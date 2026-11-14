"""Shared edge-channel helper used by both training and inference.

The 4th input channel is a line (ridge) map: it lights up on thin painted
strokes like the cat pattern and stays dark along the boundary between two
large flat regions, like a thumb against the background or the disc rim.

Keeping this in one place avoids train/inference skew - the model must see
the same line-map computation at prediction time that it was trained on.
"""

# Third-party imports
import torch
import torch.nn.functional as F

# --- Tuning knobs ------------------------------------------------------------
# Use the edge-channel panels in the notebook's Step 4b preview to check the
# effect of any change here. Changing any of these means the model has to be
# retrained and re-exported, because the channel it learned from has changed.

# EDGE_SIGMAS: blur sizes (pixels, at IMAGE_SIZE resolution) the line detector
# runs at. Each size responds best to strokes about 2x sigma wide, and the
# strongest response across sizes is kept, so strokes from ~2 to ~4 px wide
# (a near or a far disc at 128 px) all show up. Add a larger value (e.g. 2.5)
# if thick strokes start showing as two parallel lines instead of one.
EDGE_SIGMAS = (1.0, 1.5, 2.0)

# EDGE_BOUNDARY_SUPPRESSION: how much brightness slope is subtracted from the
# curvature. At the centre of a stroke the slope is zero, so strokes keep their
# full response. Along a boundary between two flat regions (thumb vs
# background, disc rim) the curvature sits where the slope is still large, so
# it cancels out. 1.0 leaves faint traces of boundaries, 1.5 removes most of
# them, and 2.0+ starts dimming thin far-away strokes too.
EDGE_BOUNDARY_SUPPRESSION = 1.5

# EDGE_SCALE: the raw response that maps to 1.0 in the channel. The raw value
# is in units of colour contrast (a stroke with contrast C at its best sigma
# scores about 0.48 * C). 0.25 puts roughly the strongest 0.1% of pixels in
# the positives at 1. This is a fixed scale on purpose, not a per-image
# normalisation, so the "how strong is this line" signal is kept.
EDGE_SCALE = 0.25


def _blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    # Kernel reaches 3 sigma either side, which covers almost all of the bell curve
    radius = max(1, int(round(3 * sigma)))
    # Pixel offsets from the centre of the kernel
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    # Gaussian weight for each offset
    kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    # Normalise so the weights sum to 1 (keeps overall brightness unchanged)
    kernel = kernel / kernel.sum()
    # Each colour channel is blurred on its own with the same kernel
    channels = img.shape[1]

    # Copy the edge pixels outward instead of padding with black, so the image border doesn't turn into a fake line
    img = F.pad(img, (radius, radius, 0, 0), mode="replicate")
    # Blur horizontally
    img = F.conv2d(img, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    # Same padding for the vertical pass
    img = F.pad(img, (0, 0, radius, radius), mode="replicate")
    # Blur vertically (two 1D passes equal one 2D Gaussian, but cheaper)
    return F.conv2d(img, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)


def _line_strength(img: torch.Tensor, sigma: float) -> torch.Tensor:
    # Blur to the chosen stroke size, then pad 1px so every pixel has all 8 neighbours
    b = F.pad(_blur(img, sigma), (1, 1, 1, 1), mode="replicate")
    # Each pixel and its left/right/up/down neighbours
    centre, left, right = b[..., 1:-1, 1:-1], b[..., 1:-1, :-2], b[..., 1:-1, 2:]
    up, down = b[..., :-2, 1:-1], b[..., 2:, 1:-1]

    # Curvature left-right and up-down (how sharply brightness bends)
    ixx = right - 2 * centre + left
    iyy = down - 2 * centre + up
    # Curvature along the diagonals
    ixy = (b[..., 2:, 2:] - b[..., 2:, :-2] - b[..., :-2, 2:] + b[..., :-2, :-2]) / 4
    # The two eigenvalues of the 2x2 curvature (Hessian) matrix are mid +- spread
    mid = (ixx + iyy) / 2
    spread = torch.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2)
    # Strongest curvature in any direction - large across a stroke, for light-on-dark and dark-on-light alike
    curvature = torch.maximum((mid + spread).abs(), (mid - spread).abs())

    # Brightness slope (how steeply brightness changes)
    slope = torch.sqrt(((right - left) / 2) ** 2 + ((down - up) / 2) ** 2)
    # Scale-normalise (sigma^2, sigma) so sizes compare fairly, and subtract slope so region boundaries cancel
    return F.relu(sigma ** 2 * curvature - EDGE_BOUNDARY_SUPPRESSION * sigma * slope)


def add_edge_channel(tensor_img: torch.Tensor) -> torch.Tensor:
    # Input: (3, H, W) in [0, 1] -> output: (4, H, W) with the line map appended
    # Add a batch dimension, shaped (1, 3, H, W) for conv2d
    img = tensor_img.unsqueeze(0)
    # Line strength at every stroke size, each shaped (1, 3, H, W)
    per_sigma = torch.stack([_line_strength(img, sigma) for sigma in EDGE_SIGMAS])
    # Best size per pixel, then best colour channel - yellow on blue is faint in grayscale but strong in red and blue
    lines = per_sigma.amax(dim=0).amax(dim=1)
    # Fixed linear scale into [0, 1], shaped (1, H, W)
    lines = (lines / EDGE_SCALE).clamp(0, 1)
    # Stack the line map onto the RGB channels
    return torch.cat([tensor_img, lines], dim=0)

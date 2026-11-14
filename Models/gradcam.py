"""
Grad-CAM for CatEyesNet.

Runs every positive image through the trained checkpoint and saves a heatmap
overlay showing which regions of the image most pushed the model's decision
towards "positive". Use this to check whether the model is keying on the
structural pattern you intend, or on some confound (background, lighting,
watermark, etc).

Usage (from the project root):
    python Models/gradcam.py
"""

# Standard library imports
import os
import sys
from pathlib import Path

# Third-party imports
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Folder that this script lives in
base_dir = os.path.dirname(os.path.abspath(__file__))
# Folder holding the positive example images
positives_dir = os.path.join(base_dir, "..", "Data", "positives")
# Folder holding the saved model checkpoints
checkpoints_dir = os.path.join(base_dir, "checkpoints")
# Folder where the heatmap overlays will be written
output_dir = os.path.join(base_dir, "gradcam_output")
# Create the output folder if it doesn't already exist
os.makedirs(output_dir, exist_ok=True)

# Make the project root importable so we can use the real model/edge-channel
# code instead of a hand-copied duplicate that can drift out of sync with it.
sys.path.insert(0, os.path.dirname(base_dir))
# Import the real model definition
from cateyes_dev.model import CatEyesNet
# Import the helper that appends the edge channel to an RGB tensor
from cateyes_dev._edges import add_edge_channel

# Side length (in pixels) that every image is resized to
IMAGE_SIZE = 128
# Use the GPU when one is available, otherwise fall back to the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_latest_checkpoint(model):
    # Find every checkpoint file, sorted so the newest name comes last
    checkpoints = sorted(Path(checkpoints_dir).glob("cateyes_*.pth"))
    # Stop early with a clear error if nothing has been trained yet
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # Pick the most recent checkpoint
    latest = checkpoints[-1]
    # Load the saved weights into the model
    model.load_state_dict(torch.load(latest, map_location=device))
    # Tell the user which checkpoint was used
    print("Loaded checkpoint:", latest.name)
    # Hand the model back so the call can be chained if wanted
    return model


class GradCAM:
    """Hooks the last conv block (index 6, the 32->64 channel Conv2d) to
    capture its activations and gradients, then combines them into a heatmap."""

    def __init__(self, model, target_layer):
        # Keep a reference to the model so we can run it later
        self.model = model
        # Placeholder for the layer's output, filled by the forward hook
        self.activations = None
        # Placeholder for the layer's output gradient, filled by the backward hook
        self.gradients = None
        # Capture the layer's activations on every forward pass
        target_layer.register_forward_hook(self._save_activation)
        # Capture the gradients flowing back through the layer on every backward pass
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        # Store the activations without tracking further gradients
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        # Store the gradient of the output without tracking further gradients
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor):
        # Clear any gradients left over from a previous image
        self.model.zero_grad()
        # Forward pass to get the raw positive-class score (logit)
        logit = self.model(input_tensor)
        # Backward pass so the hooks capture the gradients
        logit.backward()

        # Global-average-pool the gradients -> one weight per channel
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        # Weighted sum of activation maps, then ReLU (only positive influence matters)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        # Drop negative values so only evidence for "positive" remains
        cam = F.relu(cam)

        # Scale the small feature map up to the full image size
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        # Convert to a plain 2D numpy array
        cam = cam.squeeze().cpu().numpy()
        # Normalise to the 0-1 range (the tiny epsilon avoids dividing by zero)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Turn the logit into a probability between 0 and 1
        probability = torch.sigmoid(logit).item()
        # Return the heatmap along with the model's confidence
        return cam, probability


def overlay_heatmap(pil_image, cam, alpha=0.45):
    # Convert the 0-1 heatmap into 0-255 greyscale pixel values
    heatmap = (cam * 255).astype(np.uint8)
    # Resize the heatmap to match the original image dimensions
    heatmap_img = Image.fromarray(heatmap).resize(pil_image.size).convert("L")

    # Simple red-channel heatmap: red = high activation, keep original elsewhere
    # Start with an all-black RGB image (PIL size is (w, h), numpy wants (h, w))
    heatmap_rgb = np.zeros((*pil_image.size[::-1], 3), dtype=np.uint8)
    # Turn the resized heatmap into a numpy array
    heatmap_arr = np.array(heatmap_img)
    # Put the activation strength into the red channel only
    heatmap_rgb[..., 0] = heatmap_arr

    # Get the original image as floats so blending doesn't overflow
    base = np.array(pil_image.convert("RGB"), dtype=np.float32)
    # Blend the original image with the heatmap using the alpha weight
    overlay = base * (1 - alpha) + heatmap_rgb.astype(np.float32) * alpha
    # Keep values in the valid pixel range and convert back to integers
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    # Return the blended result as a PIL image
    return Image.fromarray(overlay)


def main():
    # Build the model and move it to the chosen device
    model = CatEyesNet().to(device)
    # Load the newest trained weights
    load_latest_checkpoint(model)
    # Switch to evaluation mode (disables dropout, etc.)
    model.eval()

    # Pick the last convolution layer to explain (index 6, the 32 -> 64 channel Conv2d)
    target_layer = model.features[6]
    # Attach Grad-CAM hooks to that layer
    gradcam = GradCAM(model, target_layer)

    # Pipeline that resizes an image and converts it to a tensor
    to_tensor = transforms.Compose([
        # Resize to the square size the model expects
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        # Convert the PIL image into a 0-1 float tensor
        transforms.ToTensor(),
    ])

    # File types we treat as images
    image_extensions = (".jpg", ".jpeg", ".png")
    # Collect every image in the positives folder in a stable order
    positive_paths = sorted(p for p in Path(positives_dir).iterdir() if p.suffix.lower() in image_extensions)

    # Let the user know how much work is coming
    print(f"Running Grad-CAM on {len(positive_paths)} positive images...")
    # Process each positive image one at a time
    for path in positive_paths:
        # Load the image and make sure it has three colour channels
        pil_image = Image.open(path).convert("RGB")
        # Resized copy used as the background for the overlay
        resized = pil_image.resize((IMAGE_SIZE, IMAGE_SIZE))
        # Convert the image to a tensor for the model
        rgb_tensor = to_tensor(pil_image)
        # Add the edge channel, add a batch dimension, and move to the device
        input_tensor = add_edge_channel(rgb_tensor).unsqueeze(0).to(device)
        # Track gradients on the input so the backward pass works
        input_tensor.requires_grad_(True)

        # Compute the heatmap and the model's probability for this image
        cam, probability = gradcam(input_tensor)
        # Blend the heatmap onto the resized image
        overlay = overlay_heatmap(resized, cam)

        # Build the output filename, including the probability for easy sorting
        out_path = Path(output_dir) / f"{path.stem}_p{probability:.2f}.png"
        # Save the overlay to disk
        overlay.save(out_path)

    # Tell the user where to find the results
    print("Saved overlays to", output_dir)


# Only run main() when the file is executed directly, not when imported
if __name__ == "__main__":
    # Kick off the Grad-CAM run
    main()

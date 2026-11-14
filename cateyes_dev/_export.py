"""Dev-only: convert the newest trained PyTorch checkpoint to ONNX.

Run this whenever the model is retrained:

    python -m cateyes_dev._export
"""

# Standard library imports
from pathlib import Path

# Third-party imports
import torch

# The network definition the checkpoint was trained with
from .model import CatEyesNet
# Shared image size, used to build the dummy input
from .config import IMAGE_SIZE

# Root of the project (one level above this package)
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Folder the training notebook saves checkpoints into
CHECKPOINTS_DIR = PROJECT_DIR / "Models" / "checkpoints"


def export() -> Path:
    # Find every checkpoint file, sorted so the newest name comes last
    checkpoints = sorted(CHECKPOINTS_DIR.glob("cateyes_*.pth"))
    # Stop early with a clear error if nothing has been trained yet
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {CHECKPOINTS_DIR}")
    # Filenames are timestamped, so the last one sorted is the newest
    pth_path = checkpoints[-1]

    # Build an empty model with the right architecture
    model = CatEyesNet()
    # Load the trained weights into it
    model.load_state_dict(torch.load(pth_path, map_location="cpu"))
    # Switch to evaluation mode (disables dropout)
    model.eval()

    # Save the .onnx next to this file, reusing the checkpoint's name
    onnx_path = Path(__file__).resolve().parent / pth_path.with_suffix(".onnx").name

    # Dummy input: (batch, channels, height, width). Batch is made dynamic below
    # so the exported model accepts any batch size.
    dummy = torch.zeros(1, 4, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)

    # Trace the model and write it out in ONNX format
    torch.onnx.export(
        # The trained model to export
        model,
        # Example input used to trace the graph
        dummy,
        # Where to write the file
        onnx_path.as_posix(),
        # Name the input tensor
        input_names=["image"],
        # Name the output tensor
        output_names=["logit"],
        # Let the batch size vary at inference time
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
        # ONNX operator set version
        opset_version=17,
    )
    # Tell the user where the file went
    print(f"[cateyes] Exported ONNX model -> {onnx_path}")
    # Hand the path back to the caller
    return onnx_path


# Only run the export when the file is executed directly, not when imported
if __name__ == "__main__":
    # Kick off the export
    export()

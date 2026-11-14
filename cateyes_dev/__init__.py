"""CatEyes: detects whether an image contains the trained pattern.

The package itself is callable, so usage is just:

    import cateyes
    cateyes("photo.jpg")  # True or False
"""

# Standard library imports
import sys
from pathlib import Path

# Third-party imports
import numpy as np
import torch
from PIL import Image
import onnxruntime as ort

# Shared image size and match threshold
from .config import IMAGE_SIZE, DECISION_THRESHOLD
# Helper that appends the line-map edge channel the model was trained with
from ._edges import add_edge_channel

# Resolve model path relative to this file so it works after pip install
_PACKAGE_DIR = Path(__file__).resolve().parent

# Loaded lazily on first prediction (not at import time) so that tooling like
# `python -m cateyes_dev._export` can import the package before any .onnx exists
_SESSION = None
# Name of the model's input tensor, filled in when the session loads
_INPUT_NAME = None
# Name of the model's output tensor, filled in when the session loads
_OUTPUT_NAME = None


def _get_session():
    # Allow this function to fill in the module-level cache
    global _SESSION, _INPUT_NAME, _OUTPUT_NAME
    # Only load the model the first time it is needed
    if _SESSION is None:
        # Find every exported model sitting next to this file
        onnx_files = sorted(_PACKAGE_DIR.glob("cateyes_*.onnx"))
        # Stop early with a clear error if nothing has been exported yet
        if not onnx_files:
            raise FileNotFoundError(
                "No trained model found in cateyes_dev/. Train one with Models/TrainCatEyes.ipynb, "
                "then run `python -m cateyes_dev._export` to drop a cateyes_*.onnx file here."
            )
        # Filenames are timestamped, so the last one sorted is the newest
        model_path = onnx_files[-1]
        # Start an ONNX Runtime session for the chosen model
        _SESSION = ort.InferenceSession(model_path.as_posix())
        # Remember the input tensor name so predictions can feed it
        _INPUT_NAME = _SESSION.get_inputs()[0].name
        # Remember the output tensor name so predictions can read it
        _OUTPUT_NAME = _SESSION.get_outputs()[0].name
    # Hand back the cached session
    return _SESSION


def _load_image(image):
    # Accept a file path (str/Path) or an already-open PIL Image
    if isinstance(image, (str, Path)):
        # Open the file from disk
        image = Image.open(image)
    # Make sure the image has exactly three colour channels
    return image.convert("RGB")


def _predict(image):
    # Get the (cached) inference session
    session = _get_session()
    # Load the image and resize it to the square size the model expects
    img = _load_image(image).resize((IMAGE_SIZE, IMAGE_SIZE))
    # Scale to [0, 1] floats
    array = np.asarray(img, dtype=np.float32) / 255.0
    # Arrange as (channels, height, width) and convert to a tensor
    tensor = torch.from_numpy(np.transpose(array, (2, 0, 1)))
    # Append the line-map edge channel the model was trained with
    tensor = add_edge_channel(tensor)
    # Add a batch dimension and convert back to numpy for ONNX Runtime
    array = tensor.unsqueeze(0).numpy()
    # Run inference - model outputs a raw logit, not a probability
    logit = session.run([_OUTPUT_NAME], {_INPUT_NAME: array})[0].squeeze()
    # Squash the logit into a 0-1 probability with a sigmoid
    probability = 1.0 / (1.0 + np.exp(-logit))
    # Compare against the threshold to get a plain True/False
    return bool(probability > DECISION_THRESHOLD)


# Inherit from the module's metaclass to customize module behavior
class _CallableModule(type(sys.modules[__name__])):
    def __call__(self, image):
        # This runs when you call cateyes(image)
        return _predict(image)


# Replace the module's class so it becomes callable
sys.modules[__name__].__class__ = _CallableModule

# CatEyes

Detects whether an image contains a trained pattern.

Using the TrainCatEyes notebook will allow you to create a small 2D convolutional NN which can correctly identify
a pattern shared between images within a positives folder. 

There is an app implementation included in this repo which shows the fun that can be had with this network.

## Installation

```bash
pip install git+https://github.com/Exley12/CatEyes.git
```

## Usage

Import `cateyes` and call it on an image to get `True` or `False`.

```python
import cateyes

# Pass a file path
result = cateyes("photo.jpg")  # True

# Or use an already-open PIL image
from PIL import Image
result = cateyes(Image.open("photo.jpg"))
```

## Web app

`App/` holds a small drag-and-drop web app. Drop a photo in, watch it scan,
and score 10 points for every match.

```bash
python App/server.py
```

Then open http://127.0.0.1:5000 in a browser. Any `.piskel` sprite placed in
`App/Sprites/` joins the rotation of cats on the next page load.

## Development setup

```bash
# Create the virtual environment
python3.12 -m venv .cateyes_venv

# Install every dependency plus the cateyes package
./package_installer.sh
```

### Training data

Training data lives in `Data/`, which is not included in the repo.

- Place images of the pattern within `Data/positives/`.
- Place random images within `Data/negatives/`. An example set can be found at
  https://datasetsearch.research.google.com/

### Retraining the model

`cateyes_dev/` is the dev workbench; the installed `cateyes` package is a
frozen snapshot of it.

1. **Train**: run `Models/TrainCatEyes.ipynb` end to end. This saves a new
   timestamped checkpoint to `Models/checkpoints/`.
2. **Export**: run `python -m cateyes_dev._export`. This converts the newest
   checkpoint to ONNX and drops it in `cateyes_dev/`.
3. **Install**: run `./package_installer.sh` (or `pip install .` with the venv
   active). This freezes the current `cateyes_dev/` (code and the new `.onnx`
   both) into the venv as the version everything else (the server, etc.)
   actually uses.

Restart anything that already imported `cateyes` (e.g. `App/server.py`)
afterwards, since it caches the loaded model for the life of the process.

`Models/gradcam.py` is the exception: it reads checkpoints and edge-channel
code straight from `cateyes_dev/` directly, so it always reflects your latest
training run even before you've run step 3. It saves heatmaps showing which
parts of each positive image the model focused on.

## Project layout

```
CatEyes/
├── cateyes_dev/            # Source of the cateyes package
│   ├── __init__.py         # Makes the package callable: cateyes(image)
│   ├── config.py           # Image size and match threshold
│   ├── model.py            # CatEyesNet network definition
│   ├── _edges.py           # Line-map edge channel shared by training and inference
│   ├── _export.py          # Converts the newest checkpoint to ONNX
│   └── cateyes_*.onnx      # The exported model that ships with the package
├── Models/
│   ├── TrainCatEyes.ipynb  # Training notebook
│   └── gradcam.py          # Grad-CAM heatmaps for checking what the model sees
├── App/
│   ├── server.py           # Flask backend
│   ├── static/index.html   # Drag-and-drop frontend
│   └── Sprites/            # Pixel-art cat sprites (.piskel)
├── package_installer.sh    # Installs everything into .cateyes_venv
├── packages.txt            # Full development dependency list
└── pyproject.toml          # Package metadata
```

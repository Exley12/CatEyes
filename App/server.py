"""CatEyes app backend.

Run from the project root (with .cateyes_venv active):

    python App/server.py

then open http://127.0.0.1:5000 in a browser.

The cateyes package is imported lazily inside /predict so the server still
starts (and the UI still loads) before the model has been exported. Until a
cateyes_*.onnx exists in cateyes_dev/, /predict answers 503 and the page
shows a "cats are still asleep" message instead of crashing.
"""

# Standard library imports
import base64
import io
import json
import os
import threading
from pathlib import Path

# Third-party imports
from flask import Flask, jsonify, request
from PIL import Image

# Create the Flask app, serving App/static/ at the site root
app = Flask(__name__, static_folder="static", static_url_path="")

# Folder this file lives in (App/), so paths work whatever directory the server is started from
APP_DIR = Path(__file__).resolve().parent
# Folder holding the .piskel cat sprites
SPRITES_DIR = APP_DIR / "Sprites"
# Where player accounts are saved, so they survive a server restart
ACCOUNTS_FILE = APP_DIR / "accounts.json"
# Longest allowed player name
MAX_NAME_LENGTH = 16
# Points for each photo with a cat in it
POINTS_PER_CAT = 10
# How many players the leaderboard shows
LEADERBOARD_SIZE = 10


# ---------- Accounts ----------
# There are no passwords: an account only ever gains points, so anyone typing a
# name just plays as that name. Accounts are keyed by the lowercase name so
# "Matt" and "matt" are the same player, and keep the casing typed first.

# Flask's dev server runs requests on several threads, so every read-modify-write takes this lock
_accounts_lock = threading.Lock()


def _load_accounts():
    """Read the saved accounts, or start empty if the file is missing or unreadable."""
    # No file yet means nobody has played
    if not ACCOUNTS_FILE.exists():
        return {}
    try:
        # Parse the saved table
        return json.loads(ACCOUNTS_FILE.read_text())
    except (OSError, ValueError):
        # A broken file shouldn't stop the server from starting
        app.logger.warning("Could not read %s, starting with no accounts", ACCOUNTS_FILE.name)
        return {}


def _save_accounts():
    """Write the accounts to disk. Must be called while holding _accounts_lock."""
    # Write to a temporary file first
    tmp = ACCOUNTS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_accounts, indent=2))
    # Then swap it in, so a crash mid-write can't wipe the existing accounts
    os.replace(tmp, ACCOUNTS_FILE)


# All accounts, loaded once at startup: {"matt": {"name": "Matt", "score": 30}}
_accounts = _load_accounts()


def _clean_name(raw):
    """Return a tidy player name, or None if it isn't allowed."""
    # Non-strings (e.g. missing JSON field) aren't names
    if not isinstance(raw, str):
        return None
    # Trim the ends and collapse runs of spaces inside
    name = " ".join(raw.split())
    # Must have 1-16 characters
    if not 1 <= len(name) <= MAX_NAME_LENGTH:
        return None
    # Printable ASCII only, since the pixel font has no glyphs for anything else
    if not all(" " <= ch <= "~" for ch in name):
        return None
    return name


@app.get("/")
def index():
    # Serve the single-page frontend
    return app.send_static_file("index.html")


def _decode_piskel(path):
    """Flatten a .piskel file's layers into one PNG data URI.

    Piskel files are JSON; each layer is a JSON string whose chunks hold
    base64 PNGs. Layers are stacked bottom-to-top in list order, each with
    its own opacity. Only the first frame is used.
    """
    # Read the file and pull out the piskel document
    doc = json.loads(path.read_text())["piskel"]
    # The flattened image, built up one layer at a time
    flat = None
    # Walk the layers from bottom to top
    for layer_str in doc["layers"]:
        # Each layer is itself stored as a JSON string
        layer = json.loads(layer_str)
        # Strip the "data:image/png;base64," prefix to get the raw base64
        b64 = layer["chunks"][0]["base64PNG"].split(",", 1)[1]
        # Decode the PNG into an RGBA image
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
        # Layer opacity, defaulting to fully opaque
        opacity = layer.get("opacity", 1)
        # Only adjust the alpha channel if the layer is partly transparent
        if opacity < 1:
            # Scale every pixel's alpha by the layer opacity
            alpha = img.getchannel("A").point(lambda a: int(a * opacity))
            # Write the scaled alpha back into the image
            img.putalpha(alpha)
        # Use the first layer as the base, then composite each later layer on top
        flat = img if flat is None else Image.alpha_composite(flat, img)
    # In-memory buffer to save the PNG into
    out = io.BytesIO()
    # Encode the flattened image as PNG
    flat.save(out, format="PNG")
    # Return it as a data URI the browser can use directly in an <img>
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


@app.get("/sprites")
def sprites():
    """Serve every sprite in App/Sprites/ — drop a new .piskel in the
    folder and it joins the rotation on next page load."""
    # Collected data URIs, one per sprite
    uris = []
    # Go through every .piskel file in a stable order
    for path in sorted(SPRITES_DIR.glob("*.piskel")):
        # A broken sprite shouldn't take down the whole endpoint
        try:
            # Decode and add the sprite
            uris.append(_decode_piskel(path))
        except Exception:
            # Log and skip anything that can't be read
            app.logger.warning("Skipping unreadable sprite file: %s", path.name)
    # Send the list back as JSON
    return jsonify(sprites=uris)


@app.post("/login")
def login():
    """Sign in as a name, creating the account on first use."""
    # Read the JSON body, tolerating a missing or malformed one
    data = request.get_json(silent=True) or {}
    # Validate the requested name
    name = _clean_name(data.get("name"))
    if name is None:
        return jsonify(error=f"Names must be 1-{MAX_NAME_LENGTH} letters, numbers or symbols."), 400

    with _accounts_lock:
        # Look the player up case-insensitively
        account = _accounts.get(name.lower())
        # First time this name has been used: create it with no points
        if account is None:
            account = {"name": name, "score": 0}
            _accounts[name.lower()] = account
            _save_accounts()
        # Send back the stored casing and current score
        return jsonify(name=account["name"], score=account["score"])


@app.get("/leaderboard")
def leaderboard():
    """The top players, highest score first."""
    with _accounts_lock:
        # Highest score first, ties broken alphabetically
        ranked = sorted(_accounts.values(), key=lambda a: (-a["score"], a["name"].lower()))
        # Only the top few
        top = [{"name": a["name"], "score": a["score"]} for a in ranked[:LEADERBOARD_SIZE]]
    return jsonify(players=top)


@app.post("/predict")
def predict():
    # Grab the uploaded file from the form data
    file = request.files.get("image")
    # Reject requests that didn't include an image
    if file is None:
        return jsonify(error="No image uploaded."), 400

    # Make sure the upload is actually a readable image
    try:
        # Open the uploaded bytes as a PIL image
        image = Image.open(io.BytesIO(file.read()))
        # Force a full decode now so a corrupt file fails here, not later
        image.load()
    except Exception:
        # Tell the user the file wasn't an image
        return jsonify(error="That file doesn't look like an image."), 400

    # Import cateyes here rather than at the top so the server can start without it
    try:
        # Once the import succeeds it's cached in sys.modules — no per-request cost
        import cateyes
    except ImportError:
        # The package hasn't been installed into this environment
        return jsonify(error="cateyes is not installed in this environment — run package_installer.sh."), 503

    # The model itself loads on the first call, so a missing .onnx shows up here
    try:
        # Cateyes handles resizing/normalisation internally; pass the PIL image as-is
        is_cat = cateyes(image)
    except FileNotFoundError:
        # No exported model exists yet
        return jsonify(error="Model not exported yet — run `python -m cateyes_dev._export` first."), 503

    # Points are awarded here rather than by the browser, so there's no "add points" endpoint to abuse
    result = {"is_cat": bool(is_cat)}
    # Which player sent the photo (no name means no points, but still a result)
    name = _clean_name(request.form.get("name"))
    if name is not None:
        with _accounts_lock:
            account = _accounts.get(name.lower())
            # Only existing accounts score; /login creates them
            if account is not None:
                # Add the points and save straight away
                if is_cat:
                    account["score"] += POINTS_PER_CAT
                    _save_accounts()
                # Tell the browser the player's new total
                result["score"] = account["score"]

    # Send the result back to the frontend
    return jsonify(result)


# Only start the server when the file is executed directly, not when imported
if __name__ == "__main__":
    # Run locally on port 5000
    app.run(host="127.0.0.1", port=5000)

#!/usr/bin/env bash
# Installs every dependency plus the cateyes package into .cateyes_venv.
# Usage: ./package_installer.sh

# Stop on any error, unset variable, or failed pipe
set -euo pipefail

# Folder this script lives in (the project root), wherever it's run from
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Location of the project's virtual environment
VENV_DIR="$SCRIPT_DIR/.cateyes_venv"
# Show which folder is being used
echo "Script dir: $SCRIPT_DIR"

# Bail out with instructions if the venv hasn't been created yet
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    # Explain what's missing
    echo "Error: no venv found at $VENV_DIR" >&2
    # Explain how to fix it
    echo "Create it first: python3.12 -m venv .cateyes_venv" >&2
    # Exit with a failure code
    exit 1
fi

# Activate the venv so pip installs into it
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

# Make sure pip itself is up to date
pip install --upgrade pip
# Install the tools for training, the notebook and the app (see packages.txt)
pip install -r "$SCRIPT_DIR/packages.txt"
# Deliberately NOT editable: this freezes whatever's currently in cateyes_dev/
# (code + newest .onnx) into the venv as a snapshot. Re-run this whenever you
# want to promote a new export - nothing updates automatically in between.
pip install "$SCRIPT_DIR[dev]"

# Confirm everything finished
echo "Done. Installed into $VENV_DIR"

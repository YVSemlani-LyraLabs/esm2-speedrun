#!/bin/bash

# Exit on any error
set -e

echo "Setting up esm2 venv..."

# Check if uv is available
if ! command -v uv &> /dev/null; then
    echo "Error: uv is not installed. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

VENV_NAME="esm2_env"
if [ ! -d "$VENV_NAME" ]; then
    echo "Creating virtual environment: $VENV_NAME"
    uv venv "$VENV_NAME" --python 3.11
else
    echo "Virtual environment $VENV_NAME already exists"
fi

source "$VENV_NAME/bin/activate"

# Ensure modern setuptools for building native/pyproject packages
echo "Upgrading setuptools..."
uv pip install --upgrade 'setuptools>=61'
uv pip install 'ninja'

# Install packages
echo "Installing required packages..."
uv pip install 'datasets'
uv pip install 'hydra-core'
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch"
uv pip install 'numpy'
uv pip install 'transformers==4.56.2'


uv pip install 'tqdm'
uv pip install 'pyfaidx'
uv pip install 'pandas'
uv pip install 'numpy'
uv pip install 'scipy'
uv pip install 'biopython'
uv pip install 'matplotlib'
uv pip install 'pysam'
uv pip install 'seaborn'
uv pip install 'neptune-scale'
uv pip install 'torchmetrics'

echo "Installation complete! To activate the virtual environment, run:"
echo "source $VENV_NAME/bin/activate"
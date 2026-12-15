#!/usr/bin/env bash
set -e

python -m ensurepip # ensures pip is installed in the current environment
pip install --upgrade pip==24.0
pip install wheel

# Install the CPU wheels before MedMNIST can pull a different PyTorch build.
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu

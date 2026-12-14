#!/usr/bin/env bash
set -e

# Resolve shared packaging and networkx constraints together with GaNDLF.
pip install -e . jupyterlab openvino-dev==2023.0.1 mlcube_docker medmnist==2.1.0
pip check
gandlf verify-install
gzip -dk -r tutorials/classification_medmnist_notebook/medmnist/dataset

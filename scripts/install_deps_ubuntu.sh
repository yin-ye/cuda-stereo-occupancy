#!/usr/bin/env bash
# Build dependencies on Ubuntu 22.04 / 24.04. Assumes the NVIDIA driver and the
# CUDA Toolkit 12.x are already installed (https://developer.nvidia.com/cuda-downloads).
set -euo pipefail
sudo apt-get update
sudo apt-get install -y build-essential cmake git unzip libopencv-dev libgtest-dev

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v nvidia-smi >/dev/null; then pip install torch torchvision
else pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu; fi
pip install -r requirements.txt

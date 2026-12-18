#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d third_party_gnm ] || git clone --depth 1 https://github.com/google/gnm.git third_party_gnm
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e "./third_party_gnm[predict,jax,pytorch]" kagglehub huggingface-hub fastapi "uvicorn[standard]" python-multipart plyfile mediapipe pytest usd-core
python - <<'P'
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks, gmr
from gnm.shape import gnm_numpy
V,H=gnm_numpy.GNMMajorVersion.V4,gnm_numpy.GNMVariant.HEAD
landmarks.LandmarkModel.from_remote(version=V,variant=H,preset=catalog.LandmarkModelPreset.VIT_LARGE); gmr.GMRModel.from_remote(version=V,variant=H)
print("models cached")
P

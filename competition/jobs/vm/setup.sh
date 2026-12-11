#!/usr/bin/env bash
# Prepares a rented GPU machine (Ubuntu with Docker and the NVIDIA runtime) to run this project's jobs as the
# Hugging Face jobs run them: Halo's image, the bucket's layout under /data/halo, caches under /data/work.
# Run once after the machine boots: `bash setup.sh`. It is safe to run again.
set -euo pipefail
IMAGE=ghcr.io/ebsc0/halo:hopper-1.3.0
sudo mkdir -p /data/halo /data/work/hf /data/work/tmp /data/code
sudo chown -R "$(id -u):$(id -g)" /data
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /data | tail -1
docker pull -q "$IMAGE"
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv  # Ubuntu's python3 ships without ensurepip
python3 -m venv --clear /data/venv
/data/venv/bin/pip install -q "huggingface_hub>=1.8.0"
docker run --rm --gpus all "$IMAGE" python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
echo setup-done

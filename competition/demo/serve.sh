#!/usr/bin/env bash
# bash serve.sh <name> <port> <server.py args ...>: the demo's model server in Halo's image, detached, on the host's
# network (job.sh's mounts and environment, plus --network host so that the forwarded port reaches it).
set -euo pipefail
name=$1; port=$2; shift 2
set -a; source /data/env; set +a
docker rm -f "$name" > /dev/null 2>&1 || true
docker run -d --name "$name" --gpus all --ipc=host --network host \
  -e HF_TOKEN -e PYTHONPATH=/workspace -e HF_HOME=/work/hf -e TMPDIR=/work/tmp -e PYTHONUNBUFFERED=1 \
  -e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v /data/halo:/mnt/halo -v /data/work:/work -v /data/code:/code:ro \
  ghcr.io/ebsc0/halo:hopper-1.3.0 \
  bash -lc "tar xzf /code/code.tar.gz -C /workspace && cd /workspace && python competition/demo/server.py --host 127.0.0.1 --port $port $(printf '%q ' "$@")"

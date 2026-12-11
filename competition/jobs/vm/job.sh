#!/usr/bin/env bash
# Runs one command in Halo's image on a rented GPU machine, with the code archive at /data/code/code.tar.gz laid
# over the image's /workspace, the bucket's copy at /mnt/halo and caches at /work, as a Hugging Face job has them.
# `bash job.sh <log name> <command ...>`; the log goes to /data/work/logs/<log name>.log. HF_TOKEN and
# WANDB_API_KEY are read from /data/env, a file only this user can read.
set -euo pipefail
name=$1; shift
mkdir -p /data/work/logs
set -a; source /data/env; set +a
docker run --rm --gpus all --ipc=host \
  -e HF_TOKEN -e WANDB_API_KEY -e PYTHONPATH=/workspace -e HF_HOME=/work/hf -e HF_DATASETS_CACHE=/work/hf/datasets \
  -e TMPDIR=/work/tmp -e HALO_DATA_ROOT=/work -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v /data/halo:/mnt/halo -v /data/work:/work -v /data/code:/code:ro \
  ghcr.io/ebsc0/halo:hopper-1.3.0 \
  bash -lc "tar xzf /code/code.tar.gz -C /workspace && cd /workspace && $(printf '%q ' "$@")" \
  2>&1 | tee "/data/work/logs/$name.log"

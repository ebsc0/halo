"""Copies parts of the storage bucket to a rented machine's /data/halo, or back. `python sync.py down runs/a/out
trainset/v1/episodes_dev.jsonl` fetches those paths; `python sync.py up rl/r2` sends a folder. Needs HF_TOKEN."""

import os
import sys
from pathlib import Path

import huggingface_hub as hub

BUCKET, LOCAL = "ebsco/halo-runs", Path("/data/halo")


def main() -> None:
    direction, paths = sys.argv[1], sys.argv[2:]
    token = os.environ["HF_TOKEN"]
    for path in paths:
        path = path.strip("/")
        local, remote = LOCAL / path, f"hf://buckets/{BUCKET}/{path}"
        if direction == "up":
            hub.sync_bucket(str(local), remote, quiet=True, token=token)
        elif Path(path).suffix:  # one file
            local.parent.mkdir(parents=True, exist_ok=True)
            hub.download_bucket_files(BUCKET, [(path, str(local))], raise_on_missing_files=True, token=token)
        else:
            local.mkdir(parents=True, exist_ok=True)
            hub.sync_bucket(remote, str(local), quiet=True, token=token)
        print(direction, path, flush=True)


if __name__ == "__main__":
    main()

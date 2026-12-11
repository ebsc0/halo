"""Copies one directory of the Modal volume `halo-runs` to the Hugging Face bucket, file for file, from inside a
Hugging Face CPU job, so that nothing passes through a laptop. Needs MODAL_TOKEN_ID, MODAL_TOKEN_SECRET and HF_TOKEN.
`pip install modal "huggingface_hub>=1.8.0" && python competition/jobs/modal_to_bucket.py trainset/v1/views`"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import huggingface_hub as hub
import modal

BUCKET = "ebsco/halo-runs"
LOCAL = Path("/work/copy")


def main() -> None:
    prefix = sys.argv[1].strip("/")
    volume = modal.Volume.from_name("halo-runs")
    entries = [entry for entry in volume.iterdir(prefix, recursive=True) if entry.type == modal.volume.FileEntryType.FILE]
    print(f"{len(entries)} files, {sum(entry.size for entry in entries) / 1e9:.1f} GB under {prefix}", flush=True)

    def fetch(entry) -> int:
        dest = LOCAL / entry.path
        if dest.exists() and dest.stat().st_size == entry.size:
            return 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".part")
        with partial.open("wb") as handle:
            for chunk in volume.read_file(entry.path):
                handle.write(chunk)
        if partial.stat().st_size != entry.size:
            raise OSError(f"{entry.path}: {partial.stat().st_size} bytes of {entry.size}")
        partial.replace(dest)
        return 1

    with ThreadPoolExecutor(48) as pool:
        for done, _ in enumerate(pool.map(fetch, entries), 1):
            if done % 5000 == 0:
                print(f"{done}/{len(entries)} fetched", flush=True)
    hub.sync_bucket(str(LOCAL / prefix), f"hf://buckets/{BUCKET}/{prefix}", quiet=True, token=os.environ["HF_TOKEN"])
    held = sum(1 for entry in hub.list_bucket_tree(BUCKET, prefix=prefix + "/", recursive=True, token=os.environ["HF_TOKEN"])
               if getattr(entry, "size", None) is not None)
    print(f"bucket holds {held} files under {prefix}; the volume held {len(entries)}", flush=True)
    if held < len(entries):
        raise SystemExit("the bucket holds fewer files than the volume")


if __name__ == "__main__":
    main()

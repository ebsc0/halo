"""Renders one shard of a training set's views in a Hugging Face job and saves them to the storage bucket through
the Hub's API, not through the bucket mount, which copies many small files one by one. The episode files are read
from the mount, the views already on the bucket are skipped (with `--skip-also`, those of another set too, whose
games are the same), and the new ones are synced to the bucket every few minutes and at the end, so a rerun
resumes. Launch it with `competition/jobs/hf_job.py run --flavor cpu-upgrade ...
-- python competition/data/build_trainset_hf.py --set trainset/v2 --shard 0 --shards 8 --workers 24`."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import huggingface_hub as hub

BUCKET, MOUNT = "ebsco/halo-runs", "/mnt/halo"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, help="the set's folder on the bucket, such as trainset/v2")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-also", action="append", default=[],
                        help="another set's folder on the bucket whose views are skipped too, such as trainset/v1")
    parser.add_argument("--local", default="/work/set")
    parser.add_argument("--every", type=int, default=300, help="seconds between syncs to the bucket")
    args = parser.parse_args()
    token, local = os.environ["HF_TOKEN"], Path(args.local)
    local.mkdir(parents=True, exist_ok=True)
    for path in Path(MOUNT, args.set).glob("episodes_*.jsonl"):
        shutil.copyfile(path, local / path.name)
    done = [item.path[len(folder) + 1:] for folder in (args.set, *args.skip_also) for item in
            hub.list_bucket_tree(BUCKET, prefix=f"{folder}/views/", token=token, recursive=True)
            if item.path.endswith(".png")]
    (local / "done.txt").write_text("\n".join(done))
    print(f"{len(done)} views already on the bucket", flush=True)

    def save() -> None:
        if (local / "views").exists():
            hub.sync_bucket(str(local / "views"), f"hf://buckets/{BUCKET}/{args.set}/views", exclude=["*.part"],
                            token=token, quiet=True)

    render = subprocess.Popen([sys.executable, str(Path(__file__).with_name("build_trainset.py")), "render",
                               "--out", str(local), "--cache", "/work/hf/hub", "--shard", str(args.shard),
                               "--shards", str(args.shards), "--workers", str(args.workers),
                               "--skip-listed", str(local / "done.txt")])
    last = time.time()
    while render.poll() is None:
        time.sleep(10)
        if time.time() - last >= args.every:
            save()
            last = time.time()
    save()
    print(f"saved shard {args.shard}", flush=True)
    sys.exit(render.returncode)


if __name__ == "__main__":
    main()

"""Lays the training data out as the training configs name it: the files of the dataset repository
`ebsco/groundcua-crop-game` (`stage_dataset.py` put them there) under `--to`, /mnt/halo by default, with the rows
where the configs read them and the images where the rows name them.

    python competition/data/fetch_dataset.py                 # everything, 19 GB of images
    python competition/data/fetch_dataset.py --only round1   # the images of supervised round 1 (or round2, rl)

A rows or groups file names its images under /mnt/halo. With another `--to`, the copies written there name them under
`--to`, and a config's `dataset` has to name the copy. A tar is deleted once it is unpacked, and a rerun skips the
tars whose images are already there."""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

REPO = "ebsco/groundcua-crop-game"
MOUNT = "/mnt/halo"
# A file of the repository, and where the configs and the launchers read it under the mount.
PLACES = {
    "rows/rows_round1.jsonl": "trainset/v1/rows_train.jsonl",
    "rows/rows_round2.jsonl": "rows/s2/rows_s2.jsonl",
    "rl/groups.jsonl": "rl/r1/merged/groups.jsonl",
    "rl/groups_like.jsonl": "rl/r1/merged/groups_like.jsonl",
    "episodes/v2/episodes_train.jsonl": "trainset/v2/episodes_train.jsonl",
    "episodes/v2/episodes_dev.jsonl": "trainset/v2/episodes_dev.jsonl",
}


def main() -> None:
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--to", default=MOUNT, help="the folder that stands for /mnt/halo")
    parser.add_argument("--only", help="unpack only the tars whose name starts with this: round1, round2 or rl")
    parser.add_argument("--revision", help="a commit of the dataset repository")
    args = parser.parse_args()
    to = Path(args.to).expanduser().resolve()

    def fetch(name: str, folder: str | None = None) -> Path:
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=args.revision, local_dir=folder))

    for name, place in PLACES.items():
        target = to / place
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(fetch(name).read_text().replace(f"{MOUNT}/", f"{to}/"))
        print(f"{name} -> {target}", flush=True)

    shards: dict[str, list[str]] = {}
    with fetch("views/index.jsonl").open() as lines:
        for line in lines:
            entry = json.loads(line)
            shards.setdefault(entry["shard"], []).append(entry["path"])
    for shard, paths in sorted(shards.items()):
        if args.only and not Path(shard).name.startswith(args.only):
            continue
        if all((to / path).exists() for path in paths):
            print(f"{shard}: {len(paths)} images already there", flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=to) as scratch, tarfile.open(fetch(shard, scratch)) as tar:
            tar.extractall(to, filter="data")
        missing = [path for path in paths if not (to / path).exists()]
        if missing:
            raise SystemExit(f"{shard}: {len(missing)} images of the index are not in the tar, such as {missing[0]}")
        print(f"{shard}: {len(paths)} images", flush=True)


if __name__ == "__main__":
    main()

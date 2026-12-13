"""Lays the training data out as the training configs name it: the files of the dataset repository
`ebsco/groundcua-crop-game` (`stage_dataset.py` put them there) under `--to`, /mnt/halo by default, with the rows
where the configs read them and the images where the rows name them.

    python competition/data/fetch_dataset.py                 # everything: 40 tars, 19 GB of images
    python competition/data/fetch_dataset.py --only round1   # the images one part's files name: round1, round2 or rl

A part's images are not all in its own tars: an image both rounds name is in a round-1 tar only. So the script reads
the images the part's files name, finds each one's tar in `views/index.jsonl`, and unpacks only those images.
`--only round2` reads all 38 tars of the two rounds (18.4 GB) for its 7.5 GB of images, since 1,018 of them are
spread over the 23 round-1 tars; round1 reads those 23 (11.2 GB) and rl its own 2 (0.7 GB). An image that the index
or its tar lacks stops the script, before any tar is read when the index lacks it.

A rows or groups file names its images under /mnt/halo. With another `--to`, the copies written there name them under
`--to`, and a config's `dataset` has to name the copy. A tar is deleted once it is unpacked, and a rerun skips the
tars whose images are already there. While the repository is private, the download needs a token that can read it
(`HF_TOKEN`)."""

import argparse
import json
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path

from stage_dataset import GROUPS, INDEX, REPO, ROOT, distinct_images

# A file of the repository, and where the configs and the launchers read it under the mount.
PLACES = {
    "rows/rows_round1.jsonl": "trainset/v1/rows_train.jsonl",
    "rows/rows_round2.jsonl": "rows/s2/rows_s2.jsonl",
    "rl/groups.jsonl": "rl/r1/merged/groups.jsonl",
    "rl/groups_like.jsonl": "rl/r1/merged/groups_like.jsonl",
    "episodes/v2/episodes_train.jsonl": "trainset/v2/episodes_train.jsonl",
    "episodes/v2/episodes_dev.jsonl": "trainset/v2/episodes_dev.jsonl",
}
PARTS = dict(GROUPS)  # a part's name and the files whose images it needs


def lay_out(fetch: Callable[..., Path], to: Path, only: str | None = None) -> None:
    """Writes the files of PLACES under `to`, naming their images under `to`, and unpacks every image that the files
    of part `only` (of every part by default) name. `fetch(name, folder=None)` returns the local path of a repository
    file, downloaded into `folder` when one is given. Raises SystemExit on an image the index or its tar lacks."""
    sources = {}
    for name, place in PLACES.items():
        sources[name] = fetch(name)
        target = to / place
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(sources[name].read_text().replace(ROOT, f"{to}/"))
        print(f"{name} -> {target}", flush=True)

    files = PARTS[only] if only else [file for part in PARTS.values() for file in part]
    needed = set().union(*(distinct_images(sources[file]) for file in files))
    with fetch(INDEX).open() as lines:
        shard_of = {entry["path"]: entry["shard"] for entry in map(json.loads, lines)}
    unindexed = sorted(needed - shard_of.keys())
    if unindexed:
        raise SystemExit(
            f"{len(unindexed)} images that {', '.join(files)} name are not in {INDEX}, such as {unindexed[0]}"
        )
    shards: dict[str, list[str]] = {}
    for path in sorted(needed):
        shards.setdefault(shard_of[path], []).append(path)
    for shard, paths in sorted(shards.items()):
        if all((to / path).exists() for path in paths):
            print(f"{shard}: {len(paths)} images already there", flush=True)
            continue
        wanted = set(paths)
        with tempfile.TemporaryDirectory(dir=to) as scratch, tarfile.open(fetch(shard, scratch)) as tar:
            tar.extractall(to, members=[member for member in tar if member.name in wanted], filter="data")
        missing = [path for path in paths if not (to / path).exists()]
        if missing:
            raise SystemExit(f"{shard}: {len(missing)} images of the index are not in the tar, such as {missing[0]}")
        print(f"{shard}: {len(paths)} images", flush=True)


def main() -> None:
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--to", default=ROOT, help="the folder that stands for /mnt/halo")
    parser.add_argument("--only", choices=sorted(PARTS), help="unpack only the images of this part's files")
    parser.add_argument("--revision", help="a commit of the dataset repository")
    args = parser.parse_args()

    def fetch(name: str, folder: str | None = None) -> Path:
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=args.revision, local_dir=folder))

    lay_out(fetch, Path(args.to).expanduser().resolve(), args.only)


if __name__ == "__main__":
    main()

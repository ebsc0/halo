"""Looks for exact duplicates between the screenshots behind the training rows and the screenshots of ScreenSpot-Pro.

    python competition/data/audit_images.py --out audit.json
    python competition/data/audit_images.py --episodes rl=episodes_unseen_whole.jsonl   # add a local episode file

Two files are duplicates when their bytes are equal, which this script reads as an equal SHA-256 in the Hub's LFS
record of each file. No image is downloaded unless `--download_check` asks: the digests come from the file trees of `ServiceNow/GroundCUA` and
`likaixin/ScreenSpot-Pro` at pinned commits. A file name is never taken for a digest: GroundCUA's image names are 64
hex characters, and none of them is the SHA-256 of its file.

The rows and the episodes come from `ebsco/groundcua-crop-game` (about 190 MB; it needs a token with read access
while the repository is private). A row names its episode, an episode names its canvas, and a canvas names the
GroundCUA screenshots it was drawn from. Those screenshots are compared, at four levels: the episodes of the
supervised rows of rounds 1 and 2, every training episode, the development episodes, and every image of GroundCUA.
The RL games' episodes are not in the dataset repository (`rl/episodes_unseen_whole.jsonl` on the bucket
`ebsco/halo-runs`), so `--episodes` adds them from a local copy.

A screenshot that was re-encoded, resized or cropped has other bytes and is not found: this is not a near-duplicate
check. `--download_check N` downloads N images of each repository and checks that the bytes hash to the LFS digest.
"""

import argparse
import hashlib
import json
import random
import re
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

CROP_GAME = ("ebsco/groundcua-crop-game", "c1e46ebd6ffbebc8fdef9a8ce3a9a7ffbd269383")
GROUNDCUA = ("ServiceNow/GroundCUA", "5d6845b0116029d46ec762e734701c5b8ce207c3")
SCREENSPOT_PRO = ("likaixin/ScreenSpot-Pro", "210e78d3844251110bff86c95835ebd37a6930fa")
ROWS = ("rows/rows_round1.jsonl", "rows/rows_round2.jsonl")
EPISODES = {"train": "episodes/v2/episodes_train.jsonl", "dev": "episodes/v2/episodes_dev.jsonl"}
# GroundCUA's folders for the applications it shares with ScreenSpot-Pro, which training leaves out.
SHARED_APPS = {"Blender", "PyCharm", "VSCode"}


def fetch(repo: tuple[str, str], name: str) -> Path:
    return Path(hf_hub_download(repo[0], name, repo_type="dataset", revision=repo[1]))


def lines(path: Path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def image_digests(api: HfApi, repo: tuple[str, str]) -> dict[str, tuple[str, int]]:
    """The SHA-256 and size of every PNG under `images/`, from the LFS records of the repository's tree."""
    digests = {}
    for entry in api.list_repo_tree(
        repo[0], repo_type="dataset", revision=repo[1], path_in_repo="images", recursive=True
    ):
        if not entry.path.lower().endswith(".png"):
            continue
        if getattr(entry, "lfs", None) is None:
            raise SystemExit(f"{repo[0]}: {entry.path} is not an LFS file, so the tree holds no SHA-256 for it")
        digests[entry.path] = (entry.lfs.sha256, entry.lfs.size)
    return digests


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_bytes(repo: tuple[str, str], digests: dict[str, tuple[str, int]], download: int, seed: int) -> dict:
    """Hashes the images of `repo` already in the local Hub cache, and `download` more drawn with `seed`."""
    cached = {}
    for path in digests:
        local = try_to_load_from_cache(repo[0], path, revision=repo[1], repo_type="dataset")
        if isinstance(local, str):
            cached[path] = Path(local)
    drawn = random.Random(seed).sample(sorted(set(digests) - set(cached)), download)
    with tempfile.TemporaryDirectory() as scratch:
        for path in drawn:
            cached[path] = Path(
                hf_hub_download(repo[0], path, repo_type="dataset", revision=repo[1], local_dir=scratch)
            )
        wrong = sorted(path for path, local in cached.items() if sha256(local) != digests[path][0])
    return {"files_hashed": len(cached), "downloaded": len(drawn), "digest_differs": wrong}


def tiles(episodes) -> set[str]:
    return {tile["image"] for episode in episodes for tile in episode["canvas"]["tiles"]}


def view_key(path: str) -> str:
    """A view's name with its two-character folder, which is the same under every mount (`0e/0ec14856454f1a63_7.png`)."""
    return "/".join(Path(path).parts[-2:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--episodes",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="another local episode file to compare, such as the RL games",
    )
    parser.add_argument(
        "--download_check",
        type=int,
        default=0,
        metavar="N",
        help="download N images of each repository and check their bytes against the LFS digest",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="write the report here as JSON")
    args = parser.parse_args()
    start = time.perf_counter()
    api = HfApi()

    episodes = {name: {e["id"]: e for e in lines(fetch(CROP_GAME, path))} for name, path in EPISODES.items()}
    for spec in args.episodes:
        name, _, path = spec.partition("=")
        episodes[name] = {e["id"]: e for e in lines(Path(path))}

    # A row's id is its episode's id and the pass it answers (`train-0002a9e89839-whole-3`).
    rows = [row for name in ROWS for row in lines(fetch(CROP_GAME, name))]
    row_episodes = {re.sub(r"-\d+$", "", row["id"]) for row in rows}
    views_off_episode = 0
    for row in rows:
        episode = episodes["train"].get(re.sub(r"-\d+$", "", row["id"]))
        names = {
            view_key(item["image"])
            for turn in row["prompt"]
            for item in turn["content"]
            if isinstance(item, dict) and item.get("type") == "image"
        }
        if episode is None or not names <= {view_key(step["image"]) for step in episode["passes"]}:
            views_off_episode += 1
    targets_off_canvas = sum(
        e["target"]["image"] not in tiles([e]) for group in episodes.values() for e in group.values()
    )

    groundcua = image_digests(api, GROUNDCUA)
    screenspot = image_digests(api, SCREENSPOT_PRO)
    annotated = set()
    for entry in api.list_repo_tree(
        SCREENSPOT_PRO[0], repo_type="dataset", revision=SCREENSPOT_PRO[1], path_in_repo="annotations"
    ):
        if entry.path.endswith(".json"):
            annotated |= {
                f"images/{item['img_filename']}" for item in json.loads(fetch(SCREENSPOT_PRO, entry.path).read_text())
            }
    benchmark: dict[str, list[str]] = {}
    for path, (digest, _) in screenspot.items():
        benchmark.setdefault(digest, []).append(path)
    benchmark_annotated = {screenspot[path][0] for path in annotated if path in screenspot}

    sets = {"sft_rows": tiles(episodes["train"][key] for key in row_episodes if key in episodes["train"])}
    sets |= {f"{name}_episodes": tiles(group.values()) for name, group in episodes.items()}
    sets["groundcua_all"] = set(groundcua)
    used = {groundcua[path][0] for path in sets["sft_rows"]}
    shared_dev = {path for path in sets["dev_episodes"] if groundcua[path][0] in used}
    affected = sorted(e["id"].removesuffix("-whole") for e in episodes["dev"].values()
                      if e["start"] == "whole" and tiles([e]) & shared_dev)
    levels = {}
    for name, paths in sets.items():
        found = [path for path in paths if path in groundcua]
        digests = {groundcua[path][0] for path in found}
        matches = sorted((path, other) for path in found for other in benchmark.get(groundcua[path][0], ()))
        levels[name] = {
            "screenshots": len(paths),
            "absent_from_groundcua_tree": len(paths) - len(found),
            "distinct_sha256": len(digests),
            "in_shared_apps": sum(Path(path).parts[1] in SHARED_APPS for path in found),
            "sha256_shared_with_screenspot_pro_all": len(digests & set(benchmark)),
            "sha256_shared_with_screenspot_pro_annotated": len(digests & benchmark_annotated),
            "matches": [{"groundcua": path, "screenspot_pro": other} for path, other in matches],
        }

    report = {
        "unit": "file bytes: SHA-256 from the Hub's LFS record of each PNG (exact duplicates only, not perceptual)",
        "revisions": dict((CROP_GAME, GROUNDCUA, SCREENSPOT_PRO)),
        "rows": {
            "rows": len(rows),
            "episodes": len(row_episodes),
            "episode_missing": len(row_episodes - set(episodes["train"])),
            "rows_with_a_view_outside_their_episode": views_off_episode,
        },
        "episodes": {name: len(group) for name, group in episodes.items()},
        "targets_not_on_their_canvas": targets_off_canvas,
        "development": {"shared_source_files": sorted(shared_dev), "affected_targets": affected},
        "groundcua": {
            "images": len(groundcua),
            "distinct_sha256": len({d for d, _ in groundcua.values()}),
            "names_equal_to_their_sha256": sum(Path(p).stem == d for p, (d, _) in groundcua.items()),
        },
        "screenspot_pro": {
            "images": len(screenspot),
            "annotated_images": len(annotated),
            "distinct_annotated_sha256": len(benchmark_annotated),
            "annotated_absent_from_tree": len(annotated - set(screenspot)),
            "distinct_sha256": len(benchmark),
        },
        "levels": levels,
        "byte_check": {
            repo[0]: check_bytes(repo, digests, args.download_check, args.seed)
            for repo, digests in ((GROUNDCUA, groundcua), (SCREENSPOT_PRO, screenspot))
        },
        "seconds": None,
    }
    report["seconds"] = round(time.perf_counter() - start, 1)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

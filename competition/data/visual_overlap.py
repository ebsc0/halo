"""Measures how close, in a coarse picture, the screenshots behind the training rows come to ScreenSpot-Pro's.

    python competition/data/visual_overlap.py plan --work DIR      # the images to compare (reads both supervised rows files)
    python competition/data/visual_overlap.py thumbs --work DIR    # downloads them and keeps a thumbnail of each
    python competition/data/visual_overlap.py compare --work DIR   # nearest neighbours, written to DIR/report.json

The measure: each screenshot is converted to RGB and resampled to 64x64 with Pillow's LANCZOS filter, whatever its
shape, and two screenshots are as far apart as the root mean square of the difference of their thumbnails on the 0
to 255 scale. The default also compares 16x16 thumbnails, the means of 4x4 blocks of the 64x64 ones, which move
less under a small crop. A copy that was re-encoded or resized keeps a small distance; a copy that was cropped,
recoloured or edited may not. The altered copies calibrate this check for specific transformations.
It cannot rule out all near duplicates.

`plan` takes the distinct screenshots (by the SHA-256 of their bytes) that tile the episodes of the supervised rows of
rounds 1 and 2, those of the development episodes, and the distinct screenshots that ScreenSpot-Pro's annotations
name. `thumbs` downloads each one from the Hub's Xet storage, checks its SHA-256, and keeps its thumbnail; for a
benchmark screenshot it also keeps thumbnails of four altered copies (half size, JPEG at quality 75, 2% and 5% cut
from each edge), which calibrate the distance. `compare` finds, by exact distance, the nearest training screenshot of
every benchmark and development screenshot, and the nearest other screenshot within each set for reference.

`thumbs` and `compare` read only public repositories and need no token. On 4 CPUs, `thumbs` took 14 minutes for
21,501 images (11.6 GB, deleted as it goes) and `compare` 11 minutes, most of it training against training.
"""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from audit_images import CROP_GAME, EPISODES, GROUNDCUA, ROWS, SCREENSPOT_PRO, fetch, lines, tiles

SIDE = 64
CONTROLS = ("half_size", "jpeg_q75", "cut_2pct", "cut_5pct")
REPOS = {"sft": GROUNDCUA, "dev": GROUNDCUA, "ssp": SCREENSPOT_PRO}
THRESHOLDS = (1, 2, 5, 10, 15, 20, 30)


def tree(repo: tuple[str, str]) -> dict[str, dict]:
    """The LFS SHA-256, size and Xet hash of every PNG under `images/` at the pinned commit."""
    entries = HfApi().list_repo_tree(
        repo[0], repo_type="dataset", revision=repo[1], path_in_repo="images", recursive=True
    )
    return {
        e.path: {"sha256": e.lfs.sha256, "bytes": e.lfs.size, "xet_hash": e.xet_hash}
        for e in entries
        if e.path.lower().endswith(".png")
    }


def plan(work: Path) -> None:
    episodes = {name: {e["id"]: e for e in lines(fetch(CROP_GAME, path))} for name, path in EPISODES.items()}
    row_episodes = {re.sub(r"-\d+$", "", row["id"]) for name in ROWS for row in lines(fetch(CROP_GAME, name))}
    annotated = set()
    for entry in HfApi().list_repo_tree(
        SCREENSPOT_PRO[0], repo_type="dataset", revision=SCREENSPOT_PRO[1], path_in_repo="annotations"
    ):
        if entry.path.endswith(".json"):
            items = json.loads(fetch(SCREENSPOT_PRO, entry.path).read_text())
            annotated |= {f"images/{item['img_filename']}" for item in items}
    paths = {
        "sft": tiles(episodes["train"][key] for key in row_episodes),
        "dev": tiles(episodes["dev"].values()),
        "ssp": annotated,
    }
    trees = {GROUNDCUA: tree(GROUNDCUA), SCREENSPOT_PRO: tree(SCREENSPOT_PRO)}
    images = []
    for name, chosen in paths.items():
        files = trees[REPOS[name]]
        by_digest: dict[str, list[str]] = {}
        for path in sorted(chosen):
            by_digest.setdefault(files[path]["sha256"], []).append(path)
        images += [{"set": name, "paths": group, **files[group[0]]} for _, group in sorted(by_digest.items())]
    work.mkdir(parents=True, exist_ok=True)
    revisions = dict((CROP_GAME, GROUNDCUA, SCREENSPOT_PRO))
    (work / "images.json").write_text(json.dumps({"revisions": revisions, "images": images}) + "\n")
    print({name: sum(i["set"] == name for i in images) for name in paths}, flush=True)


def thumbnail(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB").resize((SIDE, SIDE), Image.LANCZOS), dtype=np.uint8)


def altered(image: Image.Image, control: str) -> Image.Image:
    width, height = image.size
    if control == "half_size":
        return image.resize((max(1, width // 2), max(1, height // 2)), Image.LANCZOS)
    if control == "jpeg_q75":
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=75)
        return Image.open(io.BytesIO(buffer.getvalue()))
    cut = {"cut_2pct": 0.02, "cut_5pct": 0.05}[control]
    return image.crop((round(width * cut), round(height * cut), round(width * (1 - cut)), round(height * (1 - cut))))


def read_one(job: tuple[str, str, bool]) -> dict:
    path, digest, with_controls = job
    data = Path(path).read_bytes()
    Path(path).unlink()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path}: the downloaded bytes do not hash to {digest}")
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        out = {"thumb": thumbnail(image), "size": image.size, "mode": image.mode}
        if with_controls:
            out |= {control: thumbnail(altered(image, control)) for control in CONTROLS}
    return out


def thumbs(work: Path, batch: int, workers: int) -> None:
    from hf_xet import XetFileInfo, XetSession

    images = json.loads((work / "images.json").read_text())["images"]
    (work / "thumbs").mkdir(exist_ok=True)
    session = XetSession()
    with ProcessPoolExecutor(workers) as pool:
        for name, repo in REPOS.items():
            todo = [image for image in images if image["set"] == name]
            refresh = f"https://huggingface.co/api/datasets/{repo[0]}/xet-read-token/{repo[1]}"
            for start in range(0, len(todo), batch):
                out = work / "thumbs" / f"{name}-{start // batch:04d}.npz"
                if out.exists():
                    continue
                chunk, began = todo[start : start + batch], time.time()
                with tempfile.TemporaryDirectory() as scratch:
                    files = [f"{scratch}/{image['sha256']}.png" for image in chunk]
                    with session.new_file_download_group(token_refresh_url=refresh) as group:
                        for image, file in zip(chunk, files, strict=True):
                            group.start_download_file(XetFileInfo(image["xet_hash"], image["bytes"]), file)
                    fetched = time.time()
                    jobs = [(file, image["sha256"], name == "ssp") for image, file in zip(chunk, files, strict=True)]
                    done = list(pool.map(read_one, jobs, chunksize=4))
                arrays = {
                    "sha256": np.array([image["sha256"] for image in chunk]),
                    "size": np.array([d["size"] for d in done]),
                    "mode": np.array([d["mode"] for d in done]),
                    "thumb": np.stack([d["thumb"] for d in done]),
                }
                if name == "ssp":
                    arrays |= {control: np.stack([d[control] for d in done]) for control in CONTROLS}
                np.savez_compressed(out.with_suffix(".tmp.npz"), **arrays)
                out.with_suffix(".tmp.npz").rename(out)
                print(
                    f"{out.name}: {len(chunk)} images, {sum(i['bytes'] for i in chunk) / 1e6:.0f} MB, download "
                    f"{fetched - began:.0f} s, thumbnails {time.time() - fetched:.0f} s",
                    flush=True,
                )


def load(work: Path, name: str) -> dict[str, np.ndarray]:
    parts = [dict(np.load(path)) for path in sorted((work / "thumbs").glob(f"{name}-*.npz"))]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def nearest(a: np.ndarray, b: np.ndarray, same: bool = False, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For each thumbnail of `a`, the index of the nearest thumbnail of `b` and their RMSE (itself left out if `same`)."""
    a = a.reshape(len(a), -1).astype(np.float64)
    b = b.reshape(len(b), -1).astype(np.float64)
    b_sq = (b * b).sum(1)
    index, rmse = np.empty(len(a), dtype=np.int64), np.empty(len(a))
    for start in range(0, len(a), chunk):
        part = a[start : start + chunk]
        squared = (part * part).sum(1)[:, None] + b_sq[None, :] - 2.0 * part @ b.T
        if same:
            squared[np.arange(len(part)), np.arange(start, start + len(part))] = np.inf
        # The expansion loses digits; the five best candidates are measured again exactly.
        k = min(5, len(b))
        candidates = np.argpartition(squared, k - 1, axis=1)[:, :k]
        exact = ((part[:, None, :] - b[candidates]) ** 2).mean(2)
        if same:
            exact[candidates == np.arange(start, start + len(part))[:, None]] = np.inf
        best = exact.argmin(1)
        index[start : start + len(part)] = candidates[np.arange(len(part)), best]
        rmse[start : start + len(part)] = np.sqrt(exact[np.arange(len(part)), best])
    return index, rmse


def summary(values: np.ndarray) -> dict:
    quantiles = {f"p{q:g}": round(float(np.percentile(values, q)), 3) for q in (0, 1, 5, 25, 50, 75, 95, 99, 100)}
    return quantiles | {f"under_{t}": int((values < t).sum()) for t in THRESHOLDS} | {"n": len(values)}


def pooled(thumbs: np.ndarray, side: int) -> np.ndarray:
    """Thumbnails reduced to `side` x `side` by the mean of square blocks."""
    block = SIDE // side
    return thumbs.reshape(len(thumbs), side, block, side, block, 3).astype(np.float64).mean((2, 4))


def compare(work: Path, closest: int, sides: list[int]) -> None:
    images = json.loads((work / "images.json").read_text())
    paths = {(image["set"], image["sha256"]): image["paths"] for image in images["images"]}
    sets = {name: load(work, name) for name in REPOS}
    for name, data in sets.items():
        expected = [entry["sha256"] for entry in images["images"] if entry["set"] == name]
        if data["sha256"].tolist() != expected:
            raise ValueError(f"Mismatch between {name} thumbnails and the image plan. Finish thumbs in a clean folder.")
    report = {
        "measure": f"RMSE of {SIDE}x{SIDE} RGB thumbnails (Pillow LANCZOS, aspect ignored), 0-255 scale; a smaller "
        "side is the mean of square blocks of those",
        "revisions": images["revisions"],
        "screenshots": {name: len(s["sha256"]) for name, s in sets.items()},
        "sides": {},
    }
    for side in sides:
        thumbs = {name: pooled(s["thumb"], side) for name, s in sets.items()}
        result, found = {"nearest": {}, "controls": {}}, {}
        for query, target in (("ssp", "sft"), ("dev", "sft"), ("ssp", "ssp"), ("dev", "dev"), ("sft", "sft")):
            a, b = sets[query], sets[target]
            index, rmse = nearest(thumbs[query], thumbs[target], same=query == target)
            found[query, target] = rmse
            rows = [
                {
                    "rmse": round(float(rmse[i]), 3),
                    "sha256": str(a["sha256"][i]),
                    "paths": paths[query, str(a["sha256"][i])],
                    "size": a["size"][i].tolist(),
                    "nearest_sha256": str(b["sha256"][index[i]]),
                    "nearest_paths": paths[target, str(b["sha256"][index[i]])],
                    "nearest_size": b["size"][index[i]].tolist(),
                }
                for i in np.argsort(rmse, kind="stable")
            ]
            with (work / f"nearest-{side}-{query}-{target}.jsonl").open("w") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in rows)
            result["nearest"][f"{query}_to_{target}"] = {"rmse": summary(rmse), "closest": rows[:closest]}
            print(f"{side}: {query} -> {target}: {result['nearest'][f'{query}_to_{target}']['rmse']}", flush=True)
        # An altered copy of a benchmark screenshot, were it a training screenshot, would be found when it is nearer to
        # the screenshot than the nearest real training screenshot is.
        for control in CONTROLS:
            to_original = np.sqrt(((pooled(sets["ssp"][control], side) - thumbs["ssp"]) ** 2).mean((1, 2, 3)))
            result["controls"][control] = {
                "rmse_to_original": summary(to_original),
                "nearer_than_nearest_sft": int((to_original < found["ssp", "sft"]).sum()),
            }
        report["sides"][str(side)] = result
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["plan", "thumbs", "compare"])
    parser.add_argument("--work", type=Path, required=True, help="the folder for the plan, thumbnails and report")
    parser.add_argument("--batch", type=int, default=256, help="images downloaded at a time")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes that make thumbnails")
    parser.add_argument("--closest", type=int, default=20, help="closest pairs listed for each comparison")
    parser.add_argument("--sides", type=int, nargs="+", default=[SIDE, 16], help="thumbnail sides to compare at")
    args = parser.parse_args()
    if any(side <= 0 or SIDE % side for side in args.sides):
        parser.error("--sides must divide 64")
    if args.action == "plan":
        plan(args.work)
    elif args.action == "thumbs":
        thumbs(args.work, args.batch, args.workers)
    else:
        compare(args.work, args.closest, args.sides)


if __name__ == "__main__":
    main()

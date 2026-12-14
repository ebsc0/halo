"""Rebuild the four illustrations of the LibreOffice example using the released dataset and GroundCUA.

    python competition/writeup/training_example.py --out /tmp/writer-illustrations

The static page ships smaller JPEGs. This script neither changes the training data nor calls a labelling model.
"""

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("data", "train")]
import build_trainset as builder
import rewrite_pilot
import rows

TARGET = "train-2614e7c570bd"
REVISION = "c1e46ebd6ffbebc8fdef9a8ce3a9a7ffbd269383"


def records(name):
    path = hf_hub_download("ebsco/groundcua-crop-game", name, repo_type="dataset", revision=REVISION)
    with Path(path).open() as source:
        for line in source:
            yield json.loads(line)


def illustrate(out: Path):
    games = {g["id"]: g for g in records("episodes/v2/episodes_train.jsonl") if g["id"].startswith(TARGET + "-")}
    whole = games[TARGET + "-whole"]
    target = whole["target"]
    label, = (r for r in records("labels/groundcua_ember_v0.jsonl")
              if r["screen"] == target["screen"] and r.get("label") == target["label"])
    assert label["phrase"] == whole["instruction"] == "make the selected text italic"
    assert label["jev"] == target["jev"] == 0.95
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(builder.fetch(label["image"], None)) as source:
        marked, _ = rewrite_pilot.view(source.convert("RGB"), label["bbox"])
    # Keep the toolbar and its original annotation. All four panels use the same display aspect ratio.
    marked.crop((25, 0, 1255, 690)).save(out / "writer-label.jpg", quality=94, optimize=True)
    canvas = builder.compose(whole["canvas"], None)
    seen = set()
    for row in records("rows/rows_round1.jsonl"):
        key, _, index = row["id"].rpartition("-")
        if key not in games:
            continue
        episode = games[key]
        assert episode["canvas"] == whole["canvas"]
        assert rows.game_rows(episode, "/mnt/halo/trainset/v1", [int(index)]) == [row]
        step = episode["passes"][int(index) - 1]
        path = tuple(step["path"])
        answer = row["prompt"][1]["content"][0]["text"]
        copies = len(row["prompt"][0]["content"]) - 1
        assert (path, copies, answer) == {
            TARGET + "-whole-1": ((), 1, "6"),
            TARGET + "-inside-1": ((6,), 1, "7"),
            TARGET + "-wrong-5": ((6, 7), 3, "(1137, 251)"),
        }[row["id"]]
        view = canvas.resize(episode["render"], Image.LANCZOS, box=step["view"])
        view.thumbnail((1230, 690), Image.LANCZOS)
        view.save(out / f"writer-view-{len(path)}.jpg", quality=92, optimize=True)
        seen.add(row["id"])
        print(row["id"], path, copies, answer)
    assert len(seen) == 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    illustrate(parser.parse_args().out)

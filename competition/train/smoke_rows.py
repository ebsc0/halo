"""Builds the image rows of the LoRA smoke run in Halo's chat format: the first `--n` first-pass GroundCUA labels of the
train split with a Jev score of at least `--min-jev`, each the whole screenshot resized to `game.render_size`, the
user text of `varloop_passes_base.PROMPT`, and the answer `(x, y)`, the box's centre in the shown image's pixels. Every
row renders at reasoning effort `none`, as the evaluation does. Screenshots come from `ServiceNow/GroundCUA` (needs
HF_TOKEN). The rows name each image at `--image-root`, where the run reads them (the `halo-runs` volume's `smoke/`).
`python competition/train/smoke_rows.py --labels <groundcua_ember_v0.jsonl> --out <dir>`, then
`modal volume put halo-runs <dir> smoke`."""

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "zoom"))
sys.path.insert(0, str(Path(__file__).parents[1] / "jobs"))
import game  # noqa: E402
from varloop_passes_base import PROMPT  # noqa: E402

REPO = "ServiceNow/GroundCUA"
Image.MAX_IMAGE_PIXELS = None


def answer(size, box) -> str:
    x, y = game.to_view(size, (), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    return f"({round(x)}, {round(y)})"


def row(label: dict, image_path: str) -> dict:
    w, h = game.render_size(label["size"])
    text = PROMPT.format(instruction=label["phrase"], w=w, h=h)
    return {
        "prompt": [
            {"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": text}]},
            {"role": "assistant", "content": answer(label["size"], label["bbox"])},
        ],
        "reasoning_effort": "none",
        "id": label["id"],
        "app": label["app"],
        "size": label["size"],
        "bbox": label["bbox"],
    }


def main() -> None:
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-root", default="/mnt/halo/smoke/images")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--min-jev", type=float, default=0.8)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = []
    with open(args.labels) as lines:
        for line in lines:
            label = json.loads(line)
            if label["split"] == "train" and label["jev"] is not None and label["jev"] >= args.min_jev:
                labels.append(label)
            if len(labels) == args.n:
                break
    if len(labels) < args.n:
        raise SystemExit(f"only {len(labels)} labels pass the filter, {args.n} asked for")
    rows = []
    for label in labels:
        name = Path(label["image"]).stem + ".png"
        local = out / "images" / name
        if not local.exists():
            source = hf_hub_download(REPO, label["image"], repo_type="dataset", token=os.environ["HF_TOKEN"])
            screenshot = Image.open(source).convert("RGB")
            if list(screenshot.size) != label["size"]:
                raise ValueError(f"{label['image']} is {screenshot.size}, the label says {label['size']}")
            screenshot.resize(game.render_size(label["size"]), Image.LANCZOS).save(local)
        rows.append(row(label, f"{args.image_root}/{name}"))
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    shown = {tuple(game.render_size(label["size"])) for label in labels}
    screenshots = {r["prompt"][0]["content"][0]["image"] for r in rows}
    print(f"{len(rows)} rows, {len(screenshots)} screenshots, shown at {shown}")


if __name__ == "__main__":
    main()

"""Contact sheets of a built training set, for inspection by eye only: they are never training images. `games` draws
one sheet per game, with the view of every pass, the target outlined in red on a copy, the move under each view and
the instruction on top. `canvases` draws the whole view of each canvas with the target outlined and the instruction,
beside the target's surroundings at native size, to check that the instruction names one element.
`python competition/data/build_trainset_sheets.py games --out <built set> --sheets <folder> --count 12`"""

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_trainset as bt  # noqa: E402

game = bt.game

FONT = ImageFont.load_default(size=22)
RED = (255, 0, 0)


def outlined(out: Path, g: dict, one: dict) -> Image.Image:
    """A copy of the view of pass `one` with the target's box drawn on it."""
    img = Image.open(out / one["image"]).convert("RGB")
    size = g["canvas"]["size"]
    box = g["target"]["box"]
    x0, y0 = game.to_view(size, one["path"], box[:2])
    x1, y1 = game.to_view(size, one["path"], box[2:])
    ImageDraw.Draw(img).rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=RED, width=3)
    return img


def caption(img: Image.Image, lines: list, width: int) -> Image.Image:
    sheet = Image.new("RGB", (width, img.height + 30 * len(lines) + 10), "white")
    draw = ImageDraw.Draw(sheet)
    for i, line in enumerate(lines):
        draw.text((10, 5 + 30 * i), line, fill="black", font=FONT)
    sheet.paste(img, (0, 30 * len(lines) + 10))
    return sheet


def games(args, rows: list) -> None:
    rng = random.Random(args.seed)
    picked = []
    for start in ("whole", "inside", "wrong"):  # games of every start, the most from the whole canvas
        pool = [g for g in rows if g["start"] == start]
        picked += rng.sample(pool, min(len(pool), {"whole": args.count // 2, "inside": args.count // 4}.get(
            start, args.count - args.count // 2 - args.count // 4)))
    for k, g in enumerate(picked):
        views = []
        for i, one in enumerate(g["passes"]):
            img = outlined(args.out, g, one)
            img.thumbnail((800, 800))
            views.append(caption(img, [f"pass {i + 1}: path {one['path'] or '()'}, {one['move']}"], img.width))
        width = sum(v.width for v in views) + 10 * (len(views) - 1)
        row = Image.new("RGB", (width, max(v.height for v in views)), "white")
        x = 0
        for v in views:
            row.paste(v, (x, 0))
            x += v.width + 10
        head = [f"{g['id']}  {g['app']}  [{g['instruction_kind']}]  \"{g['instruction']}\"",
                f"start {g['start']}, again {g['again']}, centred {g['centred']}, canvas {g['canvas']['layout']} "
                f"{g['canvas']['size']}, label \"{g['target']['label']}\", click {g['click']}"]
        caption(row, head, max(width, 1200)).save(args.sheets / f"game-{k:02d}.png")


def canvases(args, rows: list) -> None:
    rng = random.Random(args.seed)
    whole = [g for g in rows if g["start"] == "whole"]
    for k, g in enumerate(rng.sample(whole, min(args.count, len(whole)))):
        img = outlined(args.out, g, g["passes"][0])
        img.thumbnail((1600, 1600))
        recipe = g["canvas"]
        tile = recipe["tiles"][recipe["target_tile"]]
        local = Image.open(bt.fetch(tile["image"], args.cache)).convert("RGB")
        scale = [tile["size"][0] / tile["source_size"][0], tile["size"][1] / tile["source_size"][1]] * 2
        box = [(v - o) / k for v, o, k in zip(g["target"]["box"], tile["offset"] * 2, scale, strict=True)]
        ImageDraw.Draw(local).rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), outline=RED, width=3)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        near = local.crop((int(cx - 300), int(cy - 200), int(cx + 300), int(cy + 200)))
        board = Image.new("RGB", (img.width + near.width + 10, max(img.height, near.height)), "white")
        board.paste(img, (0, 0))
        board.paste(near, (img.width + 10, 0))
        apps = ", ".join(t["app"] for t in recipe["tiles"])
        head = [f"{g['id']}  [{g['instruction_kind']}]  \"{g['instruction']}\"  (label \"{g['target']['label']}\")",
                f"{recipe['layout']} {recipe['size']}: {apps}"]
        caption(board, head, board.width).save(args.sheets / f"canvas-{k:02d}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("games", "canvases"))
    parser.add_argument("--out", type=Path, required=True, help="the built set: episodes_*.jsonl and views/")
    parser.add_argument("--sheets", type=Path, required=True)
    parser.add_argument("--cache", help="canvases: Hugging Face cache folder of GroundCUA")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.sheets.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for path in sorted(args.out.glob("episodes_*.jsonl")) for line in path.open()]
    (games if args.mode == "games" else canvases)(args, rows)


if __name__ == "__main__":
    main()

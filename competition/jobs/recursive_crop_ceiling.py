"""How far a recursive half-size crop could take base Inkling-2-Mini on ScreenSpot-Pro, before any training. Every
view is shown at one image-token budget. Oracle chain: at each level the view is one of the nine overlapping
half-size windows that holds the target, so the click's accuracy is the ceiling for a perfect crop-chooser. Self
chain: the model's own click centres the next half-size window, which is what training has to beat. Through
OpenRouter, with the model's written reasoning. Needs OPENROUTER_API_KEY.
`python competition/jobs/recursive_crop_ceiling.py --limit 1000`"""

import argparse
import json
import math
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import screenspot_pro_openrouter as base

BUDGET = 960  # image tokens of every view, inside the 1,024-token local attention window
LEVELS = 4  # views of 1, 1/2, 1/4 and 1/8 of the screenshot's side
MAX_UPSCALE = 4.0
lock = threading.Lock()


def holds(window, box) -> bool:
    return window[0] <= box[0] and window[1] <= box[1] and window[2] >= box[2] and window[3] >= box[3]


def half_window(centre, parent):
    """The window of half `parent`'s side centred on `centre`, moved to stay inside `parent`."""
    w, h = (parent[2] - parent[0]) / 2, (parent[3] - parent[1]) / 2
    x0 = min(max(centre[0] - w / 2, parent[0]), parent[2] - w)
    y0 = min(max(centre[1] - h / 2, parent[1]), parent[3] - h)
    return (x0, y0, x0 + w, y0 + h)


def oracle_window(parent, box, rng):
    """One of `parent`'s nine overlapping half-size windows (a 3x3 grid, a quarter apart) that holds `box`, drawn
    at random so the target is not always central; None when none holds it."""
    w, h = (parent[2] - parent[0]) / 2, (parent[3] - parent[1]) / 2
    grid = [(parent[0] + c * w / 2, parent[1] + r * h / 2, parent[0] + c * w / 2 + w, parent[1] + r * h / 2 + h)
            for r in range(3) for c in range(3)]
    options = [window for window in grid if holds(window, box)]
    return rng.choice(options) if options else None


def click(img, window, instruction: str, key: str, seed: int) -> dict:
    """The model's click on `window` of `img`, shown at the token budget, in the screenshot's pixels."""
    x0, y0 = round(window[0]), round(window[1])
    crop = img.crop((x0, y0, round(window[2]), round(window[3])))
    scale = min(MAX_UPSCALE, math.sqrt(BUDGET * base.PATCH ** 2 / (crop.width * crop.height)))
    shown, fx, fy = base.fit(crop, scale)
    answer = base.ask(shown, instruction, True, key, seed)
    point = (x0 + answer["point"][0] / fx, y0 + answer["point"][1] / fy) if answer.get("point") else None
    return {"point": point, "seen_size": shown.size, "window": [round(v) for v in window],
            **{k: answer.get(k) for k in ("text", "prompt_tokens", "reasoning_tokens", "cost", "finish", "error")}}


def run_item(item: dict, n: int, args, key: str, cache: Path) -> dict:
    url = f"{base.SSP}/images/{base.urllib.parse.quote(item['img_filename'])}"
    img = Image.open(base.fetch(url, cache / "images" / item["img_filename"])).convert("RGB")
    box, seed = item["bbox"], args.seed * 1000 + n
    rng = random.Random(seed)
    full = (0, 0, img.width, img.height)
    row = {"id": item["id"], "n": n, "ui_type": item.get("ui_type"), "size": img.size, "bbox": box, "oracle": [],
           "self": []}

    def level(window, in_view: bool) -> dict:
        result = click(img, window, item["instruction"], key, seed)
        result["in_view"] = in_view
        result["hit"] = base.inside(result["point"], box)
        result["next_holds"] = bool(result["point"]) and holds(half_window(result["point"], window), box)
        return result

    window = full
    for _ in range(LEVELS):
        if window is None:  # no half-size window of the grid holds the target: it cannot be zoomed further
            break
        row["oracle"].append(level(window, True))
        window = oracle_window(window, box, rng)
    row["self"].append(row["oracle"][0])  # the same call: the whole screenshot
    window = full
    for _ in range(LEVELS - 1):
        previous = row["self"][-1]
        if previous["point"] is None:
            break
        window = half_window(previous["point"], window)
        row["self"].append(level(window, holds(window, box)))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--out", default="/tmp/ssp/ceiling.jsonl")
    parser.add_argument("--cache", default="/tmp/ssp/cache")
    args = parser.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    cache = Path(args.cache)
    items = []
    for app in base.APPS:
        url = f"{base.SSP}/annotations/{app}.json"
        items += json.loads(base.fetch(url, cache / "annotations" / f"{app}.json").read_text())
    assert len(items) == 1581, len(items)
    random.Random(args.seed).shuffle(items)
    out = Path(args.out)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [(n, item) for n, item in enumerate(items[:args.limit]) if item["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)

    def work(pair):
        n, item = pair
        try:
            row = run_item(item, n, args, key, cache)
        except Exception as error:  # noqa: BLE001
            return {"id": item["id"], "failed": repr(error)[:300]}
        with lock, out.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        for count, row in enumerate(pool.map(work, todo), 1):
            if count % 20 == 0 or "failed" in row:
                print(f"{count}/{len(todo)} {row.get('failed', '')}", flush=True)


if __name__ == "__main__":
    main()

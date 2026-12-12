"""Base Inkling-2-Mini on ScreenSpot-Pro through OpenRouter, with the model's written reasoning: one pass at full
size, then one zoom on that click, and one pass with reasoning off. Same items, prompt and zoom window as
`screenspot_pro_base.py`, whose arms run without reasoning on Modal. Needs OPENROUTER_API_KEY in the environment.
`uv run --no-config --with pillow python competition/jobs/screenspot_pro_openrouter.py --limit 162`"""

import argparse
import base64
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
MODEL = "thinkingmachines/inkling-2-mini"
SSP = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main"
APPS = ["android_studio_macos", "autocad_windows", "blender_windows", "davinci_macos", "eviews_windows", "excel_macos", "fruitloops_windows", "illustrator_windows", "inventor_windows", "linux_common_linux", "macos_common_macos", "matlab_macos", "origin_windows", "photoshop_windows", "powerpoint_windows", "premiere_windows", "pycharm_macos", "quartus_windows", "solidworks_windows", "stata_windows", "unreal_engine_windows", "vivado_windows", "vmware_macos", "vscode_macos", "windows_common_windows", "word_macos"]
PATCH, MAX_SIDE, CROP_FRACTION, ZOOM = 40, 4096, 1 / 3, 2.0
PROMPT = ("Task: {instruction}\n\nThe image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to "
          "click, as (x, y).")
lock = threading.Lock()


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(url, timeout=120).read()
                path.write_bytes(data)
                break
            except Exception:  # noqa: BLE001
                if attempt == 4:
                    raise
                time.sleep(3 * (attempt + 1))
    return path


def fit(img, scale: float):
    """`img` resized by `scale` to whole patches, with the factors that map its pixels back."""
    w = max(PATCH, round(img.width * scale / PATCH) * PATCH)
    h = max(PATCH, round(img.height * scale / PATCH) * PATCH)
    if (w, h) == img.size:
        return img, 1.0, 1.0
    return img.resize((w, h), Image.LANCZOS), w / img.width, h / img.height


def ask(img, instruction: str, reasoning: bool, key: str, seed: int) -> dict:
    """One answer of the model to one image: its text, its click in the image's pixels, and the usage."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}},
               {"type": "text", "text": PROMPT.format(instruction=instruction, w=img.width, h=img.height)}]
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "seed": seed,
            "max_tokens": 6000 if reasoning else 64, "usage": {"include": True}}
    if not reasoning:
        body["reasoning"] = {"effort": "none"}
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    last = None
    for attempt in range(6):
        try:
            started = time.time()
            reply = json.load(urllib.request.urlopen(request, timeout=600))
            if "choices" not in reply:
                raise RuntimeError(json.dumps(reply)[:300])
            message = reply["choices"][0]["message"]
            text = message.get("content") or ""
            numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)][:2]
            usage = reply.get("usage", {})
            return {"text": text.strip()[:200], "point": tuple(numbers) if len(numbers) == 2 else None,
                    "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cost": usage.get("cost"), "seconds": round(time.time() - started, 1),
                    "finish": reply["choices"][0].get("finish_reason"), "provider": reply.get("provider"),
                    "reasoning_chars": len(message.get("reasoning") or "")}
        except urllib.error.HTTPError as error:
            last = f"HTTP {error.code}: {error.read()[:200]!r}"
        except Exception as error:  # noqa: BLE001
            last = repr(error)[:300]
        time.sleep(4 * (attempt + 1))
    return {"error": last, "point": None}


def inside(point, box) -> bool:
    return point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def run_item(item: dict, n: int, args, key: str, cache: Path) -> dict:
    url = f"{SSP}/images/{urllib.parse.quote(item['img_filename'])}"
    img = Image.open(fetch(url, cache / "images" / item["img_filename"])).convert("RGB")
    native, sx, sy = fit(img, min(1.0, MAX_SIDE / max(img.size)))
    box = item["bbox"]
    row = {"id": item["id"], "n": n, "ui_type": item.get("ui_type"), "group": item.get("group"), "size": img.size,
           "bbox": box}

    def original(answer, fx, fy, x0=0, y0=0):
        return (x0 + answer["point"][0] / fx, y0 + answer["point"][1] / fy) if answer.get("point") else None

    full = ask(native, item["instruction"], True, key, args.seed * 1000 + n)
    first = original(full, sx, sy)
    row["reason_full"] = {**full, "point": first, "hit": inside(first, box)}
    if first is not None:
        cw, ch = img.width * CROP_FRACTION, img.height * CROP_FRACTION
        x0 = round(min(max(first[0] - cw / 2, 0), img.width - cw))
        y0 = round(min(max(first[1] - ch / 2, 0), img.height - ch))
        zoomed, zx, zy = fit(img.crop((x0, y0, round(x0 + cw), round(y0 + ch))), ZOOM)
        zoom = ask(zoomed, item["instruction"], True, key, args.seed * 1000 + n)
        point = original(zoom, zx, zy, x0, y0)
        row["reason_zoom"] = {**zoom, "point": point, "hit": inside(point, box),
                              "target_in_crop": box[0] >= x0 and box[1] >= y0 and box[2] <= x0 + cw and box[3] <= y0 + ch}
    else:
        row["reason_zoom"] = {"point": None, "hit": False, "target_in_crop": False}
    if not args.skip_plain:
        plain = ask(native, item["instruction"], False, key, args.seed * 1000 + n)
        point = original(plain, sx, sy)
        row["plain_full"] = {**plain, "point": point, "hit": inside(point, box)}
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=162)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="/tmp/ssp/openrouter.jsonl")
    parser.add_argument("--cache", default="/tmp/ssp/cache")
    parser.add_argument("--skip-plain", action="store_true")
    args = parser.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    cache = Path(args.cache)
    items = []
    for app in APPS:  # the sorted order of the annotation files, as on Modal
        items += json.loads(fetch(f"{SSP}/annotations/{app}.json", cache / "annotations" / f"{app}.json").read_text())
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
            row = {"id": item["id"], "n": n, "failed": repr(error)[:300]}
        if "failed" not in row:
            with lock, out.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        for count, row in enumerate(pool.map(work, todo), 1):
            if count % 10 == 0 or "failed" in row:
                print(f"{count}/{len(todo)} {row.get('failed', '')}", flush=True)


if __name__ == "__main__":
    main()

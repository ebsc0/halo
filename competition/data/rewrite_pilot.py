"""Pilot for the instruction rewrite: which model turns a GroundCUA element label into a short, correct action
phrase. Samples labelled elements from apps outside ScreenSpot-Pro, has several writers rewrite each label, runs a
checker that must pick the target among its neighbours, and has a judge model grade every phrase. No benchmark text
is used in any prompt: the examples are our own. Needs NEBIUS_API_KEY, OPENROUTER_API_KEY and HF_TOKEN.
`python competition/data/rewrite_pilot.py --out ~/halo-competition-work/pilot-rewrite`"""

import argparse
import base64
import io
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HUB = "https://huggingface.co"
REPO = "ServiceNow/GroundCUA"
SHARED_WITH_BENCHMARK = {"Blender", "PyCharm", "VSCode"}
NEBIUS = "https://api.tokenfactory.nebius.com/v1/chat/completions"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
META = "https://api.meta.ai/v1/chat/completions"
WRITERS = {  # name: (endpoint, model, tier)
    "gemma3": (NEBIUS, "google/gemma-3-27b-it", "cheap"),
    "qwen38": (NEBIUS, "Qwen/Qwen3.8-27B", "cheap"),
    "kimi3": (NEBIUS, "moonshotai/Kimi-K3", "stronger"),
    "minimax3": (NEBIUS, "MiniMaxAI/MiniMax-M3", "stronger"),
    "opus55": (OPENROUTER, "anthropic/claude-opus-5.5", "yardstick"),
    "kimi31pro": (NEBIUS, "moonshotai/Kimi-K3.1-Pro", "stronger"),
    "glm53flash": (NEBIUS, "zai-org/GLM-5.3-Flash", "cheap"),
    "deepseekflash": (NEBIUS, "deepseek-ai/DeepSeek-V4.1-Flash-1017", "cheap"),
    "minimax31flash": (NEBIUS, "MiniMaxAI/MiniMax-M3.1-Flash", "cheap"),
    "nemotron": (NEBIUS, "nvidia/Nemotron-3.5-Super-VL", "cheap"),
    "gptluna": (OPENROUTER, "openai/gpt-6-luna", "cheap"),
    "gptterra": (OPENROUTER, "openai/gpt-6.1-terra", "stronger"),
    "gptsol": (OPENROUTER, "openai/gpt-6.2-sol", "stronger"),
    "ember11": (META, "muse-ember-1.1", "cheap"),
    "ember11_6to8": (META, "muse-ember-1.1", "cheap"),
    "ember11_9to13": (META, "muse-ember-1.1", "cheap"),
}
CHECKERS = {"nemotron": (NEBIUS, "nvidia/Nemotron-3.5-Super-VL"), "gemma3": (NEBIUS, "google/gemma-3-27b-it")}
JUDGE = (OPENROUTER, "google/gemini-4-neon")
JUNK = {"cursor", "unknown", "image", "icon", "button", "text", "label", "menu", "window", "panel", "none", ""}

WRITE_PROMPT = """The image shows part of the application "{app}". One element is outlined in red. Its label in the \
interface is "{label}".

Write the instruction a user would give an assistant so that it clicks this element. Rules:
- a short action phrase of 2 to 7 words that starts with a verb, in lowercase;
- say what the element does or what the user wants done, in this application's terms;
- do not say where it is on the screen, what it looks like, or the words "button", "icon" or "click".

Examples of the style (label -> instruction):
Bold -> make the selected text bold
New Layer -> add a new layer
Zoom In -> zoom in on the canvas
Trash -> delete the selected item
Word Wrap -> turn on word wrap

Reply with the instruction only."""

_LONG_EXAMPLES = {
    "6to8": ("make the selected text in the document bold", "add a new layer to the image",
             "zoom in on the canvas for detail", "move the selected item to the trash",
             "turn on word wrap in the editor"),
    "9to13": ("make the text that is selected in the document bold",
              "add a new empty layer on top of the current image",
              "zoom in on the canvas to see the drawing in more detail",
              "move the item that is selected in the list to the trash",
              "turn on word wrap so that long lines fit in the editor"),
}
# Longer instructions, by band of words: the benchmark's instructions run to 6 words or more three times in ten.
LONG_PROMPTS = {
    band: f"""The image shows part of the application "{{app}}". One element is outlined in red. Its label in the \
interface is "{{label}}".

Write the instruction a user would give an assistant so that it clicks this element, the way a user writes when \
being specific. Rules:
- one instruction of {band.split("to")[0]} to {band.split("to")[1]} words that starts with a verb, in lowercase;
- say what the user wants done and what it applies to, in this application's terms;
- every detail must be true of this element on this screen: add nothing that the label and the image do not show;
- do not fill the length with the application's name or with the words "application", "window" or "interface";
- do not say where it is on the screen, what it looks like, or the words "button", "icon" or "click".

Examples of the style (label -> instruction):
""" + "\n".join(f"{label} -> {example}" for label, example in
                 zip(("Bold", "New Layer", "Zoom In", "Trash", "Word Wrap"), examples, strict=True)) + """

Reply with the instruction only."""
    for band, examples in _LONG_EXAMPLES.items()
}
WRITER_PROMPTS = {"ember11_6to8": LONG_PROMPTS["6to8"], "ember11_9to13": LONG_PROMPTS["9to13"]}  # others: WRITE_PROMPT

CHECK_PROMPT = """The image shows part of the application "{app}". Several elements are outlined and numbered.

Instruction: "{phrase}"

Which numbered element would you click to carry out this instruction? Reply with the number only, or 0 if none of \
them fits or you cannot tell."""

JUDGE_PROMPT = """The image shows part of the application "{app}". One element is outlined in red. Its label in the \
interface is "{label}".

Below are candidate instructions that are each meant to make an assistant click exactly this element. Grade each:
- "correct": a user who gave this instruction would want this element clicked, and the instruction describes what \
it does accurately for this application;
- "vague": not wrong, but it would fit several different elements of this screen equally well;
- "wrong": it describes something this element does not do, or points at a different element.

Candidates:
{candidates}

Reply with JSON only, for example {{"A": "correct", "B": "wrong"}}."""


def http_json(url, headers, body=None, timeout=120, tries=5):
    last = None
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=headers)
            return json.load(urllib.request.urlopen(request, timeout=timeout))
        except urllib.error.HTTPError as error:
            last = f"HTTP {error.code}: {error.read()[:200]!r}"
            if error.code in (400, 401, 402, 403, 404):  # 402: the account is out of credit
                break
        except Exception as error:  # noqa: BLE001
            last = repr(error)[:200]
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(last)


def hub(path, raw=False):
    request = urllib.request.Request(f"{HUB}{path}", headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}",
                                                               "User-Agent": "curl/8"})
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(request, timeout=120).read()
            return data if raw else json.loads(data)
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def chat(endpoint, model, prompt, image, max_tokens=700, temperature=0.0):
    key = os.environ[{NEBIUS: "NEBIUS_API_KEY", META: "META_API_KEY"}.get(endpoint, "OPENROUTER_API_KEY")]
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}},
               {"type": "text", "text": prompt}]
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature}
    if endpoint == OPENROUTER:
        body["reasoning"] = {"effort": "low"}
        body["usage"] = {"include": True}
    if endpoint == META:
        body["reasoning_effort"] = "low"
    reply = http_json(endpoint, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body)
    message = reply["choices"][0]["message"]
    return (message.get("content") or "").strip(), reply.get("usage", {})


def icon_like(box) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return max(w, h) <= 48 and 0.6 <= w / max(h, 1) <= 1.7


def view(img, box, others=(), numbered=None, pad=320, scale=2):
    """A window of the screenshot around `box`, magnified, with the target outlined in red, or with the boxes of
    `numbered` (a list of boxes) outlined and numbered."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(min(max(cx - pad, 0), max(img.width - 2 * pad, 0)))
    y0 = int(min(max(cy - pad * 0.75, 0), max(img.height - 1.5 * pad, 0)))
    x1, y1 = min(x0 + 2 * pad, img.width), min(y0 + int(1.5 * pad), img.height)
    crop = img.crop((x0, y0, x1, y1))
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
    draw = ImageDraw.Draw(crop)

    def rect(b, colour, width=3):
        draw.rectangle([(b[0] - x0) * scale - 3, (b[1] - y0) * scale - 3, (b[2] - x0) * scale + 3,
                        (b[3] - y0) * scale + 3], outline=colour, width=width)

    if numbered is None:
        rect(box, (255, 0, 0))
    else:
        font = ImageFont.load_default(size=22)
        for n, b in enumerate(numbered, 1):
            rect(b, (255, 0, 255))
            tx, ty = (b[0] - x0) * scale - 3, max((b[1] - y0) * scale - 30, 0)
            draw.rectangle([tx, ty, tx + 24, ty + 26], fill=(255, 0, 255))
            draw.text((tx + 5, ty), str(n), fill=(255, 255, 255), font=font)
    return crop, (x0, y0, x1, y1)


def sample(out: Path, n: int, seed: int) -> list:
    rng = random.Random(seed)
    apps = sorted(t["path"].split("/")[-1] for t in hub(f"/api/datasets/{REPO}/tree/main/data"))
    apps = [a for a in apps if a not in SHARED_WITH_BENCHMARK]
    rng.shuffle(apps)
    items, want_icon = [], True
    per_app = math.ceil(n / 40)
    for app in apps:
        if len(items) >= n:
            break
        files = [t["path"] for t in hub(f"/api/datasets/{REPO}/tree/main/data/{urllib.parse.quote(app)}?limit=1000")
                 if t["path"].endswith(".json")]
        rng.shuffle(files)
        taken = 0
        for path in files[:12]:
            if taken >= per_app or len(items) >= n:
                break
            elements = hub(f"/datasets/{REPO}/resolve/main/{urllib.parse.quote(path)}")
            counts = {}
            for e in elements:
                counts[str(e.get("text", "")).strip().lower()] = counts.get(str(e.get("text", "")).strip().lower(), 0) + 1
            good = [e for e in elements if e.get("bbox") and len(e["bbox"]) == 4
                    and str(e.get("text", "")).strip().lower() not in JUNK
                    and not re.search(r"cursor|pointer|mouse", str(e.get("text", "")).lower())  # the pointer itself
                    and re.search(r"[A-Za-z]{2}", str(e.get("text", ""))) and 1 <= len(str(e["text"]).split()) <= 4
                    and counts[str(e["text"]).strip().lower()] == 1
                    and min(e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]) >= 10
                    and max(e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]) <= 400]
            pool = [e for e in good if icon_like(e["bbox"]) == want_icon]
            if not pool:
                continue
            target = rng.choice(pool)
            image_path = "images/" + path[len("data/"):-len(".json")] + ".png"
            local = out / "screens" / (path.split("/")[-1][:16] + ".png")
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.exists():
                local.write_bytes(hub(f"/datasets/{REPO}/resolve/main/{urllib.parse.quote(image_path)}", raw=True))
            centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)  # noqa: E731
            neighbours = sorted((e for e in good if e is not target),
                                key=lambda e: math.dist(centre(e["bbox"]), centre(target["bbox"])))[:4]
            items.append({"n": len(items), "app": app, "screen": str(local), "label": str(target["text"]).strip(),
                          "bbox": target["bbox"], "icon_like": want_icon, "category": target.get("category"),
                          "neighbours": [{"label": str(e["text"]).strip(), "bbox": e["bbox"]} for e in neighbours]})
            want_icon = not want_icon
            taken += 1
        print(f"{app}: {taken} | total {len(items)}", flush=True)
    return items


def clean(text: str) -> str:
    text = text.strip().split("\n")[0].strip().strip('"\'`*').rstrip(".")
    return re.sub(r"\s+", " ", text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.expanduser("~/halo-competition-work/pilot-rewrite"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage", default="all")
    parser.add_argument("--writers", default="gemma3,qwen38,kimi3,minimax3,opus55")
    parser.add_argument("--no-check", action="store_true", help="skip the neighbour-picking checker")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items_path = out / "items.json"
    if not items_path.exists():
        items_path.write_text(json.dumps(sample(out, args.n, args.seed)))
    items = json.loads(items_path.read_text())
    print(len(items), "elements;", sum(i["icon_like"] for i in items), "icon-like", flush=True)
    screens = {}

    def screen(item):
        if item["screen"] not in screens:
            screens[item["screen"]] = Image.open(item["screen"]).convert("RGB")
        return screens[item["screen"]]

    def cached(path: Path, keys, work):
        done = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                done[row["key"]] = row
        todo = [k for k in keys if k not in done]

        def run(key):
            try:
                row = {"key": key, **work(key)}
            except Exception as error:  # noqa: BLE001
                row = {"key": key, "error": repr(error)[:300]}
            return row

        with ThreadPoolExecutor(args.workers) as pool, path.open("a") as handle:
            for count, row in enumerate(pool.map(run, todo), 1):
                if "error" not in row:
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    done[row["key"]] = row
                elif count % 1 == 0:
                    print("error", row["key"], row["error"][:160], flush=True)
                if count % 100 == 0:
                    print(f"{path.name}: {count}/{len(todo)}", flush=True)
        return done

    by_n = {i["n"]: i for i in items}
    writers = {name: WRITERS[name] for name in args.writers.split(",")}
    # Writers.
    def write(key):
        n, writer = key.split("|")
        item = by_n[int(n)]
        endpoint, model, _ = writers[writer]
        image, _ = view(screen(item), item["bbox"])
        prompt = WRITER_PROMPTS.get(writer, WRITE_PROMPT)
        text, usage = chat(endpoint, model, prompt.format(app=item["app"], label=item["label"]), image,
                           max_tokens=1500, temperature=0.3)
        return {"phrase": clean(text), "raw": text[:200], "cost": usage.get("cost")}

    phrases = cached(out / "phrases.jsonl", [f"{i['n']}|{w}" for i in items for w in writers], write)
    if args.stage == "write":
        return

    # Checker: the target among its neighbours, numbered in a random order.
    def check(key):
        n, writer = key.split("|")
        item = by_n[int(n)]
        rng = random.Random(int(n) * 7 + 1)
        boxes = [item["bbox"]] + [e["bbox"] for e in item["neighbours"]]
        order = list(range(len(boxes)))
        rng.shuffle(order)
        image, window = view(screen(item), item["bbox"], numbered=[boxes[k] for k in order])
        row = {"target_number": order.index(0) + 1, "options": len(boxes)}
        for name, checker in CHECKERS.items():
            text, _ = chat(*checker, CHECK_PROMPT.format(app=item["app"], phrase=phrases[key]["phrase"]), image,
                           max_tokens=1500)
            picked = re.search(r"\d+", text)
            row[name] = int(picked.group(0)) if picked else -1
        row["accepted"] = row["nemotron"] == row["target_number"]
        row["accepted_gemma3"] = row["gemma3"] == row["target_number"]
        return row

    if args.no_check:
        checks = {k: {"accepted": True, "accepted_gemma3": True} for k in phrases}
    else:
        checks = cached(out / "checks.jsonl", [k for k in phrases if phrases[k].get("phrase")], check)

    # Judge: all of an element's phrases at once, in a random order, without the writers' names.
    def judge(key):
        item = by_n[int(key)]
        names = [w for w in writers if f"{key}|{w}" in phrases]
        random.Random(int(key) * 13 + 5).shuffle(names)
        letters = "ABCDEFGH"[:len(names)]
        candidates = "\n".join(f'{letter}: "{phrases[f"{key}|{w}"]["phrase"]}"' for letter, w in zip(letters, names, strict=True))
        image, _ = view(screen(item), item["bbox"])
        text, usage = chat(*JUDGE, JUDGE_PROMPT.format(app=item["app"], label=item["label"], candidates=candidates),
                           image, max_tokens=1500)
        grades = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        return {"grades": {w: grades.get(letter) for letter, w in zip(letters, names, strict=True)}, "cost": usage.get("cost")}

    judged = cached(out / "judge.jsonl", [str(i["n"]) for i in items], judge)

    # Report.
    def pct(k, n):
        return f"{100 * k / n:5.1f}%" if n else "    -"

    print(f"\n{'writer':9} {'tier':9} {'n':>4} | judged correct: all / icon-like / other | after checker: kept, "
          f"correct among kept (all / icon-like) | words median | starts lowercase")
    for writer, (_, _, tier) in writers.items():
        rows = []
        for item in items:
            key = f"{item['n']}|{writer}"
            if key in phrases and str(item["n"]) in judged and key in checks:
                rows.append((item, phrases[key]["phrase"], judged[str(item["n"])]["grades"].get(writer),
                             checks[key]["accepted"]))
        ok = lambda rs: sum(g == "correct" for _, _, g, _ in rs)  # noqa: E731
        icons = [r for r in rows if r[0]["icon_like"]]
        other = [r for r in rows if not r[0]["icon_like"]]
        kept = [r for r in rows if r[3]]
        kept_icons = [r for r in kept if r[0]["icon_like"]]
        words = sorted(len(p.split()) for _, p, _, _ in rows)
        lower = sum(p[:1].islower() for _, p, _, _ in rows)
        empty = sum(1 for item in items if not phrases.get(f"{item['n']}|{writer}", {}).get("phrase"))
        vague = sum(g == "vague" for _, _, g, _ in rows)
        print(f"{writer:9} {tier:9} {len(rows):4} | {pct(ok(rows), len(rows))} / {pct(ok(icons), len(icons))} / "
              f"{pct(ok(other), len(other))} | {pct(len(kept), len(rows))}, {pct(ok(kept), len(kept))} / "
              f"{pct(ok(kept_icons), len(kept_icons))} | {words[len(words) // 2] if words else '-'} | "
              f"{pct(lower, len(rows))} | vague {pct(vague, len(rows))} | empty {empty}")
    cost = sum((r.get("cost") or 0) for r in list(phrases.values()) + list(judged.values()))
    print(f"\nOpenRouter cost recorded: ${cost:.2f}")


if __name__ == "__main__":
    main()

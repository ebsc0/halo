"""Checks of an instruction phrase with the Jev decision model (typesafe/jev-1.14, through OpenRouter's Decisions
API), measured against the judge's grades of the rewrite pilot: a yes-probability that the phrase fits the outlined
element (with and without its label), a choice among numbered neighbours, and a box found from the phrase alone.
Needs OPENROUTER_API_KEY. `python competition/data/jev_checks.py --work ~/halo-competition-work`"""

import argparse
import base64
import io
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import rewrite_pilot as rp  # noqa: E402

DECISIONS = "https://openrouter.ai/api/alpha/decisions"
CORRECT = ("The instruction is a correct instruction for the element outlined in red: a user who gave it would want "
           "exactly this element clicked, and clicking it would do what the instruction says in this application.")


def data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def decide(state, questions) -> dict:
    body = {"model": "typesafe/jev-1.14", "state": state, "questions": questions}
    reply = rp.http_json(DECISIONS, {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                     "Content-Type": "application/json"}, body)
    return {"answers": reply["answers"], "cost": reply.get("usage", {}).get("cost")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default=os.path.expanduser("~/halo-competition-work"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--writers", default="ember11,gptluna,glm53flash,minimax31flash,kimi31pro,gptsol")
    args = parser.parse_args()
    work = Path(args.work)
    out = work / "pilot-jev-checks"
    out.mkdir(exist_ok=True)
    items = json.loads((work / "pilot-rewrite" / "items.json").read_text())
    by_n = {i["n"]: i for i in items}
    phrases, grades = {}, {}
    for folder in ("pilot-rewrite", "pilot-rewrite-2"):
        for line in (work / folder / "phrases.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("phrase"):
                phrases[row["key"]] = row["phrase"]
        for line in (work / folder / "judge.jsonl").read_text().splitlines():
            row = json.loads(line)
            for writer, grade in row["grades"].items():
                grades[f"{row['key']}|{writer}"] = grade
    graded = [k for k in phrases if grades.get(k) and k.split("|")[1] in args.writers.split(",")]
    screens = {}

    def screen(item):
        if item["screen"] not in screens:
            screens[item["screen"]] = Image.open(item["screen"]).convert("RGB")
        return screens[item["screen"]]

    def check(key):
        n, _ = key.split("|")
        item = by_n[int(n)]
        phrase = phrases[key]
        img = screen(item)
        red, window = rp.view(img, item["bbox"])
        intro = f'Screenshot of part of the application "{item["app"]}". One element is outlined in red.'
        with_label = decide([intro + f' Its label is "{item["label"]}".', {"type": "image_url", "image_url": {"url": data_url(red)}},
                             f'Instruction: "{phrase}"'], {"correct": {"type": "noul", "instructions": CORRECT}})
        blind = decide([intro, {"type": "image_url", "image_url": {"url": data_url(red)}}, f'Instruction: "{phrase}"'],
                       {"correct": {"type": "noul", "instructions": CORRECT}})
        rng = random.Random(int(n) * 7 + 1)
        boxes = [item["bbox"]] + [e["bbox"] for e in item["neighbours"]]
        order = list(range(len(boxes)))
        rng.shuffle(order)
        numbered, _ = rp.view(img, item["bbox"], numbered=[boxes[k] for k in order])
        options = {str(k + 1): f"the element numbered {k + 1}" for k in range(len(boxes))}
        pick = decide([f'Screenshot of part of the application "{item["app"]}". Several elements are outlined and numbered.',
                       {"type": "image_url", "image_url": {"url": data_url(numbered)}}, f'Instruction: "{phrase}"'],
                      {"element": {"type": "choice", "instructions": "Which numbered element would a user click to carry out the instruction?",
                                   "criteria": options}})
        plain, _ = rp.view(img, item["bbox"], numbered=[])
        found = decide([f'Screenshot of part of the application "{item["app"]}":',
                        {"type": "image_url", "image_url": {"url": data_url(plain)}}],
                       {"target": {"type": "box", "instructions": f"the element of the screenshot that a user would click to: {phrase}"}})
        x0, y0, x1, y1 = window
        box = found["answers"]["target"]["box"]
        cx = x0 + (box["left"] + box["right"]) / 2 * (x1 - x0)
        cy = y0 + (box["top"] + box["bottom"]) / 2 * (y1 - y0)
        b = item["bbox"]
        margin = 6
        choice = pick["answers"]["element"]
        return {"p_label": with_label["answers"]["correct"]["noul"], "p_blind": blind["answers"]["correct"]["noul"],
                "pick_right": str(choice.get("choice") or choice.get("answer") or choice.get("value")) == str(order.index(0) + 1),
                "pick_raw": {k: v for k, v in choice.items() if k != "type"},
                "box_hit": b[0] - margin <= cx <= b[2] + margin and b[1] - margin <= cy <= b[3] + margin,
                "box_confidence": found["answers"]["target"].get("confidence"),
                "cost": sum((r["cost"] or 0) for r in (with_label, blind, pick, found))}

    path = out / "checks.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row
    todo = [k for k in graded if k not in done]

    def run(key):
        try:
            return {"key": key, **check(key)}
        except Exception as error:  # noqa: BLE001
            return {"key": key, "error": repr(error)[:300]}

    errors = 0
    with ThreadPoolExecutor(args.workers) as pool, path.open("a") as handle:
        for count, row in enumerate(pool.map(run, todo), 1):
            if "error" in row:
                errors += 1
                if errors <= 3:
                    print("error", row["key"], row["error"], flush=True)
            else:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                done[row["key"]] = row
            if count % 100 == 0:
                print(f"{count}/{len(todo)} | cost so far ${sum(r.get('cost', 0) for r in done.values()):.2f}", flush=True)
    print(f"{len(done)} checked, {errors} errors, cost ${sum(r.get('cost', 0) for r in done.values()):.2f}")


if __name__ == "__main__":
    main()

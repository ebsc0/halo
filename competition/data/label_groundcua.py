"""Labels GroundCUA elements with short action phrases: Muse Ember 1.1 writes each phrase from the element's label
and a view of the screenshot, and the Jev decision model gives the probability that the phrase fits the element.
Every row keeps its score, so the threshold is chosen later (the pilot kept 0.8 and above). The three applications
GroundCUA shares with ScreenSpot-Pro are left out, and a seeded draw of applications is set aside as our own
development split. No benchmark text is used in any prompt. Needs META_API_KEY, OPENROUTER_API_KEY and HF_TOKEN.
`python competition/data/label_groundcua.py --out labels.jsonl --cache cache --train-screens 20000`"""

import argparse
import io
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import jev_checks as jc  # noqa: E402
import rewrite_pilot as rp  # noqa: E402

REPO = "ServiceNow/GroundCUA"
SHARED_WITH_BENCHMARK = {"Blender", "PyCharm", "VSCode"}
NOT_CLICKED = {"Information Display", "Visual Elements"}
WRITER = "muse-ember-1.1"
CHECKER = "typesafe/jev-1.14"
Image.MAX_IMAGE_PIXELS = None


def ember(prompt: str, image) -> str:
    import base64
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}},
               {"type": "text", "text": prompt}]
    body = {"model": WRITER, "messages": [{"role": "user", "content": content}], "max_tokens": 2500,
            "temperature": 0.3, "reasoning_effort": "low"}
    reply = rp.http_json(rp.META, {"Authorization": f"Bearer {os.environ['META_API_KEY']}",
                                    "Content-Type": "application/json"}, body, tries=8)
    return (reply["choices"][0]["message"].get("content") or "").strip()


def fetch(path: str, cache: Path) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, path, repo_type="dataset", token=os.environ["HF_TOKEN"], cache_dir=str(cache / "hf"))


def write(img, app: str, label: str, box, prompt: str = rp.WRITE_PROMPT) -> str:
    big, _ = rp.view(img, box)
    return rp.clean(ember(prompt.format(app=app, label=label), big))


def valid(phrase: str, most: int = 8) -> bool:
    return bool(phrase) and 2 <= len(phrase.split()) <= most


def check(img, app: str, label: str, box, phrase: str):
    """Jev's probability that `phrase` fits the element, and the cost of the call. A failed call gives no score:
    the phrase is kept and the score is filled in later."""
    small, _ = rp.view(img, box, scale=1)
    intro = f'Screenshot of part of the application "{app}". One element is outlined in red. Its label is "{label}".'
    try:
        reply = jc.decide([intro, {"type": "image_url", "image_url": {"url": jc.data_url(small)}},
                           f'Instruction: "{phrase}"'], {"correct": {"type": "noul", "instructions": jc.CORRECT}})
        return reply["answers"]["correct"]["noul"], reply["cost"] or 0.0
    except Exception:  # noqa: BLE001
        return None, 0.0


def run(todo: list, work, out: Path, workers: int) -> None:
    """Calls `work` on every item of `todo` in a thread pool and appends the rows it returns to `out`."""
    started, counter = time.time(), {"rows": 0, "items": 0, "errors": 0, "unscored": 0, "cost": 0.0}

    def guarded(item):
        try:
            return work(item), None
        except Exception as error:  # noqa: BLE001
            return None, repr(error)[:300]

    with ThreadPoolExecutor(workers) as pool, out.open("a") as handle:
        for rows, error in pool.map(guarded, todo):
            counter["items"] += 1
            if error:
                counter["errors"] += 1
                if counter["errors"] <= 5:
                    print("error", error, flush=True)
            else:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
                    counter["rows"] += 0 if row.get("empty") else 1
                    counter["unscored"] += 1 if row.get("phrase") and row.get("jev") is None else 0
                    counter["cost"] += row.get("cost") or 0.0
                handle.flush()
            if counter["items"] % 200 == 0:
                minutes = (time.time() - started) / 60
                print(f"{counter['items']}/{len(todo)} done, {counter['rows']} phrases, {counter['unscored']} unscored, "
                      f"{counter['errors']} errors, Jev ${counter['cost']:.2f}, {minutes:.0f} min", flush=True)
    print(f"finished: {counter}", flush=True)


def usable(element: dict, counts: dict, size) -> bool:
    text = str(element.get("text", "")).strip()
    box = element.get("bbox")
    if not box or len(box) != 4 or element.get("category") in NOT_CLICKED:
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    return (text.lower() not in rp.JUNK and not re.search(r"cursor|pointer|mouse", text.lower())
            and bool(re.search(r"[A-Za-z]{2}", text)) and 1 <= len(text.split()) <= 6
            and counts[text.lower()] == 1 and min(w, h) >= 8 and max(w, h) <= 500
            and box[0] >= 0 and box[1] >= 0 and box[2] <= size[0] and box[3] <= size[1]
            and w * h <= 0.05 * size[0] * size[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--train-screens", type=int, default=20000)
    parser.add_argument("--dev-apps", type=int, default=8)
    parser.add_argument("--dev-screens-per-app", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    plan_path = cache / f"plan-seed{args.seed}-{args.train_screens}.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
    else:
        apps = sorted(entry.path.split("/")[-1] for entry in api.list_repo_tree(REPO, path_in_repo="data", repo_type="dataset"))
        apps = [a for a in apps if a not in SHARED_WITH_BENCHMARK]
        dev_apps = sorted(rng.sample(apps, args.dev_apps))
        files = {}
        for app in apps:
            files[app] = sorted(entry.path for entry in api.list_repo_tree(REPO, path_in_repo=f"data/{app}", repo_type="dataset")
                                if entry.path.endswith(".json"))
            rng.shuffle(files[app])
            print(f"{app}: {len(files[app])} screens", flush=True)
        train_apps = [a for a in apps if a not in dev_apps]
        quota = math.ceil(args.train_screens / len(train_apps))
        chosen = {a: files[a][:quota] for a in train_apps}
        spare = [(a, f) for a in train_apps for f in files[a][quota:]]
        rng.shuffle(spare)
        short = args.train_screens - sum(len(v) for v in chosen.values())
        for a, f in spare[:max(short, 0)]:
            chosen[a].append(f)
        screens = [{"split": "train", "app": a, "path": f} for a in train_apps for f in chosen[a]]
        screens += [{"split": "dev", "app": a, "path": f} for a in dev_apps for f in files[a][:args.dev_screens_per_app]]
        rng.shuffle(screens)
        plan = {"seed": args.seed, "dev_apps": dev_apps, "train_apps": train_apps, "screens": screens,
                "left_out": sorted(SHARED_WITH_BENCHMARK), "writer": WRITER, "checker": CHECKER}
        plan_path.write_text(json.dumps(plan))
    print(f"{len(plan['screens'])} screens; dev apps {plan['dev_apps']}", flush=True)

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            done.add(json.loads(line)["screen"])
    todo = [s for s in plan["screens"] if s["path"] not in done]
    print(f"{len(done)} screens done, {len(todo)} to do", flush=True)

    def work(screen: dict) -> list:
        elements = json.loads(Path(fetch(screen["path"], cache)).read_text())
        image_path = "images/" + screen["path"][len("data/"):-len(".json")] + ".png"
        img = Image.open(fetch(image_path, cache)).convert("RGB")
        counts = {}
        for e in elements:
            key = str(e.get("text", "")).strip().lower()
            counts[key] = counts.get(key, 0) + 1
        good = [e for e in elements if usable(e, counts, img.size)]
        local = random.Random(f"{args.seed}:{screen['path']}")
        rows = []
        for want_icon in (True, False):
            pool = [e for e in good if rp.icon_like(e["bbox"]) == want_icon]
            if not pool:
                continue
            target = local.choice(pool)
            label = str(target["text"]).strip()
            phrase = write(img, screen["app"], label, target["bbox"])
            score, cost = check(img, screen["app"], label, target["bbox"], phrase) if valid(phrase) else (None, 0.0)
            rows.append({"screen": screen["path"], "split": screen["split"], "app": screen["app"], "image": image_path,
                         "size": list(img.size), "id": target.get("id"), "bbox": target["bbox"], "label": label,
                         "category": target.get("category"), "icon_like": want_icon, "phrase": phrase,
                         "jev": score, "cost": cost})
        if not rows:  # no usable element: remember the screen so that a restart skips it
            rows.append({"screen": screen["path"], "split": screen["split"], "app": screen["app"], "empty": True})
        return rows

    run(todo, work, out, args.workers)

if __name__ == "__main__":
    main()

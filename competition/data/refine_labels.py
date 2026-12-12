"""Further passes over the raw labels that `label_groundcua.py` wrote. Each adds rows to a new file and changes none.
`swap`: where one phrase was kept more than `--cap` times in one application, each extra row gets another element of
the same screenshot, the one whose label that application has drawn least. `reword`: a kept phrase that starts with
"open" and does not name a menu gets a second phrasing that starts with another verb. `lengthen`: a seeded share of
the kept elements, menus and window buttons left out, gets a longer instruction, of 6 to 8 or of 9 to 13 words, and
with `--longest-count` that many of them one of 12 to 16 words. `more`: each training screen of the first pass gets
one more icon-like element and one more other element, among the usable ones not labelled yet, the label its
application has drawn least first. `reword` and `lengthen` take the rows of `--rows` in place of the first pass and
its swaps. Muse Ember 1.1 writes and Jev scores, as in the first pass. Needs META_API_KEY, OPENROUTER_API_KEY and
HF_TOKEN.
`python competition/data/refine_labels.py swap --labels v0.jsonl --out swaps.jsonl --cache cache`
`python competition/data/refine_labels.py more --labels v0.jsonl --swaps swaps.jsonl --plan plan.json --out more.jsonl
 --cache cache`"""

import argparse
import collections
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import label_groundcua as lg  # noqa: E402
import rewrite_pilot as rp  # noqa: E402

WINDOW_BUTTON = re.compile(r"\b(minimi[sz]e|maximi[sz]e|restore|close)\b.*\bwindow\b")
STYLE_RULE = 'or the words "button", "icon" or "click".'
NO_OPEN_PROMPT = rp.WRITE_PROMPT.replace(
    STYLE_RULE, STYLE_RULE[:-1] + ';\n- do not start with the verb "open": use another verb that fits what the element does.')
assert NO_OPEN_PROMPT != rp.WRITE_PROMPT
# A third band of longer instructions, of 12 to 16 words, in the prompt of the other two with examples of its length.
_LONGEST_EXAMPLES = ("make the selected text in the document bold so that it stands out",
                     "add a new empty layer on top of the image to draw on",
                     "zoom in on the canvas to see the details of the drawing more closely",
                     "move the item that is selected in the list to the trash",
                     "turn on word wrap so that long lines of text fit the width of the editor")
LONG_PROMPTS = {**rp.LONG_PROMPTS, "12to16": rp.LONG_PROMPTS["9to13"].replace("of 9 to 13 words", "of 12 to 16 words")}
for _short, _long in zip(rp._LONG_EXAMPLES["9to13"], _LONGEST_EXAMPLES, strict=True):
    LONG_PROMPTS["12to16"] = LONG_PROMPTS["12to16"].replace(f"-> {_short}\n", f"-> {_long}\n")
assert "12 to 16 words" in LONG_PROMPTS["12to16"]
assert all(f"-> {e}\n" in LONG_PROMPTS["12to16"] for e in _LONGEST_EXAMPLES)


def read(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def kept(rows: list, keep: float) -> list:
    return [r for r in rows if r.get("phrase") and r.get("jev") is not None and r["jev"] >= keep]


def element(row: dict) -> tuple:
    return row["screen"], tuple(row["bbox"])


def surplus(rows: list, keep: float, cap: int) -> list:
    """The kept rows beyond the `cap` best-scored ones of each (application, phrase)."""
    groups = collections.defaultdict(list)
    for row in kept(rows, keep):
        groups[(row["app"], row["phrase"])].append(row)
    extra = []
    for group in groups.values():
        group.sort(key=lambda r: (-r["jev"], r["screen"]))
        extra += group[cap:]
    return sorted(extra, key=element)


def pick_swaps(rows: list, extra: list, cache: Path, seed: int, workers: int) -> list:
    """For each surplus row, another usable element of its screen: least-drawn label of the application first, then
    the same kind (icon-like or not) as the row it replaces, then at random."""
    drawn = collections.defaultdict(collections.Counter)
    taken = collections.defaultdict(set)
    for row in rows:
        if not row.get("empty"):
            drawn[row["app"]][row["label"].lower()] += 1
            taken[row["screen"]].add(tuple(row["bbox"]))
    screens = sorted({row["screen"] for row in extra})
    with ThreadPoolExecutor(workers) as pool:
        paths = dict(zip(screens, pool.map(lambda path: lg.fetch(path, cache), screens), strict=True))
    rng, picks = random.Random(seed), []
    for row in extra:
        elements = json.loads(Path(paths[row["screen"]]).read_text())
        counts = collections.Counter(str(e.get("text", "")).strip().lower() for e in elements)
        free = [e for e in elements if lg.usable(e, counts, row["size"]) and tuple(e["bbox"]) not in taken[row["screen"]]]
        if not free:
            continue
        rng.shuffle(free)
        target = min(free, key=lambda e: (drawn[row["app"]][str(e["text"]).strip().lower()],
                                          rp.icon_like(e["bbox"]) != row["icon_like"]))
        label = str(target["text"]).strip()
        drawn[row["app"]][label.lower()] += 1
        taken[row["screen"]].add(tuple(target["bbox"]))
        picks.append({"screen": row["screen"], "split": row["split"], "app": row["app"], "image": row["image"],
                      "size": row["size"], "id": target.get("id"), "bbox": target["bbox"], "label": label,
                      "category": target.get("category"), "icon_like": rp.icon_like(target["bbox"]),
                      "replaces": {"bbox": row["bbox"], "phrase": row["phrase"]}})
    return picks


def pick_more(rows: list, swaps: list, plan: dict, cache: Path, seed: int, workers: int) -> list:
    """On each training screen of `plan`, one icon-like and one other usable element that no row labels yet: the
    label its application has drawn least first, then at random."""
    drawn = collections.defaultdict(collections.Counter)
    taken = collections.defaultdict(set)
    size = {}
    for row in rows + swaps:
        if not row.get("empty"):
            drawn[row["app"]][row["label"].lower()] += 1
            taken[row["screen"]].add(tuple(row["bbox"]))
            size[row["screen"]] = row["size"]
    screens = sorted(s["path"] for s in plan["screens"] if s["split"] == "train" and s["path"] in size)
    apps = {s["path"]: s["app"] for s in plan["screens"]}
    with ThreadPoolExecutor(workers) as pool:
        paths = dict(zip(screens, pool.map(lambda path: lg.fetch(path, cache), screens), strict=True))
    rng, picks = random.Random(seed), []
    for screen in screens:
        app, elements = apps[screen], json.loads(Path(paths[screen]).read_text())
        counts = collections.Counter(str(e.get("text", "")).strip().lower() for e in elements)
        for want_icon in (True, False):
            free = [e for e in elements if lg.usable(e, counts, size[screen]) and rp.icon_like(e["bbox"]) == want_icon
                    and tuple(e["bbox"]) not in taken[screen]]
            if not free:
                continue
            rng.shuffle(free)
            target = min(free, key=lambda e: drawn[app][str(e["text"]).strip().lower()])
            label = str(target["text"]).strip()
            drawn[app][label.lower()] += 1
            taken[screen].add(tuple(target["bbox"]))
            picks.append({"screen": screen, "split": "train", "app": app,
                          "image": "images/" + screen[len("data/"):-len(".json")] + ".png", "size": size[screen],
                          "id": target.get("id"), "bbox": target["bbox"], "label": label,
                          "category": target.get("category"), "icon_like": want_icon})
    return picks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("swap", "reword", "lengthen", "more"))
    parser.add_argument("--labels", required=True, help="the raw labels of the first pass")
    parser.add_argument("--swaps", help="reword, lengthen, more: the rows of the swap pass, which take part too")
    parser.add_argument("--rows", help="reword, lengthen: these rows only, in place of the first pass and its swaps")
    parser.add_argument("--plan", help="more: the plan of the first pass, with its screens and splits")
    parser.add_argument("--longest-count", type=int, default=0, help="lengthen: elements given 12 to 16 words")
    parser.add_argument("--share", type=float, default=0.55, help="lengthen: share of the eligible elements")
    parser.add_argument("--longest-share", type=float, default=0.28, help="lengthen: share of those at 9 to 13 words")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--keep", type=float, default=0.8, help="Jev score from which a phrase is kept")
    parser.add_argument("--cap", type=int, default=3, help="times one phrase may be kept in one application")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="only the first rows, for a trial")
    args = parser.parse_args()
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    rows = read(args.labels)
    extra = surplus(rows, args.keep, args.cap)
    print(f"{len(kept(rows, args.keep))} phrases kept at {args.keep}; {len(extra)} beyond {args.cap} per application",
          flush=True)

    if args.mode == "swap":
        plan = cache / f"swaps-keep{args.keep}-cap{args.cap}-seed{args.seed}-limit{args.limit}.json"
        if not plan.exists():
            plan.write_text(json.dumps(pick_swaps(rows, extra[:args.limit or None], cache, args.seed, args.workers)))
        todo = json.loads(plan.read_text())
        prompt = rp.WRITE_PROMPT
    elif args.mode == "more":
        plan = cache / f"more-seed{args.seed}.json"
        if not plan.exists():
            plan.write_text(json.dumps(pick_more(rows, read(args.swaps), json.loads(Path(args.plan).read_text()),
                                                 cache, args.seed, args.workers)))
        todo = json.loads(plan.read_text())[:args.limit or None]
        prompt = rp.WRITE_PROMPT
    else:
        swapped = {element(row) for row in extra}
        todo = [r for r in kept(rows, args.keep) if element(r) not in swapped]
        todo += kept(read(args.swaps), args.keep) if args.swaps else []
        todo = kept(read(args.rows), args.keep) if args.rows else todo
        if args.mode == "reword":
            todo = [r for r in todo if r["phrase"].split()[0] == "open" and r["phrase"].split()[-1] != "menu"]
            todo = sorted(todo, key=element)
        else:  # a longer instruction for a menu or a window button would only be padding
            todo = [r for r in todo if r["phrase"].split()[-1] != "menu" and not WINDOW_BUTTON.search(r["phrase"])]
            print(f"{len(todo)} elements can take a longer instruction", flush=True)
            rng = random.Random(args.seed)
            todo = rng.sample(sorted(todo, key=element), round(args.share * len(todo)))
            todo = [{**r, "band": "9to13" if rng.random() < args.longest_share else "6to8"} for r in todo]
            for r in rng.sample(todo, min(args.longest_count, len(todo))) if args.longest_count else ():
                r["band"] = "12to16"
        todo = todo[:args.limit or None]
        prompt = NO_OPEN_PROMPT
    done = {element(row) for row in read(out)} if out.exists() else set()
    todo = [item for item in todo if element(item) not in done]
    print(f"{args.mode}: {len(done)} done, {len(todo)} to do", flush=True)

    def work(item: dict) -> list:
        img = Image.open(lg.fetch(item["image"], cache)).convert("RGB")
        longer = args.mode == "lengthen"
        phrase = lg.write(img, item["app"], item["label"], item["bbox"],
                          LONG_PROMPTS[item["band"]] if longer else prompt)
        most = 17 if longer and item["band"] == "12to16" else 14 if longer else 8
        fits = lg.valid(phrase, most=most) and not (args.mode == "reword" and phrase.split()[0] == "open")
        score, cost = lg.check(img, item["app"], item["label"], item["bbox"], phrase) if fits else (None, 0.0)
        row = {key: item[key] for key in ("screen", "split", "app", "image", "size", "id", "bbox", "label", "category",
                                          "icon_like")}
        row.update({"phrase": phrase, "jev": score, "cost": cost, "pass": args.mode})
        if args.mode == "swap":
            row["replaces"] = item["replaces"]
        elif args.mode != "more":
            row["first"] = {"phrase": item["phrase"], "jev": item["jev"]}
        if longer:
            row["band"] = item["band"]
        return [row]

    lg.run(todo, work, out, args.workers)


if __name__ == "__main__":
    main()

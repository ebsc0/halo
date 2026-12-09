"""Builds a training set of the crop game (`competition/zoom/game.py`) from the GroundCUA labels that
`label_groundcua.py` and `refine_labels.py` wrote. Every random choice is seeded, and only counts of ScreenSpot-Pro
shape the data.

1. Select: phrases with a Jev score of at least `--keep`; the first pass without its rows beyond `--cap` per
   (application, phrase), plus the kept swaps; a row whose reworded phrase was kept has two phrasings. The combined
   set is capped again at `--cap` per (application, phrase).
2. Instructions: `--label-share` of the targets get the bare GroundCUA label and the others an action phrase. A row
   with two phrasings takes the one whose first word is rarer so far. Rows whose phrase starts with a word that
   heads more than `--max-first-word` of the targets take the label first. `--capitalise` of the action phrases
   start with a capital. No instruction is used more than `--cap` times in one application.
3. Canvases: the target's screenshot is tiled with screenshots of other applications of its split (layouts 1x1,
   2x1, 1x2, 2x2) so that canvas sizes follow the benchmark's screen sizes. A tile holds no element whose label
   equals the target's or shares a content word with it. A window's own control (close, minimise, maximise,
   restore) stays alone on its screenshot unless `--no-controls-alone`, since every tile has such controls, often
   under another label or none. Each canvas is stored as a recipe, so that it can be rebuilt.
4. Episodes: one game from the whole canvas for every target, plus games that start inside or at a wrong window.

A target's canvas and games are seeded from the target (its screenshot and box), not from its instruction, and a
view's file is named by the digest of its canvas's recipe: a rebuild with new phrases rewrites only the episode
files, and `render` skips every view that is on disk already.

`plan` writes `episodes_<split>.jsonl` and `stats.json` under `--out`. `render` renders each distinct view of a shard
of the canvases once, as PNG, with no mark drawn on it. `stats` checks that every view was rendered, adds the image
counts and sizes to `stats.json`, and with `--prune` deletes the views no episode uses. `build_trainset_modal.py`
runs the three on Modal.
`python competition/data/build_trainset.py plan --labels <dir of the raw labels> --cache <HF cache> --out <dir>`
`python competition/data/build_trainset.py render --cache <HF cache> --out <dir> --shard 0 --shards 1`"""

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zoom"))
import game  # noqa: E402

REPO, REVISION = "ServiceNow/GroundCUA", "5d6845b0116029d46ec762e734701c5b8ce207c3"
# ScreenSpot-Pro's eight most common screen sizes with their counts (1,438 of its 1,581 items), measured from its
# annotation files in the data survey. The canvas sizes are drawn from these counts.
BENCHMARK_SCREENS = {(2560, 1440): 514, (3840, 2160): 270, (3840, 1080): 181, (3456, 2234): 161, (2160, 1440): 99,
                     (2880, 1800): 82, (5120, 2880): 70, (5120, 1440): 61}
LAYOUTS = {"1x1": (1, 1), "2x1": (2, 1), "1x2": (1, 2), "2x2": (2, 2)}  # columns, rows
# A window's own controls, by the target's label or by its phrase.
CONTROL_LABEL = re.compile(r"(close|minimi[sz]e|maximi[sz]e|restore|restore down|exit|quit)"
                           r"( (the |this )?(window|dialog|app|application|program|panel|tab|pane))?")
CONTROL_PHRASE = re.compile(r"(minimi[sz]e|maximi[sz]e)\b|restore (the )?(window|down|size)\b"
                            r"|close (the |this )?(window|dialog|app|application|program|interface)\b")
STOPWORDS = {"the", "and", "for", "with", "from", "into", "onto", "this", "that", "these", "those", "your", "you",
             "our", "its", "all", "any", "are", "was", "were", "has", "have", "had", "not", "but", "can", "will",
             "via", "per", "out", "off", "than", "then", "too", "who", "what", "when", "where", "which", "how"}
BACKGROUNDS = ((0, 0, 0), (32, 33, 36), (45, 52, 64), (24, 64, 112), (58, 58, 58), (16, 72, 72))  # desktop colours
Image.MAX_IMAGE_PIXELS = None


def fetch(path: str, cache: str) -> str:
    """The local path of a GroundCUA file: the cached copy when there is one, else a download into the cache."""
    return hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, cache_dir=cache,
                           token=os.environ.get("HF_TOKEN") or None)


def read(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def kept(rows: list, keep: float) -> list:
    return [r for r in rows if r.get("phrase") and r.get("jev") is not None and r["jev"] >= keep]


def element(row: dict) -> tuple:
    return row["screen"], tuple(row["bbox"])


def best(rows: list, key, score, cap: int) -> list:
    """The `cap` best-scored rows of each group of `key`, ties broken by screen as in `refine_labels.surplus`."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return [r for group in groups.values() for r in sorted(group, key=lambda r: (-score(r), r["screen"]))[:cap]]


def select(labels: Path, tag: str, keep: float, cap: int) -> list:
    """Step 1: the targets, each with one or two phrasings."""
    first = kept(read(labels / f"groundcua_ember_{tag}.jsonl"), keep)
    swaps = kept(read(labels / f"groundcua_ember_{tag}_swaps.jsonl"), keep)
    reworded = {element(r): r for r in kept(read(labels / f"groundcua_ember_{tag}_reworded.jsonl"), keep)}
    rows = best(first, lambda r: (r["app"], r["phrase"]), lambda r: r["jev"], cap) + swaps
    targets = []
    for row in rows:
        phrasings = [{"text": row["phrase"], "jev": row["jev"], "kind": "phrase"}]
        if element(row) in reworded:
            phrasings.append({"text": reworded[element(row)]["phrase"], "jev": reworded[element(row)]["jev"],
                              "kind": "reworded"})
        control = bool(CONTROL_LABEL.fullmatch(row["label"].strip().lower())
                       or any(CONTROL_PHRASE.match(p["text"].lower()) for p in phrasings))
        targets.append({key: row[key] for key in ("screen", "image", "size", "bbox", "label", "app", "split",
                                                  "icon_like", "category")}
                       | {"source": row.get("pass", "first"), "phrasings": phrasings, "window_control": control})
    if len({element(t) for t in targets}) != len(targets):
        raise SystemExit("an element is a target twice")
    targets = best(targets, lambda t: (t["app"], t["phrasings"][-1]["text"]), lambda t: t["phrasings"][-1]["jev"], cap)
    return sorted(targets, key=element)


def content_words(text: str) -> set:
    """The words of a label that name something: lowercase, without stopwords and words under 3 letters."""
    return {w for w in re.findall(r"[^\W\d_]+", text.lower()) if len(w) >= 3 and w not in STOPWORDS}


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def first_word(text: str) -> str:
    return text.split()[0].lower()


def instructions(targets: list, rng: random.Random, cap: int, label_share: float, max_first_word: float,
                 capitalise: float) -> None:
    """Step 2: sets `instruction`, `instruction_kind` (phrase, reworded or label), `capitalised` and `jev`."""
    used = collections.Counter()  # (application, instruction in lowercase): targets that use it
    heads = collections.Counter()  # first word: targets whose action phrase starts with it
    order = targets[:]
    rng.shuffle(order)
    for t in order:  # rows with one phrasing have no choice, so they are counted first
        if len(t["phrasings"]) == 1:
            t["chosen"] = t["phrasings"][0]
            used[t["app"], t["chosen"]["text"].lower()] += 1
            heads[first_word(t["chosen"]["text"])] += 1
    for t in order:
        if len(t["phrasings"]) == 2:  # the last phrasing is always free: `select` capped on it
            free = [p for p in t["phrasings"] if used[t["app"], p["text"].lower()] < cap]
            t["chosen"] = min(free, key=lambda p: (heads[first_word(p["text"])], rng.random()))
            used[t["app"], t["chosen"]["text"].lower()] += 1
            heads[first_word(t["chosen"]["text"])] += 1

    budget, labelled = round(label_share * len(targets)), set()

    def take(t: dict) -> None:
        key = (t["app"], t["label"].lower())
        if len(labelled) < budget and id(t) not in labelled and used[key] < cap:
            labelled.add(id(t))
            used[t["app"], t["chosen"]["text"].lower()] -= 1
            used[key] += 1

    by_head = collections.defaultdict(list)
    for t in order:
        by_head[first_word(t["chosen"]["text"])].append(t)
    for _, group in sorted(by_head.items()):
        over = len(group) - int(max_first_word * len(targets))
        for t in group:
            if over <= 0:
                break
            before = len(labelled)
            take(t)
            over -= len(labelled) - before
    rest = order[:]  # a fresh order: the first rows of `order` hold the labels just taken
    rng.shuffle(rest)
    for t in rest:
        take(t)
    phrased = [t for t in order if id(t) not in labelled]
    upper = {id(t) for t in rng.sample(phrased, round(capitalise * len(phrased)))}
    for t in targets:
        text = t["chosen"]["text"]
        t["capitalised"] = id(t) in upper
        t["instruction"] = t["label"] if id(t) in labelled else text[0].upper() + text[1:] if t["capitalised"] else text
        t["instruction_kind"] = "label" if id(t) in labelled else t["chosen"]["kind"]
        t["jev"] = t["chosen"]["jev"]


def screen_index(labels: Path, tag: str, cache: str, workers: int) -> dict:
    """Every labelled screen: application, split, image, size and the lowercase labels of its elements."""
    screens = {}
    for row in read(labels / f"groundcua_ember_{tag}.jsonl"):
        if not row.get("empty"):
            screens.setdefault(row["screen"], {key: row[key] for key in ("screen", "app", "split", "image", "size")})

    def labels_of(path: str) -> list:
        elements = json.loads(Path(fetch(path, cache)).read_text())
        return sorted({str(e.get("text", "")).strip().lower() for e in elements})

    with ThreadPoolExecutor(workers) as pool:
        for screen, names in zip(screens, pool.map(labels_of, screens), strict=True):
            screens[screen]["labels"] = names
    return screens


def pick_layout(size, rng: random.Random, tall_share: float) -> str:
    """The layout whose canvas, with tiles about the target's size, is nearest in area to a benchmark screen size
    drawn by its count. Two tiles stand side by side (2x1), or one above the other (1x2) with `tall_share`."""
    want = rng.choices(list(BENCHMARK_SCREENS), weights=list(BENCHMARK_SCREENS.values()))[0]
    two = "1x2" if rng.random() < tall_share else "2x1"
    tiles = {"1x1": 1, two: 2, "2x2": 4}
    return min(tiles, key=lambda name: abs(math.log(tiles[name] * size[0] * size[1] / (want[0] * want[1]))))


def pick_tiles(target: dict, count: int, pool: list, rng: random.Random, candidates: int,
               draws: collections.Counter) -> list | None:
    """`count` screens of other applications, one application each, none holding an element whose label equals the
    target's or shares a content word with it. Each is the one nearest the target's size among `candidates` drawn
    at random. None when the pool has too few such screens. `draws` counts the draws and why they were rejected."""
    apps, label, words, tiles = {target["app"]}, target["label"].strip().lower(), content_words(target["label"]), []
    for _ in range(count):
        drawn, tries = [], 0
        while len(drawn) < candidates and tries < 100 * candidates:
            screen, tries = rng.choice(pool), tries + 1
            reason = ("application" if screen["app"] in apps else "equal label" if label in screen["labels"]
                      else "shared word" if words & screen["words"] else "kept")
            draws[reason] += 1
            if reason == "kept":
                drawn.append(screen)
        if not drawn:
            return None
        tile = min(drawn, key=lambda s: abs(math.log(s["size"][0] / target["size"][0]))
                   + abs(math.log(s["size"][1] / target["size"][1])))
        tiles.append(tile)
        apps.add(tile["app"])
    return tiles


def canvas(target: dict, pool: list, rng: random.Random, tall_share: float, candidates: int,
           controls_alone: bool, draws: collections.Counter) -> dict:
    """Step 3: the recipe of the target's canvas and the target's box in it."""
    wanted = layout = pick_layout(target["size"], rng, tall_share)
    if controls_alone and target["window_control"]:
        layout = "1x1"
    others = pick_tiles(target, math.prod(LAYOUTS[layout]) - 1, pool, rng, candidates, draws)
    while others is None:  # too few screens without the target's words: one tile less, counted in the stats
        layout = {"2x2": "2x1", "2x1": "1x1", "1x2": "1x1"}[layout]
        others = pick_tiles(target, math.prod(LAYOUTS[layout]) - 1, pool, rng, candidates, draws)
    cols, rows = LAYOUTS[layout]
    mine = rng.randrange(cols * rows)
    placed = others[:mine] + [target] + others[mine:]  # in reading order of the grid's cells
    widths = [max(placed[r * cols + c]["size"][0] for r in range(rows)) for c in range(cols)]
    heights = [max(placed[r * cols + c]["size"][1] for c in range(cols)) for r in range(rows)]
    tiles = []
    for cell, screen in enumerate(placed):
        r, c = divmod(cell, cols)
        x = sum(widths[:c]) + rng.randint(0, widths[c] - screen["size"][0])
        y = sum(heights[:r]) + rng.randint(0, heights[r] - screen["size"][1])
        tiles.append({"image": screen["image"], "app": screen["app"], "offset": [x, y], "size": screen["size"]})
    x, y = tiles[mine]["offset"]
    box = [target["bbox"][0] + x, target["bbox"][1] + y, target["bbox"][2] + x, target["bbox"][3] + y]
    if not game.holds((x, y, x + target["size"][0], y + target["size"][1]), box):
        raise SystemExit(f"the box of {target['screen']} leaves its screenshot")
    recipe = {"layout": layout, "wanted_layout": wanted, "size": [sum(widths), sum(heights)],
              "background": list(rng.choice(BACKGROUNDS)), "tiles": tiles, "target_tile": mine}
    return {"recipe": recipe, "box": box}


def view_name(canvas_id: str, split: str, path) -> str:
    return f"views/{split}/{canvas_id[:2]}/{canvas_id}_{''.join(map(str, path)) or 'whole'}.png"


def play(target: dict, start: str, seed: int, again: list, centred: float) -> dict | None:
    """One game of step 4, with its own seeded draws of `again` and `centred`."""
    rng = random.Random(f"{seed}:game:{target['id']}:{start}")
    looks, straight = rng.choices(range(len(again)), weights=again)[0], rng.random() < centred
    played = game.episode(target["canvas"]["recipe"]["size"], target["canvas"]["box"], rng, start=start,
                          again=looks, centred=straight)
    if played is None:
        return None
    for one in played["passes"]:
        one["image"] = view_name(target["canvas_id"], target["split"], one["path"])
    recipe = target["canvas"]["recipe"]
    return {"id": f"{target['id']}-{start}", "split": target["split"], "app": target["app"],
            "instruction": target["instruction"], "instruction_kind": target["instruction_kind"],
            "capitalised": target["capitalised"], "canvas": {"id": target["canvas_id"], **recipe},
            "target": {"screen": target["screen"], "image": target["image"], "box": target["canvas"]["box"],
                       "label": target["label"], "icon_like": target["icon_like"], "jev": target["jev"],
                       "phrase": target["chosen"]["text"], "source": target["source"], "category": target["category"],
                       "window_control": target["window_control"]},
            "start": start, "again": looks, "centred": straight, "render": played["render"],
            "passes": played["passes"], "click": played["click"]}


def quantiles(values: list, points=(0.1, 0.5, 0.9)) -> list:
    values = sorted(values)
    return [values[min(len(values) - 1, int(p * len(values)))] for p in points] if values else []


def shares(counter: collections.Counter, total: int, top: int = 0) -> dict:
    return {str(k): round(v / total, 4) for k, v in (counter.most_common(top) if top else sorted(counter.items()))}


def wording(targets: list) -> dict:
    """The distributions of the instructions, one per target."""
    n = len(targets)
    words = collections.Counter(min(len(t["instruction"].split()), 9) for t in targets)
    heads = collections.Counter(first_word(t["instruction"]) for t in targets)
    return {
        "instruction_kinds": shares(collections.Counter(t["instruction_kind"] for t in targets), n),
        "instruction_words": shares(words, n),
        "instruction_words_median": quantiles([len(t["instruction"].split()) for t in targets], (0.5,))[0],
        "first_words_top": shares(heads, n, 12), "first_words_distinct": len(heads),
        "lowercase": round(sum(t["instruction"][0].islower() for t in targets) / n, 4),
        "capitalised_action_phrases": round(sum(t["capitalised"] for t in targets)
                                            / max(1, sum(t["instruction_kind"] != "label" for t in targets)), 4),
    }


def describe(games: list) -> dict:
    """The distributions that stats.json reports: per target for the targets, per game for the games."""
    targets = [g for g in games if g["start"] == "whole"]
    n = len(targets)
    depth = collections.defaultdict(collections.Counter)
    for g in games:
        depth[g["start"]][len(g["passes"][-1]["path"])] += 1
    area = [(g["target"]["box"][2] - g["target"]["box"][0]) * (g["target"]["box"][3] - g["target"]["box"][1])
            / (g["canvas"]["size"][0] * g["canvas"]["size"][1]) for g in targets]
    return {
        "targets": n, "games": len(games), "applications": len({g["app"] for g in targets}),
        "views": len({p["image"] for g in games for p in g["passes"]}),
        "canvas_megapixels_p10_p50_p90": [round(v / 1e6, 2) for v in quantiles(
            [g["canvas"]["size"][0] * g["canvas"]["size"][1] for g in targets])],
        "target_area_percent_p10_p50_p90": [round(100 * v, 4) for v in quantiles(area)],
        "icon_like": round(sum(g["target"]["icon_like"] for g in targets) / n, 4),
        "layouts": shares(collections.Counter(g["canvas"]["layout"] for g in targets), n),
        "window_controls": round(sum(g["target"]["window_control"] for g in targets) / n, 4),
        "fewer_tiles_than_wanted": sum(g["canvas"]["layout"] != g["canvas"]["wanted_layout"]
                                       and not g["target"]["window_control"] for g in targets),
        **wording(targets),
        "sources": shares(collections.Counter(g["target"]["source"] for g in targets), n),
        "starts": shares(collections.Counter(g["start"] for g in games), len(games)),
        "passes": shares(collections.Counter(len(g["passes"]) for g in games), len(games)),
        "last_view_depth": {start: shares(c, sum(c.values())) for start, c in sorted(depth.items())},
        "again": shares(collections.Counter(g["again"] for g in games), len(games)),
        "centred": round(sum(g["centred"] for g in games) / len(games), 4),
        "moves": shares(collections.Counter(p["move"].split(":")[0] for g in games for p in g["passes"]),
                        sum(len(g["passes"]) for g in games)),
    }


def plan(args) -> None:
    out, labels = Path(args.out), Path(args.labels)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    targets = select(labels, args.tag, args.keep, args.cap)
    print(f"{len(targets)} targets selected", flush=True)
    splits = sorted({t["split"] for t in targets})
    for split in splits:  # each split is balanced on its own
        instructions([t for t in targets if t["split"] == split], rng, args.cap, args.label_share,
                     args.max_first_word, args.capitalise)
    every = {split: wording([t for t in targets if t["split"] == split]) for split in splits}
    print("instructions of every selected target:", json.dumps(every), flush=True)
    if args.limit:
        targets = sorted(rng.sample(targets, args.limit), key=element)
    index_path = out / "screens.json"
    if not index_path.exists():
        index_path.write_text(json.dumps(screen_index(labels, args.tag, args.cache, args.workers)))
    screens = json.loads(index_path.read_text())
    pools = collections.defaultdict(list)  # a tile comes from the target's split only
    for screen in screens.values():
        words = set().union(*map(content_words, screen["labels"]))
        pools[screen["split"]].append(screen | {"labels": set(screen["labels"]), "words": words})
    games, draws = [], {}
    for split in splits:
        mine, draws[split] = [t for t in targets if t["split"] == split], collections.Counter()
        for t in mine:  # seeded from the target alone, so that new instructions leave canvases and games as they are
            t["id"] = f"{split}-{digest([t['screen'], t['bbox']])[:12]}"
            t["canvas"] = canvas(t, pools[split], random.Random(f"{args.seed}:canvas:{t['screen']}:{t['bbox']}"),
                                 args.tall_share, args.candidates, args.controls_alone, draws[split])
            t["canvas_id"] = digest(t["canvas"]["recipe"])
        played = [play(t, "whole", args.seed, args.again, args.centred) for t in mine]  # never None from the whole
        for start, share in (("inside", args.inside), ("wrong", args.wrong)):
            want = round(len(mine) * share / (1 - args.inside - args.wrong))
            order = sorted(mine, key=lambda t: digest([args.seed, t["id"], start]))  # a fixed order per target
            extra = []
            for t in order:
                if len(extra) == want:
                    break
                one = play(t, start, args.seed, args.again, args.centred)
                if one is not None:
                    extra.append(one)
            print(f"{split}: {len(extra)} of {want} {start} games", flush=True)
            played += extra
        played.sort(key=lambda g: g["id"])
        with (out / f"episodes_{split}.jsonl").open("w") as handle:
            for one in played:
                handle.write(json.dumps(one) + "\n")
        games += played
    tile_draws = {split: shares(c, sum(c.values())) | {"draws": sum(c.values())} for split, c in draws.items()}
    stats = {"source": {"repo": REPO, "revision": REVISION, "labels_tag": args.tag}, "selected": every,
             "tile_draws": tile_draws,
             "flags": {k: v for k, v in vars(args).items() if k not in ("func",)},
             "all": describe(games), **{split: describe([g for g in games if g["split"] == split])
                                        for split in sorted({g["split"] for g in games})}}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["all"], indent=1), flush=True)


def views_of(out: Path) -> dict:
    """Every canvas of the episode files with its recipe, split, index and the views its games look at."""
    found = {}
    for path in sorted(out.glob("episodes_*.jsonl")):
        for g in read(path):
            one = found.setdefault(g["canvas"]["id"], {"recipe": g["canvas"], "views": {}})
            for p in g["passes"]:
                one["views"][p["image"]] = p["path"]
    return found


def render_canvas(job) -> tuple:
    """Builds one canvas from its recipe and saves each of its views that is not on disk yet."""
    recipe, views, out, cache = job
    size = tuple(recipe["size"])
    shown, todo = game.render_size(size), {name: path for name, path in views.items() if not (out / name).exists()}
    if todo:
        board = Image.new("RGB", size, tuple(recipe["background"]))
        for tile in recipe["tiles"]:
            img = Image.open(fetch(tile["image"], cache)).convert("RGB")
            if list(img.size) != tile["size"]:
                raise ValueError(f"{tile['image']} is {img.size}, the recipe says {tile['size']}")
            board.paste(img, tuple(tile["offset"]))
        for name, path in todo.items():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            part = out / (name + ".part")
            board.resize(shown, Image.LANCZOS, box=game.window(size, path)).save(part, format="PNG")
            part.rename(out / name)
    return len(views), len(todo), sum((out / name).stat().st_size for name in views)


def render(args) -> None:
    out = Path(args.out)
    canvases = views_of(out)
    mine = [c for name, c in sorted(canvases.items()) if int(name, 16) % args.shards == args.shard]
    jobs = [(c["recipe"], c["views"], out, args.cache) for c in mine]
    total = collections.Counter()
    with Pool(args.workers) as pool:
        for done, (views, made, size) in enumerate(pool.imap_unordered(render_canvas, jobs, chunksize=4), 1):
            total.update({"canvases": 1, "views": views, "rendered": made, "bytes": size})
            if done % 500 == 0:
                print(f"shard {args.shard}: {done}/{len(jobs)} canvases, {dict(total)}", flush=True)
    (out / "render").mkdir(exist_ok=True)
    (out / "render" / f"shard-{args.shard:03d}-of-{args.shards:03d}.json").write_text(json.dumps(dict(total)))
    print(f"shard {args.shard} finished: {dict(total)}", flush=True)


def stats(args) -> None:
    out = Path(args.out)
    canvases = views_of(out)
    names = {name for c in canvases.values() for name in c["views"]}
    missing = [name for name in names if not (out / name).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(names)} views are not rendered, such as {missing[0]}")
    split_bytes = collections.Counter()
    for name in names:
        split_bytes[name.split("/")[1]] += (out / name).stat().st_size
    unused = [path for path in (out / "views").rglob("*.png") if str(path.relative_to(out)) not in names]
    for path in unused if args.prune else []:
        path.unlink()
    summary = json.loads((out / "stats.json").read_text())
    summary["images"] = {"views": len(names), "gigabytes": round(sum(split_bytes.values()) / 1e9, 2),
                         ("unused_views_deleted" if args.prune else "unused_views"): len(unused),
                         "gigabytes_by_split": {k: round(v / 1e9, 3) for k, v in sorted(split_bytes.items())},
                         "megabytes_per_view": round(sum(split_bytes.values()) / 1e6 / len(names), 3)}
    (out / "stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["images"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    steps = parser.add_subparsers(required=True)
    one = steps.add_parser("plan")
    one.add_argument("--labels", required=True, help="folder of the raw label files")
    one.add_argument("--tag", default="v0")
    one.add_argument("--keep", type=float, default=0.8, help="Jev score from which a phrase is kept")
    one.add_argument("--cap", type=int, default=3, help="times one instruction may appear in one application")
    one.add_argument("--label-share", type=float, default=0.2, help="targets whose instruction is the bare label")
    one.add_argument("--max-first-word", type=float, default=0.08, help="share above which a first word is cut")
    one.add_argument("--capitalise", type=float, default=0.21, help="action phrases that start with a capital")
    one.add_argument("--tall-share", type=float, default=0.0, help="two-tile canvases stacked (1x2), not 2x1")
    one.add_argument("--candidates", type=int, default=16, help="tiles drawn per cell, the nearest in size kept")
    one.add_argument("--controls-alone", action=argparse.BooleanOptionalAction, default=True,
                     help="a window's close, minimise, maximise or restore control gets a canvas of its own")
    one.add_argument("--inside", type=float, default=0.2, help="share of games that start inside")
    one.add_argument("--wrong", type=float, default=0.2, help="share of games that start at a wrong window")
    one.add_argument("--again", type=lambda s: [float(v) for v in s.split(",")], default=[0.3, 0.5, 0.2],
                     help="weights of 0, 1, 2, ... extra looks")
    one.add_argument("--centred", type=float, default=0.7, help="share of games whose teacher zooms centred")
    one.add_argument("--limit", type=int, default=0, help="only this many targets, drawn at random, for a pilot")
    one.add_argument("--seed", type=int, default=7)
    one.set_defaults(func=plan)
    two = steps.add_parser("render")
    two.add_argument("--shard", type=int, default=0)
    two.add_argument("--shards", type=int, default=1)
    two.set_defaults(func=render)
    three = steps.add_parser("stats")
    three.add_argument("--prune", action="store_true", help="delete the views that no episode uses")
    three.set_defaults(func=stats)
    for step in (one, two, three):
        step.add_argument("--out", required=True)
        step.add_argument("--cache", required=True, help="Hugging Face cache folder of GroundCUA")
        step.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

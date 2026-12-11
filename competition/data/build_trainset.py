"""Builds a training set of the crop game (`competition/zoom/game.py`) from the GroundCUA labels that
`label_groundcua.py` and `refine_labels.py` wrote. Every random choice is seeded, and only counts of ScreenSpot-Pro
shape the data.

1. Select: phrases with a Jev score of at least `--keep`; the first pass without its rows beyond `--cap` per
   (application, phrase), plus the kept swaps; a row whose reworded phrase was kept has two phrasings. The combined
   set is capped again at `--cap` per (application, phrase). With `--long`, the kept long phrasings of the third
   pass (`--keep-long` per band) are added as further options.
2. Instructions: each target's instruction is its bare GroundCUA label or one of its phrasings, chosen so that the
   word counts follow the benchmark's (`--words`), with at most `--max-labels` bare labels, no first word above
   `--max-first-word`, no instruction more than `--cap` times in one application, and `--lowercase` of the
   instructions starting lowercase.
3. Canvases: each canvas has a benchmark screen size, drawn by its count, and holds the target's screenshot and
   screenshots of other applications of its split in a 1x1, 2x1, 1x2 or 2x2 grid, each scaled by `--scales` to fit
   its cell. A tile holds no element whose label equals the target's or shares a content word with it. A window's
   own control (close, minimise, maximise, restore) stays alone on its canvas unless `--no-controls-alone`, since
   every tile has such controls, often under another label or none. Each canvas is stored as a recipe, and
   `compose` rebuilds it.
4. Episodes: one game from the whole canvas for every target, plus games that start inside or at a wrong window.

A target's canvas and games are seeded from the target (its screenshot and box), not from its instruction, and a
view's file is named by the digest of its canvas's recipe: a rebuild with new phrases rewrites only the episode
files, and `render` skips every view that is on disk already.

`plan` writes `episodes_<split>.jsonl` and `stats.json` under `--out`. `render` renders each distinct view of a shard
of the canvases once, as PNG, with no mark drawn on it. `stats` checks that every view was rendered, adds the image
counts and sizes to `stats.json`, and with `--prune` deletes the views no episode uses. `build_trainset_modal.py`
runs the three on Modal.
`python competition/data/build_trainset.py plan --labels <dir of the raw labels> --cache <HF cache> --out <dir> --long`
`python competition/data/build_trainset.py render --cache <HF cache> --out <dir> --shard 0 --shards 1`"""

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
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
# ScreenSpot-Pro's instructions of 1, 2, ... 12 and 13 or more words, in percent, from its annotation files.
BENCHMARK_WORDS = (5.9, 14.5, 20.4, 17.4, 11.4, 10.9, 6.6, 5.1, 2.1, 1.9, 1.5, 0.7, 1.5)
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


def as_target(row: dict, reworded: dict) -> dict:
    """A kept row as a target: its short phrasing, its reworded one if that was kept, and whether it is a window's
    own control."""
    phrasings = [{"text": row["phrase"], "jev": row["jev"], "kind": "phrase"}]
    if element(row) in reworded:
        phrasings.append({"text": reworded[element(row)]["phrase"], "jev": reworded[element(row)]["jev"],
                          "kind": "reworded"})
    control = bool(CONTROL_LABEL.fullmatch(row["label"].strip().lower())
                   or any(CONTROL_PHRASE.match(p["text"].lower()) for p in phrasings))
    return ({key: row[key] for key in ("screen", "image", "size", "bbox", "label", "app", "split", "icon_like",
                                       "category")}
            | {"source": row.get("pass", "first"), "phrasings": phrasings, "window_control": control})


def add_long(targets: list, path: Path, keep_long: dict) -> None:
    """Adds to each target its long phrasings of `path` kept by `keep_long`, after the window controls are known, so
    that canvases do not depend on them."""
    ours = {element(t): t for t in targets}
    for row in read(path):
        if element(row) in ours and row.get("phrase") and (row.get("jev") or 0) >= keep_long[row["band"]]:
            ours[element(row)]["phrasings"].append({"text": row["phrase"], "jev": row["jev"], "kind": "long",
                                                    "band": row["band"]})


def select(labels: Path, tag: str, keep: float, cap: int, keep_long: dict | None) -> list:
    """Step 1: the targets, each with one or two short phrasings and, with `keep_long`, the long ones kept."""
    first = kept(read(labels / f"groundcua_ember_{tag}.jsonl"), keep)
    swaps = kept(read(labels / f"groundcua_ember_{tag}_swaps.jsonl"), keep)
    reworded = {element(r): r for r in kept(read(labels / f"groundcua_ember_{tag}_reworded.jsonl"), keep)}
    rows = best(first, lambda r: (r["app"], r["phrase"]), lambda r: r["jev"], cap) + swaps
    targets = [as_target(row, reworded) for row in rows]
    if len({element(t) for t in targets}) != len(targets):
        raise SystemExit("an element is a target twice")
    targets = best(targets, lambda t: (t["app"], t["phrasings"][-1]["text"]), lambda t: t["phrasings"][-1]["jev"], cap)
    if keep_long is not None:
        add_long(targets, labels / f"groundcua_ember_{tag}_long.jsonl", keep_long)
    return sorted(targets, key=element)


def select_more(labels: Path, tag: str, keep: float, keep_long: dict) -> list:
    """The targets of the second draw (`refine_labels.py more`), with their reworded and long phrasings. Their cap per
    application is left to step 2, which counts the instructions already taken."""
    old = {element(r) for name in ("", "_swaps") for r in read(labels / f"groundcua_ember_{tag}{name}.jsonl")
           if not r.get("empty")}
    rows = kept(read(labels / f"groundcua_ember_{tag}_more.jsonl"), keep)
    if old & {element(r) for r in rows} or len({element(r) for r in rows}) != len(rows):
        raise SystemExit("the second draw repeats an element")
    reworded = {element(r): r for r in kept(read(labels / f"groundcua_ember_{tag}_more_reworded.jsonl"), keep)}
    targets = [as_target(row, reworded) for row in rows]
    add_long(targets, labels / f"groundcua_ember_{tag}_more_long.jsonl", keep_long)
    return sorted(targets, key=element)


def content_words(text: str) -> set:
    """The words of a label that name something: lowercase, without stopwords and words under 3 letters."""
    return {w for w in re.findall(r"[^\W\d_]+", text.lower()) if len(w) >= 3 and w not in STOPWORDS}


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def first_word(text: str) -> str:
    return text.split()[0].lower()


def word_bin(text: str) -> int:
    """The bin of `words` an instruction falls in: 1, 2, ... words, the last bin holding all longer ones."""
    return min(len(text.split()), len(BENCHMARK_WORDS)) - 1


def instructions(targets: list, rng: random.Random, cap: int, max_labels: float, max_first_word: float,
                 first_word_weight: float, lowercase: float, words: list, prior: list = (), strict: bool = False,
                 max_band: dict | None = None, total: int = 0) -> dict:
    """Step 2: for each target, in a seeded random order, the option (its bare label or one of its phrasings) whose
    length is furthest below the share `words` asks for, so far, as a fraction of that share, less
    `first_word_weight` times the fraction of `max_first_word` its first word has used. An option is skipped while
    its first word heads `max_first_word` of the targets, while bare labels are `max_labels` of them, while the
    same instruction has been taken `cap` times in the application, or while its band of long phrasings holds its
    share of `max_band`. Ties go to a phrase. A target with no option within these limits drops the limit on labels
    first, then the one on first words, then the one per application, or with `strict` is left out (its `chosen` is
    None). The episodes in `prior` (an earlier set's games from the whole canvas) count towards every share and
    limit, and their instructions stay as they are. Shares are of `total` targets, by default all of them. Then
    enough phrases are capitalised that `lowercase` of all the instructions start lowercase. Sets `chosen`,
    `instruction`, `instruction_kind`, `capitalised` and `jev`, and returns how many targets dropped each limit or
    were left out."""
    n, max_band = total or len(targets) + len(prior), max_band or {}
    want = [w / sum(words) * n for w in words]
    have, used, heads, dropped = [0] * len(words), collections.Counter(), collections.Counter(), collections.Counter()
    bands = collections.Counter()
    for g in prior:
        have[word_bin(g["instruction"])] += 1
        used[g["app"], g["instruction"].lower()] += 1
        heads[first_word(g["instruction"])] += 1
    labels, limits = sum(g["instruction_kind"] == "label" for g in prior), ("labels", "first word", "per application")

    def within(o: dict, app: str, drop: int) -> bool:  # the limits in the order they are dropped, the band's last
        checks = (o["kind"] != "label" or labels < max_labels * n, heads[first_word(o["text"])] < max_first_word * n,
                  used[app, o["text"].lower()] < cap,
                  o.get("band") not in max_band or bands[o["band"]] < max_band[o["band"]] * n)
        return all(checks[drop:])

    def score(o: dict) -> tuple:
        b = word_bin(o["text"])
        head = heads[first_word(o["text"])] / (max_first_word * n)
        return (want[b] - have[b]) / want[b] - first_word_weight * head, o["kind"] != "label", rng.random()

    order = targets[:]
    rng.shuffle(order)
    for t in order:
        options = [{"text": t["label"], "kind": "label", "jev": t["phrasings"][0]["jev"]}, *t["phrasings"]]
        for drop in range(1 if strict else len(limits) + 2):  # with every limit dropped, every option is free
            free = [o for o in options if within(o, t["app"], drop)]
            if free:
                break
        if not free:  # only with `strict`
            t["chosen"] = None
            dropped["left out"] += 1
            continue
        dropped.update(limits[:drop])
        chosen = max(free, key=score)
        t["chosen"] = chosen
        have[word_bin(chosen["text"])] += 1
        used[t["app"], chosen["text"].lower()] += 1
        heads[first_word(chosen["text"])] += 1
        bands[chosen.get("band")] += 1
        labels += chosen["kind"] == "label"
    placed = [t for t in targets if t["chosen"] is not None]
    phrased = [t for t in order if t["chosen"] and t["chosen"]["kind"] != "label" and t["chosen"]["text"][0].islower()]
    low = (len(phrased) + sum(t["chosen"]["kind"] == "label" and t["label"][0].islower() for t in placed)
           + sum(g["instruction"][0].islower() for g in prior))
    upper = {id(t) for t in rng.sample(phrased, max(0, min(len(phrased), round(low - lowercase * (len(prior)
                                                                                                   + len(placed))))))}
    for t in placed:
        text = t["chosen"]["text"]
        t["capitalised"] = id(t) in upper
        t["instruction"] = text[0].upper() + text[1:] if t["capitalised"] else text
        t["instruction_kind"], t["jev"] = t["chosen"]["kind"], t["chosen"]["jev"]
    return dict(dropped)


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


def fit_scale(size, cell) -> float:
    """The scale at which a `size` screenshot just fits a `cell`."""
    return min(cell[0] / size[0], cell[1] / size[1])


def pick_layout(target: dict, rng: random.Random, shrink: list, scales: list, fill_weight: float,
                controls_alone: bool) -> tuple:
    """A benchmark screen size drawn by its count and the layout for it. A layout's tiles take equal cells, and the
    target's screenshot is scaled to fit its cell, at most to `scales[1]`; a layout that needs less than `scales[0]`
    is left out. The layout chosen divides the target's share of its screenshot by a factor nearest one drawn
    log-uniformly in `shrink`, plus `fill_weight` times the share of the canvas its tiles would leave bare if all
    had the target's size. A size with no layout is drawn again. Returns the size, the layout and the redraws."""
    want = math.exp(rng.uniform(math.log(shrink[0]), math.log(shrink[1])))
    area = target["size"][0] * target["size"][1]
    for redraws in range(20):
        size = rng.choices(list(BENCHMARK_SCREENS), weights=list(BENCHMARK_SCREENS.values()))[0]
        options = []
        for name, (cols, rows) in LAYOUTS.items():
            scale = fit_scale(target["size"], (size[0] // cols, size[1] // rows))
            if scale < scales[0] or (controls_alone and target["window_control"] and name != "1x1"):
                continue
            factor = size[0] * size[1] / (min(scale, scales[1]) ** 2 * area)
            bare = 1 - min(1.0, cols * rows / factor)
            options.append((abs(math.log(factor / want)) + fill_weight * bare, -cols * rows, name))
        if options:
            return size, min(options)[2], redraws
    raise SystemExit(f"no benchmark screen size takes {target['screen']}")


def pick_tiles(target: dict, count: int, cell: tuple, pool: list, rng: random.Random, candidates: int,
               scales: list, draws: collections.Counter) -> list:
    """`count` screens of other applications, one application each, none holding an element whose label equals the
    target's or shares a content word with it, and each fitting `cell` at a scale of at least `scales[0]`. Each is
    the one that covers most of its cell among `candidates` drawn at random; None in place of a tile when the pool
    has no such screen. `draws` counts the draws and why they were rejected."""
    apps, label, words, tiles = {target["app"]}, target["label"].strip().lower(), content_words(target["label"]), []
    for _ in range(count):
        drawn, tries = [], 0
        while len(drawn) < candidates and tries < 100 * candidates:
            screen, tries = rng.choice(pool), tries + 1
            reason = ("application" if screen["app"] in apps else "equal label" if label in screen["labels"]
                      else "shared word" if words & screen["words"]
                      else "scale" if fit_scale(screen["size"], cell) < scales[0] else "kept")
            draws[reason] += 1
            if reason == "kept":
                drawn.append(screen)
        tile = max(drawn, key=lambda s: min(fit_scale(s["size"], cell), scales[1]) ** 2 * s["size"][0] * s["size"][1],
                   default=None)
        tiles.append(tile)
        apps |= {tile["app"]} if tile else set()
    return tiles


def canvas(target: dict, pool: list, rng: random.Random, args, draws: collections.Counter) -> dict:
    """Step 3: the recipe of the target's canvas, the target's box in it and the size redraws."""
    size, layout, redraws = pick_layout(target, rng, args.shrink, args.scales, args.fill_weight, args.controls_alone)
    cols, rows = LAYOUTS[layout]
    cell = (size[0] // cols, size[1] // rows)
    others = pick_tiles(target, cols * rows - 1, cell, pool, rng, args.candidates, args.scales, draws)
    mine = rng.randrange(cols * rows)
    tiles = []
    for index, screen in enumerate(others[:mine] + [target] + others[mine:]):  # in reading order of the cells
        if screen is None:  # no screen fits this cell: it stays bare, counted in the stats
            continue
        scale = min(fit_scale(screen["size"], cell), args.scales[1])
        shown = [int(screen["size"][0] * scale), int(screen["size"][1] * scale)]
        r, c = divmod(index, cols)
        offset = [c * cell[0] + rng.randint(0, cell[0] - shown[0]), r * cell[1] + rng.randint(0, cell[1] - shown[1])]
        tiles.append({"image": screen["image"], "app": screen["app"], "offset": offset, "size": shown,
                      "source_size": list(screen["size"])})
        if index == mine:
            target_tile = len(tiles) - 1
    tile = tiles[target_tile]
    (x, y), (w, h), (w0, h0) = tile["offset"], tile["size"], tile["source_size"]
    box = [x + target["bbox"][0] * w / w0, y + target["bbox"][1] * h / h0,  # multiplied first, so an edge stays exact
           x + target["bbox"][2] * w / w0, y + target["bbox"][3] * h / h0]
    if not game.holds((x, y, x + w, y + h), box):
        raise SystemExit(f"the box of {target['screen']} leaves its screenshot")
    recipe = {"layout": layout, "size": list(size), "background": list(rng.choice(BACKGROUNDS)), "tiles": tiles,
              "target_tile": target_tile, "bare_cells": cols * rows - len(tiles)}
    return {"recipe": recipe, "box": box, "redraws": redraws}


def compose(recipe: dict, cache: str) -> Image.Image:
    """The full-size RGB canvas of a recipe (an episode's `canvas`): its background, and each tile resized with
    Lanczos from its `source_size` to its `size` and pasted at its `offset`. Fails if a screenshot is not the size
    the recipe says."""
    board = Image.new("RGB", tuple(recipe["size"]), tuple(recipe["background"]))
    for tile in recipe["tiles"]:
        img = Image.open(fetch(tile["image"], cache)).convert("RGB")
        if list(img.size) != tile["source_size"]:
            raise ValueError(f"{tile['image']} is {img.size}, the recipe says {tile['source_size']}")
        if tile["size"] != tile["source_size"]:
            img = img.resize(tuple(tile["size"]), Image.LANCZOS)
        board.paste(img, tuple(tile["offset"]))
    return board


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
                       "phrasings": target["phrasings"], "source": target["source"], "category": target["category"],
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
    words = collections.Counter(word_bin(t["instruction"]) + 1 for t in targets)
    heads = collections.Counter(first_word(t["instruction"]) for t in targets)
    return {
        "instruction_kinds": shares(collections.Counter(t["instruction_kind"] for t in targets), n),
        "instruction_words": shares(words, n),
        "instruction_words_minus_benchmark": {str(b + 1): round(words[b + 1] / n - w / sum(BENCHMARK_WORDS), 4)
                                              for b, w in enumerate(BENCHMARK_WORDS)},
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
        "canvas_sizes": shares(collections.Counter("x".join(map(str, g["canvas"]["size"])) for g in targets), n),
        "canvases_3_to_1_or_wider": round(sum(g["canvas"]["size"][0] >= 3 * g["canvas"]["size"][1]
                                              for g in targets) / n, 4),
        "layouts": shares(collections.Counter(g["canvas"]["layout"] for g in targets), n),
        "target_tile_scale_p10_p50_p90": [round(v, 3) for v in quantiles(
            [g["canvas"]["tiles"][g["canvas"]["target_tile"]]["size"][0]
             / g["canvas"]["tiles"][g["canvas"]["target_tile"]]["source_size"][0] for g in targets])],
        "canvas_covered_by_tiles_p10_p50_p90": [round(v, 3) for v in quantiles(
            [sum(t["size"][0] * t["size"][1] for t in g["canvas"]["tiles"])
             / (g["canvas"]["size"][0] * g["canvas"]["size"][1]) for g in targets])],
        "bare_cells": sum(g["canvas"]["bare_cells"] for g in targets),
        "window_controls": round(sum(g["target"]["window_control"] for g in targets) / n, 4),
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
    limits = (args.cap, args.max_labels, args.max_first_word, args.first_word_weight, args.lowercase, args.words)
    base, prior_lines, prior = Path(args.base) if args.base else None, [], []
    if base:  # the base set's games stay as they are, and the second draw is added to its training games
        prior_lines = (base / "episodes_train.jsonl").read_text().splitlines()
        prior = [g for g in map(json.loads, prior_lines) if g["start"] == "whole"]
        targets = select_more(labels, args.tag, args.keep, args.keep_long)
        print(f"{len(targets)} targets of the second draw selected, {len(prior)} in the base set", flush=True)
        trial = copy.deepcopy(targets)  # a first round counts the targets left out, so that shares are of the rest
        instructions(trial, random.Random(f"{args.seed}:trial"), *limits, prior=prior, strict=True,
                     max_band=args.max_band)
        total = len(prior) + sum(t["chosen"] is not None for t in trial)
        forced = {"train": instructions(targets, rng, *limits, prior=prior, strict=True, max_band=args.max_band,
                                        total=total)}
        targets = [t for t in targets if t["chosen"] is not None]
        every = {"train": wording(prior + targets) | {"limits_dropped": forced["train"]}}
    else:
        targets = select(labels, args.tag, args.keep, args.cap, args.keep_long if args.long else None)
        print(f"{len(targets)} targets selected", flush=True)
        forced = {split: instructions([t for t in targets if t["split"] == split], rng, *limits,
                                      max_band=args.max_band)
                  for split in sorted({t["split"] for t in targets})}  # each split is balanced on its own
        every = {split: wording([t for t in targets if t["split"] == split]) | {"limits_dropped": dropped}
                 for split, dropped in forced.items()}
    splits = sorted({t["split"] for t in targets})
    print("instructions of every selected target:", json.dumps(every), flush=True)
    if args.limit:
        targets = sorted(rng.sample(targets, args.limit), key=element)
    index_path = out / "screens.json"
    if not index_path.exists() and base and (base / "screens.json").exists():
        shutil.copyfile(base / "screens.json", index_path)
    if not index_path.exists():
        index_path.write_text(json.dumps(screen_index(labels, args.tag, args.cache, args.workers)))
    screens = json.loads(index_path.read_text())
    pools = collections.defaultdict(list)  # a tile comes from the target's split only
    for screen in screens.values():
        words = set().union(*map(content_words, screen["labels"]))
        pools[screen["split"]].append(screen | {"labels": set(screen["labels"]), "words": words})
    games, draws, redraws = [], {}, collections.Counter()
    for split in splits:
        mine, draws[split] = [t for t in targets if t["split"] == split], collections.Counter()
        for t in mine:  # seeded from the target alone, so that new instructions leave canvases and games as they are
            t["id"] = f"{split}-{digest([t['screen'], t['bbox']])[:12]}"
            t["canvas"] = canvas(t, pools[split], random.Random(f"{args.seed}:canvas:{t['screen']}:{t['bbox']}"),
                                 args, draws[split])
            t["canvas_id"] = digest(t["canvas"]["recipe"])
            redraws[split] += t["canvas"]["redraws"]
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
        part = out / f"episodes_{split}.jsonl.part"  # renamed when complete, so that a reader never sees half a file
        with part.open("w") as handle:
            for line in prior_lines if split == "train" else ():  # the base set's lines, byte for byte
                handle.write(line + "\n")
            for one in played:
                handle.write(json.dumps(one) + "\n")
        part.rename(out / f"episodes_{split}.jsonl")
        games += played
    added = games[:]
    if base:  # the base set's games count in the statistics, and its other splits are copied as they are
        games += [json.loads(line) for line in prior_lines]
        for path in sorted(base.glob("episodes_*.jsonl")):
            if path.name != "episodes_train.jsonl":
                shutil.copyfile(path, out / path.name)
                games += read(out / path.name)
    tile_draws = {split: shares(c, sum(c.values())) | {"draws": sum(c.values())} for split, c in draws.items()}
    stats = {"source": {"repo": REPO, "revision": REVISION, "labels_tag": args.tag}, "selected": every,
             "tile_draws": tile_draws, "canvas_size_redraws": dict(redraws),
             "flags": {k: v for k, v in vars(args).items() if k not in ("func",)},
             "all": describe(games), **{split: describe([g for g in games if g["split"] == split])
                                        for split in sorted({g["split"] for g in games})}}
    if base:
        stats["added"] = describe(added) if added else {}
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
    """Saves each view of one canvas that is not on disk yet: a copy of the base set's file where it has one, else
    rendered from the canvas, built from its recipe."""
    recipe, views, out, cache, base = job
    size = tuple(recipe["size"])
    todo = {name: path for name, path in views.items() if not (out / name).exists()}
    for name in [name for name in todo if base and (base / name).exists()]:  # the same name is the same image
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / name, out / (name + ".part"))
        (out / (name + ".part")).rename(out / name)
        del todo[name]
    shown = game.render_size(size)
    if todo:
        board = compose(recipe, cache)
        for name, path in todo.items():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            part = out / (name + ".part")
            board.resize(shown, Image.LANCZOS, box=game.window(size, path)).save(part, format="PNG")
            part.rename(out / name)
    return len(views), len(todo), sum((out / name).stat().st_size for name in views)


def render(args) -> None:
    out = Path(args.out)
    canvases, skip = views_of(out), set(Path(args.skip_listed).read_text().split()) if args.skip_listed else set()
    mine = [c | {"views": {n: p for n, p in c["views"].items() if n not in skip}}
            for name, c in sorted(canvases.items()) if int(name, 16) % args.shards == args.shard]
    mine = [c for c in mine if c["views"]]
    jobs = [(c["recipe"], c["views"], out, args.cache, Path(args.base) if args.base else None) for c in mine]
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


def numbers(text: str) -> list:
    return [float(v) for v in text.split(",")]


def numbers_by_name(text: str) -> dict:
    return {name: float(v) for name, _, v in (part.partition("=") for part in text.split(","))}


def main() -> None:
    parser = argparse.ArgumentParser()
    steps = parser.add_subparsers(required=True)
    one = steps.add_parser("plan")
    one.add_argument("--labels", required=True, help="folder of the raw label files")
    one.add_argument("--tag", default="v0")
    one.add_argument("--keep", type=float, default=0.8, help="Jev score from which a phrase is kept")
    one.add_argument("--cap", type=int, default=3, help="times one instruction may appear in one application")
    one.add_argument("--long", action="store_true", help="add the long phrasings of the third pass")
    one.add_argument("--keep-long", type=numbers_by_name, default={"6to8": 0.8, "9to13": 0.85, "12to16": 0.85},
                     help="Jev score from which a long phrasing is kept, per band")
    one.add_argument("--max-band", type=numbers_by_name, default={"12to16": 0.02},
                     help="most targets whose instruction comes from a band of long phrasings")
    one.add_argument("--base", help="an earlier set whose games stay as they are: the second draw is added to its "
                                    "training games, and its other splits are copied")
    one.add_argument("--words", type=numbers, default=list(BENCHMARK_WORDS),
                     help="shares of instructions of 1, 2, ... words, the last for that many and more")
    one.add_argument("--max-labels", type=float, default=0.2, help="most targets whose instruction is the bare label")
    one.add_argument("--max-first-word", type=float, default=0.08, help="most targets one first word may head")
    one.add_argument("--first-word-weight", type=float, default=0.1,
                     help="weight of a first word's use against the length histogram")
    one.add_argument("--lowercase", type=float, default=0.74, help="instructions that start lowercase")
    one.add_argument("--shrink", type=numbers, default=[1.5, 5.0],
                     help="range of the factor by which the canvas divides the target's area share")
    one.add_argument("--scales", type=numbers, default=[0.6, 1.5], help="smallest and largest scale of a tile")
    one.add_argument("--fill-weight", type=float, default=2.0, help="weight of the bare canvas in the layout choice")
    one.add_argument("--candidates", type=int, default=16, help="tiles drawn per cell, the one covering most kept")
    one.add_argument("--controls-alone", action=argparse.BooleanOptionalAction, default=True,
                     help="a window's close, minimise, maximise or restore control gets a canvas of its own")
    one.add_argument("--inside", type=float, default=0.2, help="share of games that start inside")
    one.add_argument("--wrong", type=float, default=0.2, help="share of games that start at a wrong window")
    one.add_argument("--again", type=numbers, default=[0.3, 0.5, 0.2],
                     help="weights of 0, 1, 2, ... extra looks")
    one.add_argument("--centred", type=float, default=0.7, help="share of games whose teacher zooms centred")
    one.add_argument("--limit", type=int, default=0, help="only this many targets, drawn at random, for a pilot")
    one.add_argument("--seed", type=int, default=7)
    one.set_defaults(func=plan)
    two = steps.add_parser("render")
    two.add_argument("--shard", type=int, default=0)
    two.add_argument("--shards", type=int, default=1)
    two.add_argument("--base", help="an earlier set whose views are copied, not rendered again")
    two.add_argument("--skip-listed", help="a file naming views that are done elsewhere, one per line")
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

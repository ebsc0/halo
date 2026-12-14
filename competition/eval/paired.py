"""Re-score the archived greedy predictions and bootstrap their paired difference. No model is loaded.

Pass --rows with both supervised JSONL files for a post-hoc instruction overlap audit. The audit prints
counts, not a list of examples to filter. It never changes the benchmark, the rows or the reported score.
"""

import argparse
import gzip
import itertools
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "artifacts/eval/screenspot-pro"
BASE = "base-click-zoom-greedy"
ADAPTER = "adapter-crop-game-greedy"
DRAWS = 10_000


def score(path, items, seed=0):
    """Reconstruct a click from its last view and answer. Check it against the pinned annotation and saved row."""
    out = {}
    for file in sorted(path.glob(f"rows-s{seed}*.jsonl.gz")):
        with gzip.open(file, "rt") as lines:
            for line in lines:
                row = json.loads(line)
                key = row["id"]
                item = items[key]
                if key in out or row["seed"] != seed or row["bbox"] != item["bbox"] or row["size"] != item["img_size"]:
                    raise ValueError(f"{file}: duplicate or mismatched item {key}")
                call = row["calls"][-1]
                x, y, w, h = 0, 0, *row["size"]
                for window in call["path"]:
                    i, j = divmod(window - 1, 3)
                    x, y, w, h = x + j * w / 4, y + i * h / 4, w / 2, h / 2
                nums = re.findall(r"-?\d+(?:\.\d+)?", call["text"])
                point = None
                if len(nums) >= 2:
                    point = [x + float(nums[0]) * w / call["shown"][0], y + float(nums[1]) * h / call["shown"][1]]
                lft, top, right, bottom = item["bbox"]
                hit = point is not None and lft <= point[0] <= right and top <= point[1] <= bottom
                contains = x <= lft and y <= top and x + w >= right and y + h >= bottom
                if point != row["point"] or hit != row["hit"] or contains == row["lost"]:
                    raise ValueError(f"{file}: click, hit or containment disagrees with saved row for {key}")
                out[key] = row
    if out.keys() != items.keys():
        raise ValueError(f"{path}: expected {len(items)} items, got {len(out)}")
    return out


def compare(base, trained, keys):
    counts = Counter((base[k]["hit"], trained[k]["hit"]) for k in keys)
    both, won, lost = counts[True, True], counts[False, True], counts[True, False]
    n = counts.total()
    return {"n": n, "both": both, "gained": won, "lost": lost, "neither": counts[False, False],
            "base_pct": round(100 * (both + lost) / n, 2), "adapter_pct": round(100 * (both + won) / n, 2),
            "delta_pp": round(100 * (won - lost) / n, 2)}


def interval(base, trained, items, cluster=False):
    """Paired percentile interval. Draw applications as units but still weight each item equally within a draw."""
    groups = defaultdict(list)
    for k, item in items.items():
        groups[item["application"] if cluster else k].append(int(trained[k]["hit"]) - int(base[k]["hit"]))
    pairs = [(sum(v), len(v)) for _, v in sorted(groups.items())]
    rng, samples = random.Random(7), []
    for _ in range(DRAWS):
        gains, sizes = zip(*rng.choices(pairs, k=len(pairs)), strict=True)
        samples.append(100 * sum(gains) / sum(sizes))
    samples.sort()
    return [round(samples[i - 1], 2) for i in (DRAWS // 40, 39 * DRAWS // 40)]


def describe(rows):
    return {"hits": sum(r["hit"] for r in rows),
            "miss_not_contained": sum(not r["hit"] and r["lost"] for r in rows),
            "miss_contained": sum(not r["hit"] and not r["lost"] for r in rows),
            "hits_not_contained": sum(r["hit"] and r["lost"] for r in rows),
            "mean_generated_tokens": round(statistics.mean(sum(c["new_tokens"] for c in r["calls"]) for r in rows), 3),
            "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 4)}


def moves_by_game(rows):
    """Count games separately from actions: one game can have several sideways moves."""
    side_games = recoveries = recovery_hits = 0
    actions, depths, looks = Counter(), Counter(), Counter()
    for row in rows:
        calls = row["calls"]
        moves = [c["move"].partition(":")[0] for c in calls]
        actions.update(moves)
        depths[len(calls[-1]["path"])] += 1
        looks[max(c["looks"] for c in calls)] += 1
        side_games += "side" in moves
        recovered = any(a["move"].startswith("side:") and not a["in_view"] and b["in_view"]
                        for a, b in itertools.pairwise(calls))
        recoveries += recovered
        recovery_hits += recovered and row["hit"]
    return {"actions": dict(sorted(actions.items())), "final_depth": dict(sorted(depths.items())),
            "maximum_looks": dict(sorted(looks.items())), "games_with_side_moves": side_games,
            "games_recovering_by_side_move": recoveries, "hits_after_recovery": recovery_hits}


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def trigrams(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def near_matches(queries, phrases):
    """SequenceMatcher(query, phrase) >= .90, including exact matches. The order matters."""
    index = defaultdict(set)
    for phrase in phrases:
        for gram in trigrams(phrase):
            index[gram].add(phrase)
    found = set()
    for key, query in queries.items():
        # For combined length N > 8, a .90 match has >= .45N matches and <= .1N unmatched characters.
        # At most .1N + 1 runs of length <= 2 cannot contain .45N matches. A shared trigram is necessary.
        candidates = phrases if len(query) < 5 else set().union(*(index[g] for g in trigrams(query)))
        for phrase in candidates:
            if 20 * min(len(phrase), len(query)) < 9 * (len(phrase) + len(query)):
                continue
            match = SequenceMatcher(None, query, phrase)
            if match.quick_ratio() >= 0.9 and match.ratio() >= 0.9:
                found.add(key)
                break
    return found


def overlap(files, items, base, trained, episodes=None):
    instructions = {}
    for path in files:
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                target = row["id"].rsplit("-", 2)[0]
                prompt = row["prompt"][0]["content"][-1]["text"]
                task, sep, _ = prompt.partition("\n\nThe image is ")
                if not sep or not task.startswith("Task: ") or instructions.setdefault(target, task[6:]) != task[6:]:
                    raise ValueError(f"unknown or inconsistent instruction for {target}")
    phrases = set(instructions.values())
    norm = {normalize(p) for p in phrases}
    queries = {k: normalize(v["instruction"]) for k, v in items.items()}
    tests = {"verbatim": {k for k, v in items.items() if v["instruction"] in phrases},
             "normalized": {k for k, q in queries.items() if q in norm}, "similar": near_matches(queries, norm)}
    if episodes:
        with episodes.open() as lines:
            sizes = {tuple(row["canvas"]["size"]) for line in lines
                     if (row := json.loads(line))["id"].rsplit("-", 1)[0] in instructions}
        if not sizes:
            raise ValueError("no supervised training targets found in episodes")
        tests["canvas_size"] = {k for k, v in items.items() if tuple(v["img_size"]) in sizes}
    return {"training_targets": len(instructions), **{
        label: {"match": compare(base, trained, matches), "other": compare(base, trained, items.keys() - matches)}
        for label, matches in tests.items()}}


def development_sensitivity(path):
    """Use every tile, including distractors, for the more conservative development check."""
    with path.open() as lines:
        canvases = {e["id"].removesuffix("-whole"): e["canvas"]["tiles"]
                    for line in lines if (e := json.loads(line))["start"] == "whole"}
    with (RUNS.parents[1] / "overlap/nearest-64-dev-sft.jsonl").open() as lines:
        distance = {name: row["rmse"] for row in map(json.loads, lines) for name in row["paths"]}
    closest = {k: min(distance[t["image"]] for t in tiles) for k, tiles in canvases.items()}
    scores = {}
    for run in ("round1-crop-game-greedy", ADAPTER, "grpo-round1-step100", "grpo-corrected-step200"):
        hits = {}
        for file in (RUNS.parent / "development" / run).glob("rows-s0*.jsonl.gz"):
            with gzip.open(file, "rt") as lines:
                hits.update({row["id"]: row["hit"] for row in map(json.loads, lines)})
        if hits.keys() != canvases.keys():
            raise ValueError(f"wrong development split for {run}")
        scores[run] = {}
        for cutoff in (0, 1, 2, 5):
            kept = [h for k, h in hits.items() if closest[k] >= cutoff]
            scores[run][f"min_rmse_ge_{cutoff}"] = {"n": len(kept), "hits": sum(kept),
                                                  "pct": round(100 * sum(kept) / len(kept), 2)}
    return scores


def one_look_control(items, trained):
    """Compare the same greedy adapter with and without permission to request another pass."""
    path = RUNS / "adapter-crop-game-one-look"
    config = json.loads((path / "config.json").read_text())
    expected = json.loads((RUNS / ADAPTER / "config.json").read_text())
    if expected["options"]["looks"] != "model":
        raise ValueError("expected the learned look policy")
    expected["options"]["looks"] = "1"
    if config != expected:
        raise ValueError("only the look setting may change in the one-look control")
    control = score(path, items)
    if any(c["move"] == "again" or c["looks"] != 1 for row in control.values() for c in row["calls"]):
        raise ValueError("the one-look control used an extra pass")
    return {"one_look": describe(control.values()), "moves": moves_by_game(control.values()),
            "one_to_learned": compare(control, trained, items),
            "application_95_pp": interval(control, trained, items, True),
            "by_type": {kind: compare(control, trained, [k for k, v in items.items() if v["ui_type"] == kind])
                        for kind in ("text", "icon")}}


def fixed_policy(items, base, trained):
    """Check that the fixed control changed only the adapter, then compare coordinates at each depth."""
    paths = [RUNS / name for name in ("base-fixed-masked", "adapter-fixed-masked")]
    configs = [json.loads((path / "config.json").read_text()) for path in paths]
    if configs[0].pop("adapter") or not configs[1].pop("adapter") or configs[0] != configs[1]:
        raise ValueError("the two controls must differ only in the adapter")
    plain, adapted = (score(path, items) for path in paths)
    if any(plain[k][field] != base[k][field] for k in items for field in ("moves", "point", "hit")):
        raise ValueError("the move mask changed the base model's greedy predictions")
    depths = []
    for step in range(3):
        hits = []
        for system in (plain, adapted):
            points = {}
            for key, row in system.items():
                call = row["calls"][step]
                left, top, right, bottom = items[key]["bbox"]
                x, y = call["point"]
                if len(row["calls"]) != 3 or call["looks"] != 2 or len(call["path"]) != step:
                    raise ValueError(f"unexpected path at step {step} of {key}")
                points[key] = {"hit": left <= x <= right and top <= y <= bottom}
            hits.append(points)
        depths.append(compare(*hits, items))
    return {"clicks_before_and_after_each_zoom": depths, "base": describe(plain.values()),
            "adapter": describe(adapted.values()), "application_95_pp": interval(plain, adapted, items, True),
            "adaptive_to_fixed": compare(trained, adapted, items),
            "adaptive_to_fixed_application_95_pp": interval(trained, adapted, items, True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, nargs=2, metavar=("ROUND1", "ROUND2"))
    parser.add_argument("--episodes", type=Path, help="episodes_train.jsonl for canvas sizes; requires --rows")
    parser.add_argument("--dev-episodes", type=Path, help="episodes_dev.jsonl for visual overlap sensitivity")
    parser.add_argument("--annotations", type=Path, help="local ScreenSpot-Pro annotations directory at 210e78d3")
    args = parser.parse_args()
    if args.episodes and not args.rows:
        parser.error("--episodes requires --rows")
    if args.annotations:
        inputs = [item for p in sorted(args.annotations.glob("*.json")) for item in json.loads(p.read_text())]
    else:
        from screenspot_pro import load_items

        inputs = load_items()
    items = {item["id"]: item for item in inputs}
    if len(items) != 1581 or len(items) != len(inputs):
        raise ValueError("expected all 1,581 distinct ScreenSpot-Pro annotations")
    base, trained = score(RUNS / BASE, items), score(RUNS / ADAPTER, items)
    apps = defaultdict(list)
    for k, v in items.items():
        apps[v["application"]].append(k)
    differences = [compare(base, trained, keys)["delta_pp"] for keys in apps.values()]
    report = {"seed": 0, "overall": compare(base, trained, items),
              "base": describe(base.values()), "adapter": describe(trained.values()),
              "apps_won_tied_lost": [sum(d > 0 for d in differences), differences.count(0), sum(d < 0 for d in differences)],
              "paired_95_pp": interval(base, trained, items), "application_95_pp": interval(base, trained, items, True)}
    report["moves"] = moves_by_game(trained.values())
    report["fixed_policy"] = fixed_policy(items, base, trained)
    report["look_control"] = one_look_control(items, trained)
    if args.rows:
        report["overlap"] = overlap(args.rows, items, base, trained, args.episodes)
    if args.dev_episodes:
        report["development"] = development_sensitivity(args.dev_episodes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

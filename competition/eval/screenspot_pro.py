"""One command that scores a model on ScreenSpot-Pro (`likaixin/ScreenSpot-Pro`, 1,581 items): a click is right when
it lands inside the target's box. Each call is one forced answer with no written reasoning, the recipe of
`competition/jobs/varloop_passes_base.py`: one screenshot per call, eager attention, the prefill
`<|message_model|><|content_text|>`, sampling at temperature 1.0 from a seed per item and call, and
`loop_num_passes` set on the looped text model and checked against the layer calls of every answer.

A policy picks the views of the screenshot the model sees, one call each, and the click. `POLICIES` holds them by
name; a new one is a function with the signature of `oracle_zoom` and an entry there.
- `single`: the whole screenshot shown at `game.render_size` (about 960 image tokens), the in-loop model's baseline.
- `full`: the whole screenshot at full size, its longer side at most 4,096 pixels: the base model's best single look.
- `oracle-zoom`: a DIAGNOSTIC that reads the true box, never a result. Each view `game.teacher` plays from the box is
  its own call, and the click is the last view's: the ceiling of a perfect zoom policy.

On the unmodified Halo 1.3.0 image, on one GPU; it installs nothing and needs no token. From the root of the checkout:

    python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --policy single \\
        --passes 3 --seeds 3 --out /scratch/ssp-eval/single-p3

`--adapter <dir>` merges a PEFT LoRA adapter into the model first. `--limit N` takes the first N items of a seeded
shuffle of the benchmark and `--ids <file>` the items a JSON list of ids names (`--write-ids <file>` writes the ids
`--limit` takes, and stops). Rows go to `<out>/rows-s<seed>.jsonl`, one per item, and a rerun skips the items there;
`--only-seed S --shard K/N` plays every Nth item of one seed, so that several processes can share a seed.
`<out>/results.json` holds the accuracy per seed, and its mean and spread over the seeds that finished, overall, by
`ui_type` and by `group`, with image tokens and seconds per item. `--report` rebuilds it from the rows, with no GPU."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zoom"))
import game  # noqa: E402

SSP = "likaixin/ScreenSpot-Pro"
SSP_REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"  # the benchmark's commit this eval reads
SHUFFLE_SEED = 0  # the order `--limit` takes its first items from
STOP_ID = 200006  # <|content_model_end_sampling|>
MAX_SIDE = 4096  # the longest image side the model card allows
MAX_NEW_TOKENS = 24
PROMPT = ("Task: {instruction}\n\nThe image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to "
          "click, as (x, y).")
PREFILL = "<|message_model|><|content_text|>"  # opens the answer, so the model writes no reasoning
# The recipe is eager. The second, Halo's patches and kernel for the prefill (decoding stays eager), changed 24 of
# 50 replies against eager on the same seeds and was no faster at about 1,000 tokens: for experiments only.
ATTENTION = ("eager", "inkling2_relative_flex")
REPO = Path(__file__).resolve().parents[2]
DIAGNOSTIC = "DIAGNOSTIC: reads the true box, a ceiling for a perfect zoom policy, never a result"
Image.MAX_IMAGE_PIXELS = None


@dataclass(frozen=True)
class View:
    """A window of the screenshot (`box`, in its pixels) as the model sees it, resized to `shown` pixels."""

    box: tuple[float, float, float, float]
    shown: tuple[int, int]

    def render(self, image: Image.Image) -> Image.Image:
        if self.box == (0, 0, *image.size) and self.shown == image.size:
            return image
        return image.resize(self.shown, Image.LANCZOS, box=self.box)

    def to_screen(self, point) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return x0 + point[0] * (x1 - x0) / self.shown[0], y0 + point[1] * (y1 - y0) / self.shown[1]


def game_view(size, path=()) -> View:
    """The view at `path` of the crop game, shown at the game's one size for the screen."""
    return View(game.window(size, path), game.render_size(size))


def full_view(size) -> View:
    """The whole screen, shrunk only as far as a longer side of `MAX_SIDE`, on the grid of image tokens."""
    scale = min(1.0, MAX_SIDE / max(size))
    shown = tuple(max(game.PATCH, round(side * scale / game.PATCH) * game.PATCH) for side in size)
    return View((0.0, 0.0, float(size[0]), float(size[1])), shown)


def parse_point(text: str):
    numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)][:2]
    return tuple(numbers) if len(numbers) == 2 else None


def hit(point, box) -> bool:
    return point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


class Clicker:
    """The model behind one forced answer per call. `answer` is in the shown image's pixels, `look` in the screen's."""

    def __init__(self, model, processor, text_model):
        self.model, self.processor, self.text_model = model, processor, text_model
        self.layer_calls = {"all": 0, "first": 0}
        if text_model is not None:
            for n, layer in enumerate(text_model.layers):
                layer.register_forward_hook(self._counter(n == 0))

    def _counter(self, first: bool):
        def count(*_) -> None:
            self.layer_calls["all"] += 1
            self.layer_calls["first"] += first
        return count

    def set_passes(self, passes: int) -> int:
        """Sets the passes through the looped layers and returns the layer calls one forward must then make."""
        config = self.text_model.config
        config.loop_num_passes = passes
        assert self.text_model.config.loop_num_passes == passes
        return config.num_hidden_layers + (passes - 1) * (config.loop_layer_index_end - config.loop_layer_index_start)

    def answer(self, image: Image.Image, instruction: str, passes: int, seed: int) -> dict:
        import torch

        text = PROMPT.format(instruction=instruction, w=image.width, h=image.height)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none") + PREFILL
        enc = self.processor(images=[image], text=[prompt], return_tensors="pt")
        tokens = int((enc["input_ids"][0] == self.processor.image_token_id).sum())
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(self.model.dtype)
        per_forward = self.set_passes(passes)
        self.layer_calls.update(all=0, first=0)
        torch.manual_seed(seed)
        started = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=MAX_NEW_TOKENS,
                                      eos_token_id=STOP_ID, pad_token_id=self.processor.tokenizer.pad_token_id)
        ids = out[0, enc["input_ids"].shape[1]:].tolist()
        seconds = time.time() - started
        calls = self.layer_calls
        assert calls["first"] and calls["all"] == per_forward * calls["first"], (passes, calls)
        reply = self.processor.tokenizer.decode(ids, skip_special_tokens=False).split("<|end_message|>")[0].strip()
        return {"text": reply[:80], "point": parse_point(reply), "image_tokens": tokens, "new_tokens": len(ids),
                "stopped": STOP_ID in ids, "seconds": round(seconds, 3)}

    def look(self, image: Image.Image, view: View, instruction: str, passes: int, seed: int) -> dict:
        reply = self.answer(view.render(image), instruction, passes, seed)
        point = None if reply["point"] is None else view.to_screen(reply["point"])
        return {**reply, "shown_point": reply["point"], "point": point, "view": [round(v, 2) for v in view.box],
                "shown": list(view.shown)}


def load_clicker(model_id: str, processor_id: str, adapter: str | None, attn: str) -> tuple[Clicker, dict]:
    import torch
    import transformers

    processor = transformers.AutoProcessor.from_pretrained(processor_id)
    if attn == "inkling2_relative_flex":
        from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
        from halo.models.families.inkling2 import apply_inkling2_patches

        apply_inkling2_patches()
        register_inkling2_relative_flex()
    started = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
    env = {"model_commit": hub_commit(model_id)}
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
        weights = sorted(Path(adapter).glob("adapter_model.*"))
        env["adapter_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in weights}
    if attn == "inkling2_relative_flex":
        from halo.models.attention.inkling2_relative_flex import warm_inkling2_relative_flex_kernels

        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)
    texts = [m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel"]
    assert len(texts) == 1, f"expected one Inkling2LoopTextModel in {model_id}, found {len(texts)}"
    gen = model.generation_config
    env.update({"transformers": transformers.__version__, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(), "load_seconds": round(time.time() - started, 1),
                "attn_implementation": model.config._attn_implementation,
                "experts_implementation": getattr(model.config, "_experts_implementation", None),
                "loop_num_passes_loaded": texts[0].config.loop_num_passes,
                "sampling": {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": gen.top_k,
                             "max_new_tokens": MAX_NEW_TOKENS, "stop_id": STOP_ID}})
    return Clicker(model, processor, texts[0]), env


def hub_commit(repo: str) -> str | None:
    """The commit of a hub model as the local cache holds it; None for a local directory."""
    from huggingface_hub import try_to_load_from_cache

    if Path(repo).exists():
        return None
    cached = try_to_load_from_cache(repo, "config.json")
    return Path(cached).parent.name if isinstance(cached, str) else None


# A policy plays one item: (clicker, screenshot, item, passes, seed) -> {"point": click in screen pixels or None,
# "calls": [one `Clicker.look` record per call]}. Seeds `seed`, `seed + 1`, ... are its calls' seeds.
Policy = Callable[[Clicker, Image.Image, dict, int, int], dict]


def one_look(view_of: Callable[[tuple[int, int]], View]) -> Policy:
    def play(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int) -> dict:
        call = clicker.look(image, view_of(image.size), item["instruction"], passes, seed)
        return {"point": call["point"], "calls": [call]}
    return play


def oracle_zoom(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int) -> dict:
    calls = []
    for n, (path, _) in enumerate(game.teacher(image.size, item["bbox"])):
        call = clicker.look(image, game_view(image.size, path), item["instruction"], passes, seed + n)
        calls.append({"path": list(path), **call})
    return {"point": calls[-1]["point"], "calls": calls}


POLICIES: dict[str, Policy] = {"single": one_look(game_view), "full": one_look(full_view), "oracle-zoom": oracle_zoom}
DIAGNOSTICS = {"oracle-zoom"}  # policies that read the true box


def load_items() -> list[dict]:
    """The benchmark's items in a seeded shuffle, at the pinned commit."""
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(SSP, repo_type="dataset", revision=SSP_REVISION, allow_patterns="annotations/*"))
    items = [item for name in sorted(folder.glob("annotations/*.json")) for item in json.loads(name.read_text())]
    assert len(items) == len({item["id"] for item in items}) == 1581, len(items)
    random.Random(SHUFFLE_SEED).shuffle(items)
    return items


def select(items: list[dict], ids_file: str | None, limit: int | None) -> list[dict]:
    if ids_file:
        by_id = {item["id"]: item for item in items}
        ids = json.loads(Path(ids_file).read_text())
        missing = [i for i in ids if i not in by_id]
        assert not missing and len(set(ids)) == len(ids), f"{ids_file}: {len(missing)} unknown or repeated ids"
        items = [by_id[i] for i in ids]
    return items[:limit] if limit else items


def open_screenshot(item: dict) -> Image.Image:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(SSP, f"images/{item['img_filename']}", repo_type="dataset", revision=SSP_REVISION)
    image = Image.open(path).convert("RGB")
    assert list(image.size) == list(item["img_size"]), (item["id"], image.size, item["img_size"])
    return image


def item_seed(seed: int, item_id: str) -> int:
    """The seed of an item's first call: the same for an item and a seed whatever the subset or the order."""
    return zlib.crc32(f"{seed}:{item_id}".encode())


def read_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines, rows = path.read_text().splitlines(), {}
    for n, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if n < len(lines) - 1:
                raise
            print(f"{path}: dropping a partial last row, left by a run that stopped while writing it", flush=True)
            path.write_text("".join(f"{kept}\n" for kept in lines[:-1]))
            break
        rows[row["id"]] = row
    return rows


def shard_suffix(shard: tuple[int, int]) -> str:
    return "" if shard == (0, 1) else f"-shard{shard[0]}of{shard[1]}"


def seed_rows(out: Path, seed: int) -> dict[str, dict]:
    """The rows of one seed, from its own file and from its shards' files."""
    rows = {}
    for path in [out / f"rows-s{seed}.jsonl", *sorted(out.glob(f"rows-s{seed}-shard*.jsonl"))]:
        rows.update(read_rows(path))
    return rows


def run_seed(clicker: Clicker, play: Policy, items: list[dict], passes: int, seed: int, out: Path,
             shard: tuple[int, int] = (0, 1), open_image: Callable[[dict], Image.Image] = open_screenshot,
             stop_at: float = math.inf) -> bool:
    """Plays the items of `shard` (K/N: every Nth item from the Kth) that no row of the seed holds yet and appends
    one row per item to the shard's file, until the clock passes `stop_at`. True when every item is done."""
    items, done = items[shard[0]::shard[1]], seed_rows(out, seed)
    todo = [item for item in items if item["id"] not in done]
    rows_path = out / f"rows-s{seed}{shard_suffix(shard)}.jsonl"
    print(f"seed {seed}: {len(items) - len(todo)} of {len(items)} items done before, {len(todo)} to play", flush=True)
    hits, started = 0, time.time()
    with rows_path.open("a") as handle, ThreadPoolExecutor(1) as reader:
        upcoming = reader.submit(open_image, todo[0]) if todo else None
        for n, item in enumerate(todo, 1):
            if time.time() > stop_at:
                print(f"seed {seed}: stopped at the time limit with {len(todo) - n + 1} items left", flush=True)
                return False
            t0 = time.time()
            image = upcoming.result()
            if n < len(todo):  # the next screenshot decodes while the model plays this one
                upcoming = reader.submit(open_image, todo[n])
            played = play(clicker, image, item, passes, item_seed(seed, item["id"]))
            calls = [{**call, "hit": hit(call["point"], item["bbox"])} for call in played["calls"]]
            row = {"id": item["id"], "seed": seed, "ui_type": item["ui_type"], "group": item["group"],
                   "application": item["application"], "size": list(image.size), "bbox": item["bbox"],
                   "point": played["point"], "hit": hit(played["point"], item["bbox"]), "calls": calls,
                   "image_tokens": sum(c["image_tokens"] for c in calls),
                   "seconds": round(sum(c["seconds"] for c in calls), 3), "wall_seconds": round(time.time() - t0, 3)}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            hits += row["hit"]
            if n % 10 == 0 or n == len(todo):
                print(f"seed {seed}: {n}/{len(todo)} played, {100 * hits / n:.1f}% hit, "
                      f"{(time.time() - started) / n:.2f} s per item", flush=True)
    return True


def accuracy(rows: list[dict]) -> dict:
    hits = sum(row["hit"] for row in rows)
    return {"n": len(rows), "hits": hits, "acc": round(100 * hits / len(rows), 2) if rows else None}


def breakdown(rows: list[dict]) -> dict:
    out = {"overall": accuracy(rows)}
    for key in ("ui_type", "group"):
        values = sorted({row[key] for row in rows})
        out[key] = {value: accuracy([row for row in rows if row[key] == value]) for value in values}
    return out


def spread(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 2), "std": round(statistics.stdev(values), 2) if len(values) > 1
            else None, "min": min(values), "max": max(values), "seeds": len(values)}


def summarize(rows_by_seed: dict[int, list[dict]], n_items: int) -> dict:
    """Accuracy per seed, and over the seeds that hold every item its mean, standard deviation and range."""
    per_seed = {seed: breakdown(rows) for seed, rows in rows_by_seed.items()}
    complete = [seed for seed, rows in rows_by_seed.items() if rows and len(rows) == n_items]
    over = None
    if complete:
        first = per_seed[complete[0]]
        over = {"overall": spread([per_seed[s]["overall"]["acc"] for s in complete])}
        for key in ("ui_type", "group"):
            over[key] = {value: spread([per_seed[s][key][value]["acc"] for s in complete]) for value in first[key]}
    rows = [row for seed in complete for row in rows_by_seed[seed]]
    calls = [call for row in rows for call in row["calls"]]
    cost = None if not rows else {
        "image_tokens_per_item": round(statistics.mean(r["image_tokens"] for r in rows), 1),
        "seconds_per_item": round(statistics.mean(r["seconds"] for r in rows), 3),
        "wall_seconds_per_item": round(statistics.mean(r["wall_seconds"] for r in rows), 3),
        "calls_per_item": round(len(calls) / len(rows), 3),
        "unparsed_calls": sum(call["point"] is None for call in calls),
        "unstopped_calls": sum(not call["stopped"] for call in calls)}
    return {"items": n_items, "complete_seeds": complete, "per_seed": per_seed, "over_seeds": over, "cost": cost}


def report(out: Path, items: list[dict], seeds: int) -> dict:
    config = json.loads((out / "config.json").read_text())
    ids = {item["id"] for item in items}
    rows_by_seed = {s: [row for row in seed_rows(out, s).values() if row["id"] in ids] for s in range(seeds)}
    envs = {path.stem: json.loads(path.read_text()) for path in sorted(out.glob("env-s*.json"))}
    results = {**({"label": DIAGNOSTIC} if config["policy"] in DIAGNOSTICS else {}), "config": config,
               **summarize(rows_by_seed, len(items)), "env": envs}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print_results(results)
    return results


def print_results(results: dict) -> None:
    config, per_seed, over = results["config"], results["per_seed"], results["over_seeds"]
    print(f"\n{results.get('label', 'result')}\n{config['policy']} at {config['passes']} passes, {config['model']}"
          f"{' + ' + config['adapter'] if config['adapter'] else ''}, {results['items']} items, "
          f"complete seeds {results['complete_seeds']}")
    lines = [("overall", lambda b: b["overall"], over and over["overall"])]
    for key in ("ui_type", "group"):
        for value in (over[key] if over else {}):
            lines.append((value, lambda b, k=key, v=value: b[k].get(v, {"acc": None}), over[key][value]))
    for name, get, spread_ in lines:
        accs = " ".join(f"{get(b)['acc']!s:>6}" for b in per_seed.values())
        tail = "" if not spread_ else (f"| mean {spread_['mean']:.1f} sd {spread_['std']} "
                                       f"range {spread_['min']}-{spread_['max']}")
        print(f"{name:>12} {accs} {tail}")
    print(f"cost: {results['cost']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", help="hub id or local path")
    parser.add_argument("--processor", help="hub id or local path of the processor (default: --model)")
    parser.add_argument("--adapter", help="a PEFT LoRA adapter directory, merged into the model")
    parser.add_argument("--policy", choices=sorted(POLICIES))
    parser.add_argument("--passes", type=int, default=3, help="passes through the looped layers in every call")
    parser.add_argument("--seeds", type=int, default=3, help="seeds 0 to N-1")
    parser.add_argument("--only-seed", type=int, help="play this seed alone (one container per seed)")
    parser.add_argument("--shard", default="0/1", help="K/N: play every Nth item from the Kth, with --only-seed")
    parser.add_argument("--attn", choices=ATTENTION, default="eager")
    parser.add_argument("--max-minutes", type=float, default=math.inf, help="stop after this long, to resume later")
    parser.add_argument("--out", help="a directory outside the repository")
    parser.add_argument("--limit", type=int, help="the first N items of the seeded shuffle, or of --ids")
    parser.add_argument("--ids", help="a JSON list of item ids")
    parser.add_argument("--report", action="store_true", help="rebuild results.json from the rows, with no GPU")
    parser.add_argument("--write-ids", help="write the ids of the selected items to this file, and stop")
    args = parser.parse_args()
    out = Path(args.write_ids or args.out or REPO).expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise SystemExit(f"{out} is inside the repository, or no --out was given; results stay outside it")
    items = select(load_items(), args.ids, args.limit)
    if args.write_ids:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([item["id"] for item in items], indent=0))
        print(f"wrote {len(items)} ids to {out}")
        return
    if args.report:
        report(out, items, args.seeds)
        return
    if not (args.model and args.policy):
        raise SystemExit("--model and --policy are needed to play")
    config = {"model": args.model, "processor": args.processor or args.model, "adapter": args.adapter,
              "policy": args.policy, "passes": args.passes, "attn": args.attn, "prompt": PROMPT, "prefill": PREFILL,
              "dataset": SSP, "dataset_revision": SSP_REVISION}
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != config:
        raise SystemExit(f"{out} holds rows of another run: {saved.read_text()}")
    saved.write_text(json.dumps(config, indent=1))
    if args.policy in DIAGNOSTICS:
        print(f"{args.policy}: {DIAGNOSTIC}", flush=True)
    seeds = range(args.seeds) if args.only_seed is None else [args.only_seed]
    shard = tuple(int(n) for n in args.shard.split("/"))
    assert all(0 <= s < args.seeds for s in seeds), (args.only_seed, args.seeds)
    assert 0 <= shard[0] < shard[1] and (shard == (0, 1) or args.only_seed is not None), args.shard
    stop_at = time.time() + 60 * args.max_minutes
    clicker, env = load_clicker(args.model, config["processor"], args.adapter, args.attn)
    env.update(passes_asserted=args.passes, layer_calls_per_forward=clicker.set_passes(args.passes))
    for seed in seeds:
        (out / f"env-s{seed}{shard_suffix(shard)}.json").write_text(json.dumps(env, indent=1))
        run_seed(clicker, POLICIES[args.policy], items, args.passes, seed, out, shard, stop_at=stop_at)
    report(out, items, args.seeds)


if __name__ == "__main__":
    main()

"""One command that scores a model on ScreenSpot-Pro (`likaixin/ScreenSpot-Pro`, 1,581 items), or on the targets of an
episodes file of our training set (`--data <episodes_dev.jsonl>`): a click is right when it lands inside the target's
box. Each call is one forced answer with no written reasoning, the recipe of
`competition/jobs/varloop_passes_base.py`: one screenshot per call, eager attention, the prefill
`<|message_model|><|content_text|>`, sampling at temperature 1.0 from a seed per item and call, and
`loop_num_passes` set on the looped text model and checked against the layer calls of every answer.

A policy picks the views of the screenshot the model sees, one call each, and the click. `POLICIES` holds them by
name; a new one is a function with the signature of `oracle_zoom` and an entry there.
- `single`: the whole screenshot shown at `game.render_size` (about 960 image tokens), the in-loop model's baseline.
- `full`: the whole screenshot at full size, its longer side at most 4,096 pixels: the base model's best single look.
- `oracle-zoom`: a DIAGNOSTIC that reads the true box, never a result. Each view `game.teacher` plays from the box is
  its own call. The last view gives a diagnostic click, not an upper bound.
- `click-zoom`: a training-free rival of `zoom`: the model's own click on a view picks the window to zoom into
  (`--depth` times, every call at `--looks` passes), and the click on the last view is scored.
- `zoom`: the crop game played by the model, one call per pass. Each call shows the current view at as many passes as
  the looks at it so far, and its first generated token is the move (`competition/zoom/moves.py`): a digit zooms, a
  capital A-I steps sideways, `=` looks again, anything else is a click, read as the other policies read theirs. The
  game's limits forbid tokens at the first position (`zoom_limits`); `--looks 1|2|3` clicks after exactly that many
  looks at a view, and `--moves greedy` takes the likeliest allowed move. `--passes` does not apply to it.
- `think`: the view of `full` with written reasoning, the one exception to the recipe above: the chat template at its
  default effort (0.9, `high`) and the prefill `<|message_model|>` only, so that the model opens its thinking block,
  up to `--max-new-tokens` tokens. The click is the last `(x, y)` or `[x, y]` after the block ends; a reply with none,
  one cut at the cap among them, is a miss and counts as `no_answer`.

On the unmodified Halo 1.3.0 image, on one GPU; it installs nothing and needs no token. From the root of the checkout:

    python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --policy single \\
        --passes 3 --seeds 3 --out /scratch/ssp-eval/single-p3

`--data <file>` scores each target of a training-set episodes file once (`competition/data/build_trainset.py`): its
canvas is rebuilt from the recipe of its game from the whole canvas, with tiles from GroundCUA (`--tile-cache`), and
the results break down by `icon_like` and `application` in place of `ui_type` and `group`.

`--adapter <dir or Hub repository>` merges a PEFT LoRA adapter into the model first, and `--model` may itself name
an adapter, which then stands for its base model with that adapter. Without `--policy`, a model with an adapter
plays `zoom` and a model without one plays the strongest method we found that needs no training, `click-zoom` with
two zooms and two looks, both with the likeliest token at every step, so that one command scores the base model and
a post-trained one and its seeds give one result. The play is then fixed: `--moves`, `--click`, `--looks` and
`--depth` apply only with `--policy`.

    python competition/eval/screenspot_pro.py --model <Hub ID> --out-root /scratch/ssp-eval

With `--out-root`, each model gets a directory named for the last component of its ID under that root.
Use `--out` to choose an exact directory instead, e.g. when running multiple policies on one model.

`--limit N` takes the first N items of a seeded
shuffle (of the benchmark, or within each application of an episodes file with the applications taken in turn), and
`--ids <file>` the items a JSON list of ids names (`--write-ids <file>` writes the ids `--limit` takes, and stops).
Rows go to `<out>/rows-s<seed>.jsonl`, one per item, and a rerun skips the items there; `--shard K/N` plays every Nth
item (of each seed, or of `--only-seed S`), so that several processes can share the items. `<out>/results.json`
holds the accuracy per seed, and its mean and spread over the seeds that finished, overall and by the two fields, with
image tokens and seconds per item. `--report` rebuilds it from the rows, with no GPU."""

import argparse
import collections
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import random
import re
import resource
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
import moves  # noqa: E402

SSP = "likaixin/ScreenSpot-Pro"
SSP_REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"  # the benchmark's commit this eval reads
SHUFFLE_SEED = 0  # the order `--limit` takes its first items from
STOP_ID = 200006  # <|content_model_end_sampling|>
MAX_SIDE = 4096  # the longest image side the model card allows
MAX_NEW_TOKENS = 24
PROMPT = ("Task: {instruction}\n\nThe image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to "
          "click, as (x, y).")
PREFILL = "<|message_model|><|content_text|>"  # opens the answer, so the model writes no reasoning
THINK_PREFILL = "<|message_model|>"  # opens the reply only: the model writes its thinking block, then its answer
THINK_MAX_NEW_TOKENS = 2048
ANSWER_POINT = re.compile(r"[(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[)\]]")  # (x, y) or [x, y]
# The recipe is eager. The second, Halo's patches and kernel for the prefill (decoding stays eager), changed 24 of
# 50 replies against eager on the same seeds and was no faster at about 1,000 tokens: for experiments only.
ATTENTION = ("eager", "inkling2_relative_flex")
REPO = Path(__file__).resolve().parents[2]
DIAGNOSTIC = "DIAGNOSTIC: reads the true box to choose teacher views, never a result"
ROW_FIELDS = ("ui_type", "group", "icon_like", "application")  # what a row keeps of its item, to break results down
AHEAD = 2  # screenshots loaded (or canvases built) ahead of the model, in threads
MAX_LOOKS = 3  # looks at one view in a game of `zoom`
ZOOMS, SIDES = frozenset("123456789"), frozenset(moves.SIDES)  # the first tokens of zoom:n and side:n
MOVES = ZOOMS | SIDES | {moves.AGAIN}  # every first token that is not a click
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


@dataclass(frozen=True)
class FirstToken:
    """Limits on the first generated token: never one of `forbidden`, only one of `allowed` unless that is None,
    the likeliest such token if `greedy` or else one drawn at temperature 1, and the answer ends after it when it is
    one of `stop_after`. The token is chosen under these limits whether the rest of the answer is sampled or not."""

    forbidden: frozenset = frozenset()
    allowed: frozenset | None = None
    greedy: bool = False
    stop_after: frozenset = frozenset()


def first_token_hooks(first: FirstToken, start: int, token_id: Callable[[str], int]) -> tuple:
    """A logits processor and a stopping criterion for `generate` that hold the token at position `start` to
    `first`. `token_id` maps a token's text to its id."""
    import torch
    from transformers import LogitsProcessor, StoppingCriteria

    forbidden = [token_id(t) for t in sorted(first.forbidden)]
    allowed = None if first.allowed is None else [token_id(t) for t in sorted(first.allowed)]
    stop_after = {token_id(t) for t in first.stop_after}

    class Limit(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if input_ids.shape[1] != start:
                return scores
            banned = torch.zeros_like(scores, dtype=torch.bool)
            if allowed is not None:
                banned[:] = True
                banned[:, allowed] = False
            banned[:, forbidden] = True
            scores = scores.masked_fill(banned, -math.inf)
            chosen = (scores.argmax(-1, keepdim=True) if first.greedy
                      else torch.multinomial(torch.softmax(scores.float(), -1), 1))
            return torch.full_like(scores, -math.inf).scatter(-1, chosen, 0.0)

    stop_ids = torch.tensor(sorted(stop_after), dtype=torch.long)

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            moved = torch.isin(input_ids[:, -1], stop_ids.to(input_ids.device))
            return moved & (input_ids.shape[1] == start + 1)  # per row: its first token was a move

    return Limit(), Stop()


def parse_point(text: str):
    numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)][:2]
    return tuple(numbers) if len(numbers) == 2 else None


def think_answer(reply: str) -> tuple[str | None, tuple | None]:
    """The answer of a reply with reasoning, as `tokenizer.decode` writes it with its special tokens: the text after
    the thinking block ends (its first `<|content_text|>`), and the last `(x, y)` or `[x, y]` in it. (None, None) when
    the reply never gets past its thinking, as when it is cut at the cap."""
    if "<|content_text|>" not in reply:
        return None, None
    text = re.sub(r"<\|[a-z_]+\|>", " ", reply.split("<|content_text|>", 1)[1]).strip()
    found = ANSWER_POINT.findall(text)
    return text, (tuple(float(v) for v in found[-1]) if found else None)


def hit(point, box) -> bool:
    return point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


class Clicker:
    """The model behind one forced answer per call. `answer` is in the shown image's pixels, `look` in the screen's."""

    def __init__(self, model, processor, text_model, sample: bool = True):
        self.model, self.processor, self.text_model, self.sample = model, processor, text_model, sample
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

    def token_id(self, text: str) -> int:
        ids = self.processor.tokenizer.encode(text, add_special_tokens=False)
        assert len(ids) == 1, f"{text!r} is {len(ids)} tokens"
        return ids[0]

    def answer(self, image: Image.Image, instruction: str, passes: int, seed: int,
               first: FirstToken | None = None) -> dict:
        return self.answers(image, instruction, passes, seed, first)[0]

    def answers(self, image: Image.Image, instruction: str, passes: int, seed: int, first: FirstToken | None = None,
                n: int = 1, sample: bool | None = None, think: bool = False,
                max_new_tokens: int = MAX_NEW_TOKENS) -> list[dict]:
        """`n` answers to one prompt, drawn in one batch of `n` identical rows; `sample` overrides the clicker's own
        choice of sampling or argmax for this call. With `think` the model writes its reasoning first (policy
        `think`), up to `max_new_tokens` tokens in all."""
        import torch

        text = PROMPT.format(instruction=instruction, w=image.width, h=image.height)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        if think:  # the template's default effort
            prompt = self.processor.apply_chat_template(messages, tokenize=False) + THINK_PREFILL
        else:
            prompt = self.processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none") + PREFILL
        enc = self.processor(images=[image] * n, text=[prompt] * n, return_tensors="pt")
        tokens = int((enc["input_ids"][0] == self.processor.image_token_id).sum())
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(self.model.dtype)
        per_forward = self.set_passes(passes)
        self.layer_calls.update(all=0, first=0)
        hooks = {}
        if first is not None:
            limit, stop = first_token_hooks(first, enc["input_ids"].shape[1], self.token_id)
            hooks = {"logits_processor": [limit], "stopping_criteria": [stop]}
        torch.manual_seed(seed)
        started = time.time()
        sample = self.sample if sample is None else sample
        with torch.no_grad():
            drawn = {"do_sample": True, "temperature": 1.0, "top_p": 1.0} if sample else {"do_sample": False}
            out = self.model.generate(**enc, **drawn, max_new_tokens=max_new_tokens, eos_token_id=STOP_ID,
                                      pad_token_id=self.processor.tokenizer.pad_token_id, **hooks)
        seconds = time.time() - started
        calls = self.layer_calls
        assert calls["first"] and calls["all"] == per_forward * calls["first"], (passes, calls)
        tok, replies = self.processor.tokenizer, []
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            moved = first is not None and tok.decode(row[:1]) in first.stop_after
            ids = row[:1] if moved else row[:row.index(STOP_ID) + 1] if STOP_ID in row else row
            reply = tok.decode(ids, skip_special_tokens=False)
            if think:
                answer, point = think_answer(reply)
                extra = {"no_answer": point is None, "reply_tail": reply[-200:],
                         "effort": re.search(r"Thinking effort level: ([0-9.]+)", prompt)[1]}
            else:
                answer = reply.split("<|end_message|>")[0].strip()
                point, extra = parse_point(answer), {}
            replies.append({"text": (answer or "")[:80], "first": tok.decode(ids[:1]), "point": point,
                            "image_tokens": tokens, "new_tokens": len(ids), "stopped": STOP_ID in ids or moved,
                            "seconds": round(seconds, 3), **extra})
        return replies

    def look(self, image: Image.Image, view: View, instruction: str, passes: int, seed: int,
             first: FirstToken | None = None, **options) -> dict:
        return self.looks(image, view, instruction, passes, seed, first, **options)[0]

    def looks(self, image: Image.Image, view: View, instruction: str, passes: int, seed: int,
              first: FirstToken | None = None, n: int = 1, sample: bool | None = None, **options) -> list[dict]:
        """`answers` on `view` of `image`, each point mapped back to the screen's pixels; `options` go to `answers`."""
        out = []
        for reply in self.answers(view.render(image), instruction, passes, seed, first, n, sample, **options):
            point = None if reply["point"] is None else view.to_screen(reply["point"])
            out.append({**reply, "shown_point": reply["point"], "point": point,
                        "view": [round(v, 2) for v in view.box], "shown": list(view.shown)})
        return out


def load_clicker(model_id: str, processor_id: str, adapter: str | None, attn: str,
                 sample: bool = True) -> tuple[Clicker, dict]:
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
        from peft.utils import get_peft_model_state_dict, load_peft_weights

        model = PeftModel.from_pretrained(model, adapter)
        saved, live = load_peft_weights(adapter, device="cpu"), get_peft_model_state_dict(model)
        if set(saved) != set(live) or not all(torch.equal(saved[k].to(live[k]), live[k]) for k in saved):
            raise SystemExit(f"{adapter}: the model holds {len(live)} adapter tensors, the file {len(saved)}, and they "
                             f"differ: {sorted(set(saved) ^ set(live))[:4]}")
        nonzero = sum(bool(v.abs().sum()) for k, v in saved.items() if "lora_B" in k)
        model = model.merge_and_unload().eval()
        weights = sorted(Path(adapter).glob("adapter_model.*"))
        env["adapter_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in weights}
        env["adapter_tensors"] = {"loaded": len(saved), "nonzero_lora_B": nonzero}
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
                "sampling": {"do_sample": sample, "temperature": 1.0, "top_p": 1.0, "top_k": gen.top_k,
                             "max_new_tokens": MAX_NEW_TOKENS, "stop_id": STOP_ID}})
    return Clicker(model, processor, texts[0], sample), env


def hub_commit(repo: str) -> str | None:
    """The commit of a hub model as the local cache holds it; None for a local directory."""
    from huggingface_hub import try_to_load_from_cache

    if Path(repo).exists():
        return None
    cached = try_to_load_from_cache(repo, "config.json")
    return Path(cached).parent.name if isinstance(cached, str) else None


# A policy plays one item. It takes the clicker, the screenshot, the item, the passes and the seed, and returns a
# dict with `point` (the click in screen pixels, or None) and `calls` (one record per call to the model). A record
# holds at least `point` (screen pixels or None),
# `image_tokens`, `seconds` and `stopped`, as `Clicker.look` writes them, and anything else it keeps. Seeds `seed`,
# `seed + 1`, ... are its calls' seeds. A policy whose one call looks at several views, one per pass, renders them
# with `game_view(size, path).render(image)` and drives `clicker.model` itself.
Policy = Callable[[Clicker, Image.Image, dict, int, int], dict]


def one_look(view_of: Callable[[tuple[int, int]], View]) -> Policy:
    def play(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int) -> dict:
        call = clicker.look(image, view_of(image.size), item["instruction"], passes, seed)
        return {"point": call["point"], "calls": [call]}
    return play


def oracle_zoom(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int) -> dict:
    (w, h), (x0, y0, x1, y1) = image.size, item["bbox"]
    shown = (max(x0, 0), max(y0, 0), min(x1, w), min(y1, h))  # a few benchmark boxes run past the screen's edge
    calls = []
    for n, (path, _) in enumerate(game.teacher(image.size, shown)):
        call = clicker.look(image, game_view(image.size, path), item["instruction"], passes, seed + n)
        calls.append({"path": list(path), **call})
    return {"point": calls[-1]["point"], "calls": calls}


def zoom_limits(size, path: tuple, looks: int, step: int, left: int | None, fixed: int | None) -> FirstToken:
    """The first tokens the game allows at pass `step` (from 1) on the view at `path`, after `looks` looks at it
    (this one included); `left` is the window a sideways step just left. The last pass clicks. No zoom below
    `game.max_depth`, no sideways step at the whole screen, to the current window or back to `left`, at most
    `MAX_LOOKS` looks at a view. With `fixed` looks, a view is clicked on at exactly its `fixed`-th look: before it
    only a move is allowed, at it no further look, and no new view when too few passes are left for its looks."""
    if step == game.MAX_PASSES:
        return FirstToken(forbidden=MOVES, stop_after=MOVES)
    forbidden = set()
    if len(path) >= game.max_depth(size):
        forbidden |= ZOOMS
    forbidden |= SIDES if not path else {moves.SIDES[n - 1] for n in (path[-1], left) if n}
    if looks >= MAX_LOOKS:
        forbidden.add(moves.AGAIN)
    allowed = None
    if fixed is not None:
        if step + fixed > game.MAX_PASSES:
            forbidden |= ZOOMS | SIDES
        if looks < fixed:
            allowed = MOVES
        else:
            forbidden.add(moves.AGAIN)
    assert allowed is None or allowed - forbidden, (size, path, looks, step, left, fixed)
    return FirstToken(forbidden=frozenset(forbidden), allowed=allowed, stop_after=MOVES)


def first_move(token: str) -> str:
    """The move a first generated token decides: `zoom:n`, `side:n`, `again`, or else a click."""
    try:
        return moves.move_of(token)[0]
    except ValueError:
        return "click"


def zoom(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int, looks: str = "model",
         moves_by: str = "sample") -> dict:
    """The crop game played by the model, one call per pass (see the module's docstring); `passes` is not used."""
    size, box = image.size, item["bbox"]
    fixed = None if looks == "model" else int(looks)
    path, seen, left, calls = (), 1, None, []
    for step in range(1, game.MAX_PASSES + 1):
        limits = zoom_limits(size, path, seen, step, left, fixed)
        if moves_by == "greedy":
            limits = dataclasses.replace(limits, greedy=True)
        call = clicker.look(image, game_view(size, path), item["instruction"], seen, seed + step - 1, limits)
        move = first_move(call["first"])
        calls.append({"step": step, "path": list(path), "looks": seen, "move": move,
                      "in_view": game.holds(game.window(size, path), box), **call})
        kind, _, n = move.partition(":")
        if kind == "click":
            break
        if kind == "zoom":
            path, seen, left = (*path, int(n)), 1, None
        elif kind == "side":
            path, seen, left = (*path[:-1], int(n)), 1, path[-1]
        else:
            seen += 1
    assert calls[-1]["move"] == "click", "the last pass of a game clicks"
    return {"point": calls[-1]["point"], "calls": calls, "moves": [c["move"] for c in calls],
            "passes": len(calls), "loop_passes": sum(c["looks"] for c in calls), "lost": not calls[-1]["in_view"]}


def nearest_window(size, path: tuple, point) -> int:
    """The window of the nine of the view at `path` whose centre is nearest `point` (screen pixels); ties go to the
    lowest index."""
    def distance(n: int) -> float:
        x0, y0, x1, y1 = game.window(size, (*path, n))
        return math.hypot((x0 + x1) / 2 - point[0], (y0 + y1) / 2 - point[1])

    return min(range(1, 10), key=lambda n: (distance(n), n))


def click_zoom(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int, looks: str = "1",
               depth: int = 1, forbid_moves: bool = False) -> dict:
    """A training-free rival of `zoom`: on each view the model clicks at `looks` passes, and the game zooms into the
    window whose centre is nearest that click, `depth` times (fewer below `game.max_depth`), then scores the click on
    the last view. An answer with no point ends the game there. With `forbid_moves` no call may start with a move
    token, for a model trained to write moves. `passes` is not used."""
    size, box, looks = image.size, item["bbox"], int(looks)
    if (depth + 1) * looks > game.MAX_PASSES:
        raise SystemExit(f"click-zoom: {depth} zooms and a click at {looks} passes each pass {game.MAX_PASSES}")
    clicks_only = FirstToken(forbidden=MOVES, greedy=not clicker.sample) if forbid_moves else None
    path, calls = (), []
    while True:
        call = clicker.look(image, game_view(size, path), item["instruction"], looks, seed + len(calls), clicks_only)
        last = len(calls) == depth or len(path) == game.max_depth(size) or call["point"] is None
        move = "click" if last else f"zoom:{nearest_window(size, path, call['point'])}"
        calls.append({"step": len(calls) + 1, "path": list(path), "looks": looks, "move": move,
                      "in_view": game.holds(game.window(size, path), box), **call})
        if last:
            break
        path = (*path, int(move.partition(":")[2]))
    return {"point": calls[-1]["point"], "calls": calls, "moves": [c["move"] for c in calls],
            "passes": looks * len(calls), "loop_passes": looks * len(calls), "lost": not calls[-1]["in_view"]}


def think(clicker: Clicker, image: Image.Image, item: dict, passes: int, seed: int,
          max_new_tokens: int = THINK_MAX_NEW_TOKENS) -> dict:
    """One call on the view of `full` with written reasoning (see the module's docstring)."""
    call = clicker.look(image, full_view(image.size), item["instruction"], passes, seed, think=True,
                        max_new_tokens=max_new_tokens)
    return {"point": call["point"], "calls": [call]}


POLICIES: dict[str, Policy] = {"single": one_look(game_view), "full": one_look(full_view), "oracle-zoom": oracle_zoom,
                               "zoom": zoom, "click-zoom": click_zoom, "think": think}
DIAGNOSTICS = {"oracle-zoom"}  # policies that read the true box
OPTIONS = {"zoom": ("looks", "moves_by"), "click-zoom": ("looks", "depth", "forbid_moves"),
           "think": ("max_new_tokens",)}  # keywords from the CLI


@dataclass(frozen=True)
class Source:
    """The items to score in a fixed order, the screenshot of an item, and the two fields the results break down by."""

    name: str
    revision: str
    items: list[dict]
    open_image: Callable[[dict], Image.Image]
    keys: tuple[str, str]


def load_source(data: str, tile_cache: str | None = None) -> Source:
    if data == "screenspot-pro":
        return Source(SSP, SSP_REVISION, load_items(), open_screenshot, ("ui_type", "group"))
    return load_episodes(data, tile_cache)


def trainset_builder():
    """`competition/data/build_trainset.py`, which rebuilds a training-set canvas from its recipe."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    import build_trainset

    return build_trainset


def load_episodes(path: str, tile_cache: str | None) -> Source:
    """Each target of a training-set episodes file once, from its game that starts on the whole canvas, in a seeded
    shuffle within each application, the applications taken in turn so that the first N spread over them."""
    build_trainset = trainset_builder()
    text = Path(path).read_text()
    by_app = collections.defaultdict(list)
    for line in text.splitlines():
        if line.strip() and (one := json.loads(line))["start"] == "whole":
            by_app[one["app"]].append({
                "id": one["id"].removesuffix("-whole"), "instruction": one["instruction"],
                "bbox": one["target"]["box"], "img_size": one["canvas"]["size"],
                "icon_like": one["target"]["icon_like"], "application": one["app"], "canvas": one["canvas"]})
    for app, targets in by_app.items():
        random.Random(f"{SHUFFLE_SEED}:{app}").shuffle(targets)
    items = [t for turn in itertools.zip_longest(*(by_app[app] for app in sorted(by_app))) for t in turn if t]
    assert items and len({t["id"] for t in items}) == len(items), f"{path}: no targets, or one target twice"

    def open_canvas(item: dict) -> Image.Image:
        image = build_trainset.compose(item["canvas"], tile_cache)
        assert list(image.size) == list(item["img_size"]), (item["id"], image.size, item["img_size"])
        return image

    digest = hashlib.sha256(text.encode()).hexdigest()
    return Source(str(path), digest, items, open_canvas, ("icon_like", "application"))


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
    with rows_path.open("a") as handle, ThreadPoolExecutor(AHEAD) as reader:
        upcoming = collections.deque(reader.submit(open_image, item) for item in todo[:AHEAD])
        for n, item in enumerate(todo, 1):
            if time.time() > stop_at:
                print(f"seed {seed}: stopped at the time limit with {len(todo) - n + 1} items left", flush=True)
                return False
            t0 = time.time()
            image = upcoming.popleft().result()
            if n + AHEAD <= len(todo):  # the next screenshots load while the model plays this one
                upcoming.append(reader.submit(open_image, todo[n + AHEAD - 1]))
            played = play(clicker, image, item, passes, item_seed(seed, item["id"]))
            calls = [{**call, "hit": hit(call["point"], item["bbox"])} for call in played["calls"]]
            row = {"id": item["id"], "seed": seed, **{key: item[key] for key in ROW_FIELDS if key in item},
                   "size": list(image.size), "bbox": item["bbox"],
                   "point": played["point"], "hit": hit(played["point"], item["bbox"]), "calls": calls,
                   **{key: value for key, value in played.items() if key not in ("point", "calls")},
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


def breakdown(rows: list[dict], keys: tuple[str, str]) -> dict:
    out = {"overall": accuracy(rows)}
    for key in keys:
        values = sorted({row[key] for row in rows})
        out[key] = {value: accuracy([row for row in rows if row[key] == value]) for value in values}
    return out


def spread(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 2), "std": round(statistics.stdev(values), 2) if len(values) > 1
            else None, "min": min(values), "max": max(values), "seeds": len(values)}


def summarize(rows_by_seed: dict[int, list[dict]], n_items: int, keys: tuple[str, str]) -> dict:
    """Accuracy per seed, and over the seeds that hold every item its mean, standard deviation and range."""
    per_seed = {seed: breakdown(rows, keys) for seed, rows in rows_by_seed.items()}
    complete = [seed for seed, rows in rows_by_seed.items() if rows and len(rows) == n_items]
    over = None
    if complete:
        first = per_seed[complete[0]]
        over = {"overall": spread([per_seed[s]["overall"]["acc"] for s in complete])}
        for key in keys:
            over[key] = {value: spread([per_seed[s][key][value]["acc"] for s in complete]) for value in first[key]}
    rows = [row for seed in complete for row in rows_by_seed[seed]]
    calls = [call for row in rows for call in row["calls"]]
    cost = None if not rows else {
        "image_tokens_per_item": round(statistics.mean(r["image_tokens"] for r in rows), 1),
        "seconds_per_item": round(statistics.mean(r["seconds"] for r in rows), 3),
        "wall_seconds_per_item": round(statistics.mean(r["wall_seconds"] for r in rows), 3),
        "calls_per_item": round(len(calls) / len(rows), 3),
        "unparsed_calls": sum(call["point"] is None and call.get("move", "click") == "click" for call in calls),
        "unstopped_calls": sum(not call["stopped"] for call in calls)}
    if any("no_answer" in call for call in calls):  # a policy with written reasoning: its length and its misses
        cost["new_tokens_per_item"] = round(statistics.mean(sum(c["new_tokens"] for c in r["calls"]) for r in rows), 1)
        cost["no_answer"] = sum(call.get("no_answer", False) for call in calls)
    games = [row for row in rows if "moves" in row]
    if games:  # a policy that plays the game: where its misses come from, and what it played
        cost["game"] = {
            "passes_per_item": round(statistics.mean(r["passes"] for r in games), 3),
            "loop_passes_per_item": round(statistics.mean(r["loop_passes"] for r in games), 3),
            "lost_target": sum(r["lost"] for r in games),
            "missed_click": sum(not r["hit"] and not r["lost"] for r in games),
            "moves": dict(collections.Counter(move.split(":")[0] for r in games for move in r["moves"])),
            "zooms_that_kept_the_target": zoom_keeps(games)}
    return {"items": n_items, "keys": list(keys), "complete_seeds": complete, "per_seed": per_seed,
            "over_seeds": over, "cost": cost}


def zoom_keeps(rows: list[dict]) -> dict:
    """Of the zooms played from a view that held the target, by the depth of that view: how many there were and the
    share whose window still held it."""
    played = collections.defaultdict(list)
    for row in rows:
        for before, after in itertools.pairwise(row["calls"]):
            if before["move"].startswith("zoom") and before["in_view"]:
                played[len(before["path"])].append(after["in_view"])
    return {depth: {"zooms": len(kept), "kept": round(sum(kept) / len(kept), 4)}
            for depth, kept in sorted(played.items())}


def report(out: Path, items: list[dict], seeds: int, keys: tuple[str, str]) -> dict:
    config = json.loads((out / "config.json").read_text())
    ids = {item["id"] for item in items}
    rows_by_seed = {s: [row for row in seed_rows(out, s).values() if row["id"] in ids] for s in range(seeds)}
    envs = {path.stem: json.loads(path.read_text()) for path in sorted(out.glob("env-s*.json"))}
    results = {**({"label": DIAGNOSTIC} if config["policy"] in DIAGNOSTICS else {}), "config": config,
               **summarize(rows_by_seed, len(items), keys), "env": envs}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print_results(results)
    return results


def print_results(results: dict) -> None:
    config, per_seed, over = results["config"], results["per_seed"], results["over_seeds"]
    print(f"\n{results.get('label', 'result')}\n{config['policy']} {config.get('options') or ''} at "
          f"{config['passes']} passes, {config['model']}"
          f"{' + ' + config['adapter'] if config['adapter'] else ''}, {results['items']} items, "
          f"complete seeds {results['complete_seeds']}")
    lines = [("overall", lambda b: b["overall"], over and over["overall"])]
    for key in results["keys"]:
        for value in (over[key] if over else {}):
            name = value if isinstance(value, str) else f"{key}={value}"
            lines.append((name, lambda b, k=key, v=value: b[k].get(v, {"acc": None}), over[key][value]))
    for name, get, spread_ in lines:
        accs = " ".join(f"{get(b)['acc']!s:>6}" for b in per_seed.values())
        tail = "" if not spread_ else (f"| mean {spread_['mean']:.1f} sd {spread_['std']} "
                                       f"range {spread_['min']}-{spread_['max']}")
        print(f"{name!s:>16} {accs} {tail}")
    print(f"cost: {results['cost']}")


# What a model plays when no --policy is given, each with its likeliest tokens, so that a run has no seed to vary.
# One with an adapter plays the crop game: sampled at temperature 1 it scored 50.7% on ScreenSpot-Pro against 60.9%.
# One without plays the strongest method we found that needs no training: 52.8%, against 51.7% with sampled clicks.
POST_TRAINED = {"policy": "zoom", "looks": "model", "moves_by": "greedy", "click": "greedy"}
TRAINING_FREE = {"policy": "click-zoom", "depth": 2, "looks": "2", "click": "greedy"}


def default_play(has_adapter: bool) -> dict:
    """The policy and its options for a model, when the command line names no policy."""
    return dict(POST_TRAINED if has_adapter else TRAINING_FREE)


def resolve_model(model: str, adapter: str | None) -> tuple[str, str | None]:
    """The model to load and the folder of the adapter to merge into it, or None. `adapter`, and `model` itself, may
    be a folder or a Hub repository of a PEFT adapter; a `model` that is an adapter stands for its base model."""
    from huggingface_hub import snapshot_download

    def folder(name: str, patterns=None) -> Path:
        return Path(name) if Path(name).is_dir() else Path(snapshot_download(name, allow_patterns=patterns))

    if adapter:
        return model, str(folder(adapter))
    config = folder(model, ["adapter_config.json"]) / "adapter_config.json"
    if not config.exists():
        return model, None
    return json.loads(config.read_text())["base_model_name_or_path"], str(folder(model))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", help="hub id or local path, of a model or of a PEFT adapter of one")
    parser.add_argument("--processor", help="hub id or local path of the processor (default: --model)")
    parser.add_argument("--adapter", help="a PEFT LoRA adapter (a folder or a Hub repository), merged into the model")
    parser.add_argument("--policy", choices=sorted(POLICIES), help="default: zoom with an adapter, click-zoom without")
    parser.add_argument("--data", default="screenspot-pro", help="screenspot-pro, or a training-set episodes file")
    parser.add_argument("--tile-cache", help="the Hugging Face cache of the GroundCUA tiles, with --data <file>")
    parser.add_argument("--passes", type=int, default=3, help="passes through the looped layers in every call")
    parser.add_argument("--looks", choices=("model", "1", "2", "3"), default="model",
                        help="zoom: looks at a view before a click; click-zoom: passes of each of its calls")
    parser.add_argument("--depth", type=int, default=1, help="click-zoom: zooms before the click it scores")
    parser.add_argument("--forbid-moves", action="store_true", help="click-zoom: no call may start with a move token")
    parser.add_argument("--max-new-tokens", type=int, default=THINK_MAX_NEW_TOKENS,
                        help="think: the cap on the tokens of a reply, its reasoning and its answer")
    parser.add_argument("--moves", dest="moves_by", choices=("sample", "greedy"), default="sample",
                        help="zoom: how the first token, the move, is chosen")
    parser.add_argument("--click", choices=("sample", "greedy"), default="sample",
                        help="how the answer's tokens are decoded: drawn at temperature 1 (the recipe), or by argmax")
    parser.add_argument("--seeds", type=int, default=3, help="seeds 0 to N-1")
    parser.add_argument("--only-seed", type=int, help="play this seed alone (one container per seed)")
    parser.add_argument("--shard", default="0/1", help="K/N: play every Nth item from the Kth")
    parser.add_argument("--attn", choices=ATTENTION, default="eager")
    parser.add_argument("--max-minutes", type=float, default=math.inf, help="stop after this long, to resume later")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", help="a directory outside the repository")
    output.add_argument("--out-root", help="parent for one output directory per model")
    parser.add_argument("--limit", type=int, help="the first N items of the seeded shuffle, or of --ids")
    parser.add_argument("--ids", help="a JSON list of item ids")
    parser.add_argument("--report", action="store_true", help="rebuild results.json from the rows, with no GPU")
    parser.add_argument("--write-ids", help="write the ids of the selected items to this file, and stop")
    args = parser.parse_args()
    if args.out_root:
        if not args.model or args.write_ids:
            parser.error("--out-root requires --model and cannot be used with --write-ids")
        name = Path(args.adapter or args.model).name
        if not name or name == "..":
            parser.error("use --out for a model without a directory name")
        args.out = Path(args.out_root) / name
    out = Path(args.write_ids or args.out or REPO).expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise SystemExit(f"{out} is inside the repository, or no --out was given; results stay outside it")
    source = load_source(args.data, args.tile_cache)
    items = select(source.items, args.ids, args.limit)
    if args.write_ids:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([item["id"] for item in items], indent=0))
        print(f"wrote {len(items)} ids to {out}")
        return
    if args.report:
        report(out, items, args.seeds, source.keys)
        return
    if not args.model:
        raise SystemExit("--model is needed to play")
    args.model, args.adapter = resolve_model(args.model, args.adapter)
    if args.policy is None:
        for key, value in default_play(bool(args.adapter)).items():
            setattr(args, key, value)
        print(f"policy: {args.policy} (the model has {'an' if args.adapter else 'no'} adapter)", flush=True)
    options = {key: getattr(args, key) for key in OPTIONS.get(args.policy, ())}
    play = functools.partial(POLICIES[args.policy], **options)
    config = {"model": args.model, "processor": args.processor or args.model, "adapter": args.adapter,
              "policy": args.policy, "options": options,
              "passes": None if args.policy in ("zoom", "click-zoom") else args.passes,
              "attn": args.attn, "click": args.click, "prompt": PROMPT,
              "prefill": THINK_PREFILL if args.policy == "think" else PREFILL,
              "dataset": source.name, "dataset_revision": source.revision}
    out.mkdir(parents=True, exist_ok=True)
    if args.policy == "click-zoom" and args.forbid_moves:
        # Older masked runs sampled the first token even for a greedy click. Never resume into those rows.
        config["masked_first_token"] = args.click
    saved = out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != config:
        raise SystemExit(f"{out} holds rows of another run: {saved.read_text()}")
    saved.write_text(json.dumps(config, indent=1))
    if args.policy in DIAGNOSTICS:
        print(f"{args.policy}: {DIAGNOSTIC}", flush=True)
    seeds = range(args.seeds) if args.only_seed is None else [args.only_seed]
    shard = tuple(int(n) for n in args.shard.split("/"))
    assert all(0 <= s < args.seeds for s in seeds), (args.only_seed, args.seeds)
    assert 0 <= shard[0] < shard[1], args.shard
    stop_at = time.time() + 60 * args.max_minutes
    clicker, env = load_clicker(args.model, config["processor"], args.adapter, args.attn, args.click == "sample")
    env.update(passes_asserted=args.passes, layer_calls_per_forward=clicker.set_passes(args.passes),
               peak_rss_gib_after_load=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))
    for seed in seeds:
        (out / f"env-s{seed}{shard_suffix(shard)}.json").write_text(json.dumps(env, indent=1))
        run_seed(clicker, play, items, args.passes, seed, out, shard, source.open_image, stop_at)
    report(out, items, args.seeds, source.keys)


if __name__ == "__main__":
    main()

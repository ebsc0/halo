"""Samples groups for Halo's offline GRPO (`agent-docs/training-methods/grpo/offline.md`) from the crop game
(`competition/zoom/game.py`) as the current policy plays it on training targets. One group is one decision:
`{"prompt": [...], "completions": [[assistant message], ...], "rewards": [...]}`.

For each target (a seeded draw of `--targets` whole-canvas games of a training episodes file; a development target is
refused), the policy plays one game from the whole canvas, its moves drawn at temperature 1 under the game's limits
(`screenspot_pro.zoom_limits`), until it clicks. At each state of that game it draws `--group` answers in one batch.
A click returns 1 if it lands in the target's box, else 0. Another move returns what the policy, played greedily
(moves and click) from the state the move leads to, gets at its click; each distinct state is played once. Every
return is less `--pass-cost` times the passes of its whole game. A group whose returns are all equal is dropped and
counted. A row's prompt is the user turn `rows.py` writes for that state: its view once per look, then the prompt
text. A group holds the keys of `smoke_groups.py`'s (id, prompt, completions, rewards) and no reasoning effort: the
GRPO config renders with `inkling2-effort-none.jinja`, whose default effort is the `none` the sampler prompts at.
The views are rendered once, as PNG, under `<out>/views/`.

Inside the Halo image, from the root of the checkout:
`python competition/train/groups.py --episodes /mnt/halo/trainset/v1/episodes_train.jsonl --adapter <checkpoint>
    --targets 40 --out /mnt/halo/rl/<round> --tile-cache /mnt/halo/labels/cache/hf [--shard K/N]`
writes one line per target (its game and its groups) to `<out>/targets-shard<K>of<N>.jsonl`, and a rerun skips the
targets there. `--merge` writes `<out>/groups.jsonl` (the kept groups) and `<out>/stats.json` from every shard."""

import argparse
import collections
import dataclasses
import json
import random
import statistics
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
sys.path.insert(0, str(HERE))
import rows as training_rows  # noqa: E402
import screenspot_pro as ssp  # noqa: E402  (it puts competition/zoom on the path)

game, moves = ssp.game, ssp.moves
MODEL = "thinkingmachines/TML-d24-varloop-research"


@dataclasses.dataclass(frozen=True)
class State:
    """A state of the game: the pass about to be played (from 1), the view's path, the looks at it with this one, and
    the window a sideways step just left."""

    step: int
    path: tuple
    looks: int
    left: int | None

    def after(self, move: str) -> "State":
        kind, _, n = move.partition(":")
        if kind == "zoom":
            return State(self.step + 1, (*self.path, int(n)), 1, None)
        if kind == "side":
            return State(self.step + 1, (*self.path[:-1], int(n)), 1, self.path[-1])
        assert kind == "again", move
        return State(self.step + 1, self.path, self.looks + 1, self.left)


def view_name(target_id: str, path) -> str:
    return f"views/{target_id}/{''.join(map(str, path)) or 'whole'}.png"


class Target:
    """One target's game: draws answers at a state, and plays greedily from a state to its click."""

    def __init__(self, clicker: ssp.Clicker, item: dict, image, seed: int, out: Path):
        self.clicker, self.item, self.image, self.out = clicker, item, image, out
        self.size, self.box, self.seed, self.calls = image.size, item["bbox"], seed, 0
        self.greedy_ends: dict[State, tuple[bool, int]] = {}

    def draw(self, state: State, n: int, greedy: bool) -> list[dict]:
        limits = ssp.zoom_limits(self.size, state.path, state.looks, state.step, state.left, None)
        if greedy:
            limits = dataclasses.replace(limits, greedy=True)
        self.calls += 1
        view = ssp.game_view(self.size, state.path)
        return self.clicker.looks(self.image, view, self.item["instruction"], state.looks, self.seed + self.calls,
                                  limits, n, sample=not greedy)

    def greedy_end(self, state: State) -> tuple[bool, int]:
        """Whether the greedy policy's click from `state` hits, and the passes of the whole game at that click."""
        if state not in self.greedy_ends:
            reply = self.draw(state, 1, greedy=True)[0]
            move = ssp.first_move(reply["first"])
            clicked = move == "click"
            self.greedy_ends[state] = ((ssp.hit(reply["point"], self.box), state.step) if clicked
                                       else self.greedy_end(state.after(move)))
        return self.greedy_ends[state]

    def prompt(self, played: list, state: State) -> list:
        """The prompt `rows.py` writes for `state`, after the passes `played`; its view is saved once, as PNG."""
        name = view_name(self.item["id"], state.path)
        if not (self.out / name).exists():
            (self.out / name).parent.mkdir(parents=True, exist_ok=True)
            ssp.game_view(self.size, state.path).render(self.image).save(self.out / f"{name}.part", format="PNG")
            (self.out / f"{name}.part").rename(self.out / name)
        passes = [{"path": list(s.path), "move": move, "image": view_name(self.item["id"], s.path)}
                  for s, move in played]
        passes.append({"path": list(state.path), "move": "click", "image": name})  # the move does not reach the prompt
        rendered = {"id": self.item["id"], "instruction": self.item["instruction"], "passes": passes, "click": [0, 0],
                    "render": list(game.render_size(self.size))}
        prompt = training_rows.game_rows(rendered, str(self.out), passes=[len(passes)])[0]["prompt"][:1]
        assert len(prompt[0]["content"]) - 1 == state.looks, (prompt, state)
        return prompt


def play(clicker: ssp.Clicker, item: dict, image, seed: int, out: Path, group: int, pass_cost: float) -> dict:
    """One target: its sampled game, and one group per state of it."""
    target, state, played, states = Target(clicker, item, image, seed, out), State(1, (), 1, None), [], []
    started = time.time()
    while True:
        replies = target.draw(state, group, greedy=False)
        drawn, returns = [ssp.first_move(reply["first"]) for reply in replies], []
        for reply, move in zip(replies, drawn, strict=True):
            hit, passes = ((ssp.hit(reply["point"], target.box), state.step) if move == "click"
                           else target.greedy_end(state.after(move)))
            returns.append(round(float(hit) - pass_cost * passes, 6))
        texts = [reply["text"] if move == "click" else moves.text_of(move)
                 for reply, move in zip(replies, drawn, strict=True)]
        states.append({"step": state.step, "path": list(state.path), "looks": state.looks,
                       "in_view": game.holds(game.window(target.size, state.path), target.box), "moves": drawn,
                       "returns": returns, "kept": len(set(returns)) > 1,
                       "group": {"id": f"{item['id']}-{state.step}", "prompt": target.prompt(played, state),
                                 "completions": [[{"role": "assistant", "content": [{"type": "text", "text": text}]}]
                                                 for text in texts],
                                 "rewards": returns}})
        played.append((state, drawn[0]))  # the game goes on with the first draw
        if drawn[0] == "click":
            break
        state = state.after(drawn[0])
    return {"id": item["id"], "application": item["application"], "icon_like": item["icon_like"],
            "moves": [move for _, move in played], "hit": ssp.hit(replies[0]["point"], target.box),
            "calls": target.calls, "seconds": round(time.time() - started, 2), "states": states}


def training_targets(episodes: str, tile_cache: str | None, count: int, seed: int) -> tuple[list[dict], ssp.Source]:
    source = ssp.load_episodes(episodes, tile_cache)
    refused = [item["id"] for item in source.items if not item["id"].startswith("train-")]
    if refused:
        raise SystemExit(f"{episodes} holds {len(refused)} targets outside the training split, e.g. {refused[0]}")
    targets = sorted(source.items, key=lambda item: item["id"])
    random.Random(seed).shuffle(targets)
    return targets[:count], source


def merge(out: Path) -> dict:
    done = [target for path in sorted(out.glob("targets-shard*.jsonl")) for target in ssp.read_rows(path).values()]
    states = [state for target in done for state in target["states"]]
    kinds = collections.defaultdict(list)
    for state in states:
        for move, value in zip(state["moves"], state["returns"], strict=True):
            kinds[move.split(":")[0]].append(value)
    kept = [state["group"] for state in states if state["kept"]]
    random.Random(0).shuffle(kept)
    (out / "groups.jsonl").write_text("".join(json.dumps(group) + "\n" for group in kept))
    stats = {"targets": len(done), "states": len(states), "groups_kept": len(kept),
             "groups_dropped": len(states) - len(kept),
             "groups_kept_per_target": round(len(kept) / max(1, len(done)), 3),
             "states_with_the_target_lost": round(sum(not s["in_view"] for s in states) / max(1, len(states)), 4),
             "game_hit": round(sum(t["hit"] for t in done) / max(1, len(done)), 4),
             "game_passes": round(statistics.mean(len(t["moves"]) for t in done), 3) if done else None,
             "moves_drawn": {kind: len(values) for kind, values in sorted(kinds.items())},
             "mean_return_by_move": {kind: round(statistics.mean(values), 4) for kind, values in sorted(kinds.items())},
             "seconds_per_state": round(sum(t["seconds"] for t in done) / max(1, len(states)), 3),
             "seconds_per_target": round(statistics.mean(t["seconds"] for t in done), 2) if done else None,
             "calls_per_target": round(statistics.mean(t["calls"] for t in done), 2) if done else None}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", required=True, help="a training-set episodes file of the training split")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", help="the policy's LoRA adapter, merged into the model")
    parser.add_argument("--targets", type=int, default=40)
    parser.add_argument("--group", type=int, default=6)
    parser.add_argument("--pass-cost", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard", default="0/1", help="K/N: play every Nth target from the Kth")
    parser.add_argument("--tile-cache", help="the Hugging Face cache of the GroundCUA tiles")
    parser.add_argument("--merge", action="store_true", help="write groups.jsonl and stats.json from every shard")
    args = parser.parse_args()
    out = Path(args.out)
    if out == ssp.REPO or ssp.REPO in out.resolve().parents:
        raise SystemExit(f"{out} is inside the repository; samples stay outside it")
    if args.merge:
        merge(out)
        return
    k, n = (int(part) for part in args.shard.split("/"))
    targets, source = training_targets(args.episodes, args.tile_cache, args.targets, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    settings = {"episodes": args.episodes, "episodes_sha256": source.revision, "model": args.model,
                "adapter": args.adapter, "targets": args.targets, "group": args.group, "pass_cost": args.pass_cost,
                "seed": args.seed, "prompt": ssp.PROMPT, "limits": "screenspot_pro.zoom_limits, looks model"}
    saved = out / "settings.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        raise SystemExit(f"{out} holds samples of other settings: {saved.read_text()}")
    saved.write_text(json.dumps(settings, indent=1))
    path = out / f"targets-shard{k}of{n}.jsonl"
    done = ssp.read_rows(path)
    mine = [item for item in targets[k::n] if item["id"] not in done]
    print(f"shard {k}/{n}: {len(targets[k::n]) - len(mine)} targets done before, {len(mine)} to play", flush=True)
    clicker, env = ssp.load_clicker(args.model, args.model, args.adapter, "eager", sample=True)
    (out / f"env-shard{k}of{n}.json").write_text(json.dumps(env, indent=1))
    with path.open("a") as handle:
        for count, item in enumerate(mine, 1):
            seed = zlib.crc32(f"{args.seed}:{item['id']}".encode())
            target = play(clicker, item, source.open_image(item), seed, out, args.group, args.pass_cost)
            handle.write(json.dumps(target) + "\n")
            handle.flush()
            kept = sum(state["kept"] for state in target["states"])
            print(f"shard {k}/{n}: {count}/{len(mine)} {item['id']} moves {target['moves']} hit {target['hit']} "
                  f"states {len(target['states'])} kept {kept} {target['seconds']} s", flush=True)


if __name__ == "__main__":
    main()

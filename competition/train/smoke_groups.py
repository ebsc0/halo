"""Synthetic offline-GRPO groups for a smoke run of the crop game's RL stage, from training games: one decision each.
A group's prompt is the user turn of the `rows.py` row of one pass of a game (the pass drawn as `rows.py
--rows-per-game 1` draws it). Its six completions are the teacher's move and five other legal moves or clicks, each
as one text part as `moves.py` writes it. A completion's reward is 1 where the move keeps the target in view or the
click lands in its box, else 0. `python competition/train/smoke_groups.py --episodes <episodes_train.jsonl>
--image-root /mnt/halo/trainset/v1 --out groups.jsonl [--groups 60 --seed 7]`"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "zoom"))
import game as crop  # noqa: E402
import moves  # noqa: E402
import rows  # noqa: E402

COMPLETIONS = 6


def reward(one: dict, path: tuple, move: str, point=None) -> float:
    size, box = one["canvas"]["size"], one["target"]["box"]
    kind, _, n = move.partition(":")
    if kind == "click":
        x, y = crop.to_screen(size, path, point)
        return float(box[0] <= x <= box[2] and box[1] <= y <= box[3])
    view = {"zoom": (*path, int(n or 0)), "side": (*path[:-1], int(n or 0)), "again": path}[kind]
    return float(crop.holds(crop.window(size, view), box))


def legal_moves(one: dict, path: tuple) -> list[str]:
    deeper = len(path) < crop.max_depth(one["canvas"]["size"])
    zooms = [f"zoom:{n}" for n in range(1, 10)] if deeper else []
    sides = [f"side:{n}" for n in range(1, 10) if n != path[-1]] if path else []
    return [*zooms, *sides, "again"]


def group(one: dict, k: int, image_root: str, rng: random.Random) -> dict:
    """The group of pass `k` of game `one`: the teacher's answer first, then five others drawn at random."""
    played = one["passes"][k - 1]
    path, last = tuple(played["path"]), k == len(one["passes"])
    teacher = (played["move"], one["click"] if last else None)
    w, h = one["render"]
    box = [crop.to_view(one["canvas"]["size"], path, corner) for corner in (one["target"]["box"][:2],
                                                                             one["target"]["box"][2:])]
    centre = ((box[0][0] + box[1][0]) / 2, (box[0][1] + box[1][1]) / 2)
    others = [(move, None) for move in legal_moves(one, path) if move != teacher[0]]
    others += [("click", (rng.uniform(0, w - 1), rng.uniform(0, h - 1)))]
    if 0 <= centre[0] < w and 0 <= centre[1] < h and not last:
        others.append(("click", centre))
    answers = [teacher, *rng.sample(others, COMPLETIONS - 1)]
    texts = [moves.text_of(move, point) for move, point in answers]
    prompt = rows.game_rows(one, image_root, [k])[0]["prompt"][:1]
    return {"id": f"{one['id']}-{k}",
            "prompt": prompt,
            "completions": [[{"role": "assistant", "content": [{"type": "text", "text": text}]}] for text in texts],
            "rewards": [reward(one, path, move, moves.move_of(text)[1]) for (move, _), text in zip(answers, texts,
                                                                                                   strict=True)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--groups", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    groups = []
    with open(args.episodes) as lines:
        for line in lines:
            one = json.loads(line)
            k = (rows.drawn_passes(one, 1, args.seed) or [1])[0]
            built = group(one, k, args.image_root, random.Random(f"{args.seed}:{one['id']}"))
            if built["rewards"][0] != 1.0:
                raise ValueError(f"{built['id']}: the teacher's move scores {built['rewards'][0]}")
            if len(set(built["rewards"])) > 1:  # a group of one reward teaches nothing
                groups.append(built)
            if len(groups) == args.groups:
                break
    Path(args.out).write_text("".join(json.dumps(one) + "\n" for one in groups))
    looks = [len(one["prompt"][0]["content"]) - 1 for one in groups]
    rewarded = sum(sum(one["rewards"]) for one in groups) / len(groups)
    print(f"{len(groups)} groups, images per prompt {dict(sorted((n, looks.count(n)) for n in set(looks)))}, "
          f"{rewarded:.2f} rewarded completions a group")


if __name__ == "__main__":
    main()

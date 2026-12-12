"""Turns the crop game's episode files (`trainset/v1/episodes_<split>.jsonl` from `competition/data/build_trainset.py`)
into Halo chat rows. A game of K passes gives up to K rows. Row k shows the view of pass k as one image part per look
the game has taken at it so far (the move `again` looks once more), so the number of images is the number of passes
its answer is read after (`competition/zoom/views.py`). The views before it are left out: a new view starts the
looped layers afresh, because the base model clicks far worse when the messages of a pass on another view reach it
(`competition/jobs/views_probe.py`). Then comes the text of `varloop_passes_base.PROMPT` at the game's render size.
The assistant text is the move of pass k as `competition/zoom/moves.py` writes it, as one text part; the
last pass writes the click. Every row renders at reasoning effort `none`. The rows name each view at `--image-root`,
where training reads them: the episode files' own directory on the `halo-runs` volume.
`python competition/train/rows.py --episodes episodes_dev.jsonl --out rows_dev.jsonl [--rows-per-game 2 --seed 7]`"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "zoom"))
sys.path.insert(0, str(Path(__file__).parents[1] / "jobs"))
import moves  # noqa: E402
from varloop_passes_base import PROMPT  # noqa: E402


def game_rows(game: dict, image_root: str, passes=None) -> list[dict]:
    """The rows of `game` for the 1-based pass indices `passes`, all of them by default."""
    played = game["passes"]
    last = len(played)
    w, h = game["render"]
    text = PROMPT.format(instruction=game["instruction"], w=w, h=h)
    rows = []
    for k in range(1, last + 1) if passes is None else passes:
        looks = 1  # passes on this view so far, this one included
        while looks < k and played[k - 1 - looks]["path"] == played[k - 1]["path"]:
            looks += 1
        images = [{"type": "image", "image": f"{image_root}/{played[k - 1]['image']}"}] * looks
        move = played[k - 1]["move"]
        if (move == "click") != (k == last):
            raise ValueError(f"game {game['id']}: pass {k} of {last} plays {move}")
        answer = moves.text_of(move, game["click"] if k == last else None)
        rows.append({
            # The answer as a text part, not a string: `datasets` types a content column that mixes lists and strings
            # as Json and decodes a string that is valid JSON text, so "1" would come back as the number 1.
            "prompt": [{"role": "user", "content": [*images, {"type": "text", "text": text}]},
                       {"role": "assistant", "content": [{"type": "text", "text": answer}]}],
            "reasoning_effort": "none",
            "id": f"{game['id']}-{k}",
        })
    return rows


def drawn_passes(game: dict, rows_per_game: int | None, seed: int, again_weight: float = 1.0, used=frozenset()):
    """`rows_per_game` pass indices of `game`, drawn without replacement and seeded by the game; None for all. A
    pass that plays `again` is drawn `again_weight` times as often as another: whether to look again does not show
    in the view, so such a row teaches less than a zoom or a click. A pass whose row id is in `used` is not drawn."""
    last = len(game["passes"])
    left = [k for k in range(1, last + 1) if f"{game['id']}-{k}" not in used]
    if rows_per_game is None or rows_per_game >= len(left):
        return left if used else None
    rng, drawn = random.Random(f"{seed}:{game['id']}"), []
    for _ in range(rows_per_game):
        weights = [again_weight if game["passes"][k - 1]["move"] == "again" else 1.0 for k in left]
        drawn.append(rng.choices(left, weights)[0])
        left.remove(drawn[-1])
    return sorted(drawn)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-root", default="/mnt/halo/trainset/v1")
    parser.add_argument("--rows-per-game", type=int, default=None)
    parser.add_argument("--again-weight", type=float, default=1.0)
    parser.add_argument("--exclude", help="a rows file of an earlier run: its rows are not written again")
    parser.add_argument("--limit", type=int, default=0, help="keep this many rows of the shuffled output")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.rows_per_game is not None and args.rows_per_game < 1:
        raise SystemExit("--rows-per-game takes 1 or more")
    games = 0
    lines = Path(args.exclude).read_text().splitlines() if args.exclude else []
    used = frozenset(json.loads(line)["id"] for line in lines)
    images, kinds, written = {}, {}, []
    with open(args.episodes) as lines:
        for line in lines:
            game = json.loads(line)
            games += 1
            drawn = drawn_passes(game, args.rows_per_game, args.seed, args.again_weight, used)
            written += [json.dumps(row) for row in game_rows(game, args.image_root, drawn)]
    random.Random(args.seed).shuffle(written)  # the episode files run application by application
    written = written[:args.limit or None]
    for row in map(json.loads, written):
        count = len(row["prompt"][0]["content"]) - 1
        images[count] = images.get(count, 0) + 1
        kind = moves.move_of(row["prompt"][1]["content"][0]["text"])[0].split(":")[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    Path(args.out).write_text("\n".join(written) + "\n")
    print(f"{games} games, {len(written)} rows; by image count: {dict(sorted(images.items()))}; "
          f"by move: {dict(sorted(kinds.items()))}")


if __name__ == "__main__":
    main()

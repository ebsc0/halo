"""Splits the RL groups of `groups.py` so that an answer is compared only with answers of its own kind: the clicks
of a state with each other, and its moves (zoom, sideways, look again) with each other. In a mixed group the clicks
get less reward on average than the moves, so every token of a click's text is pushed down, its digits and brackets
included, and after about 200 steps the click no longer parses (`competition/zoom/LOG.md`). A part with fewer than
two answers, or whose rewards are all equal, is dropped.
`python competition/train/regroup.py groups.jsonl groups_like.jsonl`"""

import json
import sys

MOVES = set("123456789ABCDEFGHI=")


def answer(completion) -> str:
    content = completion[0]["content"]
    return content[0]["text"] if isinstance(content, list) else content


def main() -> None:
    source, dest = sys.argv[1:3]
    kept = {"clicks": 0, "moves": 0}
    answers = {"clicks": 0, "moves": 0}
    with open(source) as lines, open(dest, "w") as out:
        for line in lines:
            group = json.loads(line)
            parts = {"clicks": [], "moves": []}
            for completion, reward in zip(group["completions"], group["rewards"], strict=True):
                text = answer(completion)
                if text.startswith("("):
                    parts["clicks"].append((completion, reward))
                elif text in MOVES:
                    parts["moves"].append((completion, reward))
            for name, part in parts.items():
                if len(part) >= 2 and len({reward for _, reward in part}) > 1:
                    row = {"id": f"{group['id']}-{name}", "prompt": group["prompt"],
                           "completions": [completion for completion, _ in part], "rewards": [reward for _, reward in part]}
                    out.write(json.dumps(row) + "\n")
                    kept[name] += 1
                    answers[name] += len(part)
    print(f"groups kept: {kept}; answers: {answers}")


if __name__ == "__main__":
    main()

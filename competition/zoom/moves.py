"""The crop game's moves (`game.py`) as the text the model writes after `<|message_model|><|content_text|>`, and the
move a text spells. Each move but a click is one token the tokenizer already holds, and each kind of move starts with
its own first token, so the first token the model writes decides the move:

- `zoom:n` is the digit `n` (`1` to `9`),
- `side:n` is the `n`-th capital letter (`A` to `I`),
- `again` is `=`,
- a click is `(x, y)` in whole pixels of the view it answers on, so it starts with `(`.

Measured with the checkpoint's tokenizer: `1` to `9` are ids 16 to 24, `A` to `I` 32 to 40, `=` 28 and `(` 7.
`pytest competition/zoom/test_moves.py`"""

import re

PROMPT = ("Task: {instruction}\n\nThe image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to "
          "click, as (x, y).")
SIDES = "ABCDEFGHI"
AGAIN = "="
_CLICK = re.compile(r"\((\d+), (\d+)\)")


def text_of(move: str, click=None) -> str:
    """The text of `move`; a `click` move takes the point `click`, in the pixels of the view it answers on."""
    if move == "click":
        if click is None:
            raise ValueError("a click move needs its point")
        x, y = round(click[0]), round(click[1])
        if x < 0 or y < 0:
            raise ValueError(f"a click is in a view's pixels, not at {click}")
        return f"({x}, {y})"
    if click is not None:
        raise ValueError(f"only a click takes a point, not {move!r}")
    if move == "again":
        return AGAIN
    kind, _, n = move.partition(":")
    if kind in ("zoom", "side") and n.isdigit() and 1 <= int(n) <= 9:
        return n if kind == "zoom" else SIDES[int(n) - 1]
    raise ValueError(f"no such move: {move!r}")


def move_of(text: str) -> tuple[str, tuple[int, int] | None]:
    """`(move, point)` for the exact text `text_of` writes, the point None but for a click. Any other text raises."""
    if text == AGAIN:
        return "again", None
    if len(text) == 1 and text in "123456789":
        return f"zoom:{text}", None
    if len(text) == 1 and text in SIDES:
        return f"side:{SIDES.index(text) + 1}", None
    if match := _CLICK.fullmatch(text):
        return "click", (int(match.group(1)), int(match.group(2)))
    raise ValueError(f"no move is written as {text!r}")

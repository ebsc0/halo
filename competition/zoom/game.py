"""The crop game: its views, its moves and a teacher that plays it from the target's box.

A view is a window of the screenshot named by its path from the whole screen: `()` is the whole screen and each
number 1 to 9 picks one of the nine half-size windows of the view before it, a quarter apart, in reading order.
Every view of a screenshot is shown at one size (`render_size`), so a pass through the looped layers can look at a
different view over the same token positions. After each pass the player makes one move:

- `zoom:n` looks at window `n` of the current view,
- `side:n` looks at window `n` of the view one step up, when the current window was the wrong one,
- `again` looks at the current view once more,
- `click` answers with a point of the current view.

No model is needed here, and nothing reads a benchmark."""

import math
import random

PATCH = 40  # pixels along one side of an image token
BUDGET = 960  # image tokens a view is shown at
MAX_UPSCALE = 4.0  # a view is never magnified past this, which bounds the depth
MAX_PASSES = 5  # the checkpoint was trained with 1 to 5 passes through its looped layers
MIN_TARGET_PX = 80  # the teacher zooms until the target's longer side is shown at least this large,
MIN_TARGET_SHORT_PX = 20  # and its shorter side at least this large, so that a thin text label can be read

Box = tuple[float, float, float, float]  # left, top, right, bottom


def render_size(size) -> tuple[int, int]:
    """The pixel size every view of a `size` screenshot is shown at: the screen's shape at about `BUDGET` tokens."""
    scale = math.sqrt(BUDGET * PATCH * PATCH / (size[0] * size[1]))
    return max(PATCH, round(size[0] * scale / PATCH) * PATCH), max(PATCH, round(size[1] * scale / PATCH) * PATCH)


def window(size, path) -> Box:
    x0, y0, w, h = 0.0, 0.0, float(size[0]), float(size[1])
    for n in path:
        row, col = divmod(n - 1, 3)
        w, h = w / 2, h / 2
        x0, y0 = x0 + col * w / 2, y0 + row * h / 2
    return x0, y0, x0 + w, y0 + h


def holds(view: Box, box) -> bool:
    return view[0] <= box[0] and view[1] <= box[1] and view[2] >= box[2] and view[3] >= box[3]


def max_depth(size) -> int:
    depth = 0
    while render_size(size)[0] / (size[0] / 2 ** (depth + 1)) <= MAX_UPSCALE:
        depth += 1
    return depth


def shown_px(size, path, box) -> float:
    """The longer side of `box` in the pixels the view at `path` is shown at."""
    view = window(size, path)
    return max(box[2] - box[0], box[3] - box[1]) * render_size(size)[0] / (view[2] - view[0])


def large_enough(size, path, box) -> bool:
    """Whether the view at `path` shows `box` large enough for the teacher to click it."""
    longer, shorter = max(box[2] - box[0], box[3] - box[1]), min(box[2] - box[0], box[3] - box[1])
    return shown_px(size, path, box) >= MIN_TARGET_PX and shown_px(size, path, box) * shorter / longer >= MIN_TARGET_SHORT_PX


def to_view(size, path, point) -> tuple[float, float]:
    view, shown = window(size, path), render_size(size)
    return ((point[0] - view[0]) * shown[0] / (view[2] - view[0]), (point[1] - view[1]) * shown[1] / (view[3] - view[1]))


def to_screen(size, path, point) -> tuple[float, float]:
    view, shown = window(size, path), render_size(size)
    return (view[0] + point[0] * (view[2] - view[0]) / shown[0], view[1] + point[1] * (view[3] - view[1]) / shown[1])


def windows_holding(size, path, box) -> list[int]:
    return [n for n in range(1, 10) if holds(window(size, (*path, n)), box)]


def best_window(size, path, box, rng: random.Random | None = None) -> int | None:
    """The window of the view at `path` that holds `box` with the box nearest its centre, or with `rng` one of the
    windows that hold it, drawn at random. None when no window holds the box."""
    options = windows_holding(size, path, box)
    if not options or rng is not None:
        return rng.choice(options) if options else None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    def off_centre(n: int) -> float:
        view = window(size, (*path, n))
        return abs((view[0] + view[2]) / 2 - cx) / (view[2] - view[0]) + abs((view[1] + view[3]) / 2 - cy) / (view[3] - view[1])

    return min(options, key=off_centre)


def teacher(size, box, path=(), again: int = 0, passes: int = MAX_PASSES, rng: random.Random | None = None) -> list:
    """The teacher's play from the view at `path`: a list of (path, move), one per pass, that ends with `click`.
    It steps sideways out of a window that lost the target, zooms while the target is not shown `large_enough`
    and a deeper window holds it, looks `again` times more, then clicks. With `passes` left it
    clicks on the last one whatever it sees. The view one step up from a view that lost the target must hold it."""
    path, played, deepest = tuple(path), [], max_depth(size)
    while True:
        last = len(played) == passes - 1
        if not holds(window(size, path), box):
            if not path or not holds(window(size, path[:-1]), box):
                raise ValueError("the teacher starts where the target is in view, or one step sideways of it")
            if last:
                raise ValueError("no pass left to step back to the target")
            n = best_window(size, path[:-1], box, rng)
            played.append((path, f"side:{n}"))
            path = (*path[:-1], n)
            continue
        n = best_window(size, path, box, rng) if len(path) < deepest else None
        if not last and n is not None and not large_enough(size, path, box):
            played.append((path, f"zoom:{n}"))
            path = (*path, n)
        elif not last and again > 0:
            played.append((path, "again"))
            again -= 1
        else:
            played.append((path, "click"))
            return played


def episode(size, box, rng: random.Random, start: str = "whole", again: int = 0, centred: bool = True) -> dict | None:
    """One game on a `size` screenshot whose target is `box`. `start` is `whole` (the whole screen), `inside` (a
    view on the teacher's way to the target) or `wrong` (a window beside one of those, which does not hold the
    target). None when the screenshot has no such start. `click` is the box's centre in the last view's pixels."""
    draw = None if centred else rng
    way = [played_path for played_path, _ in teacher(size, box, rng=draw)]
    path = ()
    if start == "inside":
        if len(way) < 2 or len(way[-1]) == 0:
            return None
        path = rng.choice([p for p in way if p])
    elif start == "wrong":
        starts = [(*p[:-1], n) for p in way if p for n in range(1, 10)
                  if n != p[-1] and not holds(window(size, (*p[:-1], n)), box)]
        if not starts:
            return None
        path = rng.choice(starts)
    played = teacher(size, box, path, again=again, rng=draw)
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    return {"size": list(size), "box": list(box), "render": list(render_size(size)), "start": start,
            "passes": [{"path": list(p), "view": list(window(size, p)), "move": move} for p, move in played],
            "click": [round(v, 1) for v in to_view(size, played[-1][0], centre)]}

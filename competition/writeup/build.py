"""Builds the writeup page: `WRITEUP.md` to `index.html`, with the figures drawn here as inline SVG from the numbers
below (each from a run named in the text). The page and the `media` folder beside it are a static Hugging Face Space.
`uv run --no-config --no-project --with markdown python competition/writeup/build.py`"""

import re
from pathlib import Path

import markdown

HERE = Path(__file__).parent
INK, MUTED, GRID = "#1b1f24", "#6a737d", "#d8dee4"
BASE, OURS, WARN = "#8b949e", "#0b6e4f", "#b3261e"

# Benchmark, 1,581 items: (label, hit %, trained).
RESULTS = [
    ("One look, whole screen shrunk to a view", 30.3, False),
    ("One look, whole screen at full size", 44.6, False),
    ("Zoom twice by the model's own click, greedy", 52.8, False),
    ("Crop game", 60.9, True),
    ("Crop game, three looks before each click", 61.7, True),
]
CARD_WITH_REASONING = 72.0
# Development split, 300 targets, default policy: thousands of rows seen, hit %.
RANK16 = [(4, 45.3), (8, 59.3), (16, 68.3), (24, 71.7), (32, 72.7), (36, 72.3)]
RANK64 = [(8, 65.7), (16, 72.7), (28, 76.0), (42, 78.0), (69.5, 79.0)]
DEV_UNTRAINED_FULL, ROUND_2_STARTS = 60.7, 42
# Development split, 1,083 targets: RL step, hit %.
RL = [(0, 76.9), (100, 78.5), (200, 78.3), (300, 19.9), (392, 34.3)]


def text(x, y, body, size=13, fill=INK, anchor="start", weight="normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{body}</text>')


def svg(width: int, height: int, body: list, caption: str) -> str:
    return (f'<figure><svg viewBox="0 0 {width} {height}" role="img" aria-label="{caption}" '
            f'font-family="system-ui, sans-serif">{"".join(body)}</svg><figcaption>{caption}</figcaption></figure>')


def results() -> str:
    left, right, top, row = 300, 660, 26, 34
    scale = (right - left) / 80
    body = []
    for tick in range(0, 81, 20):
        x = left + tick * scale
        body.append(f'<line x1="{x}" y1="{top - 8}" x2="{x}" y2="{top + row * len(RESULTS)}" stroke="{GRID}"/>')
        body.append(text(x, top + row * len(RESULTS) + 16, f"{tick}%", 11, MUTED, "middle"))
    for n, (label, hit, trained) in enumerate(RESULTS):
        y = top + n * row
        body.append(text(left - 10, y + 15, label, 12.5, INK, "end"))
        body.append(f'<rect x="{left}" y="{y}" width="{hit * scale:.1f}" height="20" rx="2" fill="{OURS if trained else BASE}"/>')
        body.append(text(left + hit * scale + 6, y + 15, f"{hit:.1f}", 12.5, INK, "start", "600"))
    x = left + CARD_WITH_REASONING * scale
    body.append(f'<line x1="{x}" y1="{top - 8}" x2="{x}" y2="{top + row * len(RESULTS)}" stroke="{WARN}" stroke-dasharray="4 3"/>')
    body.append(text(x + 6, top - 12, "with written reasoning (card)", 11, WARN, "end"))
    return svg(700, top + row * len(RESULTS) + 26, body,
               "ScreenSpot-Pro, all 1,581 items, no written reasoning. Grey bars are the untrained model, green bars the "
               "post-trained one. The dashed line is the checkpoint's card figure when it writes its reasoning first.")


def game() -> str:
    body, panel, gap, top = [], 200, 40, 34
    notes = [("The whole screen", "writes 6: zoom into window 6"), ("Window 6", "writes =: look again"),
             ("Window 6, second pass", "writes (412, 96): click")]
    for n, (title, wrote) in enumerate(notes):
        x = 20 + n * (panel + gap)
        body.append(text(x, top - 12, title, 12.5, INK, "start", "600"))
        body.append(f'<rect x="{x}" y="{top}" width="{panel}" height="112" fill="#f6f8fa" stroke="{INK}"/>')
        if n == 0:  # the nine half-size windows, a quarter apart; window 6 is the middle row's right one
            for k in range(9):
                r, c = divmod(k, 3)
                chosen = k == 5
                body.append(f'<rect x="{x + c * panel / 4}" y="{top + r * 28}" width="{panel / 2}" height="56" fill="none" '
                            f'stroke="{OURS if chosen else GRID}" stroke-width="{2.5 if chosen else 1}"/>')
            body.append(f'<circle cx="{x + 168}" cy="{top + 62}" r="3" fill="{WARN}"/>')
        else:
            body.append(f'<circle cx="{x + 136}" cy="{top + 68}" r="6" fill="{WARN}"/>')
            if n == 2:
                body.append(f'<circle cx="{x + 136}" cy="{top + 68}" r="13" fill="none" stroke="{OURS}" stroke-width="2.5"/>')
        body.append(text(x, top + 132, wrote, 12, MUTED))
        if n < 2:
            ax = x + panel + 8
            body.append(f'<path d="M{ax} {top + 56} h{gap - 18} m-6 -5 l6 5 l-6 5" fill="none" stroke="{MUTED}" stroke-width="1.5"/>')
    return svg(720, top + 146, body,
               "One game. The target is the red dot. Every view is shown at about 960 image tokens, so the target grows "
               "as the window shrinks. Each step is one call of the model that writes one token, or the click.")


def lines(series: list, x_max: float, y_min: float, y_max: float, x_label: str, marks: list, caption: str) -> str:
    left, right, top, bottom = 52, 660, 20, 240
    sx, sy = (right - left) / x_max, (bottom - top) / (y_max - y_min)
    body = []
    for tick in range(int(y_min), int(y_max) + 1, 10 if y_max - y_min <= 60 else 20):
        y = bottom - (tick - y_min) * sy
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, y + 4, f"{tick}%", 11, MUTED, "end"))
    body.append(text((left + right) / 2, bottom + 34, x_label, 12, MUTED, "middle"))
    for value, label, colour in marks:
        y = bottom - (value - y_min) * sy
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{colour}" stroke-dasharray="4 3"/>')
        body.append(text(right, y - 5, label, 11, colour, "end"))
    for name, colour, points in series:
        path = " ".join(f"{'M' if n == 0 else 'L'}{left + x * sx:.1f} {bottom - (y - y_min) * sy:.1f}" for n, (x, y) in enumerate(points))
        body.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2.5"/>')
        for x, y in points:
            body.append(f'<circle cx="{left + x * sx:.1f}" cy="{bottom - (y - y_min) * sy:.1f}" r="3.5" fill="{colour}"/>')
            body.append(text(left + x * sx, bottom - (y - y_min) * sy - 9, f"{y:.1f}", 10.5, colour, "middle"))
            body.append(text(left + x * sx, bottom + 15, f"{x:g}", 10.5, MUTED, "middle"))
        lx, ly = points[-1]
        body.append(text(left + lx * sx + 8, bottom - (ly - y_min) * sy + 4, name, 12, colour, "start", "600"))
    return svg(760, bottom + 44, body, caption)


def curve() -> str:
    return lines([("rank 16", BASE, RANK16), ("rank 64", OURS, RANK64)], 72, 40, 82,
                 "training rows seen, in thousands", [(DEV_UNTRAINED_FULL, "untrained, one look at full size", WARN)],
                 "Hit rate on 300 targets of the development split as supervised training goes on. The rank-64 run's "
                 "last point is the end of round 2, which starts at 42 thousand rows. The rank-16 run stopped at 36 "
                 "thousand rows when a compute credit ran out.")


def rl() -> str:
    return lines([("", OURS, RL)], 400, 0, 90, "optimizer steps of reinforcement learning", [],
                 "Hit rate on the 1,083 targets of the development split along the first reinforcement-learning run. "
                 "Step 0 is the supervised model. After step 200 the text of a click no longer parses.")


FIGURES = {"results": results, "game": game, "curve": curve, "rl": rl}
STYLE = """
body { font: 16px/1.55 system-ui, sans-serif; color: #1b1f24; max-width: 820px; margin: 2.5rem auto; padding: 0 1.2rem; }
h1 { font-size: 1.9rem; line-height: 1.2; } h2 { margin-top: 2.2rem; border-bottom: 1px solid #d8dee4; padding-bottom: .2rem; }
table { border-collapse: collapse; font-size: .86rem; margin: 1rem 0; display: block; overflow-x: auto; }
th, td { border: 1px solid #d8dee4; padding: .3rem .55rem; text-align: left; } th { background: #f6f8fa; }
code { background: #f6f8fa; padding: .1rem .3rem; border-radius: 3px; font-size: .88em; }
pre { background: #f6f8fa; padding: .8rem; overflow-x: auto; border-radius: 4px; } pre code { padding: 0; }
figure { margin: 1.4rem 0; } figcaption { font-size: .85rem; color: #6a737d; margin-top: .3rem; }
svg, video, img { width: 100%; height: auto; } .pending { background: #fff3cd; padding: 0 .3rem; }
"""


def main() -> None:
    source = (HERE / "WRITEUP.md").read_text()
    html = markdown.markdown(source, extensions=["tables", "fenced_code"])
    html = re.sub(r"<p>\{\{fig:(\w+)\}\}</p>", lambda m: FIGURES[m.group(1)](), html)
    html = re.sub(r"<p>\{\{video:([\w.-]+)\|(.*?)\}\}</p>", lambda m: (
        f'<figure><video controls preload="metadata" src="media/{m.group(1)}"></video>'
        f"<figcaption>{m.group(2)}</figcaption></figure>"), html)
    html = re.sub(r"<p>\{\{img:([\w.-]+)\|(.*?)\}\}</p>", lambda m: (
        f'<figure><img src="media/{m.group(1)}" alt="{m.group(2)}"><figcaption>{m.group(2)}</figcaption></figure>'), html)
    html = re.sub(r"\[\[(.*?)\]\]", r'<span class="pending">[\1]</span>', html)
    title = source.splitlines()[0].lstrip("# ")
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style></head>'
            f"<body>{html}</body></html>")
    (HERE / "index.html").write_text(page)
    left = re.findall(r"\[\[(.*?)\]\]", source)
    print(f"index.html: {len(page) / 1000:.0f} kB; {len(left)} pending notes: {left}")


if __name__ == "__main__":
    main()

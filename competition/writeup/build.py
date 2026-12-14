"""Build the static Space from the article, demo trace and evaluation artifacts.

uv run --no-config --no-project --with markdown python competition/writeup/build.py
"""

import json
import re
from html import escape
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "artifacts"


def load(name):
    return json.loads((DATA / name).read_text())


def slideshow(name, legend, request, slides, caption):
    """Four related images, each with an explanatory caption and a keyboard-selectable tab."""
    tabs, panes = [], []
    assert len(slides) == 4
    for n, (title, token, file, label, description, overlay) in enumerate(slides):
        checked = " checked" if not n else ""
        tabs.append(f'<input id="{name}{n}" type="radio" name="{name}"{checked}>'
                    f'<label for="{name}{n}"><small>0{n+1}</small>{title}<code>{escape(token)}</code></label>')
        panes.append(f'<div class="pane p{n}"><div class="screen"><img src="media/{file}" '
                     f'width="1640" height="920" alt="{escape(title)}. {escape(description)}">{overlay}</div>'
                     f'<div class="detail"><span>{label}</span>{escape(description)}</div></div>')
    return (f'<figure class="replay {name}"><fieldset><legend>{legend}</legend>'
            f'<div class="request">“{escape(request)}”</div><div class="tabs">{"".join(tabs)}'
            f'{"".join(panes)}</div></fieldset><figcaption>{caption}</figcaption></figure>')


def trace():
    step = load("demo/steps.json")["wireshark-stats-1"][6]
    answer = step["answer"]
    views, replies = answer["views"], answer["replies"]
    assert replies == ["1", "2", "=", "(658, 228)"] and views[2] == views[3]
    titles = ["Zoom left", "Zoom again", "Look again", "Click"]
    descriptions = ["The upper left window holds the toolbar.", "The top middle window contains three magnifiers.",
                    "The model requested a second pass over this crop.",
                    "The point maps to (576.8, 89.2) on the desktop. The packet list text grew."]
    slides = []
    for n, (view, token, title, description) in enumerate(zip(views, replies, titles, descriptions, strict=True)):
        x, y, right, bottom = view
        w, h = right - x, bottom - y
        overlay = ""
        if n < 2:
            left, top, _, _ = views[n + 1]
            overlay = f'<i class="window" style="left:{100*(left-x)/w}%;top:{100*(top-y)/h}%"></i>'
        if n == 3:
            overlay = '<i class="point" style="left:40.12%;top:24.78%"></i>'
        slides.append((title, token, f"look-{min(n + 1, 3)}.png", f"{int(w):,} × {int(h):,} px", description, overlay))
    return slideshow("call", "Wireshark · Step 7 of 8", step["say"], slides,
                     "Select a step to see the image I gave the model. I added the crop outlines and click marker "
                     f'for the replay. Four calls, five loop passes, {answer["seconds"]:.2f} seconds of generation.')


def training():
    slides = [
        ("Label", "italic", "writer-label.jpg", "Labelling only",
         "The red box identifies the Writer button for the instruction writer and checker.", ""),
        ("Full view", "6", "writer-view-0.jpg", "One pass",
         "From the full canvas, choose window 6, the middle right.",
         '<i class="window" style="left:50%;top:25%"></i>'),
        ("First crop", "7", "writer-view-1.jpg", "One pass",
         "From window 6, choose window 7, the lower left.",
         '<i class="window" style="left:0;top:50%"></i>'),
        ("Last crop", "(1137, 251)", "writer-view-2.jpg", "Three passes",
         "The centre of the italic button in the 1640 by 920 training view.",
         '<i class="point" style="left:69.33%;top:27.28%"></i>'),
    ]
    return slideshow("row", "LibreOffice Writer · Training example", "make the selected text italic", slides,
                     "The first panel shows part of the labelled screenshot. The other three show the supervised "
                     "rows for this button, one from each starting position. I added the blue windows and green "
                     "click marker for this figure. The model saw unmarked images.")


def errors():
    paired = load("paired.json")
    n = paired["overall"]["n"]
    rows = []
    for key, label in [("base", "Base zoom"), ("adapter", "Crop game")]:
        values = [paired[key][k] for k in ("hits", "miss_not_contained", "miss_contained")]
        assert sum(values) == n
        bars = "".join(f'<span style="width:{100*v/n:.5f}%">{v}</span>' for v in values)
        rows.append(f'<div class="series"><b>{label}</b><div class="stack">{bars}</div></div>')
    return ('<figure class="errors"><div class="chart-title">Hits and misses by final crop</div>'
            '<div class="key"><span>Hit</span><span>Miss, box cut off or absent</span>'
            f'<span>Miss, box fully visible</span></div>{"".join(rows)}'
            '<figcaption>All 1,581 instructions, greedy decoding. A click on a partially visible target still counts as a hit.'
            '</figcaption></figure>')


def rl():
    runs = [(0, "adapter-crop-game-greedy")] + [(s, f"grpo-round1-step{s}") for s in (100, 200, 300, 392)]
    series = []
    for step, folder in runs:
        data = load(f"eval/development/{folder}/results-all.json")
        assert data["items"] == 1083
        series.append((step, data["over_seeds"]["overall"]["mean"], data["cost"]["unparsed_calls"]))
    parts = []
    for tick in (0, 20, 40, 60, 80):
        y = 220 - tick * 2.3
        parts.append(f'<path d="M48 {y}H600" stroke="#333"/><text x="41" y="{y+5}" text-anchor="end">{tick}%</text>')
    for i, color in ((1, "#73bbff"), (2, "#ff73c9")):
        points = []
        for row in series:
            val = row[i] if i == 1 else 100 * row[i] / 1083
            x, y = 59 + row[0] * 1.34, 220 - val * 2.3
            points.append(f"{x:.2f},{y:.2f}")
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
            if i == 1 or val >= 10:
                parts.append(f'<text x="{x}" y="{y-11}" text-anchor="middle" fill="{color}">{val:.1f}</text>')
            if i == 1:
                parts.append(f'<text x="{x}" y="244" text-anchor="middle">{row[0]}</text>')
        parts.append(f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    parts.append('<text x="324" y="272" text-anchor="middle">Optimizer step</text>')
    return ('<figure class="rl"><div class="chart-title">Click accuracy during reinforcement learning</div>'
            '<div class="key"><span>Hits</span><span>No parseable click</span></div>'
            '<svg viewBox="0 0 620 283" role="img" aria-label="Development hits peaked at 78.5% at step 100. '
            'At step 300 they fell to 19.9% and 829 of 1,083 answers had no parseable click." '
            f'fill="currentColor" font-size="15">{"".join(parts)}</svg>'
            '<figcaption>First offline GRPO run. Step 0 is the supervised adapter. '
            'Each point covers the same 1,083 development targets.</figcaption></figure>')


def video():
    return ('<figure><video controls playsinline preload="none" poster="media/demo-texstudio-step2.jpg" '
            'src="media/demo-texstudio.mp4" aria-label="Nine clicks in TeXstudio"></video>'
            '<figcaption><a href="media/demo-texstudio.mp4">TeXstudio · 70 seconds</a>. All nine steps of the '
            'formatting attempt. At step four the model chooses superscript instead of subscript. The frames are held '
            'for fixed durations. A hit means the named control reacted, even when compiling failed because LaTeX '
            'was not installed.</figcaption></figure>')


FIGURES = {"trace": trace, "training": training, "errors": errors, "rl": rl, "video": video}


def appendix(body):
    """Turn the appendix headings into native disclosure controls, keeping their fragment links."""
    marker = '<h2 id="technical-appendix">'
    story, heading, rest = body.partition(marker)
    sections = re.split(r'<h3 id="([^"]+)">([^<]+)</h3>', rest)
    if not heading or len(sections) == 1:
        raise ValueError("expected a technical appendix with third-level headings")
    panels = [story, heading, sections[0]]
    for anchor, title, contents in zip(sections[1::3], sections[2::3], sections[3::3], strict=True):
        panels.append(f'<details id="{anchor}"><summary><h3>{title}</h3></summary>{contents}</details>')
    return "".join(panels)


def main():
    source = (HERE / "WRITEUP.md").read_text()
    title = source.splitlines()[0].removeprefix("# ")
    body = markdown.markdown(source, extensions=["tables", "fenced_code", "toc"])
    body = re.sub(r"<p>\{\{(\w+)\}\}</p>", lambda m: FIGURES[m[1]](), body)
    body = appendix(body)
    if "{{" in body or "[[" in body:
        raise ValueError("unfinished article markup")
    for file in re.findall(r'(?:src|poster)="(media/[^"]+)"', body):
        if not (HERE / file).is_file():
            raise FileNotFoundError(file)
    for target in re.findall('href="#([^"]+)"', body):
        if f'id="{target}"' not in body:
            raise ValueError(f"unresolved fragment {target}")
    style = (HERE / "article.css").read_text()
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · A crop game for GUI grounding</title>
<meta name="description" content="I fine-tuned a vision model with Halo to choose crops on desktop screenshots. It hit 60.85% of ScreenSpot-Pro targets in 2.03 seconds per instruction.">
<style>{style}</style></head>
<body><main><header><a href="https://whitecircle.com/halo/competition">Halo Competition</a>
<span>December 2026</span></header><article>{body}</article>
<footer><a href="#learning-where-to-look">Back to the top ↑</a></footer></main>
<script>
function reveal() {{
  const target = document.getElementById(location.hash.slice(1));
  const section = target?.closest("details");
  if (section) {{
    section.open = true;
    target.scrollIntoView();
  }}
}}
window.addEventListener("hashchange", reveal);
reveal();
</script></body></html>'''
    (HERE / "index.html").write_text(page)
    print(f"index.html: {len(page.encode()):,} bytes")


if __name__ == "__main__":
    main()

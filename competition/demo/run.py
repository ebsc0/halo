"""Plays a scripted task on a desktop with the model server's clicks, and renders the recording of it.

    run.py play   --task competition/demo/tasks/texstudio.json --server http://127.0.0.1:8000 --out <dir>
    run.py render --out <dir>

`play` opens the task's desktop (`desktop.py`), runs its setup commands, then for each instruction takes a
screenshot, asks the server (`server.py`) where to click, clicks there, and runs the step's scripted keys, if any.
It keeps every screenshot as it was sent (`<out>/screens/`), the server's answers and timings in `<out>/trace.json`,
and renders at the end. `--server stub` answers without a model (two zooms into the centre, then a click there), to
test the desktop side; its frames say STUB.

`render` draws each step's frames: the screenshot with the instruction as a caption, the model's views one after the
other (nested boxes, with the view as the model saw it in an inset), and its click. It writes them to
`<out>/frames/`, one still per step to `<out>/stills/`, and the recording to `<out>/demo.mp4` with ffmpeg. Whether a
click hit is judged by a person from the frames and written to `<out>/verdicts.json` as
`{"1": {"hit": true, "note": "...", "base_hit": false}, ...}`; once it is there, `render` shows each verdict and the
count. With `--baseline <second server>` (the untrained model with `--policy single`), `play` also asks it on each
screenshot and `render` draws its click as a blue square; that click is never performed.

A task file is JSON: `title`, `app`, `backend` (`daytona` or `browser`), `size`, `setup` (shell commands, or
`{"file": <beside the task file>, "to": <path>}` to copy a file, for `daytona`; page addresses for `browser`) and `steps`, each `{"say": <instruction>}` with optional `"keys"` (a list of
`{"type": text}` or `{"press": key}` played after the click) and `"wait"` (seconds to let the screen settle).
Runs on the laptop; the server runs on the GPU machine and is reached through a forwarded port."""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "zoom"))
import game  # noqa: E402

COLOURS = [(255, 214, 10), (255, 149, 0), (255, 69, 58), (191, 90, 242), (100, 210, 255), (48, 209, 88)]
CLICK = (255, 45, 85)
BASELINE = (64, 156, 255)
SECONDS = {"title": 4.0, "ask": 1.8, "view": 0.9, "click": 2.4, "end": 4.0}  # how long each kind of frame shows
STRIP = 270  # pixels of the caption below the screen, the same on every frame so that the video keeps one size
WORDS = {"again": "look again", "click": "click"}


def say_move(move: str) -> str:
    kind, _, n = move.partition(":")
    return WORDS.get(move) or (f"zoom {n}" if kind == "zoom" else f"sideways to {n}")


# --- play ---------------------------------------------------------------------------------------------------------

def ask(server: str, image: Image.Image, instruction: str) -> dict:
    if server == "stub":
        size, path = image.size, (5, 5)[: game.max_depth(image.size)]
        views = [list(game.window(size, path[:n])) for n in range(len(path) + 1)]
        x0, y0, x1, y1 = views[-1]
        return {"point": [(x0 + x1) / 2, (y0 + y1) / 2], "moves": [f"zoom:{n}" for n in path] + ["click"],
                "views": views, "passes": len(views), "loop_passes": len(views), "replies": [], "seconds": 0.0,
                "size": list(size), "wall_seconds": 0.0}
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    body = json.dumps({"image": base64.b64encode(buffer.getvalue()).decode(), "instruction": instruction}).encode()
    request = urllib.request.Request(f"{server}/click", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read())


def server_info(server: str) -> dict:
    if server == "stub":
        return {"model": "STUB (no model)", "adapter": None, "policy": "stub"}
    with urllib.request.urlopen(f"{server}/health", timeout=30) as response:
        return json.loads(response.read())


def play(args) -> Path:
    from desktop import open_desktop

    task = json.loads(Path(args.task).read_text())
    out = Path(args.out).expanduser()
    if (out / "trace.json").exists():
        raise SystemExit(f"{out} holds a run already; every attempt gets its own folder")
    (out / "screens").mkdir(parents=True, exist_ok=True)
    info = server_info(args.server)
    if args.baseline:
        info["baseline"] = server_info(args.baseline)
    desktop = open_desktop(task["backend"], task["size"], args.sandbox, args.keep)
    trace = {"task": task, "task_file": str(args.task), "server": info, "desktop": desktop.name,
             "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "steps": []}
    try:
        for command in task["setup"]:
            if isinstance(command, dict):  # {"file": <path beside the task file>, "to": <path on the desktop>}
                desktop.put((Path(args.task).parent / command["file"]).read_bytes(), command["to"])
                continue
            print(f"setup: {command[:100]}", flush=True)
            desktop.run(command)
        for n, step in enumerate(task["steps"], 1):
            time.sleep(step.get("wait", args.wait))
            shot = desktop.screenshot()
            shot.save(out / "screens" / f"step{n:02d}.png")
            started = time.time()
            answer = ask(args.server, shot, step["say"])
            asked = round(time.time() - started, 2)
            baseline = ask(args.baseline, shot, step["say"]) if args.baseline else None
            if answer["point"] is not None:
                desktop.click(*answer["point"])
            for key in step.get("keys", []):
                time.sleep(0.5)
                desktop.type(key["type"]) if "type" in key else desktop.press(key["press"])
            trace["steps"].append({"n": n, "say": step["say"], "keys": step.get("keys", []),
                                   "screen": f"screens/step{n:02d}.png", "answer": answer,
                                   "request_seconds": asked, **({"baseline": baseline} if baseline else {})})
            (out / "trace.json").write_text(json.dumps(trace, indent=1))
            print(f"step {n}: {step['say']!r} -> {answer['moves']} {answer['point']} "
                  f"(model {answer['seconds']} s, request {asked} s)", flush=True)
        time.sleep(args.wait)
        desktop.screenshot().save(out / "screens" / "final.png")
        trace["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        (out / "trace.json").write_text(json.dumps(trace, indent=1))
    finally:
        desktop.close()
    return out


# --- render -------------------------------------------------------------------------------------------------------

FONTS = ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def font(size: int) -> ImageFont.FreeTypeFont:
    """A font with arrows and curly quotes where the laptop has one, else Pillow's own."""
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def caption_strip(width: int, lines: list[tuple[str, int, tuple]], tag: tuple[str, tuple] | None) -> Image.Image:
    """A dark strip of text lines (text, size, colour) with an optional tag (text, colour) at the right."""
    height = max(STRIP, 40 + sum(int(size * 1.35) for _, size, _ in lines))
    strip = Image.new("RGB", (width, height), (18, 18, 22))
    draw, y = ImageDraw.Draw(strip), 20
    for text, size, colour in lines:
        draw.text((40, y), text, font=font(size), fill=colour)
        y += int(size * 1.35)
    if tag:
        text, colour = tag
        box = draw.textbbox((0, 0), text, font=font(64))
        w, h = box[2] - box[0] + 60, box[3] - box[1] + 40
        x0, y0 = width - w - 40, (height - h) // 2
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=16, fill=colour)
        draw.text((x0 + 30, y0 + 20 - box[1]), text, font=font(64), fill=(255, 255, 255))
    return strip


def stack(screen: Image.Image, strip: Image.Image) -> Image.Image:
    frame = Image.new("RGB", (screen.width, screen.height + strip.height))
    frame.paste(screen, (0, 0))
    frame.paste(strip, (0, screen.height))
    return frame


def mark(draw: ImageDraw.ImageDraw, point, scale: float = 1.0) -> None:
    """The click: a ring with a dot at its centre and four ticks."""
    x, y = point
    r = 30 * scale
    for colour, width in (((0, 0, 0), 12), (CLICK, 6)):
        draw.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=round(width * scale))
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        draw.line([x + dx * 40 * scale, y + dy * 40 * scale, x + dx * 70 * scale, y + dy * 70 * scale], fill=CLICK,
                  width=round(6 * scale))
    draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=CLICK)


def draw_views(shot: Image.Image, views: list, upto: int, point=None, baseline=None) -> Image.Image:
    """`shot` with views 1 to `upto` (the first is the whole screen) as nested boxes, the screen outside the last one
    dimmed, an inset of the last one as the model was shown it, and the click at `point`."""
    image = shot.convert("RGBA")
    last = views[upto - 1]
    whole = [0, 0, shot.width, shot.height]
    if upto > 1:
        dim = Image.new("RGBA", image.size, (0, 0, 0, 120))
        ImageDraw.Draw(dim).rectangle([round(v) for v in last], fill=(0, 0, 0, 0))
        image = Image.alpha_composite(image, dim)
    draw = ImageDraw.Draw(image)
    distinct = [k for k in range(1, upto) if views[k] != views[k - 1]]  # a look again shows the same view
    for number, k in enumerate(distinct, 1):
        box, colour = [round(v) for v in views[k]], COLOURS[(number - 1) % len(COLOURS)]
        draw.rectangle(box, outline=(0, 0, 0), width=10)
        draw.rectangle(box, outline=colour, width=6)
        draw.rectangle([box[0], box[1], box[0] + 54, box[1] + 50], fill=colour)
        draw.text((box[0] + 14, box[1] + 4), str(number), font=font(40), fill=(0, 0, 0))
    looks, k = 1, upto - 1
    while k > 0 and views[k] == views[k - 1]:  # the looks at the last view so far
        looks, k = looks + 1, k - 1
    if baseline is not None:
        x, y = baseline
        draw.rectangle([x - 22, y - 22, x + 22, y + 22], outline=(0, 0, 0), width=10)
        draw.rectangle([x - 22, y - 22, x + 22, y + 22], outline=BASELINE, width=5)
        draw.text((x + 30, y - 22), "untrained", font=font(32), fill=BASELINE, stroke_width=4, stroke_fill=(0, 0, 0))
    if point is not None:
        mark(draw, point)
    if last != whole:
        shown = game.render_size(shot.size)
        inset = shot.resize(shown, Image.LANCZOS, box=tuple(last))
        inset.thumbnail((shot.width * 0.34, shot.height * 0.34))
        if point is not None:
            scale = inset.width / (last[2] - last[0])
            mark(ImageDraw.Draw(inset), ((point[0] - last[0]) * scale, (point[1] - last[1]) * scale), 0.6)
        corners = [(40, 96), (shot.width - inset.width - 40, 96), (40, shot.height - inset.height - 40),
                   (shot.width - inset.width - 40, shot.height - inset.height - 40)]
        centre = ((last[0] + last[2]) / 2, (last[1] + last[3]) / 2)
        x0, y0 = max(corners, key=lambda c: abs(c[0] + inset.width / 2 - centre[0])
                     + abs(c[1] + inset.height / 2 - centre[1]))
        colour = COLOURS[(len(distinct) - 1) % len(COLOURS)]
        again = f", look {looks}" if looks > 1 else ""
        draw.rectangle([x0 - 8, y0 - 56, x0 + inset.width + 8, y0 + inset.height + 8], fill=colour)
        draw.text((x0 + 4, y0 - 50), f"view {len(distinct)}{again}, as shown to the model", font=font(36),
                  fill=(0, 0, 0))
        image.paste(inset, (x0, y0))
    return image.convert("RGB")


def verdict_tag(verdicts: dict, n: int):
    if str(n) not in verdicts:
        return None
    return ("HIT", (36, 160, 70)) if verdicts[str(n)]["hit"] else ("MISS", (215, 40, 40))


def render(out: Path, fps: int = 30) -> Path:
    trace = json.loads((out / "trace.json").read_text())
    verdicts = json.loads((out / "verdicts.json").read_text()) if (out / "verdicts.json").exists() else {}
    task, info, steps = trace["task"], trace["server"], trace["steps"]
    for folder in ("frames", "stills"):
        shutil.rmtree(out / folder, ignore_errors=True)
        (out / folder).mkdir()
    stub = info.get("policy") == "stub"
    model = "STUB, NO MODEL" if stub else f"{info['model'].split('/')[-1]} + our LoRA, {info.get('gpu', '')}"
    if not stub and not info.get("adapter"):
        model = f"{info['model'].split('/')[-1]}, untrained, one look"
    white, grey, yellow = (245, 245, 245), (170, 170, 178), (255, 214, 10)
    frames: list[tuple[Image.Image, float]] = []
    first = Image.open(out / steps[0]["screen"]) if steps else Image.open(out / "screens" / "final.png")
    based = any("baseline" in step for step in steps)
    title = [(f"{task['title']}, in {task['app']} (an application the model was not trained on)", 56, white),
             (f"Model: {model}. Per step: one screenshot of {first.width}x{first.height} and one instruction.", 36,
              grey),
             ("Boxes: the views the model zooms into, one call per pass. Red ring: its click, which is performed."
              + (" Blue square: the untrained model's one look." if based else ""), 36, grey),
             ("Every step of this attempt is shown, hit or miss; hits are judged by hand from these frames.", 36, grey)]
    frames.append((stack(first, caption_strip(first.width, title, None)), SECONDS["title"]))
    for step in steps:
        shot, answer, n = Image.open(out / step["screen"]), step["answer"], step["n"]
        head = f"Step {n}/{len(steps)}:  \u201c{step['say']}\u201d"
        frames.append((stack(shot, caption_strip(shot.width, [(head, 60, white), ("asking the model ...", 36, grey)],
                                                  None)), SECONDS["ask"]))
        views, moves = answer["views"], answer["moves"]
        for k in range(2, len(views) + 1):
            played = "  \u2192  ".join(say_move(m) for m in moves[: k - 1])
            frames.append((stack(draw_views(shot, views, k), caption_strip(shot.width, [(head, 60, white),
                                                                                          (played, 40, yellow)], None)),
                           SECONDS["view"]))
        played = "  \u2192  ".join(say_move(m) for m in moves)
        where = "no point written" if answer["point"] is None else f"click at ({answer['point'][0]:.0f}, " \
                                                                   f"{answer['point'][1]:.0f})"
        keys = "".join(f", then typed \u201c{k['type']}\u201d" if "type" in k else f", then pressed {k['press']}"
                       for k in step["keys"])
        cost = f"{answer['passes']} calls, {answer['loop_passes']} passes, model time {answer['seconds']:.1f} s"
        note = verdicts.get(str(n), {}).get("note", "")
        lines = [(head, 60, white), (f"{played}   |   {where}{keys}", 40, yellow),
                 (f"{cost}" + (f"   |   {note}" if note else ""), 34, grey)]
        base = step.get("baseline")
        if base:
            judged = verdicts.get(str(n), {}).get("base_hit")
            said = "" if judged is None else ("  (hit)" if judged else "  (miss)")
            at = "no point" if base["point"] is None else f"({base['point'][0]:.0f}, {base['point'][1]:.0f})"
            lines.append((f"Untrained model, one look at the whole screen (blue square, not performed): {at}{said}",
                          34, BASELINE))
        frame = stack(draw_views(shot, views, len(views), answer["point"], base and base["point"]),
                      caption_strip(shot.width, lines, verdict_tag(verdicts, n)))
        frame.save(out / "stills" / f"step{n:02d}.png")
        frames.append((frame, SECONDS["click"]))
    final = Image.open(out / "screens" / "final.png")
    if verdicts and len(verdicts) >= len(steps):
        hits = sum(verdicts[str(s["n"])]["hit"] for s in steps)
        summary = f"{hits} of {len(steps)} steps hit in this attempt (judged by hand)"
    else:
        summary = "the screen after the last step"
    seconds = sum(s["answer"]["seconds"] for s in steps)
    real = sum(s["request_seconds"] for s in steps) / max(1, len(steps))
    end = [(f"{task['title']}: {summary}", 56, white),
           (f"Model time {seconds:.0f} s over {len(steps)} steps ({sum(s['answer']['passes'] for s in steps)} calls); "
            f"a step took {real:.1f} s in real time with the upload. Each frame of this video is held for a fixed time.",
            36, grey),
           ("Captions are drawn after the run; the model saw only the plain screenshots.", 36, grey)]
    if based and verdicts and all("base_hit" in verdicts.get(str(s["n"]), {}) for s in steps):
        base_hits = sum(verdicts[str(s["n"])]["base_hit"] for s in steps)
        end.insert(1, (f"Untrained model, one look at the same screenshots: {base_hits} of {len(steps)} would have hit.",
                       40, BASELINE))
    frames.append((stack(final, caption_strip(final.width, end, None)), SECONDS["end"]))
    listing = []
    for k, (frame, duration) in enumerate(frames):
        name = f"f{k:03d}.png"
        frame.save(out / "frames" / name)
        listing.append(f"file '{name}'\nduration {duration}")
    listing.append(f"file 'f{len(frames) - 1:03d}.png'")  # the concat demuxer drops the last duration otherwise
    (out / "frames" / "list.txt").write_text("\n".join(listing) + "\n")
    video = out / "demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    str(out / "frames" / "list.txt"), "-vf", f"scale=1920:-2:flags=lanczos,fps={fps},format=yuv420p",
                    "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", str(video)], check=True)
    total = sum(d for _, d in frames)
    print(f"{video}: {len(frames)} frames, {total:.0f} s; stills in {out / 'stills'}", flush=True)
    return video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play", help="play a task and render it")
    p.add_argument("--task", required=True)
    p.add_argument("--server", required=True, help="the server's address, or `stub` to test without a model")
    p.add_argument("--out", required=True, help="a new folder for this attempt")
    p.add_argument("--baseline", help="a second server (the untrained model, one look) asked on the same screenshots; "
                   "its click is drawn, never performed")
    p.add_argument("--sandbox", help="daytona: attach to this sandbox (kept) instead of creating one")
    p.add_argument("--keep", action="store_true", help="daytona: keep the sandbox it creates")
    p.add_argument("--wait", type=float, default=2.0, help="seconds to let the screen settle before a screenshot")
    r = sub.add_parser("render", help="render the frames and the recording of a played task")
    r.add_argument("--out", required=True)
    args = parser.parse_args()
    out = play(args) if args.command == "play" else Path(args.out).expanduser()
    render(out)


if __name__ == "__main__":
    main()

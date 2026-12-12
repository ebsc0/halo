"""A small HTTP server that answers clicks with the trained model, for the computer-use demo (`run.py`).

It loads the model and its adapter once, as the eval does (`competition/eval/screenspot_pro.py`, `load_clicker`), and
plays the eval's own `zoom` policy on each screenshot it is sent, with the likeliest move and the likeliest click
(`--moves greedy --click greedy` in the eval). `--policy single` answers with one look at the whole screen instead,
for the untrained model's baseline.

    POST /click  {"image": <PNG, base64>, "instruction": "Open the Statistics menu"}
    ->  {"point": [x, y], "moves": ["zoom:5", "again", "click"], "views": [[left, top, right, bottom], ...],
         "passes": 3, "loop_passes": 4, "replies": ["5", "=", "(412, 288)"], "seconds": 2.1}

`point` is in the screenshot's pixels, or null when the model wrote no point; `views` holds the view of each call, in
the screenshot's pixels. GET /health answers `{"ok": true}` once the model is loaded. Standard library only, so it runs
in Halo's image as it is. From the root of the checkout, inside the image, on one GPU:

    python competition/demo/server.py --model thinkingmachines/TML-d24-varloop-research \\
        --adapter /mnt/halo/runs/b-r64-s2/out/checkpoint-1719 --port 8000

On a rented machine set up by `competition/jobs/vm/setup.sh`, `bash serve.sh <name> <port> <server.py args>` starts it
in the image on the host's network; the laptop reaches it through `ssh -N -L <port>:127.0.0.1:<port> <machine>`."""

import argparse
import base64
import functools
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import screenspot_pro as ssp  # noqa: E402  (it puts competition/zoom on the path)

# The zoom policy also records whether each view holds the item's true box. A live screen has no known target, so
# the server gives it an empty box and drops those fields (`in_view`, `lost`) from its answer.
NO_TARGET = [0, 0, 0, 0]


def play(clicker: ssp.Clicker, policy: str, passes: int, image: Image.Image, instruction: str) -> dict:
    """One answer of the model on `image`: its click in the screenshot's pixels and the views it looked at."""
    item = {"instruction": instruction, "bbox": NO_TARGET}
    if policy == "zoom":
        played = ssp.zoom(clicker, image, item, passes, 0, looks="model", moves_by="greedy")
    else:
        played = ssp.POLICIES[policy](clicker, image, item, passes, 0)
    calls = played["calls"]
    point = played["point"]
    return {"point": None if point is None else [round(v, 1) for v in point],
            "moves": played.get("moves", ["click"]), "views": [call["view"] for call in calls],
            "passes": played.get("passes", 1), "loop_passes": played.get("loop_passes", passes),
            "replies": [call["text"] for call in calls], "seconds": round(sum(call["seconds"] for call in calls), 3),
            "size": list(image.size)}


def handler(answer, info: dict) -> type[BaseHTTPRequestHandler]:
    """A request handler that serves `answer(image, instruction) -> dict` one request at a time."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"ok": True, **info})
            else:
                self._send(404, {"error": f"no such path {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/click":
                self._send(404, {"error": f"no such path {self.path}"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                image = Image.open(io.BytesIO(base64.b64decode(body["image"]))).convert("RGB")
                instruction = str(body["instruction"]).strip()
                if not instruction:
                    raise ValueError("an empty instruction")
            except (KeyError, TypeError, ValueError, OSError) as error:
                self._send(400, {"error": f"a request is {{image: PNG in base64, instruction}}: {error}"})
                return
            started = time.time()
            with lock:
                answered = answer(image, instruction)
            answered["wall_seconds"] = round(time.time() - started, 3)
            print(f"{instruction!r} on {image.size}: {answered['moves']} -> {answered['point']} "
                  f"in {answered['wall_seconds']} s", flush=True)
            self._send(200, answered)

        def log_message(self, *_) -> None:  # the line `do_POST` prints is the log
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="thinkingmachines/TML-d24-varloop-research", help="hub id or local path")
    parser.add_argument("--adapter", help="a PEFT LoRA adapter directory, merged into the model; none for the base")
    parser.add_argument("--policy", choices=("zoom", "single"), default="zoom")
    parser.add_argument("--passes", type=int, default=1, help="single: passes through the looped layers")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    clicker, env = ssp.load_clicker(args.model, args.model, args.adapter, "eager", sample=False)
    info = {"model": args.model, "adapter": args.adapter, "policy": args.policy, "passes": args.passes,
            "gpu": env["gpu"], "load_seconds": env["load_seconds"]}
    answer = functools.partial(play, clicker, args.policy, args.passes)
    server = HTTPServer((args.host, args.port), handler(answer, info))
    print(f"serving {info} on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

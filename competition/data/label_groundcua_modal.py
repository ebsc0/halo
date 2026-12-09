"""Runs `label_groundcua.py` on a CPU container on Modal, so that it outlives the laptop's connection. The keys are
read from the local environment and passed as secrets of this run only. From the root of the checkout, with `.env`
loaded: `modal run --detach competition/data/label_groundcua_modal.py`. Rows land on the `halo-runs` volume at
`labels/groundcua_ember_<tag>.jsonl`."""

import os
import subprocess
import time
from pathlib import Path

import modal

SCRATCH = "/mnt/halo"
FILES = ("label_groundcua", "rewrite_pilot", "jev_checks")

app = modal.App("groundcua-labels")
image = modal.Image.debian_slim(python_version="3.12").pip_install("pillow", "huggingface_hub")
for name in FILES:
    image = image.add_local_file(str(Path(__file__).with_name(f"{name}.py")), f"/root/{name}.py")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secret = modal.Secret.from_dict({key: os.environ.get(key, "") for key in ("META_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN")})


@app.function(image=image, cpu=8, memory=16384, volumes={SCRATCH: volume}, secrets=[secret], timeout=20 * 3600)
def run(train_screens: int, workers: int, tag: str) -> str:
    folder = Path(SCRATCH, "labels")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"groundcua_ember_{tag}.jsonl"
    log = folder / f"groundcua_ember_{tag}.log"
    with log.open("a") as handle:
        process = subprocess.Popen(["python", "/root/label_groundcua.py", "--out", str(out), "--cache", str(folder / "cache"),
                                    "--train-screens", str(train_screens), "--workers", str(workers)],
                                   cwd="/root", stdout=handle, stderr=subprocess.STDOUT)
        while process.poll() is None:
            time.sleep(60)
            volume.commit()
    volume.commit()
    return f"exit {process.returncode}"


@app.local_entrypoint()
def main(train_screens: int = 20000, workers: int = 10, tag: str = "v0") -> None:
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", run.spawn(train_screens, workers, tag).object_id)

"""Runs the labelling scripts on a CPU container on Modal, so that they outlive the laptop's connection. The keys are
read from the local environment and passed as secrets of this run only. From the root of the checkout, with `.env`
loaded: `modal run --detach competition/data/label_groundcua_modal.py` for the first pass (`label_groundcua.py`), and
with `--stage refine` for the second (`refine_labels.py`: swap, then reword) or `--stage lengthen` for the longer
instructions. Rows land on the `halo-runs` volume under `labels/`, as `groundcua_ember_<tag>.jsonl`, `..._swaps.jsonl`,
`..._reworded.jsonl` and `..._long.jsonl`."""

import os
import subprocess
import time
from pathlib import Path

import modal

SCRATCH = "/mnt/halo"
FILES = ("label_groundcua", "refine_labels", "rewrite_pilot", "jev_checks")

app = modal.App("groundcua-labels")
image = modal.Image.debian_slim(python_version="3.12").pip_install("pillow", "huggingface_hub")
for name in FILES:
    image = image.add_local_file(str(Path(__file__).with_name(f"{name}.py")), f"/root/{name}.py")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secret = modal.Secret.from_dict({key: os.environ.get(key, "") for key in ("META_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN")})


@app.function(image=image, cpu=8, memory=16384, volumes={SCRATCH: volume}, secrets=[secret], timeout=20 * 3600)
def run(commands: list, log_name: str) -> str:
    """Runs the commands one after the other, stops at the first that fails, and saves the volume every minute."""
    Path(SCRATCH, "labels").mkdir(parents=True, exist_ok=True)
    with Path(SCRATCH, "labels", log_name).open("a") as handle:
        for command in commands:
            process = subprocess.Popen(command, cwd="/root", stdout=handle, stderr=subprocess.STDOUT)
            while process.poll() is None:
                time.sleep(60)
                volume.commit()
            if process.returncode:
                break
    volume.commit()
    return f"exit {process.returncode}"


@app.local_entrypoint()
def main(stage: str = "label", train_screens: int = 20000, workers: int = 10, tag: str = "v0") -> None:
    folder = f"{SCRATCH}/labels"
    raw, shared = f"{folder}/groundcua_ember_{tag}.jsonl", ["--cache", f"{folder}/cache", "--workers", str(workers)]
    if stage == "label":
        commands = [["python", "/root/label_groundcua.py", "--out", raw, "--train-screens", str(train_screens), *shared]]
    elif stage == "refine":
        swaps = f"{folder}/groundcua_ember_{tag}_swaps.jsonl"
        commands = [["python", "/root/refine_labels.py", "swap", "--labels", raw, "--out", swaps, *shared],
                    ["python", "/root/refine_labels.py", "reword", "--labels", raw, "--swaps", swaps,
                     "--out", f"{folder}/groundcua_ember_{tag}_reworded.jsonl", *shared]]
    elif stage == "lengthen":
        commands = [["python", "/root/refine_labels.py", "lengthen", "--labels", raw,
                     "--swaps", f"{folder}/groundcua_ember_{tag}_swaps.jsonl",
                     "--out", f"{folder}/groundcua_ember_{tag}_long.jsonl", *shared]]
    else:
        raise SystemExit(f"unknown stage {stage!r}: use label, refine or lengthen")
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", run.spawn(commands, f"groundcua_ember_{tag}_{stage}.log").object_id)

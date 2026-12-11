"""Runs the labelling scripts on a CPU container on Modal, so that they outlive the laptop's connection. The keys are
read from the local environment and passed as secrets of this run only. From the root of the checkout, with `.env`
loaded: `modal run --detach competition/data/label_groundcua_modal.py` for the first pass (`label_groundcua.py`), and
with `--stage refine` for the second (`refine_labels.py`: swap, then reword) or `--stage lengthen` for the longer
instructions. `--stage more` draws two more elements on each training screen, and `--stage more-refine` rewords and
lengthens their phrases, after a rerun of `more` for the items that failed; `--after <log>` waits until that run
has finished; `--limit` runs a trial of that many items into `labels/trials/`. Rows land on the `halo-runs`
volume under `labels/`, as `groundcua_ember_<tag>.jsonl`, `..._swaps.jsonl`, `..._reworded.jsonl`, `..._long.jsonl`,
`..._more.jsonl`, `..._more_reworded.jsonl` and `..._more_long.jsonl`."""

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
def run(commands: list, log_name: str, after: str = "") -> str:
    """Runs the commands one after the other, stops at the first that fails, and saves the volume every minute. With
    `after`, it first waits until that log under `labels/` says its run finished."""
    while after and "finished:" not in Path(SCRATCH, "labels", after).read_text():
        time.sleep(60)
        volume.reload()
    Path(SCRATCH, "labels", "trials").mkdir(parents=True, exist_ok=True)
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
def main(stage: str = "label", train_screens: int = 20000, workers: int = 10, tag: str = "v0", limit: int = 0,
         longest_count: int = 2000, after: str = "") -> None:
    folder = f"{SCRATCH}/labels"
    raw, shared = f"{folder}/groundcua_ember_{tag}.jsonl", ["--cache", f"{folder}/cache", "--workers", str(workers)]
    swaps, more = f"{folder}/groundcua_ember_{tag}_swaps.jsonl", f"{folder}/groundcua_ember_{tag}_more"
    if limit:
        more, shared = f"{folder}/trials/groundcua_ember_{tag}_more-limit{limit}", [*shared, "--limit", str(limit)]
    if stage == "label":
        commands = [["python", "/root/label_groundcua.py", "--out", raw, "--train-screens", str(train_screens), *shared]]
    elif stage == "refine":
        swaps = f"{folder}/groundcua_ember_{tag}_swaps.jsonl"
        commands = [["python", "/root/refine_labels.py", "swap", "--labels", raw, "--out", swaps, *shared],
                    ["python", "/root/refine_labels.py", "reword", "--labels", raw, "--swaps", swaps,
                     "--out", f"{folder}/groundcua_ember_{tag}_reworded.jsonl", *shared]]
    elif stage == "more":
        commands = [["python", "/root/refine_labels.py", "more", "--labels", raw, "--swaps", swaps,
                     "--plan", f"{folder}/cache/plan-seed7-{train_screens}.json", "--out", f"{more}.jsonl", *shared]]
    elif stage == "more-refine":  # `more` first, which redoes only the items that failed
        commands = [["python", "/root/refine_labels.py", "more", "--labels", raw, "--swaps", swaps,
                     "--plan", f"{folder}/cache/plan-seed7-{train_screens}.json", "--out", f"{more}.jsonl", *shared],
                    ["python", "/root/refine_labels.py", "reword", "--labels", raw, "--rows", f"{more}.jsonl",
                     "--out", f"{more}_reworded.jsonl", *shared],
                    ["python", "/root/refine_labels.py", "lengthen", "--labels", raw, "--rows", f"{more}.jsonl",
                     "--longest-count", str(longest_count), "--out", f"{more}_long.jsonl", *shared]]
    elif stage == "lengthen":
        commands = [["python", "/root/refine_labels.py", "lengthen", "--labels", raw,
                     "--swaps", f"{folder}/groundcua_ember_{tag}_swaps.jsonl",
                     "--out", f"{folder}/groundcua_ember_{tag}_long.jsonl", *shared]]
    else:
        raise SystemExit(f"unknown stage {stage!r}: use label, refine, lengthen, more or more-refine")
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    log = f"groundcua_ember_{tag}_{stage}" + (f"-limit{limit}" if limit else "") + ".log"
    print("spawned", run.spawn(commands, log, after).object_id)

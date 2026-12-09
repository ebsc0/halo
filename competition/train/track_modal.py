"""Mirrors a training run's log to an experiment tracker while the run goes on, without touching the run: a small
CPU container on Modal reads `runs/<tag>/train.log` from the `halo-runs` volume every minute and logs each of the
trainer's metric lines (loss, gradient norm, learning rate) at its step. Evaluation points written to
`runs/<tag>/evals.jsonl` as `{"step": 250, "name": "dev300/zoom", "value": 0.61}` are logged too. The tracker is
Weights & Biases (`--to wandb`, needs WANDB_API_KEY) or a private Trackio dashboard in a Hugging Face Space
(`--to trackio --space <user/space>`, needs HF_TOKEN and a plan that hosts such a Space); the key is read from the
local environment and passed as a secret of this job.
`modal run --detach competition/train/track_modal.py --tag a --entity <entity> --project halo-competition`"""

import ast
import json
import os
import re
import time
from pathlib import Path

import modal

SCRATCH = Path("/mnt/halo")
CONFIG = Path(__file__).with_name("varloop-views-lora.yaml")
KEPT = ("loss", "grad_norm", "learning_rate", "epoch")

app = modal.App("varloop-track")
image = modal.Image.debian_slim(python_version="3.12").pip_install("trackio", "wandb")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secret = modal.Secret.from_dict({key: os.environ.get(key, "") for key in ("HF_TOKEN", "WANDB_API_KEY")})


def metric_lines(text: str) -> list[dict]:
    """The trainer's metric lines of a log, each with its step, read off the progress bar's total."""
    totals = re.findall(r"\d+/(\d+) \[", text)
    total, found = (int(totals[-1]) if totals else 0), []
    for line in re.split(r"[\r\n]+", text):
        if not (line.startswith("{'loss'") and line.rstrip().endswith("}")):
            continue
        values = ast.literal_eval(line.strip())
        row = {key: float(values[key]) for key in KEPT if key in values}
        row["step"] = round(row["epoch"] * total)
        found.append(row)
    return found


@app.function(image=image, cpu=0.25, memory=1024, volumes={str(SCRATCH): volume}, secrets=[secret], timeout=20 * 3600)
def follow(tag: str, to: str, entity: str, project: str, space: str, every: int, config: dict) -> str:
    run_dir = SCRATCH / "runs" / tag
    rows = SCRATCH / "trainset" / "v1" / "rows_train.json"
    volume.reload()
    if rows.exists():  # the record `warmup_modal.py::rows` wrote: how many rows, by move and by looks
        config = {**config, "rows": {k: v for k, v in json.loads(rows.read_text()).items() if k != "command"}}
    if to == "wandb":
        import wandb as tracker

        tracker.init(entity=entity, project=project, name=f"warmup-{tag}", id=f"warmup-{tag}", resume="allow",
                     config=config)
        # Evaluation points arrive after later training steps, so each family of metrics has its own step axis.
        for family in ("train", "eval"):
            tracker.define_metric(f"{family}/step")
            tracker.define_metric(f"{family}/*", step_metric=f"{family}/step")

        def log(family: str, metrics: dict, step: int) -> None:
            tracker.log({f"{family}/step": step, **{f"{family}/{key}": value for key, value in metrics.items()}})
    elif to == "trackio":
        import trackio as tracker

        tracker.init(project=project, name=f"warmup-{tag}", space_id=space, private=True, resume="allow",
                     config=config, auto_log_gpu=False)

        def log(family: str, metrics: dict, step: int) -> None:
            tracker.log({f"{family}/{key}": value for key, value in metrics.items()}, step=step)
    else:
        raise ValueError(f"unknown tracker {to!r}: use wandb or trackio")
    logged, points = -1, 0  # the last step logged, and the evaluation points logged
    while True:
        volume.reload()
        train_log, evals, done = run_dir / "train.log", run_dir / "evals.jsonl", (run_dir / "exit.json").exists()
        for row in metric_lines(train_log.read_text(errors="replace")) if train_log.exists() else []:
            if row["step"] > logged:
                log("train", {key: value for key, value in row.items() if key != "step"}, row["step"])
                logged = row["step"]
        lines = evals.read_text().splitlines() if evals.exists() else []
        for line in lines[points:]:
            point = json.loads(line)
            log("eval", {point["name"]: point["value"]}, point["step"])
        points = len(lines)
        if done:
            tracker.finish()
            return f"run {tag} ended; last step logged {logged}, {points} evaluation points"
        time.sleep(every)


@app.local_entrypoint()
def main(tag: str, entity: str = "", project: str = "halo-competition", to: str = "wandb", space: str = "",
         every: int = 60) -> None:
    import subprocess

    # The run's settings, for the tracker's config panel: the flat keys of the training config and the commit.
    settings = dict(line.split("#")[0].split(":", 1) for line in CONFIG.read_text().splitlines()
                    if re.match(r"^[a-z_]+: *[^ #]", line))
    config = {key: value.strip().strip("'\"") for key, value in settings.items()}
    config["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    config.update({"run_tag": tag, "track": "ft-inkling", "method": "crop game, supervised warm-up, one image per pass"})
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", follow.spawn(tag, to, entity, project, space, every, config).object_id)

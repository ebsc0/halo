"""Launches the supervised warm-up on Modal: Halo's SFT with one image per pass (`sft_views.py`) on the rows of the
crop game, with this checkout mounted over the Halo image's own.

- `modal run competition/train/warmup_modal.py::rows` builds `trainset/v1/rows_train.jsonl` on the `halo-runs`
  volume with `rows.py` and checks every row against its game: the images exist, a row shows one view, a zoom or a
  sideways step goes to a window that holds the target, and a click lands inside it.
- `modal run --detach competition/train/warmup_modal.py::train --tag a` trains into `runs/<tag>/` on the volume and
  saves it every five minutes. `--max-steps 3` is a dry run, and `--resume` carries on from the newest checkpoint.
  The run logs to Weights & Biases through Halo, as run `<tag>` of `--project`: WANDB_API_KEY is read from the
  local environment and passed as a secret of the job. `--no-track` logs nowhere. `--extra "--lora_r=64
  --lora_alpha=128"` passes further settings to Halo's SFT."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

CONFIG = "competition/train/varloop-views-lora.yaml"
SCRATCH = Path("/mnt/halo")
TRAINSET = SCRATCH / "trainset" / "v1"
ROWS = TRAINSET / "rows_train.jsonl"  # the config's dataset
LEFT_OUT = {"Blender", "PyCharm", "VSCode"}  # applications the training data shares with ScreenSpot-Pro
IGNORE = [".git", ".env", ".venv", ".pytest_cache", "**/__pycache__", "halo_competition_*.md", "checkpoints"]

app = modal.App("varloop-warmup")
checkout = str(Path(__file__).resolve().parents[2]) if modal.is_local() else "/workspace"
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{SCRATCH}/hf",
          "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets", "TMPDIR": f"{SCRATCH}/tmp", "HALO_DATA_ROOT": str(SCRATCH)})
    .add_local_dir(checkout, "/workspace", ignore=IGNORE)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
tracker_key = modal.Secret.from_dict({"WANDB_API_KEY": os.environ.get("WANDB_API_KEY", "")})


def check_rows(rows_path: Path, episodes_path: Path) -> dict:
    """Every row against the game it came from. Raises on the first row that breaks a rule."""
    sys.path.insert(0, "/workspace/competition/zoom")
    import game
    import moves

    games = {}
    with episodes_path.open() as lines:
        for line in lines:
            one = json.loads(line)
            games[one["id"]] = one
    counts = {"rows": 0, "by_move": {}, "by_images": {}, "applications": set()}
    with rows_path.open() as lines:
        for line in lines:
            row = json.loads(line)
            game_id, _, k = row["id"].rpartition("-")
            one, step = games[game_id], games[game_id]["passes"][int(k) - 1]
            size, box, path = one["canvas"]["size"], one["target"]["box"], tuple(step["path"])
            parts = row["prompt"][0]["content"]
            images = [part["image"] for part in parts if part["type"] == "image"]
            move, point = moves.move_of(row["prompt"][1]["content"][0]["text"])
            kind, _, n = move.partition(":")
            problems = [
                one["split"] != "train" and "not a training game",
                one["app"] in LEFT_OUT and "an application shared with the benchmark",
                not 1 <= len(images) <= 3 and "more than three looks",
                len(set(images)) != 1 and "more than one view",
                not Path(images[0]).is_file() and f"no file {images[0]}",
                kind == "zoom" and not game.holds(game.window(size, (*path, int(n))), box) and "a zoom off the target",
                kind == "side" and not game.holds(game.window(size, (*path[:-1], int(n))), box) and "a step off the target",
                kind in ("zoom", "again", "click") and not game.holds(game.window(size, path), box)
                and "the target is not in view",
            ]
            if kind == "click":
                x, y = game.to_screen(size, path, point)
                problems.append(not (box[0] - 1 <= x <= box[2] + 1 and box[1] - 1 <= y <= box[3] + 1) and "a click off the target")
                problems.append(not (0 <= point[0] < one["render"][0] and 0 <= point[1] < one["render"][1]) and "a click off the view")
            if any(problems):
                raise ValueError(f"row {row['id']}: {[p for p in problems if p]}")
            counts["rows"] += 1
            counts["by_move"][kind] = counts["by_move"].get(kind, 0) + 1
            counts["by_images"][len(images)] = counts["by_images"].get(len(images), 0) + 1
            counts["applications"].add(one["app"])
    counts["applications"] = len(counts["applications"])
    return counts


@app.function(image=image, cpu=4, memory=16384, volumes={str(SCRATCH): volume}, timeout=3600)
def build_rows(rows_per_game: int, again_weight: float, seed: int) -> dict:
    command = ["python", "competition/train/rows.py", "--episodes", str(TRAINSET / "episodes_train.jsonl"),
               "--out", str(ROWS), "--image-root", str(TRAINSET), "--rows-per-game", str(rows_per_game),
               "--again-weight", str(again_weight), "--seed", str(seed)]
    subprocess.run(command, cwd="/workspace", check=True)
    record = {"command": command[1:], **check_rows(ROWS, TRAINSET / "episodes_train.jsonl")}
    ROWS.with_suffix(".json").write_text(json.dumps(record, indent=1))
    volume.commit()
    return record


@app.function(image=image, gpu="H200", cpu=8, memory=49152, volumes={str(SCRATCH): volume}, secrets=[tracker_key],
              timeout=14 * 3600)
def run_training(tag: str, max_steps: int, resume: bool, project: str, extra: list[str]) -> int:
    run = SCRATCH / "runs" / tag
    run.mkdir(parents=True, exist_ok=True)
    (SCRATCH / "tmp").mkdir(exist_ok=True)
    config = Path("/workspace", CONFIG).read_text()
    if project:  # Halo takes a tracker from the config file only, so the run gets its own copy that names it
        if "\nreport_to: none\n" not in config:
            raise ValueError(f"{CONFIG} no longer says `report_to: none`")
        config = config.replace("\nreport_to: none\n", "\nreport_to: wandb\n")
        os.environ.update({"WANDB_RUN_ID": tag, "WANDB_RESUME": "allow"})  # a resumed job carries on the same run
    (run / "config.yaml").write_text(config)
    command = ["python", "competition/train/sft_views.py", str(run / "config.yaml"), f"--output_dir={run}/out"]
    command += [f"--project_name={project}", f"--run_name={tag}"] if project else []
    command += [f"--max_steps={max_steps}", "--logging_steps=1"] if max_steps else []
    command += ["--resume_from_checkpoint=true"] if resume else []
    command += extra
    with (run / "train.log").open("a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n")
        log.flush()
        process = subprocess.Popen(command, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            time.sleep(300 if not max_steps else 30)
            volume.commit()
    (run / "exit.json").write_text(json.dumps({"exit": process.returncode, "command": command}))
    volume.commit()
    return process.returncode


@app.local_entrypoint()
def rows(rows_per_game: int = 1, again_weight: float = 0.25, seed: int = 7) -> None:
    print(json.dumps(build_rows.remote(rows_per_game, again_weight, seed), indent=1))


@app.local_entrypoint()
def train(tag: str, max_steps: int = 0, resume: bool = False, project: str = "halo-competition",
          track: bool = True, extra: str = "") -> None:
    if track and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not set: load .env first, or pass --no-track to log nowhere")
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", run_training.spawn(tag, max_steps, resume, project if track else "", extra.split()).object_id)

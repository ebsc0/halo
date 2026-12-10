"""Launches training runs on Modal: Halo's SFT (`sft_views.py`) or Halo's offline GRPO (`grpo_views.py`), both with one
image per pass, on the crop game's data, with this checkout mounted over the Halo image's own.

- `modal run competition/train/warmup_modal.py::rows` builds `trainset/<--trainset>/<--name>.jsonl` on the
  `halo-runs` volume with `rows.py` (v1 and `rows_train` by default; it never overwrites a rows file) and checks
  every row against its game: the images exist, a row shows one view, a zoom or a
  sideways step goes to a window that holds the target, and a click lands inside it.
- `modal run --detach competition/train/warmup_modal.py::train --tag a` trains into `runs/<tag>/` on the volume and
  saves it every five minutes. `--script sft` (the default) or `--script grpo` picks the trainer, `--config <path in
  the repo>` its config (by default `varloop-views-lora.yaml` or `varloop-grpo-lora.yaml`), `--dataset <path on the
  volume>` the data in place of the config's own, and `--init-adapter <path on the volume>` starts the LoRA from a
  saved adapter. `--max-steps 3` is a dry run, and `--resume` carries on from the run's newest checkpoint, whose own
  adapter it restores in place of `--init-adapter`'s. The run logs to Weights & Biases through Halo, as run `<tag>`
  of `--project`: WANDB_API_KEY is read from the local environment and passed as a secret of the job. `--no-track`
  logs nowhere. `--extra "--lora_r=64 --lora_alpha=128"` passes further settings to Halo."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

CONFIG = "competition/train/varloop-views-lora.yaml"
SCRIPTS = {"sft": ("competition/train/sft_views.py", CONFIG),
           "grpo": ("competition/train/grpo_views.py", "competition/train/varloop-grpo-lora.yaml")}
SCRATCH = Path("/mnt/halo")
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
def build_rows(trainset: str, name: str, rows_per_game: int, again_weight: float, seed: int, exclude: str,
               limit: int) -> dict:
    root = SCRATCH / "trainset" / trainset
    out = root / f"{name}.jsonl"
    if out.exists():
        raise ValueError(f"{out} exists: a run may be reading it, so pick another --name")
    command = ["python", "competition/train/rows.py", "--episodes", str(root / "episodes_train.jsonl"),
               "--out", str(out), "--image-root", str(root), "--rows-per-game", str(rows_per_game),
               "--again-weight", str(again_weight), "--seed", str(seed), "--limit", str(limit)]
    command += ["--exclude", exclude] if exclude else []
    subprocess.run(command, cwd="/workspace", check=True)
    record = {"command": command[1:], **check_rows(out, root / "episodes_train.jsonl")}
    if exclude:  # no row of the earlier run may come back
        earlier = {json.loads(line)["id"] for line in open(exclude)}
        record["rows_also_in_exclude"] = sum(json.loads(line)["id"] in earlier for line in out.open())
        if record["rows_also_in_exclude"]:
            raise ValueError(f"{record['rows_also_in_exclude']} rows of {out} are also in {exclude}")
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    volume.commit()
    return record


def run_config(source: str, track: bool, dataset: str) -> str:
    """The run's own copy of the config `source`: naming the tracker, which Halo takes from the config file only, and
    `dataset` in place of the config's one dataset. Raises where the config holds neither as this expects."""
    config = Path("/workspace", source).read_text()
    if track:
        if "\nreport_to: none\n" not in config:
            raise ValueError(f"{source} no longer says `report_to: none`")
        config = config.replace("\nreport_to: none\n", "\nreport_to: wandb\n")
    if dataset:
        if not Path(dataset).is_file():
            raise ValueError(f"--dataset {dataset} is not a file on the volume")
        blocks = re.findall(r"^dataset:\n((?:- .*\n)+)", config, flags=re.MULTILINE)
        if len(blocks) != 1 or blocks[0].count("\n") != 1:
            raise ValueError(f"{source} must name one dataset, as `dataset:` and one `- <path>` line, to replace it")
        config = config.replace(f"dataset:\n{blocks[0]}", f"dataset:\n- {dataset}\n")
    return config


@app.function(image=image, gpu="H200", cpu=8, memory=49152, volumes={str(SCRATCH): volume}, secrets=[tracker_key],
              timeout=14 * 3600)
def run_training(tag: str, max_steps: int, resume: bool, project: str, extra: list[str], script: str = "sft",
                 config: str = "", init_adapter: str = "", dataset: str = "", launch: str = "") -> int:
    run = SCRATCH / "runs" / tag
    run.mkdir(parents=True, exist_ok=True)
    (SCRATCH / "tmp").mkdir(exist_ok=True)
    # Modal runs a job again from the start when it preempts its container. The launch id tells that apart from a
    # new launch under a tag that is taken: the first carries on from the newest checkpoint, the second is refused.
    out, mark = run / "out", run / "launch.json"
    again = mark.exists() and json.loads(mark.read_text())["launch"] == launch
    if out.exists() and any(out.iterdir()) and not (resume or again):
        raise ValueError(f"runs/{tag} holds another run: pick a new --tag, or pass --resume to carry it on")
    if again and not any(out.glob("checkpoint-*")):
        shutil.rmtree(out, ignore_errors=True)  # preempted before its first checkpoint: start again
    resume = resume or (again and any(out.glob("checkpoint-*")))
    mark.write_text(json.dumps({"launch": launch}))
    entry, default_config = SCRIPTS[script]
    if init_adapter and not Path(init_adapter, "adapter_model.safetensors").is_file():
        raise ValueError(f"--init-adapter {init_adapter} holds no adapter_model.safetensors")
    (run / "config.yaml").write_text(run_config(config or default_config, bool(project), dataset))
    if project:
        os.environ.update({"WANDB_RUN_ID": tag, "WANDB_RESUME": "allow"})  # a resumed job carries on the same run
    command = ["python", entry, str(run / "config.yaml"), f"--output_dir={run}/out"]
    command += [f"--init_adapter={init_adapter}"] if init_adapter else []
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
def rows(trainset: str = "v1", name: str = "rows_train", rows_per_game: int = 1, again_weight: float = 0.25,
         seed: int = 7, exclude: str = "", limit: int = 0) -> None:
    record = build_rows.remote(trainset, name, rows_per_game, again_weight, seed, exclude, limit)
    print(json.dumps(record, indent=1))


@app.local_entrypoint()
def train(tag: str, max_steps: int = 0, resume: bool = False, project: str = "halo-competition",
          track: bool = True, extra: str = "", script: str = "sft", config: str = "", init_adapter: str = "",
          dataset: str = "", launch: str = "") -> None:
    if script not in SCRIPTS:
        raise SystemExit(f"--script is one of {sorted(SCRIPTS)}, not {script!r}")
    if config and not Path(checkout, config).is_file():
        raise SystemExit(f"--config {config} is not a file of the checkout")
    if track and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not set: load .env first, or pass --no-track to log nowhere")
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    call = run_training.spawn(tag, max_steps, resume, project if track else "", extra.split(), script, config,
                              init_adapter, dataset, launch or uuid.uuid4().hex)  # --launch: to test a restart
    print("spawned", call.object_id)

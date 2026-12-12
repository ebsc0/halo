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
import subprocess
import sys
import uuid
from pathlib import Path

import modal

SCRATCH = Path("/mnt/halo")
IGNORE = [".git", ".env", ".venv", ".pytest_cache", "**/__pycache__", "halo_competition_*.md", "checkpoints"]

app = modal.App("varloop-warmup")
checkout = str(Path(__file__).resolve().parents[2]) if modal.is_local() else "/workspace"
sys.path.insert(0, str(Path(checkout) / "competition" / "train"))
from train_run import SCRIPTS, check_rows, run_logged, training_command  # noqa: E402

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
        earlier = {json.loads(line)["id"] for line in Path(exclude).read_text().splitlines()}
        record["rows_also_in_exclude"] = sum(json.loads(line)["id"] in earlier for line in out.open())
        if record["rows_also_in_exclude"]:
            raise ValueError(f"{record['rows_also_in_exclude']} rows of {out} are also in {exclude}")
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    volume.commit()
    return record


@app.function(image=image, gpu="H200", cpu=8, memory=49152, volumes={str(SCRATCH): volume}, secrets=[tracker_key],
              timeout=14 * 3600)
def run_training(tag: str, max_steps: int, resume: bool, project: str, extra: list[str], script: str = "sft",
                 config: str = "", init_adapter: str = "", dataset: str = "", launch: str = "") -> int:
    (SCRATCH / "tmp").mkdir(exist_ok=True)
    run = SCRATCH / "runs" / tag
    command = training_command(run, tag, max_steps, resume, project, extra, script, config, init_adapter, dataset,
                               launch)
    return run_logged(command, run, tick=volume.commit, every=300 if not max_steps else 30)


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

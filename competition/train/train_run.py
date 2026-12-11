"""What a training run's launchers share (`warmup_modal.py` on Modal, `hf_train.py` on Hugging Face Jobs): the checks of
a rows file against its games, the run's own copy of its config, the decision to start, resume or refuse a run
directory, and the training process with its log. Standard library only, so a launcher imports it anywhere."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
CONFIG = "competition/train/varloop-views-lora.yaml"
SCRIPTS = {"sft": ("competition/train/sft_views.py", CONFIG),
           "grpo": ("competition/train/grpo_views.py", "competition/train/varloop-grpo-lora.yaml")}
LEFT_OUT = {"Blender", "PyCharm", "VSCode"}  # applications the training data shares with ScreenSpot-Pro


def check_rows(rows_path: Path, episodes_path: Path) -> dict:
    """Every row against the game it came from. Raises on the first row that breaks a rule."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "zoom"))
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


def run_config(source: str, track: bool, dataset: str) -> str:
    """The run's own copy of the config `source`: naming the tracker, which Halo takes from the config file only, and
    `dataset` in place of the config's one dataset. Raises where the config holds neither as this expects."""
    config = Path(CHECKOUT, source).read_text()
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


def training_command(run: Path, tag: str, max_steps: int, resume: bool, project: str, extra: list[str], script: str,
                     config: str, init_adapter: str, dataset: str, launch: str) -> list[str]:
    """The command that trains run `tag` in the directory `run` (its output in `run/out`), after its own copy of the
    config is written. A launch id that `run/launch.json` already holds is the same launch started again (a platform
    rerun after a preemption): it carries on from the newest checkpoint. Another launch under a taken tag is refused
    unless `resume`."""
    run.mkdir(parents=True, exist_ok=True)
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
    command = ["python", entry, str(run / "config.yaml"), f"--output_dir={out}"]
    command += [f"--init_adapter={init_adapter}"] if init_adapter else []
    command += [f"--project_name={project}", f"--run_name={tag}"] if project else []
    command += [f"--max_steps={max_steps}", "--logging_steps=1"] if max_steps else []
    command += ["--resume_from_checkpoint=true"] if resume else []
    return command + extra


def run_logged(command: list[str], run: Path, tick=None, every: int = 300) -> int:
    """`command` in the checkout, its output appended to `run/train.log`, `tick()` every `every` seconds and at the
    end (a launcher's save), and its exit code in `run/exit.json`."""
    with (run / "train.log").open("a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n")
        log.flush()
        process = subprocess.Popen(command, cwd=CHECKOUT, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            time.sleep(every)
            if tick is not None:
                tick()
    (run / "exit.json").write_text(json.dumps({"exit": process.returncode, "command": command}))
    if tick is not None:
        tick()
    return process.returncode

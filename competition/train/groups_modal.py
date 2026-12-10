"""Runs `groups.py` on Modal, detached, on the unmodified Halo 1.3.0 image. There are `--containers` H200 containers
with `--processes` copies of the model each (default 2; two copies fit in 141 GB), and every process plays a shard of
the targets. A CPU container starts them, waits for them and merges the shards into `groups.jsonl` and `stats.json`.
The samples land on the volume `halo-runs` under `rl/<round>/`. From the root of the checkout:
`modal run --detach competition/train/groups_modal.py --round smoke --adapter runs/a/out/checkpoint-1000 --targets 40`
A rerun with the same settings resumes. `--merge-only` merges what the shards hold."""

import contextlib
import subprocess
import sys
import time
from pathlib import Path

import modal

SCRATCH = "/mnt/halo"
CODE = "/root/competition"
EPISODES = f"{SCRATCH}/trainset/v1/episodes_train.jsonl"
TILES = f"{SCRATCH}/labels/cache/hf"  # the GroundCUA download cache of the labelling and training-set runs
HERE = Path(__file__).resolve().parent
FILES = ("eval/screenspot_pro.py", "zoom/game.py", "zoom/moves.py", "data/build_trainset.py", "train/rows.py",
         "train/groups.py", "jobs/varloop_passes_base.py")

app = modal.App("rl-groups")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": f"{SCRATCH}/hf", "TMPDIR": f"{SCRATCH}/tmp",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
for name in FILES:
    image = image.add_local_file(str(HERE.parent / name), f"{CODE}/{name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", cpu=8, memory=32768, volumes={SCRATCH: volume}, timeout=12 * 3600)
def play(argv: list, out: str, shards: list, total: int) -> list:
    """Shards `shards` of `total`, one process each, side by side; saves the volume every minute."""
    Path(SCRATCH, "tmp").mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        logs = [stack.enter_context(Path(out, f"log-shard{k}of{total}.txt").open("a")) for k in shards]
        processes = [subprocess.Popen([*argv, "--shard", f"{k}/{total}"], stdout=log, stderr=subprocess.STDOUT)
                     for k, log in zip(shards, logs, strict=True)]
        while any(process.poll() is None for process in processes):
            time.sleep(60)
            volume.commit()
    volume.commit()
    return [process.returncode for process in processes]


@app.function(image=image, cpu=2, memory=8192, volumes={SCRATCH: volume}, timeout=13 * 3600)
def launch(argv: list, out: str, containers: int, processes: int, merge_only: bool) -> str:
    Path(out).mkdir(parents=True, exist_ok=True)
    volume.commit()
    total = containers * processes
    calls = [] if merge_only else [play.spawn(argv, out, list(range(c * processes, (c + 1) * processes)), total)
                                   for c in range(containers)]
    codes = []
    for call in calls:
        try:
            codes.append(call.get())
        except Exception as error:  # noqa: BLE001 - a shard that failed leaves its targets; the merge counts the rest
            codes.append(repr(error)[:200])
    volume.reload()
    sys.path.insert(0, f"{CODE}/train")
    import groups

    stats = groups.merge(Path(out))
    volume.commit()
    return f"exit codes {codes}; {stats['targets']} targets, {stats['groups_kept']} groups kept in {out}"


@app.local_entrypoint()
def main(round: str, adapter: str, targets: int = 40, containers: int = 1, processes: int = 2, group: int = 6,
         pass_cost: float = 0.02, seed: int = 0, merge_only: bool = False) -> None:
    out = f"{SCRATCH}/rl/{round}"
    argv = ["python", f"{CODE}/train/groups.py", "--episodes", EPISODES, "--out", out, "--tile-cache", TILES,
            "--adapter", str(Path(SCRATCH, adapter)), "--targets", str(targets), "--group", str(group),
            "--pass-cost", str(pass_cost), "--seed", str(seed)]
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", launch.spawn(argv, out, containers, processes, merge_only).object_id, "->", out)

"""Runs `build_trainset.py` on Modal CPU containers: `plan` on one container, `render` on `--shards` containers at
once, then `stats`. It reads the raw labels and the GroundCUA download cache of the labelling runs from the
`halo-runs` volume (`labels/`) and writes the set to the volume under `--out`, with one log per step in `logs/`.
From the root of the checkout, with `.env` loaded:
`modal run --detach competition/data/build_trainset_modal.py --out trainset/pilot --limit 200 --shards 2` (pilot)
`modal run --detach competition/data/build_trainset_modal.py --out trainset/v1 --shards 24 --plan-flags "--long"`
`modal run --detach competition/data/build_trainset_modal.py --out trainset/v2 --base trainset/v1` (the second draw)
Flags of `plan` go in `--plan-flags`, as one string. A rerun skips every view already on the volume, and with
`--base` a view of the base set is copied from it."""

import os
import shlex
import subprocess
from pathlib import Path

import modal

SCRATCH = "/mnt/halo"
LABELS, CACHE = f"{SCRATCH}/labels", f"{SCRATCH}/labels/cache/hf"
HERE = Path(__file__).resolve().parent

app = modal.App("trainset-build")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("pillow", "huggingface_hub")
         .add_local_file(str(HERE / "build_trainset.py"), "/root/data/build_trainset.py")
         .add_local_file(str(HERE.parent / "zoom" / "game.py"), "/root/zoom/game.py"))
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


@app.function(image=image, cpu=8, memory=16384, volumes={SCRATCH: volume}, secrets=[secret], timeout=6 * 3600)
def step(args: list, log_name: str) -> str:
    """One step of build_trainset.py, its output in the step's log on the volume. Fails when the step fails."""
    out = Path(SCRATCH, args[args.index("--out") + 1])
    (out / "logs").mkdir(parents=True, exist_ok=True)
    volume.reload()
    with (out / "logs" / log_name).open("a") as handle:
        code = subprocess.run(["python", "/root/data/build_trainset.py", *args], stdout=handle,
                              stderr=subprocess.STDOUT).returncode
    volume.commit()
    if code:
        raise RuntimeError(f"{args[0]} exited {code}: see {out}/logs/{log_name}")
    return log_name


@app.function(image=image, cpu=1, memory=1024, volumes={SCRATCH: volume}, timeout=12 * 3600)
def build(out: str, limit: int, shards: int, plan_flags: str, base: str = "") -> str:
    shared, based = ["--out", f"{SCRATCH}/{out}", "--cache", CACHE], ["--base", f"{SCRATCH}/{base}"] if base else []
    plan = ["plan", *shared, "--labels", LABELS, "--workers", "32", *based, *shlex.split(plan_flags)]
    step.remote(plan + (["--limit", str(limit)] if limit else []), "plan.log")
    list(step.starmap([(["render", *shared, *based, "--shard", str(i), "--shards", str(shards)], f"render-{i:03d}.log")
                       for i in range(shards)]))
    step.remote(["stats", *shared], "stats.log")
    return f"built {out}"


@app.local_entrypoint()
def main(out: str = "trainset/v0", limit: int = 0, shards: int = 24, plan_flags: str = "", base: str = "") -> None:
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", build.spawn(out, limit, shards, plan_flags, base).object_id)

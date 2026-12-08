"""Runs one of the OpenRouter measurement scripts of this folder on a CPU container on Modal, so that it outlives
the laptop's connection. The OpenRouter key is read from the local environment and passed as a secret of this run
only. From the root of the checkout, with `.env` loaded:
`modal run --detach competition/jobs/screenspot_pro_openrouter_modal.py --script recursive_crop_ceiling`."""

import os
import subprocess
import time
from pathlib import Path

import modal

SCRATCH = "/mnt/halo"
SCRIPTS = ("screenspot_pro_openrouter", "recursive_crop_ceiling")

app = modal.App("inkling-screenspot-pro-openrouter")
image = modal.Image.debian_slim(python_version="3.12").pip_install("pillow")
for name in SCRIPTS:
    image = image.add_local_file(str(Path(__file__).with_name(f"{name}.py")), f"/root/{name}.py")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secret = modal.Secret.from_dict({"OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY", "")})


@app.function(image=image, cpu=4, memory=16384, volumes={SCRATCH: volume}, secrets=[secret], timeout=6 * 3600)
def run(script: str, limit: int, workers: int, tag: str) -> str:
    assert script in SCRIPTS, script
    Path(SCRATCH, "ssp").mkdir(parents=True, exist_ok=True)
    out = f"{SCRATCH}/ssp/{script}-{tag}.jsonl"
    process = subprocess.Popen(["python", f"/root/{script}.py", "--limit", str(limit), "--workers", str(workers),
                                "--out", out, "--cache", f"{SCRATCH}/ssp/cache"], cwd="/root")
    while process.poll() is None:
        time.sleep(60)
        volume.commit()
    volume.commit()
    return f"exit {process.returncode}: {sum(1 for _ in open(out)) if Path(out).exists() else 0} rows in {out}"


@app.local_entrypoint()
def main(script: str = "screenspot_pro_openrouter", limit: int = 1581, workers: int = 12, tag: str = "base") -> None:
    # `spawn`, not `remote`: a call that the local process waits on is cancelled when that process loses its
    # connection, even under `modal run --detach`.
    call = run.spawn(script, limit, workers, tag)
    print("spawned", call.object_id)

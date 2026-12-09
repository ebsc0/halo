"""Runs `screenspot_pro.py` on Modal, detached, on the unmodified Halo 1.3.0 image: one H200 container per seed, in
which `--processes` copies of the model each play a shard of the items. A batch-1 decode leaves the GPU idle between
kernels, so with views of about 1,000 tokens (`single`, `oracle-zoom`) `--processes 2` takes the time of one process
and halves the cost, with the same clicks. Two 53 GB copies fit in the H200's 141 GB, but not with a full-size view's
eager attention: run `full` with one process. A CPU container fetches the items' screenshots to the volume, starts
the seeds, waits for them and writes `results.json` over all of them. Rows, logs and results land on the volume
`halo-runs` under `ssp/eval/<tag>/<policy>-p<passes>/`. From the root of the checkout:

    modal run --detach competition/eval/screenspot_pro_modal.py --tag dev300 --policy single --passes 3 --seeds 3 \\
        --processes 2 --ids ~/halo-competition-work/eval/dev300_ids.json

then `modal volume get halo-runs ssp/eval/dev300 <local dir>`. `--limit N` runs a subset, `--minutes` stops each
seed's container after that long (a rerun resumes it), `--model` names the model and `--adapter` a LoRA directory on
the volume (`/mnt/halo/...`)."""

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

SCRATCH = "/mnt/halo"
CODE = "/root/competition"
MODEL = "thinkingmachines/TML-d24-varloop-research"
HERE = Path(__file__).resolve().parent

app = modal.App("ssp-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": f"{SCRATCH}/hf", "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets", "TMPDIR": f"{SCRATCH}/tmp",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(str(HERE / "screenspot_pro.py"), f"{CODE}/eval/screenspot_pro.py")
    .add_local_file(str(HERE.parent / "zoom" / "game.py"), f"{CODE}/zoom/game.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", cpu=8, memory=98304, volumes={SCRATCH: volume}, timeout=8 * 3600)
def play_seed(argv: list, out: str, seed: int, shards: int) -> list:
    """One seed, its items split over `shards` processes side by side. Saves the volume every minute, so a stopped
    container loses at most a minute of rows."""
    Path(SCRATCH, "tmp").mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        logs = [stack.enter_context(Path(out, f"log-s{seed}-shard{k}of{shards}.txt").open("a")) for k in range(shards)]
        processes = [subprocess.Popen([*argv, "--only-seed", str(seed), "--shard", f"{k}/{shards}"], stdout=log,
                                      stderr=subprocess.STDOUT) for k, log in enumerate(logs)]
        while any(process.poll() is None for process in processes):
            time.sleep(60)
            volume.commit()
    volume.commit()
    return [process.returncode for process in processes]


@app.function(image=image, cpu=2, memory=8192, volumes={SCRATCH: volume}, timeout=9 * 3600)
def launch(argv: list, out: str, ids: list, limit: int, seeds: int, processes: int) -> str:
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # its log file stays open, and an open file on the volume stops a reload
    from huggingface_hub import snapshot_download

    sys.path.insert(0, f"{CODE}/eval")
    import screenspot_pro as ssp

    Path(out).mkdir(parents=True, exist_ok=True)
    ids_file = None
    if ids:
        ids_file = f"{out}/ids.json"
        Path(ids_file).write_text(json.dumps(ids))
        argv = [*argv, "--ids", ids_file]
    items = ssp.select(ssp.load_items(), ids_file, limit or None)
    snapshot_download(ssp.SSP, repo_type="dataset", revision=ssp.SSP_REVISION,
                      allow_patterns=[f"images/{item['img_filename']}" for item in items])
    volume.commit()
    calls = [play_seed.spawn(argv, out, seed, processes) for seed in range(seeds)]
    codes = []
    for call in calls:
        try:
            codes.append(call.get())
        except Exception as error:  # noqa: BLE001 - a seed that failed leaves its rows; the report counts what is there
            codes.append(repr(error)[:200])
    volume.reload()
    results = ssp.report(Path(out), items, seeds)
    volume.commit()
    return f"exit codes {codes}; complete seeds {results['complete_seeds']}; {out}/results.json"


@app.local_entrypoint()
def main(tag: str, policy: str, passes: int = 3, seeds: int = 3, model: str = MODEL, adapter: str = "",
         ids: str = "", limit: int = 0, attn: str = "eager", minutes: float = 120.0, processes: int = 1) -> None:
    out = f"{SCRATCH}/ssp/eval/{tag}/{policy}-p{passes}{'' if attn == 'eager' else '-' + attn}"
    argv = ["python", f"{CODE}/eval/screenspot_pro.py", "--model", model, "--policy", policy, "--passes", str(passes),
            "--seeds", str(seeds), "--attn", attn, "--out", out, "--max-minutes", str(minutes)]
    argv += ["--adapter", adapter] if adapter else []
    argv += ["--limit", str(limit)] if limit else []
    id_list = json.loads(Path(ids).expanduser().read_text()) if ids else []
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    print("spawned", launch.spawn(argv, out, id_list, limit, seeds, processes).object_id, "->", out)

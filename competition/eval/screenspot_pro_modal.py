"""Runs `screenspot_pro.py` on Modal, detached, on the unmodified Halo 1.3.0 image: one H200 container per seed, in
which `--processes` copies of the model each play a shard of the items. A batch-1 decode leaves the GPU idle between
kernels, so with views of about 1,000 tokens (`single`, `oracle-zoom`) `--processes 2` takes the time of one process
and halves the cost, with the same clicks. Two 53 GB copies fit in the H200's 141 GB, but not with a full-size view's
eager attention: run `full` with one process. `--pack` plays every seed in one container, seed after seed, which
saves the start of the others (about 2.5 minutes each), and `--containers N` splits each seed (or the pack) over N
containers, for the wall time; `--only-seed S` plays seed S alone, to finish one that died. A CPU container fetches
the items' screenshots to the volume, starts the seeds, waits for them and writes `results.json` over all of them.
Rows, logs and results land on the volume `halo-runs` under `ssp/eval/<tag>/<policy>-p<passes>/`. From the root of
the checkout:

    modal run --detach competition/eval/screenspot_pro_modal.py --tag dev300 --policy single --passes 3 --seeds 3 \\
        --processes 2 --ids ~/halo-competition-work/eval/dev300_ids.json

then `modal volume get halo-runs ssp/eval/dev300 <local dir>`. `--data trainset/v1/episodes_dev.jsonl` scores the
targets of an episodes file on the volume in place of the benchmark, with the GroundCUA tiles of the volume's cache.
`--limit N` runs a subset, `--minutes` stops each seed's container after that long (a rerun resumes it), `--model`
names the model and `--adapter` a LoRA directory on the volume (`/mnt/halo/...`). A finished run is logged to Weights &
Biases (project `halo-competition`, job type `eval`, group: the training run's tag or `base`, name
`<data>-<policy>-<checkpoint or base>`) with WANDB_API_KEY read from the local environment and passed as a secret of
the job; `--no-track` logs nowhere, and `--log-only` logs a finished run again without playing. `--looks` and
`--moves` are the options of `zoom`, whose results land under `zoom-looks<looks>-<moves>/`, `--looks` and `--depth`
those of `click-zoom` (`click-zoom-d<depth>-l<looks>/`), and `--click greedy`
decodes answers by argmax (a `-clickgreedy` suffix)."""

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
TILES = f"{SCRATCH}/labels/cache/hf"  # the GroundCUA download cache of the labelling and training-set runs
PROJECT = "halo-competition"
HERE = Path(__file__).resolve().parent

app = modal.App("ssp-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": f"{SCRATCH}/hf", "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets", "TMPDIR": f"{SCRATCH}/tmp",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(str(HERE / "screenspot_pro.py"), f"{CODE}/eval/screenspot_pro.py")
    .add_local_file(str(HERE.parent / "zoom" / "game.py"), f"{CODE}/zoom/game.py")
    .add_local_file(str(HERE.parent / "zoom" / "moves.py"), f"{CODE}/zoom/moves.py")
    .add_local_file(str(HERE.parent / "data" / "build_trainset.py"), f"{CODE}/data/build_trainset.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
tracker_key = modal.Secret.from_dict({"WANDB_API_KEY": os.environ.get("WANDB_API_KEY", "")})


# Memory is billed at the larger of the request and the use, so the request stays low.
@app.function(image=image, gpu="H200", cpu=8, memory=32768, volumes={SCRATCH: volume}, timeout=8 * 3600)
def play_seed(argv: list, out: str, seed: int | None, shards: list, total: int) -> list:
    """Shards `shards` of `total` of one seed (every seed when `seed` is None), one process each, side by side. Saves
    the volume every minute, so a stopped container loses at most a minute of rows."""
    Path(SCRATCH, "tmp").mkdir(parents=True, exist_ok=True)
    only = [] if seed is None else ["--only-seed", str(seed)]
    with contextlib.ExitStack() as stack:
        logs = [stack.enter_context(Path(out, f"log-s{'all' if seed is None else seed}-shard{k}of{total}.txt")
                                    .open("a")) for k in shards]
        processes = [subprocess.Popen([*argv, *only, "--shard", f"{k}/{total}"], stdout=log,
                                      stderr=subprocess.STDOUT) for k, log in zip(shards, logs, strict=True)]
        while any(process.poll() is None for process in processes):
            time.sleep(60)
            volume.commit()
    volume.commit()
    return [process.returncode for process in processes]


def track(results: dict, run: dict) -> str:
    """Logs a finished eval to Weights & Biases: its settings as config, its numbers as summary."""
    import wandb

    over, cost = results["over_seeds"], results["cost"]
    summary = {"accuracy": over["overall"]["mean"] / 100, "accuracy_sd": over["overall"]["std"],
               "seeds": over["overall"]["seeds"], "items": results["items"],
               "seconds_per_item": cost["seconds_per_item"], "wall_seconds_per_item": cost["wall_seconds_per_item"],
               "image_tokens_per_item": cost["image_tokens_per_item"], "calls_per_item": cost["calls_per_item"]}
    for key in results["keys"]:
        summary |= {f"accuracy/{key}/{value}": spread["mean"] / 100 for value, spread in over[key].items()}
    if game := cost.get("game"):
        n = results["items"] * over["overall"]["seeds"]
        summary |= {"lost_target": game["lost_target"] / n, "missed_click": game["missed_click"] / n,
                    "passes_per_item": game["passes_per_item"], "loop_passes_per_item": game["loop_passes_per_item"],
                    **{f"moves/{kind}": count / n for kind, count in game["moves"].items()}}
    tags = ["diagnostic"] if "label" in results else []
    wandb_run = wandb.init(project=PROJECT, job_type="eval", group=run["group"], name=run["name"], tags=tags,
                           config={**results["config"], **run, "label": results.get("label", "result")})
    wandb_run.summary.update(summary)
    url = wandb_run.url
    wandb_run.finish()
    return url


@app.function(image=image, cpu=2, memory=8192, volumes={SCRATCH: volume}, secrets=[tracker_key], timeout=9 * 3600)
def launch(argv: list, out: str, data: str, ids: list, limit: int, seeds: int, processes: int, pack: bool,
           run: dict, log_only: bool, containers: int = 1, only_seed: int = -1) -> str:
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
    source = ssp.load_source(data, TILES)
    items = ssp.select(source.items, ids_file, limit or None)
    if data == "screenspot-pro" and not log_only:  # the tiles of an episodes file are in the volume's cache already
        snapshot_download(ssp.SSP, repo_type="dataset", revision=ssp.SSP_REVISION,
                          allow_patterns=[f"images/{item['img_filename']}" for item in items])
    volume.commit()
    total = containers * processes
    calls = [] if log_only else [play_seed.spawn(argv, out, seed, list(range(c * processes, (c + 1) * processes)),
                                                 total)
                                 for seed in ([None] if pack else [only_seed] if only_seed >= 0 else range(seeds))
                                 for c in range(containers)]
    codes = []
    for call in calls:
        try:
            codes.append(call.get())
        except Exception as error:  # noqa: BLE001 - a seed that failed leaves its rows; the report counts what is there
            codes.append(repr(error)[:200])
    volume.reload()
    results = ssp.report(Path(out), items, seeds, source.keys)
    volume.commit()
    logged = track(results, {**run, "items": len(items)}) if run["track"] and results["over_seeds"] else "not logged"
    return f"exit codes {codes}; complete seeds {results['complete_seeds']}; {out}/results.json; {logged}"


@app.local_entrypoint()
def main(tag: str, policy: str, passes: int = 3, seeds: int = 3, model: str = MODEL, adapter: str = "",
         data: str = "screenspot-pro", ids: str = "", limit: int = 0, attn: str = "eager", minutes: float = 120.0,
         processes: int = 1, pack: bool = False, looks: str = "model", moves: str = "sample",
         click: str = "sample", data_name: str = "", track: bool = True, log_only: bool = False,
         depth: int = 1, containers: int = 1, only_seed: int = -1, forbid_moves: bool = False) -> None:
    played = {"zoom": f"zoom-looks{looks}-{moves}",
              "click-zoom": f"click-zoom-d{depth}-l{looks}{'-clickonly' if forbid_moves else ''}"}.get(
        policy, f"{policy}-p{passes}")
    suffix = ("" if attn == "eager" else f"-{attn}") + ("" if click == "sample" else f"-click{click}")
    out = f"{SCRATCH}/ssp/eval/{tag}/{played}{suffix}"
    argv = ["python", f"{CODE}/eval/screenspot_pro.py", "--model", model, "--policy", policy, "--passes", str(passes),
            "--seeds", str(seeds), "--attn", attn, "--click", click, "--out", out, "--max-minutes", str(minutes)]
    argv += ["--adapter", adapter] if adapter else []
    argv += ["--looks", looks, "--moves", moves] if policy == "zoom" else []
    argv += ["--looks", looks, "--depth", str(depth)] if policy == "click-zoom" else []
    argv += ["--forbid-moves"] if policy == "click-zoom" and forbid_moves else []
    if data != "screenspot-pro":
        data = str(Path(SCRATCH, data))
        argv += ["--data", data, "--tile-cache", TILES]
    argv += ["--limit", str(limit)] if limit else []
    id_list = json.loads(Path(ids).expanduser().read_text()) if ids else []
    if track and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not set: load .env first, or pass --no-track to log nowhere")
    step = adapter.rstrip("/").rsplit("checkpoint-", 1)[1] if "checkpoint-" in adapter else ""
    group = Path(adapter).parts[Path(adapter).parts.index("runs") + 1] if "/runs/" in adapter else "base"
    data_name = data_name or ("ssp" if data == "screenspot-pro" else "gcua_dev") + str(len(id_list) or limit or "all")
    label = (played + suffix).replace("-", "_")
    run = {"group": group, "name": f"{data_name}-{label}-{f'ckpt{step}' if step else 'base'}",
           "checkpoint_step": int(step) if step else 0, "adapter": adapter, "data_name": data_name, "track": track,
           "processes": processes, "pack": pack, "containers": containers}
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    call = launch.spawn(argv, out, data, id_list, limit, seeds, processes, pack, run, log_only, containers, only_seed)
    print("spawned", call.object_id, "->", out, "as", run["name"])

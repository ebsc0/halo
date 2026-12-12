"""Stage the crop game's training data in the private Hugging Face dataset repo `ebsco/groundcua-crop-game`.

The data lives on the private bucket `ebsco/halo-runs` (mounted at `/mnt/halo` in the jobs). The repo gets the
episode files, the rows and RL groups as trained on (image paths start with `/mnt/halo/`), the label files, and
every image the rows and groups name, packed as tar shards of about 500 MB under `views/`, with `views/index.jsonl`
(one line per image: `path` inside the tar, which is the path after `/mnt/halo/`, and `shard`). An image named by
both rows files is in a round-1 shard only. The repo stays private: this script makes nothing public.

Actions:
- `run` (on a cloud machine): copies the bucket files, writes `views/index.jsonl` (the plan; a rerun reads it back
  from the repo), then builds the shards one by one (download from the bucket, tar, upload, check the uploaded
  size and SHA-256, delete). It skips files and shards already in the repo, so a rerun resumes. It backs off on
  HTTP 429 and server errors.
- `check` (on a cloud machine): the index names exactly the distinct images of the four files, every shard is in
  the repo, `--samples` random images extracted from the uploaded tars are byte-identical to the bucket's, and the
  repo is private.
- `local` (on the laptop): uploads `README.md` (a copy of `competition/writeup/cards/DATASET_CARD.md`) and the label
  files the bucket lacks, from `~/halo-competition-work/labels/raw/`, and compares all label files with the local
  ones by SHA-256.
- `sandbox up|start|tail|exec|down` (on the laptop): a Daytona CPU sandbox (`daytona-medium`: 2 CPU, 4 GB, 8 GB
  disk) that runs `run` or `check`. HF_TOKEN goes in only as an environment variable of the command.

Laptop: `set -a && source .env && set +a && uv run --no-config --no-project --with "huggingface_hub>=1.8.0"
--with "daytona[v0-sdk]" python competition/data/stage_dataset.py sandbox up` (then `start`, `tail`, `exec check`,
`down`). Sandbox: `pip install "huggingface_hub>=1.8.0"`; `HF_TOKEN=... python stage_dataset.py run`.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "ebsco/halo-runs"
REPO = "ebsco/groundcua-crop-game"
ROOT = "/mnt/halo/"
SHARD_BYTES = 500_000_000
LABELS = ["groundcua_ember_v0.jsonl", "groundcua_ember_v0_long.jsonl", "groundcua_ember_v0_more.jsonl",
          "groundcua_ember_v0_more_long.jsonl", "groundcua_ember_v0_more_reworded.jsonl",
          "groundcua_ember_v0_reworded.jsonl", "groundcua_ember_v0_swaps.jsonl"]
LABELS_IN_BUCKET = {"groundcua_ember_v0.jsonl", "groundcua_ember_v0_more.jsonl", "groundcua_ember_v0_more_long.jsonl",
                    "groundcua_ember_v0_more_reworded.jsonl", "groundcua_ember_v0_swaps.jsonl"}
FILES = {  # repo path: bucket path
    "episodes/v2/episodes_train.jsonl": "trainset/v2/episodes_train.jsonl",
    "episodes/v2/episodes_dev.jsonl": "trainset/v2/episodes_dev.jsonl",
    "rows/rows_round1.jsonl": "trainset/v1/rows_train.jsonl",
    "rows/rows_round2.jsonl": "rows/s2/rows_s2.jsonl",
    "rl/groups.jsonl": "rl/r1/merged/groups.jsonl",
    "rl/groups_like.jsonl": "rl/r1/merged/groups_like.jsonl",
    **{f"labels/{name}": f"labels/{name}" for name in sorted(LABELS_IN_BUCKET)},
}
# Shard groups in order: an image goes to the first group whose files name it.
GROUPS = [("round1", ["rows/rows_round1.jsonl"]), ("round2", ["rows/rows_round2.jsonl"]),
          ("rl", ["rl/groups.jsonl", "rl/groups_like.jsonl"])]
INDEX = "views/index.jsonl"
WORK = Path(os.environ.get("STAGE_WORK", "/home/daytona/work"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def retry(what, fn, tries=12):
    """Call `fn`, backing off on HTTP 429, 408, 409, 412, server errors and errors without a status (network, xet).
    Any other 4xx is raised at once."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001  (classified below; everything unknown is retried)
            response = getattr(e, "response", None)
            status = getattr(response, "status_code", None)
            if status is not None and status < 500 and status not in (408, 409, 412, 429):
                raise
            wait = min(900, 20 * 2**attempt)
            if status == 429 and response is not None and response.headers.get("Retry-After", "").isdigit():
                wait = max(wait, int(response.headers["Retry-After"]))
            if attempt == tries - 1:
                raise
            log(f"{what}: {type(e).__name__} {status}: {str(e)[:300]}; retry {attempt + 1} in {wait} s")
            time.sleep(wait)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def images(obj):
    """Every image path a row or group names, in order."""
    if isinstance(obj, dict):
        if obj.get("type") == "image":
            yield obj["image"]
        for v in obj.values():
            yield from images(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from images(v)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def distinct_images(path):
    out = set()
    with open(path) as f:
        for line in f:
            out.update(images(json.loads(line)))
    bad = [p for p in out if not p.startswith(ROOT)]
    if bad:
        raise ValueError(f"{path}: {len(bad)} image paths do not start with {ROOT}, e.g. {bad[0]}")
    return {p[len(ROOT):] for p in out}


def same_as_repo(info, local):
    """Whether a repo file (a `RepoFile`) holds the bytes of a local file: by SHA-256 for LFS and xet files, by the
    git blob id for small ones."""
    if info.size != os.path.getsize(local):
        return False
    if info.lfs is not None:
        return info.lfs.sha256 == sha256(local)
    h = hashlib.sha1(b"blob %d\0" % info.size)
    h.update(Path(local).read_bytes())
    return info.blob_id == h.hexdigest()


def repo_files(api):
    return set(retry("list repo", lambda: api.list_repo_files(REPO, repo_type="dataset")))


def upload_checked(api, local, path_in_repo, message):
    """Upload one file and check that the repo holds it with the same size and SHA-256."""
    digest, size = sha256(local), os.path.getsize(local)
    retry(f"upload {path_in_repo}", lambda: api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                                                            repo_id=REPO, repo_type="dataset", commit_message=message))
    [info] = retry(f"info {path_in_repo}", lambda: api.get_paths_info(REPO, [path_in_repo], repo_type="dataset"))
    if not same_as_repo(info, local):
        raise RuntimeError(f"{path_in_repo}: the repo copy (size {info.size}) differs from the local file ({size}, {digest})")
    return digest, size


def plan(meta, sizes):
    """Shards in order, each `(name, [paths])`, about SHARD_BYTES each; `sizes` maps a bucket path to its bytes."""
    seen, shards = set(), []
    for group, files in GROUPS:
        paths = sorted(set().union(*(distinct_images(meta / f) for f in files)) - seen)
        seen.update(paths)
        current, total = [], 0
        for p in paths:
            if current and total + sizes[p] > SHARD_BYTES:
                shards.append((f"{group}-{len([s for s in shards if s[0].startswith(group + '-')]):03d}", current))
                current, total = [], 0
            current.append(p)
            total += sizes[p]
        if current:
            shards.append((f"{group}-{len([s for s in shards if s[0].startswith(group + '-')]):03d}", current))
    return shards


def bucket_info(api, paths):
    infos = {}
    for i in range(0, len(paths), 5000):
        batch = paths[i:i + 5000]
        infos.update({b.path: b for b in retry("paths-info", lambda b=batch: list(api.get_bucket_paths_info(BUCKET, b)))})
    missing = [p for p in paths if p not in infos]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not in the bucket, e.g. {missing[0]}")
    return infos


def download(api, infos, dest):
    """Download bucket files into `dest` (keeping their paths), redoing only files missing or of the wrong size."""
    def todo():
        return [(infos[p], dest / p) for p in infos if not ((dest / p).is_file() and (dest / p).stat().st_size == infos[p].size)]
    for _ in range(8):
        files = todo()
        if not files:
            return
        retry(f"download {len(files)} files to {dest.name}", lambda f=files: api.download_bucket_files(BUCKET, f))
    raise RuntimeError(f"{dest}: {len(todo())} files still missing after 8 rounds")


def build_shard(api, name, paths):
    t0 = time.time()
    dest = WORK / "views" / name
    infos = bucket_info(api, paths)
    download(api, infos, dest)
    t1 = time.time()
    tar_path = WORK / f"{name}.tar"
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tar:
        for p in paths:  # sorted, with fixed metadata, so a rebuild gives the same bytes
            info = tarfile.TarInfo(p)
            info.size, info.mode, info.mtime = infos[p].size, 0o644, 0
            with open(dest / p, "rb") as f:
                tar.addfile(info, f)
    shutil.rmtree(dest)
    with tarfile.open(tar_path) as tar:
        names = tar.getnames()
    if names != paths:
        raise RuntimeError(f"{name}: tar holds {len(names)} members, plan {len(paths)}")
    t2 = time.time()
    digest, size = upload_checked(api, tar_path, f"views/{name}.tar", f"Add views/{name}.tar ({len(paths)} images)")
    tar_path.unlink()
    log(f"shard {name}: {len(paths)} images, {size / 1e6:.0f} MB, sha256 {digest[:12]}; download {t1 - t0:.0f} s, "
        f"tar {t2 - t1:.0f} s, upload {time.time() - t2:.0f} s")
    return size


def run(args):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    meta = WORK / "meta"
    retry("download meta", lambda: api.download_bucket_files(
        BUCKET, [(b, meta / r) for r, b in FILES.items()], raise_on_missing_files=True))
    existing = repo_files(api)
    todo = [r for r in FILES if r not in existing]
    if todo:
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(meta / r)) for r in todo]
        retry("commit meta", lambda: api.create_commit(REPO, ops, repo_type="dataset",
                                                       commit_message=f"Add {len(todo)} episode, row, group and label files"))
        log(f"uploaded {len(todo)} files: {todo}")
    for r in FILES:  # the repo copies equal the bucket's
        [info] = retry(f"info {r}", lambda r=r: api.get_paths_info(REPO, [r], repo_type="dataset"))
        if not same_as_repo(info, meta / r):
            raise RuntimeError(f"{r}: the repo copy differs from the bucket's")
    if INDEX in existing:
        index = read_jsonl(retry("index", lambda: hf_hub_download(REPO, INDEX, repo_type="dataset",
                                                                 local_dir=WORK / "repo")))
        shards = {}
        for row in index:
            shards.setdefault(Path(row["shard"]).stem, []).append(row["path"])
        shards = list(shards.items())
        log(f"index from the repo: {len(index)} images in {len(shards)} shards")
    else:
        everything = sorted(set().union(*(distinct_images(meta / f) for _, fs in GROUPS for f in fs)))
        sizes = {p: b.size for p, b in bucket_info(api, everything).items()}
        shards = plan(meta, sizes)
        index_path = WORK / "index.jsonl"
        with open(index_path, "w") as f:
            for name, paths in shards:
                for p in paths:
                    f.write(json.dumps({"path": p, "shard": f"views/{name}.tar"}) + "\n")
        upload_checked(api, index_path, INDEX, f"Add {INDEX} ({len(everything)} images, {len(shards)} shards)")
        log(f"planned {len(everything)} images, {sum(sizes.values()) / 1e9:.2f} GB, in {len(shards)} shards")
    todo = [(n, p) for n, p in shards if f"views/{n}.tar" not in existing]
    log(f"{len(shards) - len(todo)} of {len(shards)} shards already in the repo")
    todo = todo[:args.limit or None]
    log(f"building {len(todo)} shards with {args.workers} workers")
    with ThreadPoolExecutor(args.workers) as pool:
        done = sum(pool.map(lambda s: build_shard(api, *s), todo))
    log(f"done: {len(todo)} shards, {done / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min")


def check(args):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    repo = WORK / "check"
    files = repo_files(api)
    get = lambda p: retry(p, lambda: hf_hub_download(REPO, p, repo_type="dataset", local_dir=repo))  # noqa: E731
    named = set().union(*(distinct_images(get(f)) for _, fs in GROUPS for f in fs))
    index = read_jsonl(get(INDEX))
    paths = [row["path"] for row in index]
    shards = sorted({row["shard"] for row in index})
    tars = sorted(f for f in files if f.startswith("views/") and f.endswith(".tar"))
    out = {"images_named": len(named), "index_lines": len(index), "index_distinct": len(set(paths)),
           "index_equals_named": set(paths) == named and len(paths) == len(set(paths)),
           "shards_in_index": len(shards), "tars_in_repo": len(tars), "tars_equal_index": tars == shards,
           "missing_files": sorted((set(FILES) | {f"labels/{n}" for n in LABELS} | {"README.md", INDEX}) - files)}
    rng = random.Random(args.seed)
    sample = rng.sample(index, args.samples)
    matches = []
    for shard in sorted({row["shard"] for row in sample}):
        tar_path = get(shard)
        with tarfile.open(tar_path) as tar:
            for row in [r for r in sample if r["shard"] == shard]:
                ours = tar.extractfile(row["path"]).read()
                theirs_path = WORK / "bucket" / row["path"]
                retry("bucket file", lambda r=row, t=theirs_path: api.download_bucket_files(
                    BUCKET, [(r["path"], t)], raise_on_missing_files=True))
                same = ours == theirs_path.read_bytes()
                matches.append(same)
                log(f"{'same' if same else 'DIFFERENT'}: {row['path']} in {shard}")
        Path(tar_path).unlink()
    out["samples_identical"] = f"{sum(matches)} of {len(matches)}"
    out["private"] = api.dataset_info(REPO).private
    shutil.rmtree(repo, ignore_errors=True)
    shutil.rmtree(WORK / "bucket", ignore_errors=True)
    print(json.dumps(out, indent=1))
    ok = (out["index_equals_named"] and out["tars_equal_index"] and not out["missing_files"]
          and all(matches) and out["private"])
    sys.exit(0 if ok else 1)


def local(args):
    from huggingface_hub import HfApi

    api = HfApi()
    repo_root = Path(__file__).resolve().parents[2]
    raw = Path.home() / "halo-competition-work/labels/raw"
    existing = repo_files(api)
    uploads = [(repo_root / "competition/writeup/cards/DATASET_CARD.md", "README.md")]
    uploads += [(raw / n, f"labels/{n}") for n in LABELS if n not in LABELS_IN_BUCKET]
    for src, dst in uploads:
        if dst not in existing or dst == "README.md":
            upload_checked(api, src, dst, f"Add {dst}")
            log(f"uploaded {dst}")
    infos = {i.path: i for i in api.get_paths_info(REPO, [f"labels/{n}" for n in LABELS], repo_type="dataset")}
    for n in LABELS:
        info = infos.get(f"labels/{n}")
        same = info is not None and same_as_repo(info, raw / n)
        log(f"labels/{n}: {'same as local' if same else 'MISSING OR DIFFERENT'}")


def sandbox(args):
    from daytona import Daytona
    from daytona.v0 import CreateSandboxFromSnapshotParams

    client = Daytona()
    id_file = Path.home() / "halo-competition-work/dataset/sandbox_id"
    box = client.v0.get(id_file.read_text().strip()) if id_file.exists() else None
    if args.what == "up":
        if box is None:
            box = client.v0.create(CreateSandboxFromSnapshotParams(
                snapshot="daytona-medium", name="dataset-stager", labels={"owner": "dataset-stager"},
                auto_stop_interval=0), timeout=180)
            id_file.write_text(box.id)
        if box.state != "started":
            box.start()
        box.set_autostop_interval(0)  # a background job is not activity; `down` deletes the sandbox
        print(box.process.exec('pip install -q "huggingface_hub>=1.8.0" && python -c "import huggingface_hub as h; '
                               'print(h.__version__)"', timeout=600).result)
        box.fs.upload_file(Path(__file__).read_bytes(), "/home/daytona/stage_dataset.py")
        print(f"sandbox {box.id} ready")
        return
    if box is None:
        raise SystemExit("no sandbox; run `sandbox up` first")
    env = {"HF_TOKEN": os.environ["HF_TOKEN"], "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
           "PYTHONUNBUFFERED": "1"}
    if args.what == "start":
        box.fs.upload_file(Path(__file__).read_bytes(), "/home/daytona/stage_dataset.py")
        cmd = (f"cd /home/daytona && nohup setsid python stage_dataset.py run {' '.join(args.rest)} "
               ">> stage.log 2>&1 < /dev/null & echo started")
        print(box.process.exec(cmd, env=env, timeout=60).result)
    elif args.what == "tail":
        print(box.process.exec("tail -n 30 /home/daytona/stage.log; df -h / | tail -1; "
                               "pgrep -af 'stage_dataset.py' || echo 'not running'", timeout=60).result)
    elif args.what == "exec":  # run an action in the foreground, e.g. `check`
        box.fs.upload_file(Path(__file__).read_bytes(), "/home/daytona/stage_dataset.py")
        done = box.process.exec(f"cd /home/daytona && python stage_dataset.py {' '.join(args.rest)} 2>&1",
                                env=env, timeout=7200)
        print(done.result)
        sys.exit(done.exit_code)
    elif args.what == "down":
        box.delete()
        id_file.unlink()
        print(f"deleted sandbox {box.id}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--limit", type=int, default=0, help="build at most this many shards (0: all)")
    c = sub.add_parser("check")
    c.add_argument("--samples", type=int, default=10)
    c.add_argument("--seed", type=int, default=0)
    sub.add_parser("local")
    s = sub.add_parser("sandbox")
    s.add_argument("what", choices=["up", "start", "tail", "exec", "down"])
    s.add_argument("rest", nargs=argparse.REMAINDER)
    args = p.parse_args()
    {"run": run, "check": check, "local": local, "sandbox": sandbox}[args.action](args)


if __name__ == "__main__":
    main()

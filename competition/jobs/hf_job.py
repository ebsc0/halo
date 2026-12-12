"""Launches one command as a Hugging Face job on Halo's image, with this checkout's code and a private storage
bucket mounted at /mnt/halo, where the data, the checkpoints and the results live.

- `python competition/jobs/hf_job.py run --name sft-eval --flavor h200 --timeout 3h
  --out /work/out/x=/mnt/halo/ssp/eval/x -- python competition/eval/screenspot_pro.py ... --out /work/out/x`
  packs the working tree (tracked and untracked files, as they are on disk), uploads it to the bucket and starts
  the job. The
  command runs from /workspace, over the image's own Halo, through `hf_run.py`, which saves each `--out` pair.
- `... logs <job id>` prints a job's log, `... status [<job id>]` its stage, or the stages of the latest jobs.
HF_TOKEN and WANDB_API_KEY are read from the local environment and passed as secrets of the job."""

import argparse
import hashlib
import io
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import huggingface_hub as hub

BUCKET = "ebsco/halo-runs"
IMAGE = "ghcr.io/ebsc0/halo:hopper-1.3.0"  # a copy of public.ecr.aws/whitecircle/halo:hopper-1.3.0, whose registry limits pulls
MOUNT = "/mnt/halo"
ENV = {"PYTHONPATH": "/workspace", "HF_HOME": "/work/hf", "HF_DATASETS_CACHE": "/work/hf/datasets",
       "TMPDIR": "/work/tmp", "HALO_DATA_ROOT": "/work", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}


def upload_code(token: str) -> str:
    """The working tree as one archive on the bucket: every file git tracks or would track, as it is on disk, since
    several people edit this checkout at once. It is named by its commit and by a hash of its content, so a job's
    code can be told from the commit's. Returns its path under the mount."""
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")
    files = sorted(name for name in files if name and os.path.isfile(name))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in files:
            archive.add(name)
    content = hashlib.sha1()
    for name in files:
        content.update(name.encode() + b"\0" + Path(name).read_bytes())
    commit = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    name = f"code/{commit}-{content.hexdigest()[:10]}.tar.gz"
    if name not in {entry.path for entry in hub.list_bucket_tree(BUCKET, prefix="code/", token=token)}:
        hub.batch_bucket_files(BUCKET, add=[(buffer.getvalue(), name)], token=token)
    return f"{MOUNT}/{name}"


def main() -> None:
    # Everything after the first lone `--` is the job's command; the options before it are this launcher's.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    command = argv[split + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "logs", "status"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--name", default="halo")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="2h")
    parser.add_argument("--attempts", type=int, default=6, help="tries, for a node that fails to pull the image")
    parser.add_argument("--out", action="append", default=[], help="LOCAL=BUCKET pairs that hf_run.py keeps")
    parser.add_argument("--secret", action="append", default=[], help="a further environment variable to pass")
    parser.add_argument("--image", default=IMAGE)
    args = parser.parse_args(argv[:split])
    token = os.environ["HF_TOKEN"]
    if args.action == "logs":
        print("\n".join(hub.fetch_job_logs(job_id=args.job, token=token)))
        return
    if args.action == "status":
        jobs = [hub.inspect_job(job_id=args.job, token=token)] if args.job else list(hub.list_jobs(token=token))[:12]
        for job in jobs:
            print(job.id, job.status.stage, job.flavor, " ".join(job.command or [])[-110:])
        return
    if not command:
        raise SystemExit("no command after --")
    hub.create_bucket(BUCKET, private=True, exist_ok=True, token=token)
    code = upload_code(token)
    outs = " ".join(f"--out {pair}" for pair in args.out)
    quoted = " ".join(shlex.quote(part) for part in command)
    script = (f"set -euo pipefail; mkdir -p /work/tmp /work/hf; tar xzf {code} -C /workspace; cd /workspace; "
              f"python competition/jobs/hf_run.py {outs} -- {quoted}")
    secrets = {key: os.environ[key] for key in ("HF_TOKEN", "WANDB_API_KEY", *args.secret) if os.environ.get(key)}
    if missing := [key for key in args.secret if key not in secrets]:
        raise SystemExit(f"--secret {missing} is not set in the environment")
    job = hub.run_job(image=args.image, command=["bash", "-lc", script], flavor=args.flavor, timeout=args.timeout,
                      env=ENV, secrets=secrets, name=args.name, attempts=args.attempts, token=token,
                      volumes=[hub.Volume(type="bucket", source=BUCKET, mount_path=MOUNT)])
    print("job", job.id, job.status.stage, file=sys.stderr)
    print(job.id)


if __name__ == "__main__":
    main()

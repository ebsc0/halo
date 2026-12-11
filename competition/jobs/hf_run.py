"""Runs one command inside a Hugging Face job and keeps its outputs on the storage bucket. A job's own disk is
deleted when the job ends, and a bucket mount is object storage, where a file that grows line by line is not safe.
So the command writes to local directories, and this wrapper copies each of them to its place under the bucket
mount every few minutes and once more at the end; a directory that already exists on the bucket is copied in first,
so that a rerun resumes. `python competition/jobs/hf_run.py --out /work/out/eval=/mnt/halo/ssp/eval/x -- <command>`"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def copy_changed(source: Path, dest: Path) -> int:
    """Copies the files of `source` that `dest` lacks or holds at another size or an older time. Each file lands
    under a temporary name first, so a reader never sees half of one."""
    copied = 0
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        target = dest / path.relative_to(source)
        stat = path.stat()
        if target.exists() and target.stat().st_size == stat.st_size and target.stat().st_mtime >= stat.st_mtime:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        shutil.copy2(path, partial)  # with its time, so a file copied in from the bucket is not copied back
        partial.replace(target)
        copied += 1
    return copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", action="append", default=[], help="LOCAL=BUCKET: a local directory and its place")
    parser.add_argument("--every", type=int, default=300, help="seconds between copies to the bucket")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    pairs = [tuple(Path(part) for part in pair.split("=", 1)) for pair in args.out]
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("no command after --")
    for local, bucket in pairs:
        local.mkdir(parents=True, exist_ok=True)
        if bucket.exists():
            print(f"resume: {copy_changed(bucket, local)} files from {bucket}", flush=True)
    process = subprocess.Popen(command)
    last = time.time()
    while process.poll() is None:
        time.sleep(5)
        if time.time() - last >= args.every:
            for local, bucket in pairs:
                copy_changed(local, bucket)
            last = time.time()
    for local, bucket in pairs:
        print(f"saved: {copy_changed(local, bucket)} files to {bucket}", flush=True)
    sys.exit(process.returncode)


if __name__ == "__main__":
    main()

"""Training runs and their rows as Hugging Face jobs (`competition/jobs/hf_job.py`), with the setup `warmup_modal.py`
uses on Modal (`train_run.py`). Run inside a job, from the checkout; `hf_run.py` keeps each `--out` directory on the
storage bucket (mounted at /mnt/halo) and copies an earlier one in first, so a relaunch resumes.

- `hf_job.py run --name s2 --flavor h200 --timeout 14h --out /work/out/s2=/mnt/halo/runs/s2 --
  python competition/train/hf_train.py train --tag s2 --script sft --init-adapter <dir> --dataset <rows> [--resume]`
  trains into /work/out/<tag> (`runs/<tag>` on the bucket): the run's own copy of the config (W&B named, `--dataset`
  in place of the config's own), `--init-adapter`, `--resume`, `--max-steps`, `--extra`, as `warmup_modal.py::train`.
  `--no-track` logs nowhere; else WANDB_API_KEY, a secret of the job, logs run `<tag>` of `--project`.
- `hf_job.py run --name rows --flavor cpu-upgrade --out /work/out/rows=/mnt/halo/<place> --
  python competition/train/hf_train.py rows --name rows_s2 --image-root <trainset dir>
  --part episodes=<file>,skip-games-in=<file>,limit=25000 --part episodes=<file>,exclude=<rows>,limit=2500`
  writes one shuffled rows file from its parts, each `rows.py` on an episode file (`skip-games-in`: leave out the
  games another episode file holds; `exclude`: rows of an earlier run; `image-root`: where this part's views are,
  `--image-root` by default), every row checked against its game."""

import argparse
import json
import os
import random
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_run import CHECKOUT, SCRIPTS, check_rows, run_logged, training_command  # noqa: E402

PART_KEYS = {"episodes", "skip-games-in", "exclude", "limit", "image-root"}


def train(args) -> int:
    if args.script not in SCRIPTS:
        raise SystemExit(f"--script is one of {sorted(SCRIPTS)}, not {args.script!r}")
    project = "" if args.no_track else args.project
    if project and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not set in the job: pass it as a secret, or pass --no-track")
    run = Path(args.run_dir or f"/work/out/{args.tag}")
    command = training_command(run, args.tag, args.max_steps, args.resume, project, args.extra.split(), args.script,
                               args.config, args.init_adapter, args.dataset, args.launch or uuid.uuid4().hex)
    return run_logged(command, run, every=60)


def part_rows(spec: str, index: int, args, work: Path) -> tuple[list[str], dict]:
    """One part's rows, as `rows.py` writes them, and its check."""
    fields = dict(item.split("=", 1) for item in spec.split(","))
    if not {"episodes"} <= fields.keys() <= PART_KEYS:
        raise SystemExit(f"--part takes episodes= and optionally {sorted(PART_KEYS - {'episodes'})}, got {spec}")
    episodes = Path(fields["episodes"])
    if "skip-games-in" in fields:
        skipped = {json.loads(line)["id"] for line in Path(fields["skip-games-in"]).read_text().splitlines()}
        kept = [line for line in episodes.read_text().splitlines() if json.loads(line)["id"] not in skipped]
        episodes = work / f"episodes-{index}.jsonl"
        episodes.write_text("\n".join(kept) + "\n")
    out = work / f"part-{index}.jsonl"
    command = ["python", "competition/train/rows.py", "--episodes", str(episodes), "--out", str(out),
               "--image-root", fields.get("image-root", args.image_root), "--rows-per-game", str(args.rows_per_game),
               "--again-weight", str(args.again_weight), "--seed", str(args.seed), "--limit", fields.get("limit", "0")]
    command += ["--exclude", fields["exclude"]] if "exclude" in fields else []
    printed = subprocess.run(command, cwd=CHECKOUT, check=True, capture_output=True, text=True).stdout.strip()
    record = {"part": fields, "rows.py": printed, **check_rows(out, episodes)}
    lines = out.read_text().splitlines()
    if "exclude" in fields:  # no row of the earlier run may come back
        earlier = {json.loads(line)["id"] for line in Path(fields["exclude"]).read_text().splitlines()}
        record["rows_also_in_exclude"] = sum(json.loads(line)["id"] in earlier for line in lines)
        if record["rows_also_in_exclude"]:
            raise ValueError(f"{record['rows_also_in_exclude']} rows of part {index} are also in {fields['exclude']}")
    return lines, record


def rows(args) -> None:
    out_dir, work = Path(args.out_dir), Path("/work/tmp/rows")
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{args.name}.jsonl"
    if target.exists():
        raise SystemExit(f"{target} exists: a run may be reading it, so pick another --name")
    written, records = [], []
    for index, spec in enumerate(args.part):
        lines, record = part_rows(spec, index, args, work)
        written += lines
        records.append(record)
    ids = [json.loads(line)["id"] for line in written]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{len(ids) - len(set(ids))} rows come twice from the parts")
    random.Random(args.seed).shuffle(written)
    target.write_text("\n".join(written) + "\n")
    record = {"rows": len(written), "parts": records}
    target.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"rows": len(written), "parts": [r["rows"] for r in records]}))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("train")
    one.add_argument("--tag", required=True)
    one.add_argument("--script", default="sft")
    one.add_argument("--config", default="", help="a config in the checkout; the script's own by default")
    one.add_argument("--init-adapter", default="")
    one.add_argument("--dataset", default="")
    one.add_argument("--max-steps", type=int, default=0)
    one.add_argument("--resume", action="store_true")
    one.add_argument("--project", default="halo-competition")
    one.add_argument("--no-track", action="store_true")
    one.add_argument("--extra", default="", help="further settings for Halo, as one string")
    one.add_argument("--launch", default="", help="a launch id, to test a restart")
    one.add_argument("--run-dir", default="", help="by default /work/out/<tag>")
    two = sub.add_parser("rows")
    two.add_argument("--name", required=True)
    two.add_argument("--out-dir", default="/work/out/rows")
    two.add_argument("--image-root", required=True)
    two.add_argument("--part", action="append", required=True)
    two.add_argument("--rows-per-game", type=int, default=1)
    two.add_argument("--again-weight", type=float, default=0.25)
    two.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.action == "train":
        sys.exit(train(args))
    rows(args)


if __name__ == "__main__":
    main()

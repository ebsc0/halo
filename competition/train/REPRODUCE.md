# Reproducing the training

The submitted adapter is two supervised rounds on the rows of the dataset repository `ebsco/groundcua-crop-game`.
Two offline GRPO runs followed it and were not kept. This page gives, for each run, the command that reproduces it
from a clean checkout and the released dataset, and the command as it ran. The runs logged to Weights & Biases;
the reproduction commands disable external logging.

All runs used Halo's image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200: round 1 up to its
checkpoint-1000 on Modal, and the rest on Hugging Face Jobs from a copy of the image
(`ghcr.io/ebsc0/halo:hopper-1.3.0`), with the data on a storage bucket mounted at `/mnt/halo`. The Hugging Face launcher set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The GRPO smoke measured a peak above 80 GiB.

## Setup

The configs and the rows name their files under `/mnt/halo`. Mount a folder of a large disk there: the data takes
19 GB, and each run writes its checkpoints under `/mnt/halo/runs`. `--scratch` keeps the model download between
commands. From the root of the checkout:

```bash
mkdir -p /data/halo /data/scratch
whitehalo shell --image public.ecr.aws/whitecircle/halo:hopper-1.3.0 --mount /data/halo:/mnt/halo \
  --scratch /data/scratch -- <command>
```

The released data and model require no sign-in once public. The commands below run inside the image. Use a fresh
output directory for each new training run.

## 1. The data

```bash
python competition/data/fetch_dataset.py
```

This writes the rows, the RL groups and the episode files where the configs read them, and unpacks the 64,321 images
they name from 40 tars (19 GB). `--only round1`, `--only round2` or `--only rl` unpacks the images of one part only;
the script's docstring says which tars each part reads.

| Repository file | Place under `/mnt/halo` | Used by |
|---|---|---|
| `rows/rows_round1.jsonl` | `trainset/v1/rows_train.jsonl` | round 1, 42,029 rows |
| `rows/rows_round2.jsonl` | `rows/s2/rows_s2.jsonl` | round 2, 27,500 rows |
| `rl/groups.jsonl` | `rl/r1/merged/groups.jsonl` | GRPO round 1, 2,351 groups |
| `rl/groups_like.jsonl` | `rl/r1/merged/groups_like.jsonl` | GRPO with corrected groups, 2,227 groups |
| `episodes/v2/episodes_train.jsonl` | `trainset/v2/episodes_train.jsonl` | rebuilding the rows |

## 2. Supervised round 1

```bash
python competition/train/sft_views.py competition/train/varloop-views-lora.yaml --report_to=none
```

LoRA rank 64, alpha 128, on the text tower's attention; learning rate 1e-4, cosine, 50 warm-up steps; 16 rows a
step; one epoch, 2,627 steps, about 8 hours. The adapter that round 2 starts from is
`/mnt/halo/runs/varloop-views-lora/checkpoint-2627`.

As run, in two launches:

- Steps 1 to 1,081, on Modal on Dec 9, stopped there when the workspace reached its spend limit (the original log is incomplete).
  The [checkpoint history](../artifacts/train/sft-round1/history.csv) covers the first 1,000 retained steps:
  `python competition/train/sft_views.py /mnt/halo/runs/b-r64/config.yaml --output_dir=/mnt/halo/runs/b-r64/out
  --project_name=halo-competition --run_name=b-r64 --lora_r=64 --lora_alpha=128`
- From checkpoint-1000 to step 2,627, on Hugging Face Jobs on Dec 11
  ([`competition/artifacts/train/sft-round1`](../artifacts/train/sft-round1)):
  `python competition/train/sft_views.py /work/out/b-r64/config.yaml --output_dir=/work/out/b-r64/out
  --project_name=halo-competition --run_name=b-r64 --resume_from_checkpoint=true --lora_r=64 --lora_alpha=128`

`config.yaml` there is the launcher's copy of `varloop-views-lora.yaml` with `report_to: wandb`. The rank and alpha
came from the command line then; the config holds them now, and with them its settings equal the run's. On the
restart Halo restored the adapter and the trainer state from checkpoint-1000, and the trainer skipped the 16,000 rows
of the first 1,000 steps, so the run kept its row order. To restart the command above the same way, add
`--resume_from_checkpoint=true`: it resumes from the newest checkpoint in `output_dir`.

## 3. Supervised round 2, the submitted adapter

```bash
python competition/train/sft_views.py competition/train/varloop-views-lora-round2.yaml --report_to=none \
  --init_adapter=/mnt/halo/runs/varloop-views-lora/checkpoint-2627
```

The settings of round 1 at learning rate 5e-5, from round 1's last checkpoint; 1,719 steps, about 5 hours. The
adapter is `/mnt/halo/runs/varloop-views-lora-round2/checkpoint-1719`, which `ebsco/TML-d24-varloop-crop-game-lora`
publishes.

As run, on Hugging Face Jobs on Dec 11 ([`competition/artifacts/train/sft-round2`](../artifacts/train/sft-round2)):
`python competition/train/sft_views.py /work/out/b-r64-s2/config.yaml --output_dir=/work/out/b-r64-s2/out
--init_adapter=/mnt/halo/runs/b-r64/out/checkpoint-2627 --project_name=halo-competition --run_name=b-r64-s2
--lora_r=64 --lora_alpha=128 --learning_rate=5e-5`. Its `config.yaml` is round 1's with the dataset replaced, and the
command line set the rank, alpha and learning rate that `varloop-views-lora-round2.yaml` holds.

## 4. Rebuilding the rows

Both files rebuilt byte for byte from dataset revision `c1e46ebd`. I ran `rows.py` on each part with standard
Python and reproduced the merge and shuffle of `hf_train.py rows`. This checked the row contents separately
from the launcher's image checks.
Round 1's games are the first 42,029 lines of the released `episodes_train.jsonl`, byte for byte. The rows name
their images under `/mnt/halo`, so they compare equal only when the data was fetched there. `hf_train.py rows`
also checks every row against its game and its image, so it needs the images of round 2.

```bash
head -n 42029 /mnt/halo/trainset/v2/episodes_train.jsonl > /mnt/halo/trainset/v1/episodes_train.jsonl
mkdir -p /tmp/rows

# Round 1: the command that its build record holds
python competition/train/rows.py --episodes /mnt/halo/trainset/v1/episodes_train.jsonl --out /tmp/rows/rows_train.jsonl \
  --image-root /mnt/halo/trainset/v1 --rows-per-game 1 --again-weight 0.25 --seed 7
cmp /tmp/rows/rows_train.jsonl /mnt/halo/trainset/v1/rows_train.jsonl

# Round 2: 25,000 rows of the games new in v2, and 2,500 rows of round 1's games that round 1's rows do not hold
python competition/train/hf_train.py rows --name rows_s2 --out-dir /tmp/rows --image-root /mnt/halo/trainset/v2 \
  --part episodes=/mnt/halo/trainset/v2/episodes_train.jsonl,skip-games-in=/mnt/halo/trainset/v1/episodes_train.jsonl,limit=25000 \
  --part episodes=/mnt/halo/trainset/v1/episodes_train.jsonl,exclude=/mnt/halo/trainset/v1/rows_train.jsonl,limit=2500,image-root=/mnt/halo/trainset/v1
cmp /tmp/rows/rows_s2.jsonl /mnt/halo/rows/s2/rows_s2.jsonl
```

The original [round 1](../artifacts/train/sft-round1/rows_train.json) and
[round 2](../artifacts/train/sft-round2/rows_s2.json) build records give the counts. The round-2 record lists the parts but not the command line, and `--image-root` is the folder
that the first part's rows name.

## 5. Offline GRPO, not in the submitted adapter

Both runs start from the round-2 adapter. `varloop-grpo-lora.yaml` names neither their groups nor their LoRA rank, so
they go through the launcher the runs used, `hf_train.py train`. It writes the run's own copy of the config with
`--dataset` in place of the config's dataset, then runs `grpo_views.py` on it. Rebuilt from the committed
`varloop-grpo-lora.yaml`, those copies equal the runs' `config.yaml` byte for byte, apart from `report_to: none`
where the runs had `wandb`.

```bash
# Round 1: 392 steps, about 100 minutes; 829 unparseable clicks on development at step 300
python competition/train/hf_train.py train --tag grpo-round1 --script grpo --no-track --run-dir /mnt/halo/runs/grpo-round1 \
  --init-adapter /mnt/halo/runs/varloop-views-lora-round2/checkpoint-1719 \
  --dataset /mnt/halo/rl/r1/merged/groups.jsonl --extra "--lora_r=64 --lora_alpha=128"

# Corrected groups: 334 steps
python competition/train/hf_train.py train --tag grpo-corrected --script grpo --no-track --run-dir /mnt/halo/runs/grpo-corrected \
  --init-adapter /mnt/halo/runs/varloop-views-lora-round2/checkpoint-1719 \
  --dataset /mnt/halo/rl/r1/merged/groups_like.jsonl --extra "--lora_r=64 --lora_alpha=128"
```

Each writes `config.yaml`, `train.log` and the checkpoints (`out/checkpoint-100`, `-200`, ...) under its `--run-dir`.
Both runs used learning rate 2e-5, constant, 36 answers a step, `z_norm` advantages, the `dapo` loss and the
`prob_weighted` gradient. The rank and alpha have to match the adapter they start from.

As run, on Hugging Face Jobs on Dec 12, both with `--init_adapter=/mnt/halo/runs/b-r64-s2/out/checkpoint-1719
--project_name=halo-competition --lora_r=64 --lora_alpha=128`:

- [`grpo-round1`](../artifacts/train/grpo-round1): `python competition/train/grpo_views.py /work/out/rl-r1/config.yaml
  --output_dir=/work/out/rl-r1/out ... --run_name=rl-r1`, on `rl/r1/merged/groups.jsonl`, to step 392.
- [`grpo-corrected`](../artifacts/train/grpo-corrected): `python competition/train/grpo_views.py
  /work/out/rl-r1b/config.yaml --output_dir=/work/out/rl-r1b/out ... --run_name=rl-r1b`, on
  `rl/r1/merged/groups_like.jsonl`. The job stopped when the compute credit ran out: its log ends at step 274 of
  334, and its last checkpoint is step 200.

`groups_like.jsonl` is `groups.jsonl` split by `competition/train/regroup.py`, which rebuilds it byte for byte:
`python competition/train/regroup.py /mnt/halo/rl/r1/merged/groups.jsonl /tmp/groups_like.jsonl`. The groups
themselves come from games the round-2 adapter played with sampled moves (`competition/train/groups.py`), and
`competition/zoom/LOG.md` gives their numbers.

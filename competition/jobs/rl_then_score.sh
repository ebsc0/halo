#!/usr/bin/env bash
# One job: trains an offline-GRPO run from an adapter, then scores each of its checkpoints on all of our own
# development split with the default policy, so that nothing has to be launched between the two.
# `bash competition/jobs/rl_then_score.sh <tag> <groups file> <adapter to start from>`; the run is kept under
# /work/out/<tag> and the scores under /work/out/<tag>-scores/step<N>.
set -euo pipefail
tag=$1; dataset=$2; init=$3
python competition/train/hf_train.py train --tag "$tag" --script grpo --init-adapter "$init" --dataset "$dataset" \
  --extra "--lora_r=64 --lora_alpha=128"
score="python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --policy zoom --looks model --moves greedy --click greedy --data /mnt/halo/trainset/v1/episodes_dev.jsonl --tile-cache /work/tiles --seeds 1"
for checkpoint in $(ls -d /work/out/"$tag"/out/checkpoint-* | sort -V); do
  out=/work/out/$tag-scores/step${checkpoint##*-}
  $score --adapter "$checkpoint" --out "$out" --shard 0/2 &
  $score --adapter "$checkpoint" --out "$out" --shard 1/2 &
  wait
  $score --adapter "$checkpoint" --out "$out" --report
done

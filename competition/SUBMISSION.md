# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/TML-d24-varloop-research
- Best-use tracks: modal, openrouter
- Team lead: @ebsc0
- Branch of the public fork that holds the final code: work

## What changed and why

The model can run its middle layers one to five times, and when it writes no reasoning those passes are the only
extra computation it has. I post-trained it with Halo's SFT (LoRA rank 64 on the text tower's attention) to play a
crop game on a screenshot. Each call shows one view of about 960 image tokens, and the model answers with one
token that zooms into one of nine windows, steps sideways or looks again with one more pass, or with the click.
The training rows are decisions of a teacher's games on GroundCUA screenshots, with instructions written by Muse
Ember 1.1 and checked by Jev, on canvases of the benchmark's screen sizes. No ScreenSpot-Pro image or text was
used. Everything is under `competition/`: `zoom/` (the game and the forward that runs K copies of a view as K
passes), `data/`, `train/`, `eval/`, `demo/` and `writeup/`. Offline GRPO with a hit-or-miss reward was run twice
and did not improve the model, so the submitted adapter is the supervised one.

## Result

ScreenSpot-Pro accuracy with no written reasoning, all 1,581 items, one H200, greedy decoding on both sides:
**52.81%** for the base model with the strongest training-free method I found, and **60.85%** with the adapter.

- Text targets: 63.36 to 70.62. Icon targets: 35.76 to 45.03.
- Against the base model's one look at the full-size screenshot (44.63): 60.85.
- Sampled at temperature 1, mean of three seeds: 51.72 for the baseline and 50.71 for the adapter, which is lower.
- Three looks forced before each click: 60.85 to 61.67.
- The adapter with no zoom: 37.0, against 30.34 for the base model at the same view.
- Development split, 300 targets of 8 held-out applications: 60.11 to 79.0.
- Offline GRPO on top of the adapter: 59.77 on the benchmark after round 1 (from 60.85), and 77.56 on the 1,083
  development targets with corrected groups (from 76.92).

## How to reproduce

```bash
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out /tmp/ssp-eval/crop-game
```

One GPU. Measured on an H200, where it takes about 60 minutes. With
`--model thinkingmachines/TML-d24-varloop-research` the same command scores the baseline. It downloads the model,
the adapter and the benchmark, needs no token and installs nothing.

## What it builds on

- `thinkingmachines/TML-d24-varloop-research`, the base model (Apache-2.0).
- `ServiceNow/GroundCUA`, the screenshots and element labels of the training data (MIT).
- `likaixin/ScreenSpot-Pro`, the benchmark.

## Limits

- The adapter has to be played greedily: sampled at temperature 1 it is below the training-free baseline.
- It is for the crop game only. With it the model no longer writes reasoning on click prompts.
- The result is below the score the checkpoint's card reports with written reasoning.
- Reinforcement learning with a sparse reward did not help.
- Measured on ScreenSpot-Pro and on a development split of GroundCUA applications only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ebsc0, 2026-12-04

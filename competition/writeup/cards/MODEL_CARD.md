---
license: apache-2.0
base_model: thinkingmachines/TML-d24-varloop-research
library_name: peft
pipeline_tag: image-text-to-text
tags:
- gui-grounding
- computer-use
- screenspot-pro
- lora
- halo-competition
datasets:
- ebsco/groundcua-crop-game
- ServiceNow/GroundCUA
---

# TML-d24-varloop-research, post-trained to click by zooming

A LoRA adapter for `thinkingmachines/TML-d24-varloop-research`, made for the **White Circle Halo Competition**
(track `ft-inkling`) and trained with [Halo](https://github.com/whitecircle/halo) 1.3.0.

Given a screenshot and a short instruction, the adapted model finds the element to click by playing a crop game:
it looks at a view of the screen and writes one token, which zooms into one of nine windows, steps sideways, looks
again with one more pass through its looped layers, or starts the click `(x, y)`. It writes no reasoning.

## Result

All 1,581 items of `likaixin/ScreenSpot-Pro` (commit `210e78d3`), one H200, no written reasoning:

| Model and method | Hit |
|---|---|
| Base model, one look at the whole screen at full size | 44.63% |
| Base model, zooming twice by its own click (no training), greedy | 52.81% |
| This adapter, crop game, greedy | 60.85% |
| This adapter, greedy, one pass per view (zoom still allowed) | 58.76% |
| This adapter, same fixed zoom rule as the base, greedy | 61.92% |
| This adapter, crop game, sampled at temperature 1 | 50.71% |

The first and last rows average three sampled seeds. The headline systems ran greedily three times each, with
identical clicks across seeds: 962 hits versus 835, with 270 gained and 143 lost. A separate control ran both
models once with the same fixed zoom rule and move-token mask. The base hit 835 and the adapter hit 979.
The adapter averaged 3.60 seconds with fixed zooms and 2.03 with the crop game.
Disabling `=` in a separate seed-0 control reduced time to 1.43 seconds, with 33 fewer hits.
Use greedy
decoding: sampling the moves and clicks at temperature 1 scored below the sampled base zoom (51.72%).
The checkpoint card reports 72% on the original task at three passes, under different conditions.
See the [writeup](https://huggingface.co/spaces/ebsco/crop-game) for the paired analysis and limits.

## How to use it

The adapter is meant to be driven by the evaluation code of the project, which plays the game and enforces its
limits:

```bash
# In the Halo 1.3.0 Hopper image
git clone --branch work https://github.com/ebsc0/halo.git && cd halo
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out-root /tmp/ssp-eval
```

Named as `--model`, the adapter stands for its base model with the adapter merged, and it is played with the
likeliest move and click.

`competition/zoom/game.py` defines the views and the moves, and `competition/zoom/moves.py` the tokens: a digit
`1` to `9` zooms, a capital `A` to `I` steps sideways, `=` looks again, and `(x, y)` clicks in the pixels of the
current view. Every call shows one view at about 960 image tokens, with the answer forced to start after
`<|message_model|><|content_text|>`; a view that has been looked at k times runs with k passes
(`loop_num_passes`).

## Training

- Data: instructions written by Muse Ember 1.1 and checked by Jev 1.14 for elements of `ServiceNow/GroundCUA`
  (MIT). The [dataset](https://huggingface.co/datasets/ebsco/groundcua-crop-game) includes a pool of 48,370
  targets, of which 43,341 contributed to supervised training. Benchmark statistics shaped the data. No
  benchmark examples went to the writers, but common wording recurs. On the 1,418 items without similar
  wording, the adapter hit 59.66% against 52.68% for the base zoom.
- Method: supervised training on a teacher's games with Halo's SFT, LoRA rank 64 (alpha 128) on the attention
  projections of the text tower; two rounds, 69,529 rows, about 14 hours on one H200.
- Files: `adapter_model.safetensors` and `adapter_config.json` are the model after round 2 (step 1,719).
  Adapter SHA-256: `0478fa2cc12b9940eb4d22520eba0e9b5189532b2b746f810e114f6f39254c2d`.

## Limits

- Use it for the crop game only. With reasoning switched on
  it opened no thinking block on 40 of 40 benchmark items and hit 14. On 16 ordinary prompts it answered 14
  correctly, with no reasoning on 15 of them, and one reply was a game move. For any other use, load the base
  model without the adapter.
- Measured on ScreenSpot-Pro and on a development split of GroundCUA applications only.
- In 397 of 619 misses the final crop did not contain the entire target box.
- One training run; no repeat with another seed.

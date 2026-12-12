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
| Base model, one look at the whole screen at full size | 44.6% |
| Base model, zooming twice by its own click (no training) | 51.7% |
| This adapter, crop game | 60.9% |

The base rows are the mean of three seeds with sampled decoding; the adapter's row is one run with greedy decoding.
The checkpoint's card reports 72% when the base model writes its reasoning first, so this adapter does not make
the model better than its own reasoning mode. It makes the mode without reasoning better. The writeup has the
method, the other measurements and the limits: [[writeup link]].

## How to use it

The adapter is meant to be driven by the evaluation code of the project, which plays the game and enforces its
limits:

```bash
git clone https://github.com/ebsc0/halo && cd halo   # inside Halo's image, or with transformers 5.24.1 and peft
python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research \
  --adapter [[this repository]] --policy zoom --looks model --moves greedy --click greedy --seeds 1 --out /tmp/ssp
```

`competition/zoom/game.py` defines the views and the moves, and `competition/zoom/moves.py` the tokens: a digit
`1` to `9` zooms, a capital `A` to `I` steps sideways, `=` looks again, and `(x, y)` clicks in the pixels of the
current view. Every call shows one view at about 960 image tokens, with the answer forced to start after
`<|message_model|><|content_text|>`; a view that has been looked at k times runs with k passes
(`loop_num_passes`).

## Training

- Data: instructions written by Muse Ember 1.1 and checked by Jev 1.14 for elements of `ServiceNow/GroundCUA`
  (MIT), on canvases of the benchmark's screen sizes; 48,370 training targets. The three applications GroundCUA
  shares with ScreenSpot-Pro were left out, and no benchmark image or text was used. Dataset: [[dataset link]].
- Method: supervised training on a teacher's games with Halo's SFT, LoRA rank 64 (alpha 128) on the attention
  projections of the text tower; two rounds, 69,529 rows, about 14 hours on one H200.
- Files: `adapter_model.safetensors` and `adapter_config.json` are the model after round 2 (step 1,719).

## Limits

- Use it for the crop game only. With the adapter the model no longer writes reasoning: with reasoning switched on
  it opened no thinking block on 40 of 40 benchmark items and hit 14. For any other use, load the base model
  without the adapter.
- Measured on ScreenSpot-Pro and on a development split of GroundCUA applications only.
- It loses the target while zooming on about a quarter of the benchmark's items.
- One training run; no repeat with another seed.

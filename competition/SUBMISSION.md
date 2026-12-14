# Learning where to look

- Track: ft-inkling
- Model: thinkingmachines/TML-d24-varloop-research
- Best-use tracks: modal, openrouter
- Team lead: @ebsc0
- Branch of the public fork that holds the final code: work
- [Post on X](https://x.com/ebsc0/status/2132343725368246387)

## What changed and why

On a dense desktop, one wrong zoom can put a button outside the next view. I used Halo SFT to train a rank-64
LoRA on 69,529 decisions in a crop game. The model selects a window, steps sideways, asks for another pass
through its loop or clicks. The training forward in `competition/zoom/views.py` lets the pass count vary by row.
The adapter comes from the last step of round two. Offline GRPO did not improve it.

## Result

On all 1,581 ScreenSpot-Pro items, the base model zooming twice toward its own click hit **52.81%**.
The adapter playing the crop game hit **60.85%**. Both used greedy decoding, batch size 1 and no written
reasoning on one H200. Three evaluation seeds gave identical predictions within each system.
The adapter gained 270 items and lost 143. Of 127 net fewer misses, 121 were on
final views that did not contain the entire target.

- A separate control using the same fixed zoom rule on both sides scored 52.81% and 61.92%.
- With zoom still available, disabling repeat looks reduced accuracy from 60.85% to 58.76%.
- Text: 63.36% to 70.62%. Icons: 35.76% to 45.03%. Mean generation time: 3.81 to 2.03 seconds.
- Sampled at temperature 1: 51.72% to 50.71%. Without zoom the greedy adapter scored 37.25%.
- On 1,418 items without a similar training instruction: 52.68% to 59.66%.
- The [writeup](https://huggingface.co/spaces/ebsco/crop-game) gives the other controls and [evidence](artifacts/README.md).

## How to reproduce

```bash
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out-root /tmp/ssp-eval
```

In the Halo 1.3.0 image, allow about 60 minutes for one adapter evaluation, excluding downloads.
For the baseline replace only the model ID with `thinkingmachines/TML-d24-varloop-research`.

## What it builds on

[Thinking Machines](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) released the checkpoint.
[GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) supplied screenshots and labels.
[ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) supplied the benchmark.

## Limits

The comparison changes both weights and policy. Public benchmark statistics shaped the training data.
Common instructions recur, and one training screenshot also appears in development. No source PNG matched
the benchmark by SHA-256. The adapter changes responses outside the game. Use the base model for other tasks.
The manifest lists the coding agents. Their session logs contain private material and are omitted.

## Acknowledgment

- Rules read and accepted by: @ebsc0, 2026-12-04

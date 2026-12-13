# Learning where to look

Team lead: @ebsc0 · White Circle Halo Competition · `ft-inkling`

A model can miss a button before it ever tries to click. If its first zoom cuts the button out of the picture, a better coordinate prediction won't help.

I used Halo to teach Thinking Machines' TML-d24-varloop-research to choose its next view with a single token. On ScreenSpot-Pro, accuracy rose from **52.81% to 60.85%** and mean generation time fell from **3.81 to 2.03 seconds** on one H200. Both systems zoomed. Neither wrote out its reasoning.

Training improved accuracy even when I held the zoom rule fixed: the adapter hit 61.92% in 3.60 seconds. Letting it choose its own moves saved time at a small cost in observed accuracy.

[Code](https://github.com/ebsc0/halo/tree/work/competition) · [Adapter](https://huggingface.co/ebsco/TML-d24-varloop-crop-game-lora) · [Training data](https://huggingface.co/datasets/ebsco/groundcua-crop-game) · [Predictions](https://github.com/ebsc0/halo/tree/work/competition/artifacts) · [Video](#demo) · [Reproduce](#reproduce)

{{trace}}

In this example the model has to find the zoom button in Wireshark. It first chooses the upper left of the desktop. Then it chooses the top middle of that crop. The third answer, `=`, asks for another pass over the same pixels. The fourth gives a point inside the magnifying glass with a plus sign.

## Where the extra hits came from

The base model, [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), can already zoom with a little help. Ask it for a click, take the window whose centre is closest to that point and repeat. After two zooms, use its third click. I tried five combinations of depth and pass count on my development set and used the best of those zoom policies as the baseline.

The trained model chooses windows directly. Across all 1,581 benchmark instructions, it hit 270 targets the baseline missed and missed 143 the baseline hit. They agreed on the other 1,168. The difference is 127 extra hits, or 8.03 percentage points using the unrounded counts.

{{errors}}

I counted each miss once, according to whether the final view contained the entire target box. Of the 127 net fewer misses, 121 were on views missing some or all of the target. A click can still hit a partly visible target. I counted 20 such hits for the baseline and 12 for the trained model.

The difference appears early. Among zooms that started with the whole target visible, the first zoom kept it visible 74.5% of the time for the baseline and 81.9% for the trained model. At the next depth the rates were 88.6% and 88.4%. The two policies reach different views, so these counts describe where the errors occurred. They don't isolate the effect of the weights.

### What if the zoom rule stays fixed?

The headline comparison changes the weights and the way the model plays. To separate them, I ran one additional greedy evaluation per model. Both had to predict coordinates three times, with two loop passes per call. I blocked the move tokens on both sides. The same rule picked the window nearest each predicted point. The mask left every base prediction unchanged.

| Coordinate prediction | Base | With adapter | Gain |
|---|---:|---:|---:|
| Before either zoom | 429 / 1,581 | 552 / 1,581 | +7.78 pp |
| After one zoom | 741 / 1,581 | 892 / 1,581 | +9.55 pp |
| After two zooms | 835 / 1,581 | 979 / 1,581 | +9.11 pp |

Only the last point counts in the score. The two earlier rows are intermediate predictions from the same runs. At the first step both models saw exactly the same pixels. The adapter already hit 123 more targets. After that their crops could differ because their points differed.

With the fixed rule, training raised accuracy from 52.81% to 61.92%. The adapter gained 266 items and lost 122. The application-level 95% interval for the gain was +5.95 to +12.22 percentage points.

The fixed rule also scored 17 more hits than the learned policy on the same adapter. It gained 104 items and lost 87, a difference of +1.08 points with an application-level interval of −0.45 to +2.60. The clearer difference was time: 3.60 seconds with the fixed rule versus 2.03 with the learned one. I kept the policy selected on development data as the headline and report this later control separately.

### How consistent was the gain?

| Application group | Targets | Base zoom | Crop game | Net hits |
|---|---:|---:|---:|---:|
| CAD | 261 | 35.63% | 48.66% | +34 |
| Creative | 341 | 54.25% | 56.60% | +8 |
| Development | 299 | 52.84% | 58.53% | +17 |
| Operating system | 196 | 47.96% | 58.16% | +20 |
| Office | 230 | 67.83% | 80.00% | +28 |
| Scientific | 254 | 58.66% | 66.54% | +20 |
| All | 1,581 | 52.81% | 60.85% | +127 |

The crop game improved on 19 of 26 application sets, tied on two and lost on five. The gain was 9.27 points on icons and 7.27 on text. A paired bootstrap gave a 95% interval of +5.57 to +10.50 points. Resampling whole applications widened it to +4.68 to +11.36.

I ran each greedy headline policy three times, with seeds 0, 1 and 2. Within each policy all 1,581 points and move sequences matched across runs. Both intervals use 10,000 draws with replacement from the seed-0 predictions only. In each draw I kept both systems' answers together and counted each item equally. These intervals measure sensitivity to which tasks were included. I trained the submitted adapter once, so they say nothing about variation across training runs.

## The crop game

The median icon in ScreenSpot-Pro is 28 pixels across. The model encodes a 40 by 40 pixel patch as one image token. Shrink a four-megapixel screen to fit about 960 tokens and a small icon can be hard to distinguish from its neighbours.

The model has another way to spend computation. Layers 6 through 17 of its 24 layers can run repeatedly. I gave the model a choice between seeing different pixels and spending another pass on the current ones.

| First token | What happens next |
|---|---|
| `1` to `9` | Zoom into one of nine overlapping windows in reading order. Each is half the width and height of the current view. |
| `A` to `I` | Switch to another window of the same parent to recover from a wrong turn. |
| `=` | Show the same view again, running the loop once more than on the previous call. |
| `(` | Finish a click as `(x, y)` in the displayed view. Map it back to the original screen. |

Each decision is a fresh model call with the same instruction. A new view starts at one pass. Each game gets up to six calls, at most three looks at one view and up to fourfold magnification. The runner masks illegal moves and requires a click on the last call. An unparseable final answer is a miss. Only the last point counts.

### Why a new view starts fresh

My first design carried internal messages from one crop into the next. I tested it before training on 145 early development games. A teacher chose the views from the correct box, so the model only had to click.

| What reached the last view | Hits out of 145 |
|---|---:|
| Messages from the preceding view at every position | 20 |
| Messages at text positions only | 64 |
| No earlier view, one pass on the final crop | 99 |
| No earlier view, three passes on the final crop | 113 |

I kept the model's usual message passing within a view and discarded it across view changes. This experiment was on the untrained checkpoint. It doesn't tell us whether training could teach the model to carry information across crops.

### The cost of a click

| Policy | Hit rate | Calls | Loop passes | Image tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Base, one small view | 30.34% ± 0.60 | 1 | 3 | 944 | 1.8 |
| Base, one full view | 44.63% ± 0.73 | 1 | 3 | 3,402 | 4.1 |
| Base, two zooms | 52.81% | 3 | 6 | 2,832 | 3.81 |
| Adapter, two fixed zooms | 61.92% | 3 | 6 | 2,832 | 3.60 |
| Adapter, crop game | 60.85% | 3.90 | 4.76 | 3,684 | 2.03 |
| Adapter, three looks before clicking | 61.67% | 4.99 | 7.99 | 4,711 | 3.04 |

All rows use the full benchmark. The first two sample at temperature 1 and show means and standard deviations over three seeds. The remaining rows use greedy decoding. A full view caps the long side at 4,096 pixels. I summed generation times across calls per item, excluding image loading, setup and network time. The two headline times average all three runs, each split between two workers sharing one H200. The adapter with fixed zooms and the forced three-look policy each ran once.

The crop game reads 30% more image tokens than the baseline zoom. But the baseline writes full coordinates at every step. A window choice costs one output token, so the trained model generates 11.2 tokens per item instead of 25.8. Forcing three looks gained 28 items and lost 15 for about one extra second per item.

**Sampling reverses the comparison.** With moves and clicks sampled at temperature 1, the adapter scored 50.71% ± 0.65 against 51.72% ± 0.88 for the base zoom over three seeds. The adapter's first zoom then kept the target only 72.7% of the time. I chose greedy play for the adapter on development data before scoring it on ScreenSpot-Pro. The main comparison uses greedy decoding for both systems.

### Changing the views

With three passes on the small whole-screen view and no zoom, the adapter hit 589 of 1,581 targets (37.25%). It hit 52.81% of text targets but only 12.09% of icons. With its own zooms it hit 45.03% of icons.

The first no-zoom diagnostic sampled the first allowed token and then decoded greedily. I corrected the mask and reran it. The change added four hits, from 37.00% to 37.25%. Neither headline policy used the affected code path.

When a teacher used the true box to choose the views, the adapter scored 77.17%, including 70.20% on icons. The teacher used three passes per call and more loop passes in total. It recovered 299 items but lost 41 that the model got right on its own. It needs the answer key, and even then it doesn't win on every item.

## How I trained it

### From interface labels to actions

[GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) labels controls by name. Users ask for actions. I drew elements from desktop screenshots and asked Muse Ember 1.1 to phrase an instruction for an outlined control. Jev 1.14 checked each phrase against a smaller crop.

I compared 14 writers on 200 elements. For Ember, the pilot had 175 graded phrases in the correct-or-wrong comparison. The checker kept 140 at a threshold of 0.8. Of those, six were graded wrong, down from 18 errors in 175 before filtering. I didn't grade the final corpus. The longer wording bands used a stricter threshold of 0.85 from nine words up.

The teacher knows the box. It zooms until the target appears at least 80 pixels along its long side and 20 along its short side, or until the game limits stop it. It then clicks the centre. I also started games partway down the path and in wrong windows so the model could practise recovery.

The pool contains 80,618 games on 48,370 training targets. The two supervised rounds together used 69,529 decisions on 43,341 distinct targets. Other targets were available for reinforcement learning. The [data log](https://github.com/ebsc0/halo/blob/work/competition/data/LOG.md) records the draws, thresholds, rejected alternatives and label checks.

### Training variable pass counts in Halo

Each training row shows one view, an instruction and the next action. To request *K* passes in a row, the dataset lists that view *K* times. A [training forward](https://github.com/ebsc0/halo/blob/work/competition/zoom/views.py) folds the repeated image blocks onto one span of token positions, runs the loop *K* times and restores the row length for the existing loss. Inference uses the stock model with its pass count set for each call.

I checked this against Halo's stock forward on a training example. The losses matched at one, two and three passes. The adapter gradients matched bit for bit at one pass. At two and three, relative differences reached 2.65%, with cosine similarity at least 0.99965. A control that gave both heads the same unfolded tensor shape eliminated the discrepancy. The [checks](https://github.com/ebsc0/halo/tree/work/competition/artifacts/checks) include runs with and without gradient checkpointing.

Halo 1.3.0 trained a rank-64 LoRA with alpha 128 on the text tower's attention projections. That updates 30,867,456 parameters. Each step accumulated 16 rows of batch size one on one H200.

| Supervised round | Rows | Steps | Peak learning rate | Development hits |
|---|---:|---:|---:|---:|
| First draw | 42,029 | 2,627 | 0.0001 | 817 / 1,083 |
| Continue on the second draw and 2,500 unused rows | 27,500 | 1,719 | 0.00005 | 833 / 1,083 |

Round one started on Modal and resumed from step 1,000 on Hugging Face Jobs. Round two started from the final adapter of round one. The two rounds took about 14 H200 hours. Round two gained 52 development targets and lost 36. I selected it on that split before running the trained model on the benchmark.

## What overlaps with the benchmark?

The training screenshots came from GroundCUA. I didn't supply ScreenSpot-Pro examples to the label writers. I did use aggregate statistics from its public annotations: I tiled screenshots to the eight most common resolutions and matched instruction length and capitalization, with a cap on frequent opening words. One fifth of the instructions were bare labels.

I excluded Blender, PyCharm and VSCode by application name. This doesn't rule out shared interfaces. Ubuntu Terminal and GNOME controls occur in training, and ScreenSpot-Pro includes Linux desktop tasks. IntelliJ IDEA shares controls with other JetBrains applications. I held out eight development applications by name. Related applications in training share some of their controls.

I traced all 69,529 supervised rows back to the 19,455 GroundCUA screenshot files used to build their canvases. None shared a SHA-256 digest with a ScreenSpot-Pro image. The [image audit](https://github.com/ebsc0/halo/blob/work/competition/artifacts/image-audit.json) compares the source files. It cannot detect re-encoding or cropping.

### A visual check beyond file hashes

I compared each of the 1,551 distinct benchmark screenshots with all 19,189 distinct supervised source screenshots. I resized each to 64 by 64 RGB pixels and measured root mean square error on a 0 to 255 scale. Lower is more similar. To see what this catches, I also compared each benchmark screen with altered copies of itself.

| Comparison | Distance |
|---|---:|
| Half-size copy, largest distance | 1.26 |
| JPEG at quality 75, largest distance | 2.06 |
| Closest training and benchmark pair | 5.75 |
| Two percent cropped from each edge, median distance | 29.85 |

No training image was as close as either resize or JPEG control. A small crop can change the distance considerably, so the [visual audit](https://github.com/ebsc0/halo/tree/work/competition/artifacts/overlap) cannot rule out edited copies. The application bootstrap keeps repeated benchmark screens together.

The development split had more overlap. One identical image appeared under Matrix in training and Element in development, affecting two targets. Some terminal windows also looked nearly identical. I removed every development canvas containing any tile within 2 RMSE units of a training screenshot for a sensitivity check. That left 955 of 1,083 targets. The adapter hit 736 of them (77.07%), close to its original 76.92%. This check did not change model selection.

### Repeated instructions

Common instructions recur independently. After training I compared each benchmark instruction with the user text in the two supervised rows files. The table reports the same saved predictions on successively smaller subsets. No example was removed from the headline result.

| Instructions retained | Items | Base zoom | Crop game | Gain |
|---|---:|---:|---:|---:|
| All | 1,581 | 52.81% | 60.85% | +8.03 pp |
| No verbatim match | 1,509 | 52.29% | 60.11% | +7.82 pp |
| No match after normalization | 1,461 | 52.64% | 59.89% | +7.26 pp |
| No match at similarity 0.90 or higher | 1,418 | 52.68% | 59.66% | +6.98 pp |

Normalization lowercases the text and joins runs of ASCII letters and digits with spaces. Similarity is Python's `SequenceMatcher` ratio on those strings, benchmark instruction first. The 163 matching or similar instructions show a larger gain, 17.18 points. Two instructions with different wording can still mean the same thing.

As a separate check, 143 screens had dimensions outside the eight training canvas sizes. The baseline hit 71 and the crop game hit 89. Both analyses are post hoc and use the [same predictions](https://github.com/ebsc0/halo/blob/work/competition/artifacts/paired.json).

## What went wrong with reinforcement learning

The supervised adapter played 3,000 games on targets not used in supervised training. At each visited state it sampled six candidate actions. A click earned one for a hit and zero otherwise. For a move I played the rest of the game greedily and scored the final click. Halo's offline GRPO compared candidates within each group. Groups with identical returns supplied no training signal.

In a pilot I subtracted 0.02 per step to break ties. In 62 of 101 retained groups all candidates had the same hit or miss outcome. Normalizing within the group turned small time penalties into the only signal in those groups. I dropped the penalty before the main run.

{{rl}}

The first run used 2,351 groups. At step 100 it gained 17 net development hits, but on ScreenSpot-Pro it gained 75 and lost 92, scoring 59.77%. I used that benchmark result to decide whether another round was worth running. By step 300, 829 of 1,083 development answers had no parseable point.

One possible cause is the way moves compete with clicks. In the saved groups, answers starting with `(` earned 0.54 on average, against 0.67 for `=`. The summed standardized advantage of those click answers was about −312. A move has one token, while the click shares its advantage across a sequence of digits and punctuation. The imbalance may have discouraged the model from producing valid coordinates.

I split the same samples into click-only and move-only groups. The second run retained 2,227 groups and reached step 274 of 334 before credit ran out. The last saved checkpoint, step 200, scored 77.56% on development against 76.92% for supervised training. It gained 44 items and lost 37, below the 78.4% threshold for another round. The first run also looked healthy at step 200, so I don't know if splitting the groups prevented the later collapse. I didn't evaluate the second run on ScreenSpot-Pro.

I kept the supervised checkpoint.

## Demo

I gave the model one instruction at a time on a real 2560 by 1440 Linux desktop in a Daytona sandbox. The runner executed each click, took the next screenshot and continued even after an error. I supplied the plan. The model chose where to click.

{{video}}

| Desktop attempt | Base, one view | Crop game |
|---|---:|---:|
| TeXstudio, edit a paper | 2/8 | 7/8 |
| Repeat with one corrected instruction | 3/8 | 8/8 |
| TeXstudio, formatting | 4/9 | 8/9 |
| Wireshark, navigation | 0/8 | 0/8 |
| Wireshark, statistics | 2/8 | 8/8 |
| All attempts | 11/41 | 31/41 |

In the first Wireshark attempt, the second click minimized the window. The next six instructions had no visible target. In the first TeXstudio attempt I asked for an infinity symbol that wasn't in the open panel. I changed it to a summation sign for the repeat. Both attempts count.

The base model made a single three-pass prediction on the same screenshots. Its clicks were drawn but never executed. The [step records](https://github.com/ebsc0/halo/blob/work/competition/artifacts/demo/steps.json) include the visual verdicts. This small demonstration uses a different baseline from the benchmark.

## Limits

The [checkpoint card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/422ff4f8) lists 72% at three passes on the original ScreenSpot-Pro task. That is higher than my result. My comparison is between systems that answer without written reasoning.

With reasoning enabled, the base model averaged 213 seconds and 1,245 generated tokens on 13 items before the time budget expired. It hit eight. The crop game hit nine of those 13, averaging 2.14 seconds. Two base replies reached the 2,048-token cap. This sample is too small to compare accuracy, and I didn't reproduce the card's evaluation.

**Use the adapter only for the crop game.** With reasoning requested on 40 benchmark items, the adapter answered directly every time. Ten replies were game moves instead of coordinates. A separate check on 16 ordinary prompts found 14 correct answers but also a Python request answered with `=` and a spelling error the base model avoided. The base model ran out of tokens on six prompts. The adapter changed how the model answered ordinary prompts. The small probe cannot establish how well it retains general capabilities.

## Related work

[ZoomClick](https://arxiv.org/abs/2512.05941) and [UI-Zoomer](https://arxiv.org/abs/2604.14113) use crops at inference without training. [GUI-C²](https://arxiv.org/abs/2605.30884) trains coarse-to-fine grounding, [ReLaViS](https://arxiv.org/abs/2610.05185) studies recurrent visual search, and [InnerZoom](https://arxiv.org/abs/2606.30084) works within one forward pass. [GUI-Actor](https://arxiv.org/abs/2506.03143) offers an alternative to generating coordinates. [DeepEyes](https://arxiv.org/abs/2505.14362) and [ViGoRL](https://arxiv.org/abs/2505.23678) study visual actions and grounding in reinforcement learning.

Here the model can ask for another pass through its own loop as well as a different crop. I didn't run those published systems. The comparison is between two ways of using a single checkpoint.

## Reproduce

Use the `work` branch in the public Halo 1.3.0 Hopper image on an H200. The two evaluation commands differ only in the model ID. The evaluator loads a PEFT adapter on its base and selects the learned policy, or runs the training-free zoom for the unmodified checkpoint. Each model gets its own output directory. One seed takes an estimated 60 minutes for the adapter and 110 for the base, excluding cold downloads.

```bash
git clone --branch work https://github.com/ebsc0/halo.git
cd halo
python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --seeds 1 --out-root /tmp/ssp-eval
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out-root /tmp/ssp-eval
```

To reproduce the fixed-rule control, run both commands with `--policy click-zoom --depth 2 --looks 2 --forbid-moves --click greedy` and a fresh `--out-root /tmp/ssp-fixed`. For the adapter without zoom, use `--policy click-zoom --depth 0 --looks 3 --forbid-moves --click greedy --out-root /tmp/ssp-no-zoom` in place of those options.

For three evaluation seeds, change `--seeds 1` to `--seeds 3`. To check the paired comparison without loading a model, run `python competition/eval/paired.py`. The [evidence guide](https://github.com/ebsc0/halo/blob/work/competition/artifacts/README.md) includes the overlap command and the original logs.

For training, mount a writable scratch volume at `/mnt/halo` for the 19 GB of views and the checkpoints. These commands reproduce the two stages with external logging disabled. The [training notes](https://github.com/ebsc0/halo/blob/work/competition/train/REPRODUCE.md) explain how the original jobs resumed across providers. I checked the settings against their logs, but haven't repeated training end to end.

```bash
python competition/data/fetch_dataset.py
python competition/train/sft_views.py competition/train/varloop-views-lora.yaml --report_to=none
python competition/train/sft_views.py competition/train/varloop-views-lora-round2.yaml --report_to=none \
  --init_adapter=/mnt/halo/runs/varloop-views-lora/checkpoint-2627
```

## Sources and versions

| Resource | Version and use |
|---|---|
| [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | `422ff4f8`, Apache 2.0, base checkpoint |
| [GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) | `5d6845b0`, MIT, source screenshots and annotations |
| [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | `210e78d3`, MIT per dataset card, evaluation |
| [Halo](https://github.com/whitecircle/halo) | `d1828363`, 1.3.0, Transformers 5.24.1, PEFT 0.22.0, TRL 1.14.2 |
| Instruction generation | `muse-ember-1.1`, `typesafe/jev-1.14`, `google/gemini-4-neon` for pilot grades |

The [writer registry](https://github.com/ebsc0/halo/blob/work/competition/data/rewrite_pilot.py#L30-L49) lists the other 13 pilot models with their API IDs. The [raw labels](https://huggingface.co/datasets/ebsco/groundcua-action-phrases-raw) include rejected phrases. In the pi harness Claude Fable 5.2 and GPT 6.2 Astra led different phases. Claude Opus 5.5, GPT 6.2 Sol, Gemini 4 Neon and DeepSeek V4.1 Flash also contributed.

## Platforms used

| Platform | Work and scale |
|---|---|
| Modal | Base measurements, rank-16 pilot, start of rank-64 training, CPU labelling, canvas rendering and shared storage. About $200 of credits. |
| Hugging Face | Jobs resumed the first round and ran the second, sampled games and trained offline GRPO. Buckets and Hub stored outputs. $150 of job credits. |
| NVIDIA Brev | H200 evaluations, controls and demo server. About $79 in total at $6.48 per hour, estimated from running time. |
| Daytona | Desktop attempts, CPU packing of 40 image shards and comparison of 21,501 source images. Estimated under $1. |
| Meta Model API | Muse Ember 1.1 generated instructions on the free tier. |
| OpenRouter | Jev scored 120,041 nonempty phrases for $6.09. Gemini graded the pilot, four models wrote pilot phrases and Inkling-2-Mini ran an early baseline. About $20 total. |
| Nebius Token Factory | Nine writer models in the 200-element pilot and a neighbour check. Cost not recorded. |
| Weights & Biases | Training curves on the free tier. |

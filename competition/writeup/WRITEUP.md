# Post-training a looped model to click by zooming

Team lead: @ebsc0

An entry for the White Circle Halo Competition, track `ft-inkling`. [Code](https://github.com/ebsc0/halo/tree/work/competition), [model](https://huggingface.co/ebsco/TML-d24-varloop-crop-game-lora), [training data](https://huggingface.co/datasets/ebsco/groundcua-crop-game) and [raw labels](https://huggingface.co/datasets/ebsco/groundcua-action-phrases-raw).

## Result

`thinkingmachines/TML-d24-varloop-research` answers a ScreenSpot-Pro item with a few one-token moves and a click, and writes no reasoning. After post-training it hits 60.9% of the 1,581 targets. Before training its best single look hits 44.6%. The best method I found that needs no training, zooming twice towards the model's own click, hits 52.8%.

| Method | Trained | Hit | Text | Icon | Model calls | Loop passes | Image tokens | Seconds |
|---|---|---|---|---|---|---|---|---|
| One look at the whole screen, shrunk to a view | no | 30.3 ± 0.6 | 40.5 | 13.9 | 1 | 3 | 944 | 1.8 |
| One look at the whole screen, full size | no | 44.6 ± 0.7 | 56.3 | 25.7 | 1 | 3 | 3,402 | 4.1 |
| Zoom twice by the model's own click | no | 51.7 ± 0.9 | 61.8 | 35.5 | 3 | 6 | 2,832 | 3.9 |
| Zoom twice by the model's own click, greedy | no | 52.8 | 63.4 | 35.8 | 3 | 6 | 2,832 | 3.9 |
| **Crop game, greedy** | yes | **60.9** | 70.6 | 45.0 | 3.9 | 4.8 | 3,684 | 2.0 |
| Crop game, three looks before each click, greedy | yes | 61.7 | 71.2 | 46.2 | 5.0 | 8.0 | 4,711 | 3.0 |
| Crop game, sampled | yes | 50.7 ± 0.7 | 60.2 | 35.3 | 3.9 | 4.6 | 3,649 | 1.9 |

Every row is all 1,581 items of `likaixin/ScreenSpot-Pro` on one H200, and a click counts when it lands inside the target's box. A row with a spread is the mean and standard deviation of three seeds under the model's own recipe, which samples at temperature 1. A greedy row takes the likeliest token at every step, so it is one run and has no spread. Calls, passes, tokens and seconds are per item; seconds are model time.

The comparison that counts is greedy against greedy: 60.9% against 52.8%, a gain of 8.0 points. I fixed greedy play for the trained model on my development split before it saw the benchmark. Greedy play also helps the untrained model's zoom, by 1.1 points.

{{fig:results}}

These limits belong beside the number.

- The trained model has to be played greedily. With its moves and its click sampled at temperature 1 it scores 50.7% ± 0.7, below the training-free zoom. Sampling picks a wrong window more often: the first zoom keeps the target 72.7% of the time against 81.9% under greedy play, and the target is lost on 551 items a seed against 409.
- The checkpoint's card reports 72% at three passes when the model writes its reasoning first. The no-reasoning mode after training is still below that. It is also about a hundred times quicker: on 13 benchmark items the untrained model with reasoning took 213 seconds and 1,245 generated tokens per answer on the same H200 and hit 8, and the crop game hit 9 of the same 13 at about 2 seconds each. Thirteen items are too few to compare accuracy.
- The adapter is for the crop game only. With it the model no longer writes reasoning: asked to reason on 40 benchmark items, it answered at once every time. On 16 ordinary prompts (sums, facts, a translation, questions about a screenshot) it answered 14 correctly, again with no reasoning on 15 of them, and one reply was a game move in place of a line of code.
- The gain comes from supervised training. Reinforcement learning with a sparse reward added 1.6 points on my own development split and lost 1.1 on the benchmark, as the section on reinforcement learning describes.
- The comparison in compute is close to even with the training-free zoom: the crop game makes more calls and reads more image tokens, and each call is shorter because a move is one token.

## The problem

ScreenSpot-Pro has 1,581 instructions on screenshots of 26 professional applications. The screens have a median of 4.1 megapixels, and the targets are small: a median of 111 pixels for text and 28 pixels for icons. The model reads one image token per 40 by 40 pixels, so a 4K screenshot is 5,184 tokens and an icon is less than one token wide.

The checkpoint has 24 layers, and layers 6 to 17 form a loop that it can run one to five times. Each pass after the first starts again from the states before the loop and receives gated messages from the pass before it. When the model may not write reasoning, these passes are the only place where it can spend more computation on an answer. On 80 items, with the whole screen shrunk to about 960 image tokens, it hit 16% at one pass and 28% to 30% at two to five passes.

Pixels limit it more than passes do. On the same 80 items, a half-size window that holds the target, shown at the same 960 tokens, raised the hit rate from 44% at one pass to 68% at five. So the plan was to teach the model to choose its own windows.

## Method

### The crop game

A **view** is a window of the screenshot, shown at about 960 image tokens whatever its size. Every view has nine half-size windows inside it, a quarter apart. The model looks at a view and writes one token:

- a digit from 1 to 9 zooms into that window;
- a capital letter from A to I steps sideways to another window at the same depth, for when the last zoom lost the target;
- `=` looks at the same view once more, with one more pass through the loop;
- `(` starts the click, `(x, y)`, in the view's pixels.

A game has at most six moves and at most three looks at one view, and a view is never magnified past four times. Each move is one call of the unchanged model, with the answer forced to start without a thinking block. A new view starts the loop at one pass, and a look again runs the same view at one more pass, which is how the checkpoint was pretrained to use its passes.

{{fig:game}}

The first design showed a new view at each pass inside one forward and kept the loop's messages across views. A probe on 145 games of the development split stopped that. With the teacher's views, the untrained model hit 68.3% after one pass on the last view alone. It hit 13.8% when the messages of a pass on another view reached every position, and 44.1% when they reached the text positions only. So a new view starts afresh.

### Training data

The source is `ServiceNow/GroundCUA` (MIT): 51,175 screenshots of 87 open-source desktop applications with a box and a name for each element. I left out the three applications it shares with the benchmark, Blender, PyCharm and VSCode, and held out eight applications as a development split: Bash, Brackets, Chromium, Element, LibreOffice Calc, Mastodon, Mozilla Firefox and QGIS. No ScreenSpot-Pro image or text went into training or into a prompt. Only counts of the benchmark shaped the data.

GroundCUA names its elements ("Bold"), and the benchmark gives short actions. Muse Ember 1.1 wrote an action phrase for each chosen element from a crop with the element outlined, and the Jev decision model scored whether the phrase fits that element. I kept phrases that scored 0.8 or more. Both were chosen in a pilot: fourteen writers on 200 elements, graded by Gemini 4 Neon, whose grades I checked by hand on 69 phrases and agreed with on 93%. Muse Ember's phrases were 10.3% wrong on their own and 4.3% wrong among the 80% that Jev kept. Over all passes the two models wrote and scored 120,183 phrases, for $6.09 of Jev calls.

The instructions and the screens follow the benchmark's counts:

- Instruction lengths follow its histogram, with a median of four words and 30.1% at six words or more against 30.3%.
- No first word is far above the benchmark's most common one ("open", 7.2%), 74% start lowercase, and 20% are bare labels.
- Each target's screenshot is tiled with screenshots of other applications into a canvas of one of the benchmark's eight screen sizes. The canvases have a median of 4.15 megapixels, and a target covers 0.035% of its canvas against 0.04% in the benchmark.

A teacher that knows the target's box plays the game on every canvas. It zooms until the target is shown at least 80 pixels long and 20 pixels high, looks again up to twice, and clicks the centre. Six games in ten start at the whole canvas, two at a view on the way and two at a wrong window, which teaches the sideways step. The first set has 25,217 training targets in 42,029 games. A second draw of elements on the same screens brought it to 48,370 targets in 80,618 games. The development split has 1,083 targets.

### Supervised training with Halo

Training ran through Halo 1.3.0's SFT with LoRA of rank 64 on the attention projections of the text tower, about 31 million trainable parameters beside 26.4 billion frozen ones, on one H200.

A training row shows the current view once per look so far and asks for the next move. Halo's data path, loss and trainers stayed as they are. The one new piece is a wrapper of the model's forward (`competition/zoom/views.py`): when a row holds K copies of an image, it folds them onto one span of positions and runs K passes. Under Halo's own load the wrapped forward gave the same loss as Halo's forward at K passes, and LoRA gradients that agree to bf16 rounding (bitwise at one pass, cosine 0.9997 or more at two and three).

Round 1 trained on 42,029 rows, one per game of the first set, for 2,627 steps of 16 rows at a peak learning rate of 1e-4. Round 2 continued from it on 27,500 rows, 25,000 of them from the second draw's targets, for 1,719 steps at 5e-5. The two rounds took about 14 hours on one H200.

{{fig:curve}}

### Evaluation

`competition/eval/screenspot_pro.py` scores a model in one command. Each way of playing is a policy in a registry, the game's limits are enforced by masking the first generated token, and every run records calls, passes, image tokens and seconds per item.

Every choice was made on the development split: the LoRA rank, the number of rounds, when to stop reinforcement learning, and which model went to the benchmark. The benchmark was used to report, with one exception that I name here: the benchmark result of the first reinforcement-learning run decided whether a second round was worth its cost.

## Results

### By application group

| Group | One look, full size | Zoom by own click, greedy | Crop game, greedy |
|---|---|---|---|
| CAD | 27.2 | 35.6 | 48.7 |
| Creative | 42.9 | 54.3 | 56.6 |
| Development | 40.7 | 52.8 | 58.5 |
| OS | 40.0 | 48.0 | 58.2 |
| Office | 63.3 | 67.8 | 80.0 |
| Scientific | 56.2 | 58.7 | 66.5 |
| All | 44.6 | 52.8 | 60.9 |

The first column is the mean of three sampled seeds. The crop game gains most where the targets are smallest, in CAD, and least in the creative applications.

### Where it fails

On the benchmark the trained model loses the target while zooming on 409 items (25.9%) and keeps it in view but misses the click on 222 (14.0%). Its first zoom keeps the target 81.9% of the time and its second 88.4%. On the development split the same two figures are 87.6% and 93.8%, so the benchmark's screens cost it most at the first zoom.

Two more runs of the trained model split the result.

| Play of the trained model | Hit | Text | Icon |
|---|---|---|---|
| No zoom: three looks at the whole screen at view size, then the click | 37.0 | 52.6 | 11.8 |
| Its own zooms (the crop game) | 60.9 | 70.6 | 45.0 |
| A teacher's zooms, then its click (a diagnostic that reads the true box) | 77.2 | 81.5 | 70.2 |

The zooms carry the gain: without them the trained model is 6.7 points above the untrained model at the same view (30.3%), and with them it is 23.9 points higher. The zooms are also where the rest is: with perfect zooms the same click would hit 77.2%, so wrong windows cost 16.3 points, most of them on icons.

### What each part added

| Change | Measured on | Before | After | Items gained, lost |
|---|---|---|---|---|
| LoRA rank 16 to rank 64, round 1 | development, 300 targets | 72.3 | 78.0 | |
| Round 2 on the second draw | development, 1,083 targets | 75.4 | 76.9 | 52, 36 |
| Three looks before each click | development, 1,083 targets | 76.9 | 77.0 | |
| Three looks before each click | benchmark | 60.9 | 61.7 | 28, 15 |

The development split is easier than the benchmark: the same model scores 76.9% there and 60.9% on ScreenSpot-Pro.

## Reinforcement learning

The reward is sparse: 1 when the final click lands in the target's box, and 0 otherwise. The trained model played 3,000 games on training targets that no supervised row had used, with sampled moves. At every state of a game it drew six answers, and each answer was scored by the outcome of its game. Halo's offline GRPO then trained the same LoRA on these groups, each answer weighed against the others of its group.

Two faults in my first setup are worth recording, because both came from how a group's rewards are compared.

- A cost of 0.02 per pass was meant as a tie-breaker. Halo's GRPO divides a group's rewards by their own spread, so in the 62 of 101 sampled groups where every answer hit or every answer missed, that 0.02 became a signal as large as a hit against a miss, and it said to click sooner. I removed the cost before the run.
- Clicks earn less than moves on average (0.54 against 0.67 for a look again), so across the 2,351 groups the click answers carried a net 312 units of negative advantage. The loss pushes down every token of an answer, so the digits and brackets of a click were pushed down for the whole run.

{{fig:rl}}

The run showed both the gain and the damage. At step 100 the model scored 78.5% on the development split against 76.9% before, with 46 targets gained and 29 lost, because it had learned to look again before clicking. By step 300 the click no longer parsed and the score was 19.9%. Scoring four checkpoints of the run, and not only its end, is what made step 100 usable.

On the benchmark the step-100 model scored 59.8%, which is 1.1 points below the supervised model and 1.9 below the supervised model with three looks. It lost the target on 476 items against 409. The gain on my own applications did not carry over.

A second run compared like with like: the clicks of a state only with each other, and its moves only with each other, on the same 3,000 games (2,227 groups). It was cut at step 200 of 334 when a compute credit ran out. It did not collapse, and it did not gain: 76.8% at step 100 and 77.6% at step 200 on the development split, against 76.9% for the supervised model, with 44 targets gained and 37 lost at step 200. That is inside the noise of 1,083 targets, so I did not run it on the benchmark and did not start a second round.

Reinforcement learning with this reward did not improve the model on ScreenSpot-Pro. What it changed reliably was how often the model looks again, and forcing three looks does that without training.

## Demo

The model server (`competition/demo/server.py`) takes a screenshot and an instruction and returns the click. A runner drove it against a Linux desktop of 2560 by 1440 pixels in a Daytona sandbox, on two applications that are not in the training data, TeXstudio and Wireshark. Each task is a list of eight or nine instructions as a user would say them. For every step the runner takes a screenshot, asks the model, draws the zoom path and performs the click.

{{video:demo-texstudio.mp4|One attempt of the task "Format a LaTeX paper" in TeXstudio: eight of nine steps hit, and the miss is shown. The video is a slideshow of the frames and does not show real time; a step took about 1.6 seconds of model time.}}

Over all five attempts the model hit 31 of 41 steps. The untrained model, asked for one look on the same screenshots, hit 11 of 41; its clicks are drawn and were never performed. Hits were judged by eye from the frames and from the next screenshot, and no attempt was retaken or cut.

- In seven steps the target was not on screen: one instruction of mine named a symbol that the open panel did not hold, and in one Wireshark attempt the second click hit the window's minimize button, which left the last six steps with no window.
- On the 34 steps with the target on screen the model hit 31. Its three misses each landed on the control beside the target, such as superscript for subscript.

{{img:demo-wireshark-step7.jpg|A step in Wireshark. The yellow and orange frames are the windows the model zoomed into, the inset is the last view as the model saw it, and the blue square is the untrained model's click.}}

## Related work

Zooming at test time with no training is known to help GUI grounding: ZoomClick ([2512.05941](https://arxiv.org/abs/2512.05941)) and UI-Zoomer ([2604.14113](https://arxiv.org/abs/2604.14113)) crop and ask again. My training-free baseline is of that kind. Learned search is also known: DeepEyes ([2505.14362](https://arxiv.org/abs/2505.14362)) and ViGoRL ([2505.23678](https://arxiv.org/abs/2505.23678)) train zooming into a model's written reasoning with reinforcement learning, GUI-C² ([2605.30884](https://arxiv.org/abs/2605.30884)) trains coarse-to-fine cropping for grounding, and ReLaViS ([2610.05185](https://arxiv.org/abs/2610.05185)) makes the search a recurrent process in latent space. InnerZoom ([2606.30084](https://arxiv.org/abs/2606.30084)) and GUI-Actor ([2506.03143](https://arxiv.org/abs/2506.03143)) go the other way and ground in one forward.

What is specific here is the model. It has a loop it can run more than once, so a move can ask for more passes on the same pixels as well as for other pixels, and every move is one token of the unchanged model with no reasoning text. I ran none of the methods above, so the numbers in this writeup compare ways of using one checkpoint and are not a ranking against them.

## Limits

- The model after training is below the same checkpoint's reported score with written reasoning, and the adapter removes that mode. With the adapter and reasoning switched on, the model opened no thinking block on 40 of 40 benchmark items, a quarter of its answers were move tokens, and it hit 14.
- A probe of 16 prompts that are not clicks (`competition/eval/regression_probe.py`) found the knowledge intact and the habit changed: 14 right answers, a thinking block on one prompt of 16, one reply that was the move token `=`, and one misspelling on a prompt that the base model got right with reasoning. The base model opened a thinking block on all 16 and ran out of the probe's 64 tokens on 6, so its count is not comparable. Sixteen prompts are a spot check.
- One training run stands behind each number. No setting was repeated with another seed.
- The development split comes from the same source as the training data. It ranked the supervised models in the order the benchmark later confirmed for the one model I ran there, and it misjudged reinforcement learning.
- About 4% of the kept instructions are wrong, estimated from 175 graded phrases.
- Deep views are magnified up to four times, so the model clicks on blurred pixels there.
- I measured ScreenSpot-Pro and my development split only.

## What I would change next

- The first zoom is the bottleneck: it loses the target on 18% of benchmark items, and perfect zooms would add 16 points. More training games on dense, full-size screens, and a first move that may keep two candidate windows, aim at that.
- Reinforcement learning needs a comparison that a state's value does not swamp. Scoring an answer against the mean reward of its own kind in its own state fixed the collapse but left little signal in 3,000 games. More games per state, or online rollouts when Halo supports them for this family, would test whether there is any.
- The adapter should keep the reasoning mode. Mixing rows with reasoning into training, or loading the adapter only for click prompts, would keep both.

## How to reproduce

All commands run from the root of the checkout inside Halo's image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one GPU with at least 64 GB.

```bash
# The post-trained model on ScreenSpot-Pro: about 60 minutes on one H200 (--shard K/N splits the items)
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out /tmp/ssp-eval/crop-game

# The base model with the training-free zoom: the same command, about 110 minutes
python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --seeds 1 --out /tmp/ssp-eval/base

# The base model's one look at full size, three sampled seeds
python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research \
  --policy full --passes 3 --seeds 3 --out /tmp/ssp-eval/full

# Training: the data (19 GB of images under /mnt/halo), then the two rounds, about 14 hours on one H200
python competition/data/fetch_dataset.py
python competition/train/sft_views.py competition/train/varloop-views-lora.yaml --report_to=none
python competition/train/sft_views.py competition/train/varloop-views-lora-round2.yaml --report_to=none \
  --init_adapter=/mnt/halo/runs/varloop-views-lora/checkpoint-2627
```

The evaluation command needs no token and installs nothing. Named as `--model`, an adapter plays the crop game and the base model plays the training-free zoom, both greedily. The labels, the games and the reinforcement-learning runs are rebuilt by the scripts under `competition/data` and `competition/train`; `competition/data/LOG.md` and `competition/zoom/LOG.md` give each step with its numbers, and `competition/artifacts` holds the logs and the per-item results of every run cited here.

## Third-party models and datasets

| Name | Version | Licence | Use |
|---|---|---|---|
| `thinkingmachines/TML-d24-varloop-research` | commit `422ff4f8` | Apache-2.0 | the model that is post-trained |
| `ServiceNow/GroundCUA` | commit `5d6845b0` | MIT | source of the training and development screenshots |
| `likaixin/ScreenSpot-Pro` | commit `210e78d3` | MIT (card) | the benchmark, for evaluation only |
| Halo | 1.3.0, `competition` branch at `d1828363` | | training framework |
| transformers, PEFT, TRL | 5.24.1, 0.22.0, 1.14.2 | Apache-2.0 | as shipped in Halo's image |
| Muse Ember 1.1 (`muse-ember-1.1`, Meta Model API) | Dec 2026 | | wrote the instructions |
| Jev (`typesafe/jev-1.14`, OpenRouter) | 1.14 | | scored the instructions |
| Gemini 4 Neon (`google/gemini-4-neon`, OpenRouter) | Nov 2026 | | judged the labelling pilot |

Thirteen other models wrote phrases in the labelling pilot only; `competition/data/LOG.md` lists them.

## Platforms used

| Platform | What ran there | How much |
|---|---|---|
| Modal | the base model's measurements, the rank-16 training run, the labelling and training-set jobs, a storage volume | about $200 of credits, H200 at about $6.10 an hour |
| Hugging Face Jobs, buckets and Hub | both rounds of the rank-64 training, the evaluations up to Dec 11, the games and training of reinforcement learning; storage of data, checkpoints, model and datasets | $150 of credits, H200 at $5.00 an hour |
| NVIDIA Brev | the evaluations of Dec 12, the demo's model server, the with-reasoning check and the probe of ordinary prompts | [[brev amount]], H200 at $6.48 an hour |
| Meta Model API | Muse Ember 1.1 wrote 120,183 instruction phrases | free tier |
| OpenRouter | Jev scored every phrase ($6.09); Gemini 4 Neon and four writers in the pilot; Inkling-2-Mini with reasoning on the benchmark | about $20 |
| Nebius Token Factory | nine open models wrote phrases in the pilot of 200 elements | not recorded, a pilot only |
| Daytona | the desktop sandbox of the demo, and a CPU sandbox that packed the dataset | under $1 |
| Weights & Biases | training curves | free tier |

The work was done with coding agents in the pi harness: Claude Fable 5.2 as the lead, and Claude Opus 5.5, GPT 6.2 Astra, GPT 6.2 Sol, Gemini 4 Neon and DeepSeek V4.1 Flash as teammates for search, review, data and evaluation code.

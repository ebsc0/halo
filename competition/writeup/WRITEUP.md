# Learning where to look

On ScreenSpot-Pro, my fine-tuned model hit **60.85% of desktop targets** in **2.03 seconds** of mean generation time. The original model, using a fixed zoom rule, hit **52.81%** in **3.81 seconds**. I used Halo to train the model to pick its own crops. I timed both models on one H200, with written reasoning turned off.

Team lead: @ebsc0 · White Circle Halo Competition · `ft-inkling`

## The idea

[Thinking Machines' TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) can run the middle 12 of its 24 layers up to five times. Each run through those layers is a **loop pass**. The weights stay the same, but each pass can use information from the one before it.

I thought a model might learn a hierarchy of information implicitly across those passes. An early pass could work out the layout of a screen, for example, and a later pass could use that layout to locate individual controls.

My original plan was to train each loop pass to handle one level of that hierarchy. For "Make the text italic" in LibreOffice Writer, the first pass would locate the toolbar, the second would find the italic button and the third would pick a point inside it.

Thinking Machines' [model page](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/422ff4f8/README.md) reports two [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) scores at three loop passes: **72.0% on the original task and 87.7% with Python**. Python lets the model crop the screen. That gap of 15.7 percentage points motivated me to try cropping, though the published results don't tell us how much of the gain came from cropping alone.

## Why cropping helps

On ScreenSpot-Pro, a click is correct if it lands inside the target's box. The median icon is 28 pixels across. To fit about 960 image tokens, I resized a 3840 by 2160 screenshot to 1640 by 920 pixels. A 28-pixel icon would shrink to about 12 pixels across. At that size, the small marks that distinguish one toolbar button from the next can be hard to see.

An image token represents a 40-by-40-pixel patch of the resized screenshot. Running the loop again can help it interpret those 12 pixels, but it can't recover detail lost during resizing. For each zoom, I went back to the original screenshot and cropped it *before* resizing. After two zooms, that same icon would be about 48 pixels across at the same input resolution.

## From loop passes to a crop game

### Why I stopped changing the image inside the loop

I originally wanted the model to zoom between loop passes within a single **model call**. In the Writer example, the first pass would see the whole screen. The next would see a crop of the toolbar along with the information the first pass had computed about the screen. The model would return one reply at the end: the click coordinates.

Before training the model to choose crops, I checked whether it could still click accurately when the image changed between passes. I used the known target boxes to supply the correct crops on 145 development examples. That way, a bad choice of crop couldn't explain a miss.

**The model did much worse when it carried information from one view to the next.** It hit 20 of 145 targets (13.8%). When I started fresh on the same final crop, a single pass hit 99 targets (68.3%).

I dropped the single-call design after [that test](#the-first-design). I never fine-tuned it, so I don't know whether training could have closed the gap.

### What I trained instead

I trained the model to choose where to zoom. It returns a window number, and my script crops that region from the original screenshot and sends it back in a new call. The new call gets the instruction and the new image, without the previous call's internal state.

Within a call, every loop pass sees the same image. I only increase the pass count when the model asks for another look at that image.

I called this the crop game. On each call the model chooses one of four actions:

- **Zoom in** (`1`–`9`). Pick one of nine overlapping windows, numbered from top left to bottom right. Each is half as wide and half as tall as the current view.
- **Move sideways** (`A`–`I`). Switch to a different window of the same parent without zooming in further. For example, `F` switches to window 6.
- **Look again** (`=`). Keep the same image and run one more loop pass on the next call, up to three passes.
- **Click** (`(x, y)`). Return a point in the current view. My script maps it back to the original screen and ends the game.

Each game allows up to six calls. If the model hasn't clicked by the sixth, it must give coordinates then.

{{trace}}

In this Wireshark example, `1` and `2` narrow the view to a 640-by-360 crop of the toolbar. The third reply, `=`, asks for another look. The fourth call runs two passes and returns `(658, 228)` in the resized 1640-by-920 image. That maps to `(577, 89)` on the desktop. The four calls used five loop passes in total.

[Code](https://github.com/ebsc0/halo/tree/work/competition) · [Adapter](https://huggingface.co/ebsco/TML-d24-varloop-crop-game-lora) · [Training data](https://huggingface.co/datasets/ebsco/groundcua-crop-game) · [Predictions](https://github.com/ebsc0/halo/tree/work/competition/artifacts) · [Video](#demo) · [Reproduce](#reproduce) · [Platforms](#platforms-used)

## Building the training data

[GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) gave me desktop screenshots with labels and boxes around controls. I added user instructions and zoom moves.

### Collecting and checking instructions

I sampled 20,000 screenshots from 76 apps for training and 800 from eight apps for development. On each screen I kept controls with a unique label and, where available, took one small, roughly square control as an icon proxy plus one other.

Take a LibreOffice Writer button labelled `italic`. I outlined it in red, doubled the 640-by-480 region around it and sent it with the app name and label to Meta's Muse Ember. It wrote "make the selected text italic." Jev via OpenRouter checked that phrase on the same region without enlarging it and scored it 0.95, above my 0.8 cutoff.

Common menu items dominated my first draw: in GnuCash alone, "open the file menu" passed 60 times. I aimed for at most three copies per app, swapped in rarer controls, reworded "open" phrases and added longer requests. About one in five kept its raw label.

### Turning a box into a game

Many GroundCUA screenshots come from small windows. My script arranged up to four screenshots from different apps onto one of eight desktop sizes and scaled and shifted the target box to match. Writer sat in the lower right of a 2560-by-1440 screen beside WordPress, Brave and LibreOffice Impress.

{{training}}

The model I trained saw unmarked images. A script I call the teacher used the target box to choose the moves. Starting from the full screen, it chose window `6`, then window `7` inside it, took another look with `=` and clicked the button's centre at `(1137, 251)` in the resized view.

### Getting more examples from one label

Knowing the box meant I could change the starting view without asking anyone to label another screenshot. For the same Writer instruction, I generated three games:

- **Full screen.** The teacher had to find the part of the desktop containing the button.
- **Correct crop.** I started inside window 6, with the button already in view. The teacher zoomed in further.
- **Wrong crop.** I started in the lower left, where the italic button was missing. The teacher's first move was `F`, switching to window 6 to bring the button back into view.

In supervised training I used the wrong crop as an input. The answer I wanted was the move that would get the button back in view. Of the 69,529 training rows, 5,343 taught the model a sideways move like this one. I only compared successful and unsuccessful actions directly in the [reinforcement learning experiment](#reinforcement-learning).

Across the training pool, 48,370 targets produced 80,618 games. About 60% started on the whole screen, 20% partway along a correct path and 20% in a wrong window.

### Training the model with Halo

I sampled individual turns from those games. Each training row paired the current view and instruction with the next move or click. The model didn't see the target box or the earlier moves. These are the three turns selected for the Writer example:

| Starting position | Turn sampled | Input to the model | Answer |
|---|---|---|---|
| Full screen | First | Full four-app screen | `6` |
| Partway zoomed | First | Crop 6 | `7` |
| Wrong window | Fifth, after recovery | Three copies of crop 7 inside crop 6 | `(1137, 251)` |

In the third row the teacher had already taken two extra looks at the last crop. I [adapted the training code](#the-game-and-the-variable-pass-training-code) to use the number of image copies as the loop count. Three copies mean the model processes one image with three loop passes.

I froze the base weights and attached a small set of trainable weights, a rank-64 LoRA adapter. I used Halo's supervised trainer to teach the adapter to predict each action as text. Round one used 42,029 rows; round two added 25,000 rows for new controls and 2,500 unused rows from round one. Together, [69,529 rows came from 43,341 controls](#the-teacher-and-the-instruction-writers) in about 14 hours on one H200.

## Results on ScreenSpot-Pro

To let the original model zoom without training, I gave it three calls under a fixed rule. After each of the first two guesses, my script zoomed into the nearest half-size window. Only the third point counted as the click. Neither model could call a Python tool or write out its reasoning.

Across 1,581 tasks, the trained model hit 270 targets the baseline missed and missed 143 it hit, for 127 extra hits.

{{errors}}

Of those 127 fewer misses, 121 were on crops where part or all of the target lay outside the final view (518 down to 397). Misses with the target fully visible fell from 228 to 222.

### Training versus the zoom rule

The headline test changed both the weights and the zoom rule, so I also ran the trained model under the same fixed rule.

| Model and zoom rule | Hit rate | Time per item |
|---|---:|---:|
| Original, two fixed zooms | 52.81% | 3.81 s |
| Trained, two fixed zooms | 61.92% | 3.60 s |
| Trained, chooses its own moves | 60.85% | 2.03 s |

With the rule fixed, supervised training added 9.11 percentage points to the final score. I also checked the first guesses, before either model zoomed. On those identical screenshots, the trained model hit 123 more targets.

Under the fixed rule, the trained model got 17 more hits than in the crop game, though the [uncertainty interval](#fixed-zooms-and-other-controls) crosses zero and it took 1.57 seconds longer. Short moves made the crop game faster: about 11 generated tokens per task instead of 25.

### Repeat looks and limits

The trained model chose `=` on 1,351 of 1,581 tasks and never asked for a third look. Turning off `=` lowered accuracy to 58.76% and mean generation time to 1.43 seconds. All 33 net extra hits came from text; on icons it gained 18 and lost 18.

These tests used greedy decoding, always picking the most likely next token. Sampling at temperature 1 kept the target in the first zoom 72.7% of the time instead of 81.9%, dropping accuracy to 50.71%, below the 51.72% sampled baseline.

Thinking Machines' 72.0% score comes from a different setup that I did not reproduce. On the same 13 items, the base model with written reasoning averaged 213 seconds per item and the crop game averaged 2.14 seconds. The sample was too small to compare accuracy.

Public ScreenSpot-Pro statistics (screen sizes, instruction lengths and capitalization) shaped my training data. Writers saw only GroundCUA screens, though short phrases repeat in both sets. On the 1,418 items [without a close text match](#overlap), the crop game gained 6.98 points.

This adapter is only for the crop game. Training changed how the model responds to [unrelated prompts](#behaviour-outside-the-game): it replied `=` when asked for a Python function.

## Reinforcement learning

In supervised training, the box told me which action to demonstrate. In reinforcement learning, I used it to score the model's own attempts.

I drew 3,000 games from a pool of 5,029 targets left out of supervised training. At each turn the model proposed six actions. A click earned 1 if it landed inside the target box and 0 if it missed. For a zoom, a sideways move or another look, I let the model finish the game and scored its final click.

I kept groups with both hits and misses. Halo's offline GRPO trainer compared actions from the same starting view. It rewarded moves that led to a hit and penalized moves that led to a miss.

On the eight development apps, accuracy rose from 76.9% to 78.5% at step 100, then collapsed. By step 300, 829 of 1,083 replies had no readable coordinates.

{{rl}}

One hypothesis is that clicks and other moves competed in the same group. Asking for `=` averaged higher scores than clicking, so below-average clicks may have penalized the parentheses, comma and digits needed for coordinates. A second run separated clicks from moves, though credits ran out before I could tell if it held up.

Step 100 of the first run scored 59.77% on ScreenSpot-Pro, below 60.85%. I kept the supervised adapter.

## Demo

I tested the supervised adapter live in TeXstudio and Wireshark on a Linux desktop. A script sent each instruction, executed the click and took a fresh screenshot for the next step.

{{video}}

Across five sessions, it hit 31 of 41 targets. In the TeXstudio formatting run above, it clicked superscript instead of subscript on step four and got the next five right.

In the first Wireshark session it missed all eight steps. After missing step one, its second click minimized the window, so the last six controls were off screen. In training, a target was always somewhere on screen. Next time I would include missing-target examples so the model can report when the requested control isn't visible.

## Technical appendix

Open any section for the full numbers, controls, data details and reproduction commands. The [per-item results](https://github.com/ebsc0/halo/tree/work/competition/artifacts) include every miss.

### Reproduce

Use the `work` branch in the public Halo 1.3.0 Hopper image on an H200 GPU. The two evaluation commands differ only in the model ID. Given the adapter ID, the script loads the LoRA weights on top of the base model and plays the learned crop game. Given the base model ID alone, it runs the fixed two-zoom baseline. Each model writes to its own output folder. One seed takes about 60 minutes for the adapter and 110 minutes for the base model, excluding cold downloads.

```bash
git clone --branch work https://github.com/ebsc0/halo.git
cd halo
python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --seeds 1 --out-root /tmp/ssp-eval
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out-root /tmp/ssp-eval
```

To disable only the second look, keep the adapter and use `--policy zoom --looks 1 --moves greedy --click greedy --out-root /tmp/ssp-one-look` in place of the original output option.

To reproduce the matched fixed-zoom control, run both commands with `--policy click-zoom --depth 2 --looks 2 --forbid-moves --click greedy` and a fresh `--out-root /tmp/ssp-fixed`. For the adapter without zooming, use `--policy click-zoom --depth 0 --looks 3 --forbid-moves --click greedy --out-root /tmp/ssp-no-zoom` instead.

For three evaluation seeds, change `--seeds 1` to `--seeds 3`. To verify the paired comparison without loading a model, run `python competition/eval/paired.py`. The [evidence guide](https://github.com/ebsc0/halo/blob/work/competition/artifacts/README.md) lists the overlap script and the saved logs.

For training, mount a writable scratch volume at `/mnt/halo` to hold the 19 GB of rendered views and the checkpoints. The commands below run both supervised rounds with external logging turned off. The [training notes](https://github.com/ebsc0/halo/blob/work/competition/train/REPRODUCE.md) explain how the original runs resumed across providers. I checked every setting against the run logs, though I have not repeated full training end to end from scratch.

```bash
python competition/data/fetch_dataset.py
python competition/train/sft_views.py competition/train/varloop-views-lora.yaml --report_to=none
python competition/train/sft_views.py competition/train/varloop-views-lora-round2.yaml --report_to=none \
  --init_adapter=/mnt/halo/runs/varloop-views-lora/checkpoint-2627
```

### Scoring, timing and uncertainty

A click counts as a hit if the final predicted point maps onto the original screen inside the annotated target box, boundary included. A reply with no parseable coordinates is a miss. The base model's two-zoom rule was the best of five zoom-depth and pass-count combinations tested on development data. I locked in greedy decoding for the trained policy on development data before running it on ScreenSpot-Pro.

| Application group | Targets | Base zoom | Crop game | Net hits |
|---|---:|---:|---:|---:|
| CAD | 261 | 35.63% | 48.66% | +34 |
| Creative | 341 | 54.25% | 56.60% | +8 |
| Development | 299 | 52.84% | 58.53% | +17 |
| Operating system | 196 | 47.96% | 58.16% | +20 |
| Office | 230 | 67.83% | 80.00% | +28 |
| Scientific | 254 | 58.66% | 66.54% | +20 |
| All | 1,581 | 52.81% | 60.85% | +127 |

The crop game improved on 19 of 26 application sets, tied on two and lost on five. The gain was 9.27 percentage points on icons and 7.27 points on text.

I ran each greedy headline system three times (seeds 0, 1 and 2). Within each system, all 1,581 move sequences and final points matched across seeds. To test how sensitive the gain is to which tasks appear in the benchmark, I ran a paired bootstrap on the seed-0 predictions. Each of the 10,000 draws resampled items with replacement, keeping both systems' answers paired and weighting items equally. That gave a 95% confidence interval of +5.57 to +10.50 percentage points. Resampling whole applications widened the interval to +4.68 to +11.36 points. Because I trained the submitted adapter once, these intervals say nothing about variance across training runs.

| Policy | Hit rate | Calls | Loop passes | Image tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Base, one small view | 30.34% ± 0.60 | 1 | 3 | 944 | 1.77 |
| Base, one full view | 44.63% ± 0.73 | 1 | 3 | 3,402 | 4.16 |
| Base, two zooms | 52.81% | 3 | 6 | 2,832 | 3.81 |
| Adapter, two fixed zooms | 61.92% | 3 | 6 | 2,832 | 3.60 |
| Adapter, crop game without `=` | 58.76% | 3.13 | 3.13 | 2,954 | 1.43 |
| Adapter, crop game | 60.85% | 3.90 | 4.76 | 3,684 | 2.03 |
| Adapter, three looks before clicking | 61.67% | 4.99 | 7.99 | 4,711 | 3.04 |

Every row covers all 1,581 tasks. The first two rows sample at temperature 1 and report means and standard deviations over three seeds. The remaining rows use greedy decoding. A full view caps the long image edge at 4,096 pixels. For the loop-pass column, I summed the configured pass count once per model call regardless of how many text tokens it generated. Timing sums model generation seconds across calls per item, excluding image loading, setup and network overhead. The two headline times average all three seeds, each split across two workers sharing one H200. The fixed-zoom control, the one-look control and the forced three-look run each ran once.

The one-look control changed only `--looks model` to `--looks 1`, so all 4,947 calls ran a single loop pass. Allowing `=` gained 65 items and lost 32, a net gain of 2.09 points with a paired 95% interval of +0.73 to +3.36 across applications. All 230 games that never chose `=` kept identical moves and points. This tests the option to look again. It does not test whether the model's learned timing beats always taking two looks.

On seed 0, the learned crop game made 3,092 zooms. It finished at zoom depths 0, 1, 2 and 3 on 6, 349, 935 and 291 items respectively. It stepped sideways 146 times across 74 items. In 15 of those games a sideways step brought the entire target back into view, and 10 of those ended in hits.

The learned policy processes 30% more image tokens than the base zoom baseline, while generating 11.2 text tokens per item versus 25.8. Forcing three looks before every click gained 28 items and lost 15 for about one extra second per item.

With sampling at temperature 1 across three seeds, the adapter scored 50.71% ± 0.65 against 51.72% ± 0.88 for the baseline. Its first zoom kept the target in view only 72.7% of the time.

### Fixed zooms and other controls

Because the headline comparison changes both the weights and the zoom policy, I ran one extra greedy control per model. Both models had to predict coordinates three times, using two loop passes per call. I blocked the move tokens (`1`–`9`, `A`–`I` and `=`) on both models so both were forced to output coordinates. The same script picked the half-size window nearest each predicted point. Blocking move tokens left every base-model prediction unchanged.

| Coordinate prediction | Base | With adapter | Gain |
|---|---:|---:|---:|
| Before either zoom | 429 / 1,581 | 552 / 1,581 | +7.78 pp |
| After one zoom | 741 / 1,581 | 892 / 1,581 | +9.55 pp |
| After two zooms | 835 / 1,581 | 979 / 1,581 | +9.11 pp |

Only the third coordinate pair counts toward the final score. The first two rows show how often the intermediate guesses used to choose crops already fell inside the target. On the first call, both models saw the exact same full-screen pixels and the adapter hit 123 more targets. After that call, their views could diverge because their predicted points differed.

Under this fixed rule, supervised training raised accuracy from 52.81% to 61.92%, gaining 266 items and losing 122. The application-level 95% confidence interval for that gain was +5.95 to +12.22 percentage points.

The fixed rule also scored 17 more hits than the learned crop game on the same adapter (104 gained, 87 lost). That +1.08-point difference had an application-level 95% interval of −0.45 to +2.60. The clearer difference was generation time: 3.60 seconds under the fixed rule versus 2.03 seconds in the crop game. I kept the crop-game policy chosen on development data as the headline system and report this matched control alongside it. On final crops, the learned policy missed 397 times when part or all of the target lay outside the crop, against 413 for the fixed rule. When the full target was visible, it missed 222 times against 189.

With three loop passes on the small whole-screen view and no zooming, the adapter hit 589 of 1,581 targets (37.25%). It hit 52.81% of text targets and only 12.09% of icons, compared with 45.03% on icons when allowed to zoom.

An initial version of that no-zoom diagnostic accidentally sampled the first allowed token before decoding greedily. I fixed the token mask and reran it, adding four hits (from 37.00% to 37.25%). Neither headline policy used that code path.

In a teacher diagnostic where a script used the true target boxes to pick the crops, the adapter scored 77.17%, including 70.20% on icons. That run used three passes per call and more passes overall. It recovered 299 items and lost 41 that the model hit on its own. I excluded it from the main comparison because it relies on the annotated boxes.

#### Where the two headline systems missed

Among zooms that started with the whole target visible, the first zoom kept it visible 74.5% of the time for the baseline and 81.9% for the trained model. At the next depth, the rates were 88.6% and 88.4%. Because the two policies visit different views, these figures describe where misses occurred and do not isolate the weights.

Both systems hit 692 targets and missed 476, agreeing on 1,168 items. I sorted misses by whether the final crop contained the entire target box. A click on a partially visible target can still land inside the box. That happened 20 times for the baseline and 12 times for the trained model, and all counted as hits.

### The game and the variable-pass training code

The base model has 24 transformer layers. Its `loop_num_passes` setting controls how many times layers 6 through 17 execute inside one forward pass, from one to five. In the crop game, every new view starts at one pass. Each `=` reply increases the pass count by one on the next call for that view.

| First token | What happens next |
|---|---|
| `1` to `9` | Zoom into one of nine overlapping windows in reading order. Each is half the width and height of the current view. |
| `A` to `I` | Switch to another window of the same parent to recover from a wrong turn. |
| `=` | Show the same view again, running the loop once more than on the previous call. |
| `(` | Finish a click as `(x, y)` in the displayed view. Map it back to the original screen. |

Each decision is a fresh model call containing the current image and the same instruction. Every game allows up to six calls, at most three looks at any single view and up to fourfold magnification. The runner masks illegal moves and forces a click on the sixth call. An unparseable final answer counts as a miss, and only the final click is scored.

#### Whole screens and known crops

Before training, I ran a [small diagnostic](https://github.com/ebsc0/halo/blob/work/competition/artifacts/checks/varloop-base.json) on 80 ScreenSpot-Pro items. The [script](https://github.com/ebsc0/halo/blob/work/competition/jobs/varloop_passes_base.py) shuffled the benchmark with seed 7, took zero-indexed positions 12 through 91 and sampled direct clicks at temperature 1. For each item, it chose one of the nine half-width, half-height windows containing the full target box. One target box did not fit inside any half-size window, leaving 79 paired items.

| Input, same 79 items | 1 pass | 2 passes | 3 passes | 4 passes | 5 passes |
|---|---:|---:|---:|---:|---:|
| Whole screenshot, hits | 13 | 22 | 24 | 23 | 24 |
| Crop selected using the target box, hits | 35 | 46 | 51 | 52 | 54 |

I budgeted about 960 image tokens per view, so each whole-screen and crop pair used the same token count (averaging 945 per view). This check measures clicking accuracy when the model already receives a good crop. It does not test finding the crop or isolate how much of Thinking Machines' published Python score came from cropping.

#### The first design

I used the base checkpoint before fine-tuning. On 145 early development games, a script chose a sequence of crops using the target box. The [experiment](https://github.com/ebsc0/halo/blob/work/competition/jobs/views_probe.py) varied which information the loop passed between views. Each comparison used the same instruction, final crop and sampling seed for a given item. The model only had to predict the click.

| What reached the last view | Hits out of 145 |
|---|---:|
| Messages from the preceding view at every position | 20 |
| Messages at text positions only | 64 |
| No earlier view, one pass on the final crop | 99 |
| No earlier view, three passes on the final crop | 113 |

I also tried giving the model a second pass on the final crop. It hit 73 of 145 targets after carrying information from earlier views at every position, compared with 104 of 145 when both passes saw only the final crop. The [saved predictions](https://github.com/ebsc0/halo/tree/work/competition/artifacts/checks) are in the two `views-v0-*.json` files.

These comparisons test the base model's ability to use changing inputs. The later [one-look control](#scoring-timing-and-uncertainty) tests whether the trained model benefits from repeating the loop on an unchanged crop.

#### Supervised training

Each training row has a user message with the current view and instruction, followed by an assistant message with the target action. To request *K* loop passes for a row, the dataset repeats that same image *K* times in the user message. A [custom training forward](https://github.com/ebsc0/halo/blob/work/competition/zoom/views.py) folds those repeated image blocks onto one span of token positions, runs the middle layers *K* times and restores the unfolded length so Halo's existing loss runs unchanged. Inference uses the unmodified model with `loop_num_passes` set per call.

I verified this wrapper against Halo's stock forward on a training row. Losses matched at one, two and three passes. Adapter gradients matched bit for bit at one pass. At two and three passes, relative differences reached 2.65%, with cosine similarity at least 0.99965. A control giving both paths the same unfolded tensor shape eliminated that difference. The [verification checks](https://github.com/ebsc0/halo/tree/work/competition/artifacts/checks) include runs with and without gradient checkpointing.

Halo 1.3.0 trained a rank-64 LoRA adapter (alpha 128) on the text tower's attention projections. I kept base weights frozen and updated 30,867,456 parameters. Each optimizer step accumulated gradients over 16 single-row batches. Both rounds ran for one epoch with a cosine learning rate schedule and 50 warm-up steps. Round two started from round one's final adapter weights with a fresh optimizer and half the peak learning rate.

| Supervised round | Rows | Steps | Peak learning rate | Development hits |
|---|---:|---:|---:|---:|
| First draw | 42,029 | 2,627 | 0.0001 | 817 / 1,083 |
| Continue on the second draw and 2,500 unused rows | 27,500 | 1,719 | 0.00005 | 833 / 1,083 |

Round one started on Modal and resumed from step 1,000 on Hugging Face Jobs. Round two continued from round one's last checkpoint. Both rounds together took about 14 H200 hours. Round two gained 52 development targets and lost 36, so I selected it on the development split before evaluating on ScreenSpot-Pro.

### The teacher and the instruction writers

#### Sampling controls

I started from the 51,175 screenshots in [ServiceNow/GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA). After excluding three applications (Blender, PyCharm and VSCode) and holding out eight for development, I sampled up to 264 screenshots per training application and filled the remainder up to 20,000 from other training screenshots. The [sampling script](https://github.com/ebsc0/halo/blob/work/competition/data/label_groundcua.py) used seed 7. Each development application contributed 100 screenshots.

I removed pointers, labels repeated on the same screen, display-only categories, boxes narrower than eight pixels on either side and boxes covering over 5% of the screen. For the icon-like slot, a control's longer side had to be at most 48 pixels with a width-to-height ratio between 0.6 and 1.7. GroundCUA does not use ScreenSpot-Pro's text and icon labels, so this filter is only a size heuristic. Requiring a unique label per screen also drops repeated controls such as identical buttons on rows of a list.

#### Writing and checking labels

I piloted 14 instruction-writing models on 200 controls. Gemini 4 Neon graded the proposed phrases, and a second review of 69 phrases agreed with it 93% of the time. For Muse Ember 1.1, 18 of the 175 phrases graded correct or wrong were wrong. Filtering with Jev at a 0.8 threshold left six wrong phrases out of 140 retained. That pilot gave the checker a larger image. A follow-up check on 338 phrases showed that a native-size view of the same area had a similar error rate at roughly one third the cost. I did not manually grade the final corpus.

For every selected control, the [writer script](https://github.com/ebsc0/halo/blob/work/competition/data/rewrite_pilot.py) sent a 640-by-480 region enlarged twofold, with the control outlined in red, along with its label and app name. The checker received the same 640-by-480 region at native size, the raw label and the proposed phrase. I kept short phrases and the 6–8 word band at scores of 0.8 or higher, and required 0.85 for the 9–13 and 12–16 word bands. I did not run a separate pilot for the longest band.

| Raw file suffix | What changed | Scored phrases | Passed threshold |
|---|---|---:|---:|
| First draw | One icon-like control and one other where available | 39,738 | 30,411 |
| `_swaps` | Replace frequently repeated controls | 8,472 | 5,599 |
| `_reworded` | Rephrase non-menu actions starting with "open" | 5,419 | 5,033 |
| `_long` | Add longer requests | 13,151 | 11,368 |
| `_more` | Draw new controls from training screens | 36,892 | 24,558 |
| `_more_reworded` | Rephrase the second draw | 4,290 | 3,899 |
| `_more_long` | Add longer requests to the second draw | 12,079 | 9,975 |
| Total | | 120,041 | 90,843 |

The [seven raw files](https://huggingface.co/datasets/ebsco/groundcua-action-phrases-raw) also keep 29 empty-screen records and 142 other attempts without a scored phrase. The first draw includes development data. Because one control can receive multiple candidate phrasings, the last column counts accepted phrasings, not distinct controls.

#### Choosing an instruction and building a screen

For each target, the [dataset builder](https://github.com/ebsc0/halo/blob/work/competition/data/build_trainset.py) chose between its raw label and its passing phrases, favouring instruction lengths underrepresented so far. I aimed for at most three copies of any instruction per app, at most 8% of instructions starting with any single word and 20% bare raw labels. The first build relaxed caps for a few targets, while the second draw dropped targets that did not fit. Requests beginning with "open" fell from 34.5% of the initial accepted phrases to 6.6% of the final training pool.

Next, the builder chose one of eight canvas resolutions and arranged screenshots into one, two or four tiles from the same split. For the filler tiles, it rejected screenshots from the target's own app and any tile holding a control whose label matched or shared a content word with the target's label. Window controls (like minimize or close) always got a single-app screen so two sets of window buttons would not compete. These filters cut ambiguity, though they cannot guarantee a unique answer in every case.

In the LibreOffice Writer example, the original screenshot measured 1894 by 986 pixels. The builder scaled it to 1280 by 666 and placed its top-left corner at `(1280, 734)` on a 2560-by-1440 canvas. It transformed the `italic` button box by the same scale and offset, placing its centre near `(1724, 818)` on the canvas. Window 7 inside window 6 starts at `(1280, 720)` and covers 640 by 360 pixels. Rescaling that centre into the 1640-by-920 view shown to the model and rounding produced `(1137, 251)`. The builder keeps unrounded coordinates throughout its intermediate math.

#### Generating games and sampling decisions

Each window is half the width and half the height of the current view. At each step, the teacher picks a window containing the entire target box. In about 70% of games it chooses the window that puts the target closest to the centre; otherwise it picks randomly among valid windows. It stops zooming once the target spans at least 80 pixels on its long side and 20 on its short side, or when no smaller zoom fits the box. Before clicking, the teacher randomly draws zero, one or two extra looks with probabilities 30%, 50% and 20%. Those counts are sampled at random and do not label how hard a control is.

Across 80,618 simulated games, 48,370 began on the full screen and 16,124 began partway down a valid zoom path. Another 16,124 began in a wrong neighbouring window whose parent still held the target, allowing recovery with a sideways step.

Of the 16,124 wrong-window games, 5,343 contributed their first turn as a supervised sideways move. The sampler could also choose a later turn, after the teacher had recovered.

For the LibreOffice Writer target `train-2614e7c570bd`, the three games below produced three training rows in round one. The bold move in each path is the answer sampled for that row.

| Start | Teacher moves in order | Saved row suffix |
|---|---|---|
| Whole screen | **6** → 7 → = → (1137, 251) | `whole-1` |
| Inside window 6 | **7** → (1137, 251) | `inside-1` |
| Inside window 7 of the original screen | F → 7 → = → = → **(1137, 251)** | `wrong-5` |

In all three rows, the text prompt following the image(s) was identical:

```text
Task: make the selected text italic

The image is 1640x920 pixels. Reply with only the pixel coordinates of the point to click, as (x, y).
```

I kept the base model's coordinate prompt unchanged and let the training replies teach the adapter when to emit a move instead of coordinates. For the first row, the entire assistant reply was `6`. For the third, it was `(1137, 251)`. Halo trained on the assistant reply as plain text, and target boxes were used only offline when constructing the dataset.

The [illustration script](https://github.com/ebsc0/halo/blob/work/competition/writeup/training_example.py) loads the raw label, rebuilds the composite canvas and checks these three examples against the published training rows. An instruction names a control without guaranteeing the action will work in the pictured app state. The Writer screenshot shows the italic button, even though no text is selected.

When assembling the training sets, the [row sampler](https://github.com/ebsc0/halo/blob/work/competition/train/rows.py) gave `=` a quarter of the sampling weight of other moves because the teacher drew extra looks randomly. Round one sampled one turn per game. Round two drew 25,000 rows from 38,589 new games plus 2,500 unused turns from round one's games, checking row IDs against round one to avoid duplicates.

| Supervised answer | Round one | Round two | Total |
|---|---:|---:|---:|
| Pick a smaller window | 16,133 | 10,690 | 26,823 |
| Move sideways | 3,296 | 2,047 | 5,343 |
| Look again | 3,977 | 3,148 | 7,125 |
| Click | 18,623 | 11,615 | 30,238 |
| Total | 42,029 | 27,500 | 69,529 |

The first draw contributed 25,217 distinct controls to supervised training. Of 23,153 controls added in the second draw, 18,124 contributed a row, leaving 5,029 distinct controls untouched by supervised training. The [build records](https://github.com/ebsc0/halo/tree/work/competition/artifacts/train) and [data log](https://github.com/ebsc0/halo/blob/work/competition/data/LOG.md) hold the full counts and settings for both rounds.

### Overlap

All training images came from GroundCUA, and the instruction writers never saw ScreenSpot-Pro examples. I did use public summary statistics from ScreenSpot-Pro's annotations to shape the training distribution. I tiled screens to its eight most common resolutions, matched instruction lengths and capitalization, capped frequent opening words and kept one fifth of instructions as bare labels.

I excluded Blender, PyCharm and VSCode by app name, which does not eliminate shared desktop elements. Ubuntu Terminal and GNOME widgets appear in training alongside Linux tasks in ScreenSpot-Pro, and IntelliJ IDEA shares controls with other JetBrains apps. Similarly, holding out eight development apps by name leaves related apps in training with some shared widgets.

I traced all 69,529 supervised rows back to their 19,455 source GroundCUA PNG files. None shared a SHA-256 file hash with any ScreenSpot-Pro image. Because the [image audit](https://github.com/ebsc0/halo/blob/work/competition/artifacts/image-audit.json) checks exact file hashes, it cannot detect resized, re-encoded or cropped copies.

#### A visual check beyond file hashes

To look past exact file hashes, I compared all 1,551 distinct ScreenSpot-Pro screenshots against all 19,189 distinct supervised source screenshots. I resized each image to 64 by 64 RGB pixels and measured root mean square pixel difference (RMSE) on a 0 to 255 scale, where lower means more similar. To see what that metric catches, I also compared every benchmark screenshot against modified copies of itself.

| Comparison | Distance |
|---|---:|
| Half-size copy, largest distance | 1.26 |
| JPEG at quality 75, largest distance | 2.06 |
| Closest training and benchmark pair | 5.75 |
| Two percent cropped from each edge, median distance | 29.85 |

No training-benchmark pair was as close as either the half-size or JPEG control. Because even a 2% border crop shifts the distance by almost 30 units, this [visual audit](https://github.com/ebsc0/halo/tree/work/competition/artifacts/overlap) cannot rule out edited copies. The application-level bootstrap keeps repeated benchmark screens grouped together.

The development split showed more overlap. One identical image appeared under Matrix in training and Element in development, affecting two targets, and some terminal windows looked nearly identical. As a sensitivity check, I removed every development screen containing any tile within 2 RMSE units of a training image, leaving 955 of 1,083 targets. On that subset, the adapter hit 736 targets (77.07%), close to its 76.92% score on the full development split, so model selection did not change.

#### Repeated instructions

Common desktop phrases recur on their own. After training, I compared every ScreenSpot-Pro instruction against the user text in both supervised training files and re-scored the saved predictions on stricter subsets. No item was removed from the headline result.

| Instructions retained | Items | Base zoom | Crop game | Gain |
|---|---:|---:|---:|---:|
| All | 1,581 | 52.81% | 60.85% | +8.03 pp |
| No verbatim match | 1,509 | 52.29% | 60.11% | +7.82 pp |
| No match after normalization | 1,461 | 52.64% | 59.89% | +7.26 pp |
| No match at similarity 0.90 or higher | 1,418 | 52.68% | 59.66% | +6.98 pp |

Normalization lowercases text and joins runs of ASCII letters and digits with single spaces. Similarity uses Python's `SequenceMatcher` ratio with the benchmark string first. On the 163 matching or highly similar instructions, the gain was larger at 17.18 percentage points. Two differently worded requests can still ask for the same action.

In a separate check, 143 benchmark screens had dimensions outside the eight training canvas sizes. On those screens, the baseline hit 71 targets and the crop game hit 89. Both checks are post hoc analyses of the [same saved predictions](https://github.com/ebsc0/halo/blob/work/competition/artifacts/paired.json).

### The two offline GRPO runs

The supervised adapter played 3,000 games on controls excluded from supervised training. At each visited view, it sampled six candidate replies. A click earned 1 for a hit and 0 for a miss. For a zoom, sideways step or repeat-look move, my script finished the game greedily and assigned the final click's outcome. Halo's offline GRPO trainer compares candidates within each group of six, ignoring groups where all six earned the same score.

In an early pilot, I subtracted 0.02 per step to break ties. In 62 of 101 retained groups, all candidates had the exact same hit or miss outcome. Normalizing rewards within the group turned tiny speed penalties into the entire learning signal, so I dropped the step penalty before the main run.

The first full run used 2,351 groups of six candidates. Of the 14,106 candidates, 8,065 earned 1 and 6,041 earned 0. The trainer converted those rewards to positive and negative advantages within each group. At step 100 it gained 17 net development hits, yet on ScreenSpot-Pro it gained 75 items and lost 92, dropping to 59.77%. I used that benchmark check to decide whether another training round was worth running. By step 300, 829 of the 1,083 development replies contained no parseable coordinates.

One possible cause is how single-token moves compete with multi-token clicks inside a group. Across the saved groups, coordinate replies starting with `(` averaged a reward of 0.54, compared with 0.67 for `=`. During GRPO, each candidate's reward is standardized relative to its group's mean and spread into an advantage score. Summed across the dataset, coordinate replies carried an advantage of roughly −312. Because a move is one token while a click spreads that negative update across parentheses, digits and a comma, the update may have discouraged valid coordinate syntax altogether.

I split the same candidate pool into click-only and move-only groups for a second run, retaining 2,227 groups. It reached step 274 of 334 before compute credits ran out. Its last saved checkpoint, step 200, scored 77.56% on development against 76.92% for supervised training (44 gained, 37 lost), below my 78.4% bar for running another round. Because the first run also looked intact at step 200, I do not know whether splitting groups prevented the later collapse. I did not evaluate the second run on ScreenSpot-Pro.

### All five desktop attempts

Each live session ran on a 2560-by-1440 Linux desktop inside a Daytona sandbox, using two apps absent from GroundCUA training. The runner captured a fresh screenshot after every click, and I judged each hit visually from the saved frames by whether the named control responded.

| Desktop attempt | Base, one view | Crop game |
|---|---:|---:|
| TeXstudio, edit a paper | 2/8 | 7/8 |
| Repeat with one corrected instruction | 3/8 | 8/8 |
| TeXstudio, formatting | 4/9 | 8/9 |
| Wireshark, navigation | 0/8 | 0/8 |
| Wireshark, statistics | 2/8 | 8/8 |
| All attempts | 11/41 | 31/41 |

In the first Wireshark attempt, the second click minimized the window, leaving the next six requests with no visible control. In the first TeXstudio attempt, I asked for an infinity symbol that was not in the open panel. I changed it to a summation sign for the repeat, and both attempts stay in the total.

For reference on those same screenshots, the base model made a single three-pass prediction whose clicks were drawn on screen instead of executed. The [step records](https://github.com/ebsc0/halo/blob/work/competition/artifacts/demo/steps.json) contain all visual verdicts. This live demonstration uses a different baseline from the ScreenSpot-Pro benchmark.

### Behaviour outside the game

Thinking Machines' [checkpoint card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/422ff4f8) lists ScreenSpot-Pro accuracy at three loop passes as 72.0% on the original task and 87.7% with Python. I did not match those numbers with direct, non-reasoning answers.

With written reasoning turned on, the base model averaged 213 seconds and 1,245 generated tokens across 13 benchmark items before hitting the time budget, hitting eight targets. The crop game hit nine of those same 13 items in an average of 2.14 seconds. Two base replies hit the 2,048-token cap. Thirteen items are too few to compare accuracy, and I did not reproduce the card's evaluation setup.

**Use the adapter only for the crop game.** When I requested written reasoning on 40 benchmark items, the adapter answered directly every time, and 10 replies were crop-game moves instead of coordinates. In a separate check on 16 ordinary prompts (12 text prompts and 4 screenshot questions), the adapter answered 14 correctly. It returned `=` when asked for a Python function and made a spelling mistake the base model avoided, while the base model ran out of tokens on six prompts. Supervised training altered responses to unrelated prompts, and this small probe cannot establish how much general capability remains.

### Related work

[ZoomClick](https://arxiv.org/abs/2512.05941) and [UI-Zoomer](https://arxiv.org/abs/2604.14113) crop screenshots at inference time without fine-tuning. [GUI-C²](https://arxiv.org/abs/2605.30884) trains coarse-to-fine clicking, [ReLaViS](https://arxiv.org/abs/2610.05185) investigates repeated visual search and [InnerZoom](https://arxiv.org/abs/2606.30084) zooms inside a single forward pass. [GUI-Actor](https://arxiv.org/abs/2506.03143) predicts click locations without generating coordinate text, while [DeepEyes](https://arxiv.org/abs/2505.14362) and [ViGoRL](https://arxiv.org/abs/2505.23678) explore visual actions and grounding with reinforcement learning.

In this project, the model can ask for extra passes through its own internal loop as well as a tighter crop. I did not run those published systems; the measurements here compare two ways of using one checkpoint.

### Sources and versions

| Resource | Version and use |
|---|---|
| [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | `422ff4f8`, Apache 2.0, base checkpoint |
| [GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) | `5d6845b0`, MIT, source screenshots and annotations |
| [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | `210e78d3`, MIT per dataset card, evaluation |
| [Halo](https://github.com/whitecircle/halo) | `d1828363`, 1.3.0, Transformers 5.24.1, PEFT 0.22.0, TRL 1.14.2 |
| Instruction generation | `muse-ember-1.1`, `typesafe/jev-1.14`, `google/gemini-4-neon` for pilot grades |

The [writer registry](https://github.com/ebsc0/halo/blob/work/competition/data/rewrite_pilot.py#L30-L49) lists the other 13 pilot models with their API IDs. The [raw labels](https://huggingface.co/datasets/ebsco/groundcua-action-phrases-raw) include rejected phrases.

I used coding agents in pi to build the data pipeline, run experiments, verify results and edit the writeup. The agents also recomputed accuracy scores from the saved coordinates and original benchmark annotations.

Claude Fable 5.2 and GPT 6.2 Astra led different phases. Gemini 4 Neon drafted the final article and GPT 6.2 Astra reviewed it. Claude Opus 5.5, GPT 6.2 Sol and DeepSeek V4.1 Flash also contributed.

### Platforms used

| Platform | Work and scale |
|---|---|
| Modal | H200s for the base measurements, rank-16 pilot and first 1,081 steps of rank-64 training. CPU workers shared a volume to label and render the screens in parallel. About $200 of credits. |
| Hugging Face | Jobs resumed round one, ran round two, sampled games and trained offline GRPO. Buckets stored runs, the Hub hosts the model and datasets, and a static Space serves this writeup. $150 of job credits. |
| NVIDIA Brev | H200 evaluations, controls and demo server. About $83 in total at $6.48 per hour, estimated from running time. |
| Daytona | Desktop attempts, CPU packing of 40 image shards and comparison of 21,501 source images. Estimated under $1. |
| Meta Model API | Muse Ember 1.1 generated instructions on the free tier. |
| OpenRouter | Jev scored 120,041 nonempty phrases for $6.09. Gemini graded the pilot, four models wrote pilot phrases and Inkling-2-Mini ran an early baseline. About $20 total. |
| Nebius Token Factory | Nine writer models in the 200-element pilot and a neighbour check. Cost not recorded. |
| Weights & Biases | Training curves on the free tier. |

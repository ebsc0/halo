# Learning where to look

Team lead: @ebsc0 · White Circle Halo Competition · `ft-inkling`

I taught a model to zoom in. Then I asked it to find the zoom button.

On ScreenSpot-Pro, the model I trained with Halo hit **60.85%** of the targets in **2.03 seconds** per instruction. The original model with a fixed zoom rule hit 52.81% in 3.81 seconds. Both answered without writing out their reasoning.

Step through one click in Wireshark. Watch the magnifying glasses in the toolbar.

{{trace}}

The model needed the one with a plus sign. Its first reply, `1`, picked the upper left of the screen. Its second, `2`, picked the top middle of that crop. By then, all three magnifying glasses were in view.

Then came `=`, the move for "let me look at this again." The model took another pass over the same pixels before giving me coordinates.

How could four replies take less time than three? I changed what I asked the model to write.

[Code](https://github.com/ebsc0/halo/tree/work/competition) · [Adapter](https://huggingface.co/ebsco/TML-d24-varloop-crop-game-lora) · [Training data](https://huggingface.co/datasets/ebsco/groundcua-crop-game) · [Predictions](https://github.com/ebsc0/halo/tree/work/competition/artifacts) · [Video](#demo) · [Reproduce](#reproduce) · [Platforms](#platforms-used)

## A guess is good enough to zoom

On [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro), a benchmark of desktop tasks, the median icon is 28 pixels across. [Thinking Machines' TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), the model I used, reads a 40 by 40 pixel patch as one image token. Shrink the screen to fit about 960 tokens and the difference between a plus and a minus gets awfully small.

But you don't have to see the plus sign to find the toolbar.

With a single full-screen view, the original model hit 44.63% of targets using sampled answers. So I tried zooming into the window closest to its guess and asking again. Even a guess on the wrong magnifying glass could bring the right one into focus.

After two zooms, I scored the third click against the target's box. With greedy decoding, always picking the most likely token, that got me to 52.81%. I was waiting for three pairs of coordinates when all I needed from the first two was a rough location.

What if I taught it to just name the window?

## Teaching the model to play

I gave the model nine overlapping windows to choose from in each view. A single digit picks one. The model can also step sideways to recover from a bad zoom, ask for another look with `=`, or finish with a click. It gets six calls at most.

I picked this model because it can run its middle 12 layers more than once. A zoom gives it more detail. Another pass gives it more time to work with the detail it has.

I tried carrying information from one crop into the next through that loop. Even with the correct crops, the untrained model hit just 20 of 145 targets. A single pass on the last crop alone got 99. So each new crop starts fresh, and I save the loop for repeat looks at the same picture.

To teach those moves, I used [GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) screenshots with boxes around the controls. One model, Muse Ember, turned labels like "Bold" into requests like "make the text bold." A second model, Jev via OpenRouter, checked whether each request fit the control.

A teacher that knew the right box could then play out a path to it. I sometimes started the teacher in the wrong window on purpose. Otherwise, where would the model see an example of how to get back?

Some decisions needed one pass through the loop, others two or three. I [adapted Halo's training code](#the-game-and-the-variable-pass-training-code) so each example could specify its own pass count. Training a rank-64 LoRA adapter on 69,529 of those decisions took about 14 hours on one H200.

## What made the clicks better?

Across 1,581 instructions, the trained model hit 270 targets my original zoom trick missed and missed 143 the original got right.

That gave me 127 extra hits. I went back through the misses to see where they came from.

{{errors}}

Misses where the final crop cut off some or all of the target fell from 518 to 397. That category accounts for 121 of the 127 fewer misses. When the whole target was in view, the difference was just six.

Did the model need its new moves to get those extra hits? To find out, I put the trained model back under the old rule, right down to writing out all three pairs of coordinates.

| Model and zoom rule | Hit rate | Time per item |
|---|---:|---:|
| Original, two fixed zooms | 52.81% | 3.81 s |
| Trained, two fixed zooms | 61.92% | 3.60 s |
| Trained, chooses its own moves | 60.85% | 2.03 s |

The old rule got the highest score. With the rule held fixed, training added 9.11 percentage points. Before either model zoomed, the trained one already hit 123 more targets on exactly the same pixels.

I'd still use the game at my desk. The model wrote about 11 tokens per instruction instead of 25, saving a second and a half per click. The fixed rule got 17 more hits, but the [comparison](#fixed-zooms-and-other-controls) was close enough that I wouldn't bet on which would win on another set of apps.

### When does the gain hold up?

The [base model's card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/422ff4f8) reports 72% on the original task. I haven't beaten that. My question was about speed. On 13 items, letting the base model write out its reasoning took 213 seconds per item on my H200. The game took 2.14 seconds. Thirteen items are enough for a timing check, too few to compare accuracy.

Greedy decoding mattered. When I sampled at temperature 1, the first zoom kept the whole target in view only 72.7% of the time, down from 81.9%. The game fell to 50.71%, below the sampled baseline of 51.72%.

The writers saw GroundCUA examples only. I used public benchmark counts to choose screen sizes, instruction lengths and capitalization. Some requests still recur in both sets. On the 1,418 instructions [without a close text match](#overlap), the game gained 6.98 points.

I'd only load the adapter for clicking. When I [asked it for a Python function](#behaviour-outside-the-game), it replied `=`. That's a perfectly good move in the game and a pretty bad function.

## Was the second look worth it?

Remember the `=` in Wireshark? The model asked for a second look on 1,351 of 1,581 tasks and never asked for a third. To see what that move was doing, I took it away. The model could still zoom and step sideways, but it got just one pass on each view.

It got faster, down to 1.43 seconds per item, and accuracy fell from 60.85% to 58.76%. The surprise was *which* clicks changed. Giving it the second look back gained 47 text targets and lost 14. On icons it gained 18 and lost 18. All 33 net extra hits came from text.

## Could it learn from its own mistakes?

The teacher knew where the button was. It couldn't tell which moves would turn the model's own misses into hits. Could the model learn that by playing the game itself?

I let it play 3,000 games and used Halo's offline GRPO trainer to compare moves from the same position. Each move earned one point if the game ended in a hit and zero otherwise.

After 100 steps the model was looking again more often. Accuracy on eight development apps I'd set aside rose from 76.9% to 78.5%. By step 300, I couldn't read a pair of coordinates out of 829 of its 1,083 replies.

{{rl}}

I suspect the trouble started when I compared replies like `=` and `(658, 228)` in the same group. Asking for another look earned a higher average reward than clicking. When a click did poorly, the training signal applied to its digits and punctuation too.

On a second run I compared clicks only with clicks and moves only with moves. I ran out of credit before I could tell whether that prevented the collapse.

What about that promising checkpoint at step 100? On ScreenSpot-Pro it scored 59.77%, below the supervised model's 60.85%. I kept the supervised adapter.

## Demo

On a benchmark, a bad click costs you one point. On a real desktop it can ruin the rest of the task.

I gave the supervised model one instruction at a time in TeXstudio and Wireshark. My script clicked where the model pointed, then took a fresh screenshot for the next instruction.

{{video}}

Across five attempts the model hit 31 of 41 steps. In the TeXstudio video, it picked superscript instead of subscript, then went on to get the next five clicks right.

In one Wireshark attempt it got zero. On the second step it minimized the window. My script dutifully kept asking it to click things it could no longer see.

## One more move

I'd given the model a way to recover from a wrong crop, but no way to tell me the button was gone. By the sixth call, my game demands coordinates either way.

So the next move I'd add is "I can't see that." Then I'd try Wireshark again. Can the model tell when it needs a closer look and when it needs the window back?

## Technical appendix

Open any section for the numbers, the controls and the commands. The [per-item results](https://github.com/ebsc0/halo/tree/work/competition/artifacts) include the misses.

### Reproduce

Use the `work` branch in the public Halo 1.3.0 Hopper image on an H200. The two evaluation commands differ only in the model ID. The evaluator loads a PEFT adapter on its base and selects the learned policy, or runs the training-free zoom for the unmodified checkpoint. Each model gets its own output directory. One seed takes an estimated 60 minutes for the adapter and 110 for the base, excluding cold downloads.

```bash
git clone --branch work https://github.com/ebsc0/halo.git
cd halo
python competition/eval/screenspot_pro.py --model thinkingmachines/TML-d24-varloop-research --seeds 1 --out-root /tmp/ssp-eval
python competition/eval/screenspot_pro.py --model ebsco/TML-d24-varloop-crop-game-lora --seeds 1 --out-root /tmp/ssp-eval
```

To disable only the second look, keep the adapter and use `--policy zoom --looks 1 --moves greedy --click greedy --out-root /tmp/ssp-one-look` instead of the original output option.

To reproduce the fixed-rule control, run both commands with `--policy click-zoom --depth 2 --looks 2 --forbid-moves --click greedy` and a fresh `--out-root /tmp/ssp-fixed`. For the adapter without zoom, use `--policy click-zoom --depth 0 --looks 3 --forbid-moves --click greedy --out-root /tmp/ssp-no-zoom` in place of those options.

For three evaluation seeds, change `--seeds 1` to `--seeds 3`. To check the paired comparison without loading a model, run `python competition/eval/paired.py`. The [evidence guide](https://github.com/ebsc0/halo/blob/work/competition/artifacts/README.md) includes the overlap command and the original logs.

For training, mount a writable scratch volume at `/mnt/halo` for the 19 GB of views and the checkpoints. These commands reproduce the two stages with external logging disabled. The [training notes](https://github.com/ebsc0/halo/blob/work/competition/train/REPRODUCE.md) explain how the original jobs resumed across providers. I checked the settings against their logs, but haven't repeated training end to end.

```bash
python competition/data/fetch_dataset.py
python competition/train/sft_views.py competition/train/varloop-views-lora.yaml --report_to=none
python competition/train/sft_views.py competition/train/varloop-views-lora-round2.yaml --report_to=none \
  --init_adapter=/mnt/halo/runs/varloop-views-lora/checkpoint-2627
```

### Scoring, timing and uncertainty

I count a hit if the last predicted point lands inside the annotated box, including its boundary. I map the point from the crop to the original screen first. An answer without a point is a miss. The base model's zoom baseline was the best of five depth and pass-count combinations I tried on development data. I chose greedy decoding for the trained policy before running it on the benchmark.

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

| Policy | Hit rate | Calls | Loop passes | Image tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Base, one small view | 30.34% ± 0.60 | 1 | 3 | 944 | 1.77 |
| Base, one full view | 44.63% ± 0.73 | 1 | 3 | 3,402 | 4.16 |
| Base, two zooms | 52.81% | 3 | 6 | 2,832 | 3.81 |
| Adapter, two fixed zooms | 61.92% | 3 | 6 | 2,832 | 3.60 |
| Adapter, crop game without `=` | 58.76% | 3.13 | 3.13 | 2,954 | 1.43 |
| Adapter, crop game | 60.85% | 3.90 | 4.76 | 3,684 | 2.03 |
| Adapter, three looks before clicking | 61.67% | 4.99 | 7.99 | 4,711 | 3.04 |

All rows use the full benchmark. The first two sample at temperature 1 and show means and standard deviations over three seeds. The remaining rows use greedy decoding. A full view caps the long side at 4,096 pixels. I summed generation times across calls per item, excluding image loading, setup and network time. The two headline times average all three runs, each split between two workers sharing one H200. The adapter with fixed zooms, the one-look control and the three-look policy each ran once.

The one-look control changed only `--looks model` to `--looks 1`. All 4,947 calls ran a single pass. Allowing `=` gained 65 items and lost 32, a gain of 2.09 points with a paired 95% interval of +0.73 to +3.36 across applications. All 230 games that never chose `=` kept their moves and points. This tests the option to look again. It doesn't show whether the learned timing beats always taking two looks.

The learned policy made 3,092 zooms on seed 0. It finished at depths 0, 1, 2 and 3 on 6, 349, 935 and 291 items respectively. It stepped sideways 146 times across 74 items. In 15 of those games a sideways step brought the whole target back into view, and ten of those ended in hits.

The learned policy reads 30% more image tokens than the base zoom. It generates 11.2 tokens per item against 25.8. Forcing three looks gained 28 items and lost 15 for about one extra second per item.

With sampling at temperature 1 over three seeds, the adapter scored 50.71% ± 0.65 against 51.72% ± 0.88. Its first zoom kept the target only 72.7% of the time.

### Fixed zooms and other controls

The headline comparison changes the weights and the way the model plays. To separate them, I ran one additional greedy evaluation per model. Both had to predict coordinates three times, with two loop passes per call. I blocked the move tokens on both sides. The same rule picked the window nearest each predicted point. The mask left every base prediction unchanged.

| Coordinate prediction | Base | With adapter | Gain |
|---|---:|---:|---:|
| Before either zoom | 429 / 1,581 | 552 / 1,581 | +7.78 pp |
| After one zoom | 741 / 1,581 | 892 / 1,581 | +9.55 pp |
| After two zooms | 835 / 1,581 | 979 / 1,581 | +9.11 pp |

Only the last point counts in the score. The two earlier rows are intermediate predictions from the same runs. At the first step both models saw exactly the same pixels. The adapter already hit 123 more targets. After that their crops could differ because their points differed.

With the fixed rule, training raised accuracy from 52.81% to 61.92%. The adapter gained 266 items and lost 122. The application-level 95% interval for the gain was +5.95 to +12.22 percentage points.

The fixed rule also scored 17 more hits than the learned policy on the same adapter. It gained 104 items and lost 87, a difference of +1.08 points with an application-level interval of −0.45 to +2.60. The clearer difference was time: 3.60 seconds with the fixed rule versus 2.03 with the learned one. I kept the policy selected on development data as the headline and report this later control separately. The learned policy had 397 misses with part or all of the target outside the final crop, against 413 for the fixed rule. With the whole target visible it missed 222 times against 189.

With three passes on the small whole-screen view and no zoom, the adapter hit 589 of 1,581 targets (37.25%). It hit 52.81% of text targets but only 12.09% of icons. With its own zooms it hit 45.03% of icons.

The first no-zoom diagnostic sampled the first allowed token and then decoded greedily. I corrected the mask and reran it. The change added four hits, from 37.00% to 37.25%. Neither headline policy used the affected code path.

When a teacher used the true box to choose the views, the adapter scored 77.17%, including 70.20% on icons. The teacher used three passes per call and more loop passes in total. It recovered 299 items but lost 41 that the model got right on its own. It needs the answer key, and even then it doesn't win on every item.

#### Where the two headline systems missed

Among zooms that started with the whole target visible, the first zoom kept it visible 74.5% of the time for the baseline and 81.9% for the trained model. At the next depth the rates were 88.6% and 88.4%. The two policies reach different views, so these counts describe where the errors occurred. They don't isolate the effect of the weights.

Both systems hit 692 targets and missed 476, agreeing on 1,168 items. I classified misses by whether the final crop contained the whole box. A partially visible target can still be hit. That happened 20 times for the baseline and 12 times for the trained model. I counted all of those as hits.

### The game and the variable-pass training code

The model has 24 layers. Layers 6 through 17 can run one to five times. A new view starts with one pass. Within a view the pass count increases by one each time the model asks for another look.

| First token | What happens next |
|---|---|
| `1` to `9` | Zoom into one of nine overlapping windows in reading order. Each is half the width and height of the current view. |
| `A` to `I` | Switch to another window of the same parent to recover from a wrong turn. |
| `=` | Show the same view again, running the loop once more than on the previous call. |
| `(` | Finish a click as `(x, y)` in the displayed view. Map it back to the original screen. |

Each decision is a fresh model call with the same instruction. Each game gets up to six calls, at most three looks at one view and up to fourfold magnification. The runner masks illegal moves and requires a click on the last call. An unparseable final answer is a miss. Only the last point counts.

#### The first design

My first design carried internal messages from one crop into the next. I tested it before training on 145 early development games. A teacher chose the views from the correct box, so the model only had to click.

| What reached the last view | Hits out of 145 |
|---|---:|
| Messages from the preceding view at every position | 20 |
| Messages at text positions only | 64 |
| No earlier view, one pass on the final crop | 99 |
| No earlier view, three passes on the final crop | 113 |

I kept the model's usual message passing within a view and discarded it across view changes. This experiment was on the untrained checkpoint. It doesn't tell us whether training could teach the model to carry information across crops.

#### Supervised training

Each training row shows one view, an instruction and the next action. To request *K* passes in a row, the dataset lists that view *K* times. A [training forward](https://github.com/ebsc0/halo/blob/work/competition/zoom/views.py) folds the repeated image blocks onto one span of token positions, runs the loop *K* times and restores the row length for the existing loss. Inference uses the stock model with its pass count set for each call.

I checked this against Halo's stock forward on a training example. The losses matched at one, two and three passes. The adapter gradients matched bit for bit at one pass. At two and three, relative differences reached 2.65%, with cosine similarity at least 0.99965. A control that gave both heads the same unfolded tensor shape eliminated the discrepancy. The [checks](https://github.com/ebsc0/halo/tree/work/competition/artifacts/checks) include runs with and without gradient checkpointing.

Halo 1.3.0 trained a rank-64 LoRA with alpha 128 on the text tower's attention projections. That updates 30,867,456 parameters. Each step accumulated 16 rows of batch size one on one H200.

| Supervised round | Rows | Steps | Peak learning rate | Development hits |
|---|---:|---:|---:|---:|
| First draw | 42,029 | 2,627 | 0.0001 | 817 / 1,083 |
| Continue on the second draw and 2,500 unused rows | 27,500 | 1,719 | 0.00005 | 833 / 1,083 |

Round one started on Modal and resumed from step 1,000 on Hugging Face Jobs. Round two started from the final adapter of round one. The two rounds took about 14 H200 hours. Round two gained 52 development targets and lost 36. I selected it on that split before running the trained model on the benchmark.

### The teacher and the instruction writers

[GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) labels controls by name. Users ask for actions. I drew elements from desktop screenshots and asked Muse Ember 1.1 to phrase an instruction for an outlined control. Jev 1.14 checked each phrase against a smaller crop.

I compared 14 writers on 200 elements. Gemini 4 Neon graded the phrases. In a separate review of 69 phrases, the grades agreed 93% of the time. For Ember, the pilot had 175 graded phrases in the correct-or-wrong comparison. The checker kept 140 at a threshold of 0.8. Of those, six were graded wrong, down from 18 errors in 175 before filtering. I didn't grade the final corpus. The longer wording bands used a stricter threshold of 0.85 from nine words up.

The teacher knows the box. It zooms until the target appears at least 80 pixels along its long side and 20 along its short side, or until the game limits stop it. It then clicks the centre. I also started games partway down the path and in wrong windows so the model could practise recovery.

The pool contains 80,618 games on 48,370 training targets. The two supervised rounds together used 69,529 decisions on 43,341 distinct targets. Other targets were available for reinforcement learning. The [data log](https://github.com/ebsc0/halo/blob/work/competition/data/LOG.md) records the draws, thresholds, rejected alternatives and label checks.

### Overlap

I built the training examples from GroundCUA screenshots. I didn't supply ScreenSpot-Pro examples to the label writers. I did use aggregate statistics from its public annotations: I tiled screenshots to the eight most common resolutions and matched instruction length and capitalization, with a cap on frequent opening words. One fifth of the instructions were bare labels.

I excluded Blender, PyCharm and VSCode by application name. This doesn't rule out shared interfaces. Ubuntu Terminal and GNOME controls occur in training, and ScreenSpot-Pro includes Linux desktop tasks. IntelliJ IDEA shares controls with other JetBrains applications. I held out eight development applications by name. Related applications in training share some of their controls.

I traced all 69,529 supervised rows back to the 19,455 GroundCUA screenshot files used to build their canvases. None shared a SHA-256 digest with a ScreenSpot-Pro image. The [image audit](https://github.com/ebsc0/halo/blob/work/competition/artifacts/image-audit.json) compares the source files. It cannot detect re-encoding or cropping.

#### A visual check beyond file hashes

I compared each of the 1,551 distinct benchmark screenshots with all 19,189 distinct supervised source screenshots. I resized each to 64 by 64 RGB pixels and measured root mean square error on a 0 to 255 scale. Lower is more similar. To see what this catches, I also compared each benchmark screen with altered copies of itself.

| Comparison | Distance |
|---|---:|
| Half-size copy, largest distance | 1.26 |
| JPEG at quality 75, largest distance | 2.06 |
| Closest training and benchmark pair | 5.75 |
| Two percent cropped from each edge, median distance | 29.85 |

No training image was as close as either resize or JPEG control. A small crop can change the distance considerably, so the [visual audit](https://github.com/ebsc0/halo/tree/work/competition/artifacts/overlap) cannot rule out edited copies. The application bootstrap keeps repeated benchmark screens together.

The development split had more overlap. One identical image appeared under Matrix in training and Element in development, affecting two targets. Some terminal windows also looked nearly identical. I removed every development canvas containing any tile within 2 RMSE units of a training screenshot for a sensitivity check. That left 955 of 1,083 targets. The adapter hit 736 of them (77.07%), close to its original 76.92%. This check did not change model selection.

#### Repeated instructions

Common instructions recur independently. After training I compared each benchmark instruction with the user text in the two supervised rows files. The table reports the same saved predictions on successively smaller subsets. No example was removed from the headline result.

| Instructions retained | Items | Base zoom | Crop game | Gain |
|---|---:|---:|---:|---:|
| All | 1,581 | 52.81% | 60.85% | +8.03 pp |
| No verbatim match | 1,509 | 52.29% | 60.11% | +7.82 pp |
| No match after normalization | 1,461 | 52.64% | 59.89% | +7.26 pp |
| No match at similarity 0.90 or higher | 1,418 | 52.68% | 59.66% | +6.98 pp |

Normalization lowercases the text and joins runs of ASCII letters and digits with spaces. Similarity is Python's `SequenceMatcher` ratio on those strings, benchmark instruction first. The 163 matching or similar instructions show a larger gain, 17.18 points. Two instructions with different wording can still mean the same thing.

As a separate check, 143 screens had dimensions outside the eight training canvas sizes. The baseline hit 71 and the crop game hit 89. Both analyses are post hoc and use the [same predictions](https://github.com/ebsc0/halo/blob/work/competition/artifacts/paired.json).

### The two offline GRPO runs

The supervised adapter played 3,000 games on targets not used in supervised training. At each visited state it sampled six candidate actions. A click earned one for a hit and zero otherwise. For a move I played the rest of the game greedily and scored the final click. Halo's offline GRPO compared candidates within each group. Groups with identical returns supplied no training signal.

In a pilot I subtracted 0.02 per step to break ties. In 62 of 101 retained groups all candidates had the same hit or miss outcome. Normalizing within the group turned small time penalties into the only signal in those groups. I dropped the penalty before the main run.

The first run used 2,351 groups. At step 100 it gained 17 net development hits, but on ScreenSpot-Pro it gained 75 and lost 92, scoring 59.77%. I used that benchmark result to decide whether another round was worth running. By step 300, 829 of 1,083 development answers had no parseable point.

One possible cause is the way moves compete with clicks. In the saved groups, answers starting with `(` earned 0.54 on average, against 0.67 for `=`. The summed standardized advantage of those click answers was about −312. A move has one token, while the click shares its advantage across a sequence of digits and punctuation. The imbalance may have discouraged the model from producing valid coordinates.

I split the same samples into click-only and move-only groups. The second run retained 2,227 groups and reached step 274 of 334 before credit ran out. The last saved checkpoint, step 200, scored 77.56% on development against 76.92% for supervised training. It gained 44 items and lost 37, below the 78.4% threshold for another round. The first run also looked healthy at step 200, so I don't know if splitting the groups prevented the later collapse. I didn't evaluate the second run on ScreenSpot-Pro.

### All five desktop attempts

Each attempt used a 2560 by 1440 Linux desktop in a Daytona sandbox. Neither app was part of the GroundCUA training set. The runner took a fresh screenshot after each step. I counted a hit when the named control reacted.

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

### Behaviour outside the game

The [checkpoint card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/422ff4f8) lists 72% at three passes on the original ScreenSpot-Pro task. That is higher than my result. My comparison is between systems that answer without written reasoning.

With reasoning enabled, the base model averaged 213 seconds and 1,245 generated tokens on 13 items before the time budget expired. It hit eight. The crop game hit nine of those 13, averaging 2.14 seconds. Two base replies reached the 2,048-token cap. This sample is too small to compare accuracy, and I didn't reproduce the card's evaluation.

**Use the adapter only for the crop game.** With reasoning requested on 40 benchmark items, the adapter answered directly every time. Ten replies were game moves instead of coordinates. In the separate check on 16 ordinary prompts, the adapter answered 14 correctly. It answered the Python request with `=` and made a spelling error the base model avoided. The base model ran out of tokens on six prompts. The adapter changed how the model answered ordinary prompts. The small probe cannot establish how well it retains general capabilities.

### Related work

[ZoomClick](https://arxiv.org/abs/2512.05941) and [UI-Zoomer](https://arxiv.org/abs/2604.14113) use crops at inference without training. [GUI-C²](https://arxiv.org/abs/2605.30884) trains coarse-to-fine grounding, [ReLaViS](https://arxiv.org/abs/2610.05185) studies recurrent visual search, and [InnerZoom](https://arxiv.org/abs/2606.30084) works within one forward pass. [GUI-Actor](https://arxiv.org/abs/2506.03143) offers an alternative to generating coordinates. [DeepEyes](https://arxiv.org/abs/2505.14362) and [ViGoRL](https://arxiv.org/abs/2505.23678) study visual actions and grounding in reinforcement learning.

Here the model can ask for another pass through its own loop as well as a different crop. I didn't run those published systems. The comparison is between two ways of using a single checkpoint.

### Sources and versions

| Resource | Version and use |
|---|---|
| [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | `422ff4f8`, Apache 2.0, base checkpoint |
| [GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) | `5d6845b0`, MIT, source screenshots and annotations |
| [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | `210e78d3`, MIT per dataset card, evaluation |
| [Halo](https://github.com/whitecircle/halo) | `d1828363`, 1.3.0, Transformers 5.24.1, PEFT 0.22.0, TRL 1.14.2 |
| Instruction generation | `muse-ember-1.1`, `typesafe/jev-1.14`, `google/gemini-4-neon` for pilot grades |

The [writer registry](https://github.com/ebsc0/halo/blob/work/competition/data/rewrite_pilot.py#L30-L49) lists the other 13 pilot models with their API IDs. The [raw labels](https://huggingface.co/datasets/ebsco/groundcua-action-phrases-raw) include rejected phrases.

I used coding agents in pi to build the data pipeline, run experiments and check the results independently. One useful check was to replay the saved predictions against the original boxes. The first breakdown had counted some successful clicks as lost targets because a crop cut off part of the box. The revised breakdown counts only misses.

Claude Fable 5.2 and GPT 6.2 Astra led different phases. Claude Opus 5.5, GPT 6.2 Sol, Gemini 4 Neon and DeepSeek V4.1 Flash also contributed.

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

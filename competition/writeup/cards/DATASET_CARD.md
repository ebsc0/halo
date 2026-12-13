---
license: mit
language:
- en
task_categories:
- image-text-to-text
tags:
- gui-grounding
- computer-use
- halo-competition
pretty_name: GroundCUA crop game
---

# GroundCUA crop game

I made this dataset for the **White Circle Halo Competition**, track `ft-inkling`. The model learns where to
zoom before it clicks. The screenshots come from [ServiceNow/GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA),
MIT, commit `5d6845b0`. The base model is `thinkingmachines/TML-d24-varloop-research`. Writeup: https://huggingface.co/spaces/ebsco/crop-game. Code: `competition/data` and `competition/train` of https://github.com/ebsc0/halo/tree/work.

Screenshots come from GroundCUA. The writers did not receive ScreenSpot-Pro prompts. Common instructions recur:
72 of 1,581 benchmark texts match a supervised instruction verbatim, 120 after normalization, and 163 at a
SequenceMatcher ratio of 0.90 or above. The benchmark supplied aggregate resolution and language statistics.
None of the 19,455 GroundCUA source screenshot files used in supervised training matched a ScreenSpot-Pro PNG
by SHA-256. This checks file identity only. See [the audits](https://github.com/ebsc0/halo/tree/work/competition/artifacts).

The split excludes Blender, PyCharm and VSCode by name. Interfaces such as GNOME controls still occur in both
datasets. Development targets come from Bash, Brackets, Chromium, Element, LibreOffice Calc, Mastodon, Mozilla
Firefox and QGIS. One identical screenshot occurs under Matrix in training and Element in development, affecting
two development targets. A second check used 64 by 64 RGB thumbnails and flagged 128 development canvases
containing a tile within 2 RMSE units of a training image. The adapter scored 77.07% on the other 955, against
76.92% on the full split. The closest benchmark screenshot to a training source had RMSE 5.75 on a 0–255 scale.
This test can miss cropped or edited copies. Development was used for model selection.

## Files

| File | What it holds |
|---|---|
| `episodes/v2/episodes_train.jsonl` | 80,618 games on 48,370 training targets. Its first 42,029 lines are the first set (`v1`). |
| `episodes/v2/episodes_dev.jsonl` | 1,805 games on the 1,083 development targets |
| `rows/rows_round1.jsonl` | the 42,029 chat rows of supervised round 1 |
| `rows/rows_round2.jsonl` | the 27,500 chat rows of supervised round 2 |
| `rl/groups.jsonl`, `rl/groups_like.jsonl` | offline GRPO groups: a state and six candidates with rewards, or two to six after regrouping |
| `views/*.tar` | the 64,321 images the rows and groups name (19 GB), as PNG, each a view of a canvas at about 960 image tokens |
| `views/index.jsonl` | one line per image: its path and the tar that holds it |
| `labels/*.jsonl` | the instruction labels the games were built from (also in `ebsco/groundcua-action-phrases-raw`) |

The two supervised files cover 43,341 distinct targets from the 48,370-target pool. They are the only training rows used by the released adapter. The RL files are for separate experiments.

A game is one line: the canvas recipe (which GroundCUA screenshots are tiled where, and its size), the target's box
and label, the instruction, and the passes of the teacher's game, each with its view, its image and its move. A
canvas can be rebuilt from its recipe with `competition/data/build_trainset.py`.

A row is one decision: the current view, once per look so far, then the prompt and the next action.
Digits `1` to `9` zoom in, letters `A` to `I` step sideways and `=` requests another look. The final
answer `(x, y)` gives the click in the current view's pixels.

An image path in a row or a group starts with `/mnt/halo/`, where the images were mounted during training. The part
after it is the image's path inside its tar. `python competition/data/fetch_dataset.py --to <folder>` in the
repository downloads the files, unpacks the tars and writes the rows with the folder in place of the prefix.

## How it was made

1. Muse Ember 1.1 on the Meta Model API wrote a short action phrase for each chosen element from a crop with the
   element outlined, and the Jev decision model (`typesafe/jev-1.14`, through OpenRouter) scored whether the phrase
   fits. Phrases that scored 0.8 or more were kept (0.85 for those of nine words or more). A pilot on 200 elements,
   graded by a stronger model and checked by hand on 69 phrases, put the share of wrong phrases among the kept ones
   at about 4%.
2. Instructions were chosen so that their lengths, first words and capitalisation follow counts of ScreenSpot-Pro
   in aggregate: a median of four words, 74% lowercase, 20% bare labels.
3. Each target's screenshot was tiled with screenshots of other applications of the same split into a canvas of
   one of the benchmark's eight most common screen sizes.
4. A teacher that knows the target's box played the game from the whole canvas, from a view on the way, and from
   a wrong window.

`competition/data/LOG.md` in the repository gives every step with its numbers and its known limits.

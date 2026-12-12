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

Training and development data of an entry to the **White Circle Halo Competition** (track `ft-inkling`): games of
a crop game on screenshots of [ServiceNow/GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA) (MIT,
commit `5d6845b0`), used to post-train `thinkingmachines/TML-d24-varloop-research` to click on a screen by
zooming. Writeup: https://huggingface.co/spaces/ebsco/crop-game. Code: `competition/data` and `competition/train` of https://github.com/ebsc0/halo/tree/work.

No image or text of ScreenSpot-Pro is in this dataset. The three applications GroundCUA shares with that benchmark
(Blender, PyCharm, VSCode) are left out. Eight applications are held out as the development split and appear in no
training file: Bash, Brackets, Chromium, Element, LibreOffice Calc, Mastodon, Mozilla Firefox, QGIS.

## Files

| File | What it holds |
|---|---|
| `episodes/v2/episodes_train.jsonl` | 80,618 games on 48,370 training targets. Its first 42,029 lines are the first set (`v1`). |
| `episodes/v2/episodes_dev.jsonl` | 1,805 games on the 1,083 development targets |
| `rows/rows_round1.jsonl` | the 42,029 chat rows of supervised round 1 |
| `rows/rows_round2.jsonl` | the 27,500 chat rows of supervised round 2 |
| `rl/groups.jsonl`, `rl/groups_like.jsonl` | the groups of the reinforcement-learning runs: a state, six sampled answers, their rewards |
| `views/*.tar` | the 64,321 images the rows and groups name (19 GB), as PNG, each a view of a canvas at about 960 image tokens |
| `views/index.jsonl` | one line per image: its path and the tar that holds it |
| `labels/*.jsonl` | the instruction labels the games were built from (also in `ebsco/groundcua-action-phrases-raw`) |

A game is one line: the canvas recipe (which GroundCUA screenshots are tiled where, and its size), the target's box
and label, the instruction, and the passes of the teacher's game, each with its view, its image and its move. A
canvas can be rebuilt from its recipe with `competition/data/build_trainset.py`.

A row is one decision: the current view, once per look so far, then the prompt, and the move as the answer. A move
is a digit `1` to `9` (zoom into that window), a capital `A` to `I` (step sideways), `=` (look again) or `(x, y)`
(click, in the view's pixels).

An image path in a row or a group starts with `/mnt/halo/`, where the images were mounted during training. The part
after it is the image's path inside its tar. `python competition/data/fetch_dataset.py --to <folder>` in the
repository downloads the files, unpacks the tars and writes the rows with the folder in place of the prefix.

## How it was made

1. Muse Ember 1.1 (Meta Model API) wrote a short action phrase for each chosen element from a crop with the
   element outlined, and the Jev decision model (`typesafe/jev-1.14`, through OpenRouter) scored whether the phrase
   fits. Phrases that scored 0.8 or more were kept (0.85 for those of nine words or more). A pilot on 200 elements,
   graded by a stronger model and checked by hand on 69 phrases, put the share of wrong phrases among the kept ones
   at about 4%.
2. Instructions were chosen so that their lengths, first words and capitalisation follow counts of ScreenSpot-Pro
   (never its text): a median of four words, 74% lowercase, 20% bare labels.
3. Each target's screenshot was tiled with screenshots of other applications of the same split into a canvas of
   one of the benchmark's eight screen sizes.
4. A teacher that knows the target's box played the game from the whole canvas, from a view on the way, and from
   a wrong window.

`competition/data/LOG.md` in the repository gives every step with its numbers and its known limits.

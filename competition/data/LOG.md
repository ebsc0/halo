# Data log

This log records how the training data for the ScreenSpot-Pro work was chosen, labelled and checked, with each
number and the run it came from. It is the source for the data section of the writeup. Entries are in the order the
work happened, and a later entry never rewrites an earlier one.

The scripts are in this folder. The pilot data, the judge's grades and the raw labels are outside the repository: on
the Modal volume `halo-runs` (`labels/` and `backup-2026-12-08/`) and in the Hugging Face dataset
`ebsco/groundcua-action-phrases-raw`, which is private until the submission.

## Rules the data follows

- No ScreenSpot-Pro item is used for training or for tuning, and no text of the benchmark appears in a prompt. Only
  counts of the benchmark shape the data.
- Applications that a source shares with the benchmark are left out of training.
- A set of applications is held out as our own development split, and choices are tuned on it.
- The raw labels are never edited or filtered in place. Each filter writes a new file.
- A labelling model is tested on a small graded sample before it labels at scale, against a pass mark fixed before
  the test.

## What the data has to match

These counts of ScreenSpot-Pro (`likaixin/ScreenSpot-Pro`, 1,581 items in 26 application sets) were measured from
its annotation files.

| Property | ScreenSpot-Pro |
|---|---|
| Targets | 977 text (median 111 px) and 604 icons (median 28 px), so 38% icons |
| Instruction length | median 4 words |
| Instructions that start with an action verb | 80% |
| Instructions that start lowercase | 74% |
| Distinct first words | 375, the most common being "open" at 7.2% |
| Screens | median 4.1 megapixels |

## Choice of the source, Dec 7 and 8

Six search agents measured candidate datasets on licence, screen size, target size, label style and overlap with
the benchmark, then checked each other's reports. `ServiceNow/GroundCUA` became the primary source.

| Property | GroundCUA |
|---|---|
| Licence | MIT |
| Size | 51,175 screenshots of 87 open-source desktop applications, 21 GB |
| Screens | 0.98, 1.94 and 3.92 megapixels at the 10th, 50th and 90th percentile |
| Targets | median 58 to 62 px, about 60 labelled elements a screen |
| Labels | median 1 word; about 3% junk; 10 to 18% repeated within a screen |
| Overlap with the benchmark | 0 of 200 sampled prompts matched and no duplicate image; three shared applications |

Blender, PyCharm and VSCode are the three shared applications, and they are left out. ScaleCUA, ShowUI, UGround,
AutoGUI, agentnet-clicks, WebUI and SeeClick were rejected on their licences. `Writer/omniact`, the desktop part of
OS-Atlas, `allenai/MolmoPoint-GUISyn`, the Jedi icons and the web part of Aria-UI are reserves, and none is used so
far.

GroundCUA's labels are names ("Bold"), and the benchmark's instructions are short actions. GroundCUA's own ablation
reports that functional instructions train better for ScreenSpot-Pro than templates or bare labels (43.0, 37.9 and
35.3); that figure is quoted from its paper and was not measured here. So the labels are rewritten into action
phrases of 2 to 7 words that start with a verb.

## Choice of the writer, Dec 8

`rewrite_pilot.py` drew 200 GroundCUA elements, half of them icon-like and none from the shared applications. An
element is icon-like when its longer side is at most 48 px and its shape is near square. Fourteen models each wrote
a phrase for every element from a crop with the element outlined, its label and the application's name.
`google/gemini-4-neon` graded each phrase correct, vague or wrong. The lead graded 69 of the phrases by hand without
seeing the judge's grade and agreed with it on 93%.

The pass mark was fixed first: at most 5% wrong, at most 10% wrong on icons, and within 3 points of the yardstick
(Claude Opus 5.5).

| Writer | Correct | Wrong | Cost for 20,000 phrases |
|---|---|---|---|
| GPT 6.2 Sol | 96.1% | 3.9% | $81 |
| Claude Opus 5.5 | 95.5% | 4.5% | $153 |
| Kimi K3.1 Pro | 93.3% | 6.1% | about $50 to $110 |
| GPT 6.1 Terra | 92.0% | 6.8% | $41 |
| Kimi K3 | 91.2% | 7.3% | about $135 to $185 |
| GLM-5.3-Flash | 89.3% | 9.6% | about $4 to $7 |
| Muse Ember 1.1 | 89.1% | 10.3% | free until Dec 15 |
| MiniMax M3, MiniMax M3.1 Flash, DeepSeek V4.1 Flash, Nemotron 3.5 Super VL, GPT 6 Luna, Qwen 3.8 | 83 to 85% | 13 to 15% | under $10 each |
| Gemma 3 27B | 72.0% | 27.0% | $1 |

Only GPT 6.2 Sol passed on its own. Muse Ember 1.1 was the best free writer, so the next question was whether a
check could bring its wrong phrases under 5%.

## Choice of the checker, Dec 8

Two checks were tried on phrases the judge had already graded.

The first showed a model the target among numbered neighbours and asked which one the phrase meant. With Nemotron
3.5 Super VL it accepted 73% of the correct phrases and 54% of the wrong ones, so it was dropped.

The second asks the Jev decision model (`typesafe/jev-1.14`, OpenRouter's decisions endpoint) for the probability
that the phrase is a correct instruction for the outlined element (`jev_checks.py`). Over the phrases of six
writers that the judge graded correct or wrong (946 and 104), the area under the curve is 0.839. At a cut-off of 0.8 it accepts 83.4% of the
correct phrases and 32.7% of the wrong ones.

| Writer | Phrases | Wrong before | Kept at 0.7, wrong among kept | Kept at 0.8, wrong among kept |
|---|---|---|---|---|
| Muse Ember 1.1 | 175 | 10.3% | 87.4%, 4.6% | 80.0%, 4.3% |
| GPT 6 Luna | 182 | 13.7% | 86.8%, 10.1% | 75.3%, 8.8% |
| GLM-5.3-Flash | 177 | 9.6% | 88.1%, 6.4% | 78.0%, 2.2% |
| MiniMax M3.1 Flash | 184 | 14.7% | 86.4%, 9.4% | 75.0%, 5.8% |
| Kimi K3.1 Pro | 163 | 6.1% | 89.0%, 4.1% | 82.2%, 3.0% |
| GPT 6.2 Sol | 179 | 3.9% | 87.2%, 0.6% | 79.9%, 0.7% |

Muse Ember 1.1 with Jev at 0.8 meets the pass mark. Its row rests on 18 wrong phrases, so the 4.3% is a rough
figure.

A check costs $0.151 per 1,000 with the 1,280 by 960 crop the writer sees and $0.051 per 1,000 with a 640 by 480
crop at native pixels. On 338 phrases the small crop kept 77.7% of Ember's phrases with 4.4% wrong at 0.8, against
80.0% and 4.3% with the large one, so the run uses the small crop.

Sending the phrases Jev rejects to a stronger writer was simulated on the same data. At a cut-off of 0.7 Jev
rejects 22 of Ember's 175 phrases, and it then accepts 2 of the 22 rewrites by Kimi K3.1 Pro and 5 of the 22 by GPT
6.2 Sol. Ember's own phrase was wrong on 11 of the 22. Rejected elements are mostly poor targets, such as a photo
credit or a document's name, so the run drops them and draws another element.

A third check, in which Muse Ember verifies its own phrases (`ember_checks.py`), was stopped partway and is not
analysed.

## First labelling pass, Dec 8

`label_groundcua.py` at commit `c9f16c3d` ran on a Modal CPU container for 4 hours 49 minutes.

- It drew 20,000 training screens from 76 applications with seed 7: up to 264 from each, and the shortfall of the
  15 applications that have fewer, at random from the others. An application has between 7 and 344 screens in the
  draw, 284 at the median.
- It drew 100 screens from each of eight development applications: Bash, Brackets, Chromium, Element, LibreOffice
  Calc, Mastodon, Mozilla Firefox and QGIS.
- On each screen it drew one icon-like element and one other element among those whose label has 1 to 6 words,
  appears once on the screen, is not a pointer and is not in the categories "Information Display" or "Visual
  Elements".
- Muse Ember 1.1 wrote each phrase at reasoning effort low, and Jev scored it.

| Result | Value |
|---|---|
| Screens labelled | 20,800, with no failed screen |
| Rows | 39,804: 39,775 phrases and 29 screens with no usable element |
| Split | 38,235 training phrases and 1,540 development phrases, over 84 applications |
| Icon-like targets | 48% |
| Phrase length | median 4 words; 2 to 7 words for all but one phrase |
| Empty replies | 37 |
| Kept at 0.7, 0.8 and 0.9 | 35,075 (88.3%), 30,411 (76.5%) and 18,658 (47.0%) |
| Cost | $2.01 for Jev; Muse Ember was free |

The raw file is `groundcua_ember_v0.jsonl`, SHA-256 `30f264670b873845222e35da854b75778e2434fa43cd63f71a240b01081569e1`.

## What the first pass got wrong

These counts are over the phrases kept at 0.8.

- "Open" starts 34.5% of the phrases, against 7.2% in the benchmark. Of the 10,011 such training phrases, 4,733
  name a menu ("open the file menu").
- One phrase recurs inside one application: 53% of the training phrases repeat a phrase already kept for that
  application. "Close the terminal window" was kept 130 times for Ubuntu Terminal and "open the file menu" 60 times
  for GnuCash. The 30,411 phrases hold 10,949 distinct ones.
- Window buttons (minimize, maximize, restore, close) are 6.6% of the phrases.
- 89% of the phrases contain every word of the element's label, so for a text target the phrase can often be
  matched by reading.
- Every phrase starts lowercase, against 74% in the benchmark.

The first two come from drawing elements at random: menu-bar items and window buttons sit on every screen of an
application.

## Second labelling pass, Dec 8 and 9

`refine_labels.py` adds two files and changes no row of the first pass.

- `swap`: of each phrase kept more than three times for one application, the three best-scored rows stay. Each of
  the other 8,561 rows gets another element of the same screenshot: the one whose label that application has drawn
  least, of the same kind (icon-like or not) where possible. 77 of those screens have no other usable element,
  which leaves 8,484 swaps.
- `reword`: each remaining phrase that starts with "open" and does not name a menu (4,220 from the first pass, plus
  those among the swaps) gets a second phrasing from the same prompt with one more rule, that it must not start
  with "open".

A trial on 30 rows of each kind, all from 7-Zip, kept 21 of 30 swaps at 0.8 and 28 of 30 reworded phrases, none of
which started with "open". Four of the 30 swaps gave the same phrase ("edit the current folder path"), so the swaps
create some new repeats, and the training set is capped again when it is built.

The full run started on Dec 8 at 23:20 EST on a Modal CPU container. The swaps took 57 minutes and the rewording 37,
with no failed row, and Jev cost $0.43 and $0.27.

| Result | Swaps | Reworded phrases |
|---|---|---|
| Rows | 8,484 | 5,419 |
| Empty replies | 12 | 0 |
| Still starting with "open" | not restricted | 0 |
| Kept at 0.7 | 6,804 (80.2%) | 5,301 (97.8%) |
| Kept at 0.8 | 5,599 (66.0%) | 5,033 (92.9%) |
| Kept at 0.9 | 3,042 (35.9%) | 3,319 (61.2%) |

The swaps pass the check less often than the first pass (66.0% against 76.5% at 0.8), because the least-drawn
labels of an application include more poor targets, such as status text and file names. They are also less often
icon-like: 29% of the new elements against 57% of the rows they replace.

The table below compares the phrases kept at 0.8 before and after. "After" takes the first pass without its
repeats beyond three, adds the kept swaps, and uses the reworded phrase wherever it was kept.

| Property | First pass | After the second pass | ScreenSpot-Pro |
|---|---|---|---|
| Phrases | 30,411 | 27,449 (26,319 training, 1,130 development) | |
| Distinct phrases | 10,949 | 14,361 | |
| Most common first word | "open", 34.5% | "show", 11.9%, then "open", 10.5% | "open", 7.2% |
| Distinct first words | 367 | 412 | 375 |
| Phrases that repeat one kept for the same application | 53% of training | 33.2% | |
| Rows beyond three per application and phrase | 8,561 | 1,149 | |
| Window-button phrases | 6.6% | 3.7% | |
| Icon-like targets | 49% | 42% | 38% icons |
| Phrases that contain every word of the label | 89% of training | 82% | |

The set is 2,962 phrases smaller, because a third of the swaps failed the check. The reworded phrases lean on
"show" (36.0% of them) and "view" (16.1%), so "show" is now the most common first word. Both phrasings of those
rows are stored, and the training-set build chooses between them.

SHA-256 of `groundcua_ember_v0_swaps.jsonl` is `dc0d8822f1e3ad11b2d480c6ad3fa67ff57bff15595f0b14f80ce4fe4c3af56c`,
and of `groundcua_ember_v0_reworded.jsonl` is `df529018f694b3d226346fa201108dddc128184f31e70c254546da77c34b6c73`.

## Known limits

- The share of wrong phrases after the check is an estimate from 175 graded phrases, and the grader is a model that
  agreed with a person on 93% of 69 phrases.
- The development applications come from the same source as the training ones, so a score on them is in-domain.
- Screens are smaller than the benchmark's (median 1.94 against 4.1 megapixels), and targets are larger. The
  training-set build has to close that gap by composing windows onto larger canvases.
- The filters keep only elements whose label appears once on a screen, so repeated controls such as list rows are
  under-represented.

## Services used for the data

| Service | Use |
|---|---|
| Meta Model API | Muse Ember 1.1 writes every phrase |
| OpenRouter | Jev scores every phrase; Gemini 4 Neon judged the pilot; Claude Opus 5.5 and three GPT models wrote pilot phrases |
| Nebius Token Factory | nine open models wrote pilot phrases, and Nemotron 3.5 Super VL ran the neighbour check |
| Modal | the CPU container that ran both labelling passes, and the volume that holds the raw files |
| Hugging Face | the source dataset and the repository of the raw labels |

## Training set build, Dec 9

`build_trainset.py` turns the kept labels into games of the crop game (`competition/zoom/game.py` at commit
`e2077f75`), and `build_trainset_modal.py` runs it on Modal CPU containers. The set is on the volume `halo-runs` under
`trainset/v0/`: `episodes_train.jsonl` and `episodes_dev.jsonl` with one game per line, the rendered views under
`views/`, and `stats.json` with every distribution below. The run was Modal function
`fc-01M9DQEND0DCMSN9H43XNRG4ZP` on Dec 9, 10:41 to about 11:00 EST, one container for the plan and 24 for the
renders. Every random choice is seeded, and every choice below is a flag of the script with the value given here.

### Selection

The selection follows the "After" column of the second pass. Of the 30,411 first-pass phrases kept at 0.8, the
8,561 rows beyond three per application and phrase are left out, and the 5,599 kept swaps are added, which gives
27,449 rows. The 5,033 rows whose reworded phrase was kept carry both phrasings. Capping again at three per
application and phrase, keyed on the reworded phrase where there is one, leaves 26,300 targets: 25,217 in training
(76 applications) and 1,083 in development (8 applications). 4,720 of them have two phrasings.

### Instructions

20.0% of the targets get the bare GroundCUA label and 80.0% an action phrase. A row with two phrasings takes the one
whose first word is rarer so far, and no instruction is used more than three times in one application. Rows whose
phrase starts with a word that heads more than 8% of the targets take the bare label first. The rest of the labels
are drawn at random. 21% of the action phrases start with a capital, so that 74% of all instructions start lowercase,
because 46% of the bare labels already start uppercase. Each split is balanced on its own.

| Property | Training set | ScreenSpot-Pro |
|---|---|---|
| Most common first words | "open" 7.15%, "show" 7.11%, "select" 4.12% | "open", 7.2% |
| Distinct first words | 1,606 over 25,217 targets | 375 over 1,581 items |
| Instructions that start lowercase | 73.8% | 74% |
| Instruction length | median 3 words | median 4 words |
| Instructions of 1, 2, 3, 4, 5 words | 10.8, 12.1, 28.1, 32.3, 12.7% | 5.9, 14.5, 20.4, 17.4, 11.4% |
| Instructions of 6 or more words | 4.0% | 30.3% |

The phrases are short because the writer was asked for 2 to 7 words, and the bare labels are shorter still.

### Canvases

Each target's screenshot is tiled with screenshots of other applications of its split, at their own size, in a 1x1,
2x1 or 2x2 grid on a plain desktop colour. The layout is the one whose canvas comes nearest in area to a screen size
drawn from the benchmark's eight largest size groups, weighted by their counts. These hold 1,438 of its 1,581 items
and were measured from its annotation files in the data survey. Each tile is the one nearest the target's size among
16 drawn screens. The stacked layout 1x2 is not used, because the benchmark has no portrait screen.

A tile comes from another application and holds no element whose label equals the target's label or shares a content
word with it (lowercase words of three or more letters, stopwords left out). Over the 1,113,050 tile draws for
training, 68.6% were kept, 22.6% were rejected for a shared word, 6.2% for an equal label and 2.6% for the
application. No canvas got fewer tiles than its layout asked for. A window's own control (close, minimise, maximise,
restore, by its label or its phrase) stays alone on its screenshot, because every other window has one too, often
under another label or none. That holds for 1,411 targets (5.4%).

| Property | Training and development | ScreenSpot-Pro |
|---|---|---|
| Canvas megapixels, 10th, 50th and 90th percentile | 3.54, 4.15, 8.28 | 3.69, 4.15, 8.29 |
| Target area share, same percentiles | 0.012, 0.037, 0.168% | 0.01, 0.04, 0.13% |
| Icon-like targets | 42.7% | 38% icons |
| Layouts | 1x1 11.3%, 2x1 38.3%, 2x2 50.4% | |
| Canvases at least three times as wide as high | 37.8% | 15.3% (3840x1080 and 5120x1440) |

Each canvas is stored as a recipe: the tile images, their offsets, the canvas size and the background colour. The
26,300 targets have 26,254 distinct canvases, since two targets on one screenshot can draw the same recipe. The
tiles come from 20,113 of the labelled screenshots, used three times at the median and 19 times at most.

### Games and views

Every target has one game from the whole canvas, and games that start inside, on the teacher's way, or at a wrong
window are added until they are 20% each. Each game draws 0, 1 or 2 extra looks with weights 30%, 50% and 20%, and a
centred teacher in 70% of games. A target's canvas and games are seeded from its screenshot and box, not from its
instruction, so a new phrase file changes only the instructions in the episode files.

| Property | Value |
|---|---|
| Games | 43,834: 60.0% whole, 20.0% inside, 20.0% wrong |
| Passes per game, 1 to 5 | 5.6, 20.3, 33.4, 28.2, 12.6% |
| Depth of the last view, games from the whole canvas, 0 to 3 | 8.7, 29.9, 50.6, 10.9% |
| Extra looks 0, 1, 2 | 30.6, 49.5, 19.9% |
| Centred teacher | 69.8% |

Each distinct view is rendered once at `game.render_size` of its canvas, with Lanczos, as PNG, and carries no mark.
A view's file is named by the digest of its canvas recipe and its path, so a rebuild skips every view already on
disk. The build made 83,844 views (80,392 for training, 3,452 for development), 25.16 GB, 0.30 MB per view.

### Checks by eye

The pilot (200 targets, `trainset/pilot/`) was looked at as contact sheets of 12 games and 40 canvases, with the
target outlined on copies. Before the window controls were kept alone and before the shared-word rule, 2 of 40
canvases were ambiguous, both window controls next to other windows with the same buttons, and 4 more had a similar
control under another label in another tile. On 40 fresh canvases of the final set, 1 is ambiguous: the bare label
"Search" for a search box, next to a tile whose unlabelled search icon fits it too.

Modal billed $1.34 for the app `trainset-build` on Dec 9, with the pilots and a stopped first run included.

### Known limits of the training set

- Instructions are shorter than the benchmark's (6 or more words: 4.0% against 30.3%), and one-word instructions are
  twice as common (10.8% against 5.9%), because 20% of the instructions are bare labels.
- The ambiguity check is by eye, on 80 canvases. A control in another tile that fits the instruction under a
  different label or under none is not caught.
- Canvases of two tiles side by side are wider than most of the benchmark's screens.
- Window controls appear only on single screenshots, at a median of 1.95 megapixels.
- Views at the deepest level are magnified up to 4 times (`MAX_UPSCALE`), and Lanczos leaves them soft.
- The tiles are the 20,800 labelled screenshots, so development canvases draw on only 7 other applications.

## Training set v1, Dec 9

v1 changes the shape of the canvases and the choice of instructions, and adds the long phrasings of a third
labelling pass. The selection of the 26,300 targets, the tile rules, the window controls and the draws of the games
are those of v0. It is on the volume `halo-runs` under `trainset/v1/`, in the same layout as v0. The canvases and
views were built by Modal function `fc-01M9DTH16MGSQ7R4V1NDFXSA55` (Dec 9, 11:35 EST). The instructions and games
were then rebuilt by `fc-01M9DYWSTXJZZ6PVQF1TR76J54` (12:51 EST), with the long phrasings and with `game.py` at
commit `1bbfa242`, which allows six passes. That run rendered no new view.

v0 stays as the record of the first build. Its views and episode files were deleted by mistake at 11:27 EST and
rebuilt from commit `a0297a53` at 11:33. The episode files came out with the same SHA-1 as before, and 70 views kept
from the first build are byte-identical to the rebuilt ones.

### Canvas shapes

Of v0's canvases, 37.8% were at least three times as wide as high, against 15.3% of the benchmark's screens, and the
shape of a canvas sets the grid of image tokens the model sees. In v1 each canvas takes one of the benchmark's eight
screen sizes, drawn by its count. Its tiles take equal cells of a 1x1, 2x1, 1x2 or 2x2 grid, and each screenshot is
scaled to fit its cell, between 0.6 and 1.5 times its size. Among the layouts the target's screenshot fits, the one
chosen divides the target's area share by a factor nearest one drawn log-uniformly between 1.5 and 5. The choice
also counts twice the share of the canvas the tiles would leave bare, if every tile had the target's size. Each
other tile is the one that covers most of its cell among 16 drawn screens. A window control has a 1x1 layout on a
size its screenshot fits, and the desktop colour shows around it where the screenshot does not fill the canvas.

| Canvas size | v1 | ScreenSpot-Pro, of the 1,438 items in these sizes |
|---|---|---|
| 2560x1440 | 35.3% | 35.7% |
| 3840x2160 | 18.6% | 18.8% |
| 3840x1080 | 12.3% | 12.6% |
| 3456x2234 | 11.5% | 11.2% |
| 2160x1440 | 7.2% | 6.9% |
| 2880x1800 | 5.7% | 5.7% |
| 5120x2880 | 5.1% | 4.9% |
| 5120x1440 | 4.4% | 4.2% |

| Property | v1 | v0 | ScreenSpot-Pro |
|---|---|---|---|
| Canvases at least 3 times as wide as high | 16.7% | 37.8% | 15.3% |
| Canvas megapixels, 10th, 50th and 90th percentile | 3.69, 4.15, 8.29 | 3.54, 4.15, 8.28 | 3.69, 4.15, 8.29 |
| Target area share, same percentiles | 0.0105, 0.035, 0.169% | 0.012, 0.037, 0.168% | 0.01, 0.04, 0.13% |

The layouts are 1x1 24.2%, 2x1 16.1%, 1x2 4.6% and 2x2 55.1%. The target's screenshot is scaled by 0.67, 1.00 and
1.50 at the 10th, 50th and 90th percentile, and the tiles cover 68%, 97% and 100% of the canvas. No cell was left
without a tile, and 101 targets had their screen size drawn again because no layout fitted the first one. Of the
1,239,671 tile draws for training, 60.5% were kept, 23.1% were rejected for a shared word, 7.7% for a scale under
0.6, 6.0% for an equal label and 2.7% for the application. `compose` in `build_trainset.py` rebuilds a canvas from
its recipe. Resized to the view size, it gave exactly the stored whole view on 4 canvases.

### Long phrasings and the choice of instructions

The third pass (`groundcua_ember_v0_long.jsonl`, 13,157 rows, SHA-256
`0e5e706e914f82c051d7ccdebacb2f421bbc7b4faa943486f8a13ad5ca5a7af4`) wrote one phrasing of 6 to 8 or of 9 to 13
words for each of 13,157 elements, 12,656 of them among the 26,300 targets. No menu got one, and 291 of the 1,411
targets this build treats as window controls did. The kept ones are those of band 6 to 8 at a Jev score of 0.8 or
more (8,616 of 9,541) and those of band 9 to 13 at 0.85 or more (2,752 of 3,616), the cut-offs from the pilot against
the judge. 10,497 training targets have one.

Each target's instruction is its bare label or one of its kept phrasings. In a seeded random order, every target
takes the option whose word count is furthest below the benchmark's share of that count, as a fraction of that
share, less 0.1 times the fraction of the 8% cap that the option's first word has used. A phrasing is binned by its
real word count. An option is skipped while bare labels are 20% of the targets, while its first word heads 8%, or
while the same instruction has been used 3 times in the application. A target with no option within these limits
drops them in that order: in training this happened to 5, 4 and 4 targets. Then enough action phrases are
capitalised that 74% of the instructions start lowercase, which is 20.2% of them in training.

| Words | Training set | Development set | ScreenSpot-Pro |
|---|---|---|---|
| 1 | 5.4% | 7.6% | 5.9% |
| 2 | 13.9% | 15.2% | 14.5% |
| 3 | 21.6% | 21.2% | 20.4% |
| 4 | 19.0% | 18.7% | 17.4% |
| 5 | 11.4% | 10.9% | 11.4% |
| 6 | 10.9% | 10.9% | 10.9% |
| 7 | 7.0% | 6.7% | 6.6% |
| 8 | 4.8% | 3.1% | 5.1% |
| 9 | 2.1% | 2.0% | 2.1% |
| 10 | 2.0% | 1.9% | 1.9% |
| 11 | 1.5% | 1.3% | 1.5% |
| 12 | 0.5% | 0.3% | 0.7% |
| 13 or more | 0.1% | 0.1% | 1.5% |

In training the median is 4 words and the mean 4.45, against 4 and 4.6. Instructions of 11 words or more are 2.0%
against 3.7%: the third pass wrote 22 kept phrasings of 13 words and none longer, so the bin of 13 and more is 1.4
points short. 20.0% of the training instructions are bare labels, so 80.0% are action phrases, which start with a
verb. "open" heads 6.6% of them and "show" 5.1%, more than any other first word, there are 1,700 distinct first
words, and 74.0% of the instructions start lowercase. The development set is balanced on its own, and with 1,083
targets it misses the limits more often: 21.1% are bare labels, "open" heads 8.0%, and 8 words are 3.1% against
5.1%.

### Games

With six passes allowed, 810 games of v0's draws gain one more look at their last view. Of the 43,834 games, 5.4%,
19.6%, 32.5%, 28.5%, 12.1% and 1.9% have 1 to 6 passes. The last view of a game from the whole canvas is at depth
0 to 3 in 9.0%, 26.9%, 50.3% and 13.8% of them. The build holds 85,835 views, 26.04 GB.

### Checks by eye

On 40 canvases of the final v1, drawn with seed 13, 37 instructions name one element. "hide the sidebar", for
Signal's menu button, also fits the menu button of an OpenProject tile. The bare label "magnification ratio", for a
zoom field in NetBeans, may also fit GIMP's zoom field. The bare label "board 2" names a board shown as "Bucket list",
a fault of the GroundCUA label. The 5 long phrasings among the 40 are each specific to their element.

Modal billed $3.05 for the app `trainset-build` on Dec 9 up to 13:07 EST, for every build of v0 and v1 that day.

### Known limits of v1

- Instructions of 13 or more words are 0.1% against 1.5%, and of 12 words 0.5% against 0.7%.
- A canvas with one screenshot that does not fill its size shows a plain desktop colour around the window. This
  holds for most window controls, which have one screenshot by rule.
- Tiles are resampled twice, once to their scale and once to the view, both with Lanczos.
- The check by eye covers 40 canvases of v1, and an element of another tile that fits the instruction under a
  different label is still not caught.

## Training set v2, Dec 9 to 11

v2 adds a second draw of targets to v1's training games, which stay as they are. Icon-like targets were the weak class
of the warm-up, so the draw is on the same 20,000 training screens. v1's development split is copied unchanged. The set
is on the private bucket `ebsco/halo-runs` under `trainset/v2/`.

### Second draw and its labels

`refine_labels.py more` took one more icon-like and one more other element on each training screen, among the
usable elements not labelled yet, the label its application had drawn least first. It drew 36,974 elements on 19,853
screens, 17,152 of them icon-like. Muse Ember 1.1 wrote and Jev scored, as in the first pass. At a Jev score of 0.8
it kept 24,558 (66.4%; the first pass kept 76.5%): 12,289 of the icon-like elements (71.6%) and 12,269 of the others
(61.9%). `reword` gave a second phrasing to the 4,290 kept phrases that start with "open" and name no menu (3,899
kept). `lengthen` wrote longer phrasings for a seeded share of the kept elements, menus and window buttons left out:
6,487 of 7,332 kept in the band of 6 to 8 words at 0.8, and 2,037 of 2,752 in the band of 9 to 13 words at 0.85.
A third band, of 12 to 16 words, has 1,451 of 2,000 kept at 0.85. This band had no pilot of its own: its prompt is
that of the 9-to-13 band with examples of its length, and its cut-off is that band's.

Ember allows this key 150 requests a minute, which set the pace: about 2.4 items a second. The Modal workspace hit
its spend limit on Dec 9 at 20:47 EST, while `more` was at 30,768 rows. The rest of `more`, and all of `reword` and
`lengthen`, ran on the laptop from the same plan of picks, and each finished file was uploaded once. Jev cost $1.87,
$0.22 and $0.62. The files, `groundcua_ember_v0_more.jsonl`, `..._more_reworded.jsonl` and `..._more_long.jsonl`, have
SHA-256 `75ea0905…`, `f883f8c0…` and `91279fa0…`.

### Instructions

The new targets take their instructions by v1's method, with v1's training instructions counted first. The word
counts, the 20% cap on bare labels, the 8% cap on a first word, the cap of 3 per application and instruction and the
74% lowercase share therefore hold over the whole of v2. A new target with no option within these limits is left
out, which happened to 1,405 of 24,558. Instructions from the 12-to-16 band are capped at 2% of the targets, and 917
(1.9%) were used.

| Words | v2 training set | ScreenSpot-Pro |
|---|---|---|
| 1 to 5 | 5.3, 13.6, 21.0, 18.5, 11.5% | 5.9, 14.5, 20.4, 17.4, 11.4% |
| 6 to 10 | 10.8, 6.8, 4.6, 2.1, 2.0% | 10.9, 6.6, 5.1, 2.1, 1.9% |
| 11, 12, 13 or more | 1.5, 0.75, 1.56% | 1.5, 0.7, 1.5% |

Bare labels are 20.0% of the training instructions, and 74.0% start lowercase. "open" heads 6.6%, and the median is
4 words. Of the new targets' instructions, 10,164 are phrases, 6,336 long phrasings, 4,648 bare labels and 2,005
reworded phrases.

### Canvases, games and views

The new targets' canvases and games are made as v1's: the benchmark's screen sizes, scaled tiles, and 60%, 20% and
20% of games from the whole canvas, inside and at a wrong window. 48.5% of the new targets are icon-like, which brings
v2 to 45.4% against v1's 42.5%, and 817 are window controls. `episodes_train.jsonl` holds 80,618 games over 48,370
targets. Its first 42,029 lines are v1's, byte for byte (SHA-256 of the file `c8b79567…`). The plan ran on the laptop
at commit `34c1f028`.

The views of the new games, 75,930, were rendered by eight CPU jobs on Hugging Face (`build_trainset_hf.py`, Dec 11,
13:51 to 14:13 EST), and all of them are in `trainset/v2/views`. 9 of them belong to canvases equal to v1 canvases
and were copied from `trainset/v1/views`. The views of v1's games are in `trainset/v1/views`, under the same names.
A first attempt also rendered 21,413 of v1's views into `trainset/v2/views`, and a sample of 6 is pixel-identical to
v1's.

### Known limits of v2

- The 12-to-16 band was not graded against a judge; only Jev's cut-off of 0.85 screens it.
- The second draw prefers the labels an application has drawn least, which include more poor targets, so its phrases
  pass the check less often than the first pass's.
- Old games keep their images in `trainset/v1/views` and new ones in `trainset/v2/views`.

## Audit after training, Dec 12

The overlap sample near the start of this log concerned the source survey, not the final supervised rows.
The training pool had 48,370 targets. The two training files actually used 43,341 of them in 69,529 rows.
The seven raw files have 120,212 records: 29 empty screens, 142 further records without a scored phrase and
120,041 nonempty phrases with a Jev score. The earlier 120,183 counts attempts after empty screens were removed.

`competition/eval/paired.py` compared user instructions in the supervised rows with the benchmark instructions.
There were 72 verbatim matches, 120 after normalization and 163 at a SequenceMatcher ratio of at least 0.90.
These are counts of benchmark items, with each threshold including stricter matches. The labels came from
GroundCUA, but independently written instructions can be identical. No benchmark items were dropped.

`audit_images.py` joined the rows to 67,029 episodes, then to the original GroundCUA tiles and their Hub LFS
SHA-256 digests. No file among 19,455 source images shared a digest with a ScreenSpot-Pro PNG. This does not
check for resized, cropped or re-encoded copies. See `competition/artifacts/image-audit.json`.

Blender, PyCharm and VSCode were excluded by application name. This did not exclude every common interface:
Ubuntu Terminal and GNOME controls are present in training. The 76 training application names and the eight
development names are disjoint. One Matrix source image also appears under Element in development. It occurs on
the canvases of two development targets, both hits for both supervised rounds. Omitting them gives 815/1,081
and 831/1,081 in place of 817/1,083 and 833/1,083. The original development scores and selection stand.

## Thumbnail comparison, Dec 12

`visual_overlap.py` verified the file digests and compared distinct source screenshots at 64 by 64 RGB pixels.
The closest pair between the 1,551 benchmark images and the 19,189 supervised sources had an RMSE of 5.753
on a 0 to 255 scale. For copies of the benchmark images resized to half size or re-encoded at JPEG quality 75,
the maximum distances were 1.262 and 2.064. Cropping two percent from each edge gave a median distance of
29.85. This measure can miss cropped or edited copies.

Of 761 development source screenshots, 61 were within 2 units of a supervised training source. Of 1,083
development targets, 64 were on such a screenshot and 128 had one anywhere on their canvas. After excluding
these 128 for analysis only, supervised rounds 1 and 2 hit 721 and 736 of 955. See `competition/artifacts/overlap/`
and the development table in `competition/artifacts/paired.json`. Daytona CPU time cost about $0.15.

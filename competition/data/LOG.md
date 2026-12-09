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

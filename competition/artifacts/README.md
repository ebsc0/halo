# Evidence for the crop game

## Check the main comparison without a GPU

Run this in the Halo 1.3.0 image at the checkout root. The first command needs only the benchmark annotations and the
committed predictions. The second adds the instruction and canvas-size audit using the files from `fetch_dataset.py`.

```bash
python competition/eval/paired.py
python competition/eval/paired.py --rows /mnt/halo/trainset/v1/rows_train.jsonl /mnt/halo/rows/s2/rows_s2.jsonl \
  --episodes /mnt/halo/trainset/v2/episodes_train.jsonl --dev-episodes /mnt/halo/trainset/v2/episodes_dev.jsonl
```

The second command produced [paired.json](paired.json). To skip the 19 GB of views, download just the two rows files
and both episode files from [the dataset](https://huggingface.co/datasets/ebsco/groundcua-crop-game) and substitute
their paths. `--annotations <folder>` reads local ScreenSpot-Pro annotation JSONs at revision `210e78d3`.

The script checks item IDs, sizes and boxes, reconstructs points from the last reply and the window path, and checks
every hit and final-window flag. It uses one pair of predictions per item from evaluation seed 0. Paired bootstrap
intervals use 10,000 draws with replacement and random seed 7. Each draw samples 1,581 items or 26 application IDs
with all their items, keeping the two systems paired. The endpoints are the 250th and 9,750th ordered differences.
The intervals describe variation across these items or applications, not training variance.

The source-image audit reads pinned file digests and the released row and episode metadata. It does not
need a GPU. Run `python competition/data/audit_images.py` for [the report](image-audit.json).
`development.affected_targets` lists development items whose canvas uses a file also present in supervised
training under another name. The two items were both hits for both supervised rounds.

## Visual similarity

The [thumbnail comparison](overlap/report.json) compares the original GroundCUA tiles before composition.
The two nearest-neighbour files there list the closest supervised source for each distinct development and
benchmark screenshot. The development check in `paired.py` uses the minimum distance over all tiles of each
whole-canvas game. It reports the unfiltered score and cutoffs of 1, 2 and 5. The sensitivity checks leave the official
scores unchanged.

To repeat the image comparison, use an empty work folder. This optional CPU audit downloads 11.6 GB in
batches. It ran with huggingface_hub 2.7.0, hf-xet 1.8.2, Pillow 13.0.0 and numpy 2.4.1.

```bash
python competition/data/visual_overlap.py plan --work /tmp/screen-audit
python competition/data/visual_overlap.py thumbs --work /tmp/screen-audit --workers 4
python competition/data/visual_overlap.py compare --work /tmp/screen-audit
```

## Files

- `eval/screenspot-pro/` contains the full benchmark runs. The headline pair is `base-click-zoom-greedy` and
  `adapter-crop-game-greedy`. The `base-fixed-masked` and `adapter-fixed-masked` folders are the matched-rule
  control. `paired.py` checks their configs, then scores each intermediate point and the final prediction.
  The one-look control is `adapter-crop-game-one-look`. It allows zooms but forbids `=`. In its paired
  comparison, `base_pct` is the one-look score and `adapter_pct` the same weights with learned looks.
  The teacher diagnostic reads the true box and is not a competing policy. The original
  `adapter-no-zoom` sampled the first token under the move mask, then decoded greedily. This did not affect either
  headline run. Commit `548c446d` makes the masked first token follow `--click` and distinguishes the new configs.
  The corrected control is `adapter-no-zoom-greedy`. In the original run one miss had a truncated 80-character
  text field. Its `shown_point` and screen coordinates are complete.
- An evaluation folder contains the policy in `config.json`, versions in `env-*.json`, scores in `results.json` and
  predictions in `rows-s<seed>*.jsonl.gz`. `lost` means the last view did not fully contain the target, even on a
  hit. `paired.py` counts only misses in its failure breakdown. To re-run `--report`, copy the folder outside the
  checkout, decompress its rows and supply the original data, item selection and number of seeds.
- `eval/development/` covers held-out GroundCUA applications. Where both exist, `results.json` is the 300-item subset
  and `results-all.json` covers 1,083 targets. `eval/one-command-smoke/` holds two 20-item checks. The timed base run
  in `eval/with-reasoning/` finished only 13 items. `eval/regression-probe/` is a separate 16-prompt spot check.
- [checks/varloop-base.json](checks/varloop-base.json) is the original pre-training diagnostic from
  [varloop_passes_base.py](../jobs/varloop_passes_base.py). There are 80 items, of which 79 have both a
  whole-screen and a box-selected half-size view. Compare the same 79 rows with nonempty `half` at each pass count.
  Only the whole screen and the full-size run were possible for the other item.
- `checks/views-v0-*.json` records the early 145-game probe on teacher crops. `checks/k-grad-*.json` compares the
  training forward with the stock forward on one training example with gradient checkpointing on and off.
- `train/` contains launch configs, logs and, for completed jobs, `exit.json` with command-line overrides. Values
  there take precedence over the configs and their old comments. Both supervised rounds used rank 64, alpha 128.
  The first round resumed from step 1,000 on Hugging Face after the Modal job stopped. Its `train.log` starts at
  resume. The two `history.csv` files contain step, epoch, learning rate, loss and gradient norm from the final
  checkpoints' `trainer_state.json` log histories. The first 100 entries matched checkpoint 1,000 exactly.
  The corrected GRPO log ends at 274/334; the last checkpoint evaluated was step 200.
- `demo/steps.json` records all five desktop attempts, including each instruction, model replies, unexecuted
  baseline clicks and visual verdicts. The video shows one complete attempt with fixed frame durations.

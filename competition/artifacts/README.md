# Artifacts

The logs and per-item results behind the numbers of `competition/submission.yaml` and the writeup.

- `train/<run>/`: the config a training run used (`config.yaml`), its command and exit code (`exit.json`), and its
  log (`train.log`). `sft-round1` and `sft-round2` made the submitted adapter; `grpo-round1` and `grpo-corrected`
  are the two reinforcement-learning runs.
- `eval/<set>/<run>/`: one run of `competition/eval/screenspot_pro.py`. `config.json` holds the policy and its
  options, `results.json` the accuracy with its breakdowns and costs, `env-*.json` the machine and library
  versions, and `rows-s<seed>*.jsonl.gz` one line per item with the calls, the moves and the click. To rebuild a
  `results.json`, unpack the rows and run the script with `--report` on the folder.
  - `screenspot-pro/`: all 1,581 items of the benchmark.
  - `development/`: the held-out GroundCUA applications, 300 targets or all 1,083 (`-all` runs).
  - `one-command-smoke/`: 20 items through the command of the manifest, for the adapter and for the base model.
  - `with-reasoning/`: the base model and the adapter with written reasoning switched on.
  - `regression-probe/`: 16 prompts that are not clicks (`competition/eval/regression_probe.py`).

A run named `diagnostic` reads the true box and is never a result.

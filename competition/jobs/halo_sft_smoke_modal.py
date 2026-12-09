"""LoRA SFT smoke run of TML-d24-varloop-research on image rows, on one Modal H200 in the Halo 1.3.0 image, with this
checkout's code at /workspace in place of the image's own Halo (`.git`, `.env` and local state left out). The rows are
`competition/train/smoke_rows.py`'s, on the `halo-runs` volume under `smoke/`. From the root of the checkout:

- `modal run competition/jobs/halo_sft_smoke_modal.py::listing`: which Halo the container imports, and the files the
  image's /workspace holds that the mounted checkout does not (CPU).
- `modal run competition/jobs/halo_sft_smoke_modal.py::tokens`: one training row as Halo's VLM collator builds it, and
  the same row's evaluation prompt as `varloop_passes_base.py` builds it, token by token (CPU).
- `modal run --detach competition/jobs/halo_sft_smoke_modal.py::train`: `scripts/training/sft.py` on
  `competition/train/varloop-smoke-lora.yaml`; the log, GPU memory samples and the adapter land in `smoke/run/`.
- `modal run --detach competition/jobs/halo_sft_smoke_modal.py::compare`: the base model alone and with the saved
  adapter, one forced click each with `varloop_passes_base.py`'s recipe, and the log-probability of each answer;
  writes `smoke/compare.json`.
- `modal run competition/jobs/halo_sft_smoke_modal.py::views`: the crop game's rows (`competition/train/rows.py`) on
  Halo's own data path: the token layout of a row of 3 views against its evaluation prompt, the moves' tokens, and a
  row of 5 views through `prepare_vlm_dataset` and `VLMDataCollator` under `varloop-views-lora.yaml` (CPU); writes
  `smoke/views/check.json`.
- `modal run competition/jobs/halo_sft_smoke_modal.py::views_rows`, then `::views_grad` and `::views_time` (both
  `--detach`): the forward of `competition/zoom/views.py` under Halo's own load, through
  `competition/train/check_views.py`: its loss and LoRA gradients against the stock forward, and a timed short run.
- `modal run --detach competition/jobs/halo_sft_smoke_modal.py::views_train`: `competition/train/sft_views.py` on
  `varloop-views-lora.yaml`, logged into `smoke/views/train/`.
- `modal run competition/jobs/halo_sft_smoke_modal.py::grpo_groups`, then `::grpo_check` and `::grpo_smoke` (both
  `--detach`): Halo's offline GRPO with one image per pass (`competition/train/grpo_views.py`) on synthetic groups
  (`competition/train/smoke_groups.py`), from the warm-up's adapter, through `competition/train/check_grpo_views.py`.
The runs that train log to Weights & Biases (project `halo-competition`) with WANDB_API_KEY from the local
environment, passed as a secret of the job; `--no-track` logs nowhere."""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

CONFIG = "competition/train/varloop-smoke-lora.yaml"
VIEWS_CONFIG = "competition/train/varloop-views-lora.yaml"
TRAINSET = "/mnt/halo/trainset/v1"  # the crop game's episode files and views
SCRATCH = Path("/mnt/halo")
SMOKE = SCRATCH / "smoke"
ROWS = SMOKE / "rows.jsonl"
RUN = SMOKE / "run"  # the config's output_dir, which Halo wants new or empty
JOB = SMOKE / "job"  # this launcher's own records of the run
IGNORE = [".git", ".env", ".venv", ".pytest_cache", "**/__pycache__", "halo_competition_*.md", "checkpoints"]

app = modal.App("halo-varloop-sft-smoke")
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{SCRATCH}/hf",
            "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
            "TMPDIR": f"{SCRATCH}/tmp",
            "HALO_DATA_ROOT": str(SCRATCH),
        }
    )
)
# The container imports this file from /root, where the checkout is not.
checkout = str(Path(__file__).resolve().parents[2]) if modal.is_local() else "/workspace"
image = halo_image.add_local_dir(checkout, "/workspace", ignore=IGNORE)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# As competition/train/warmup_modal.py passes it: read from the local environment, a secret of the job.
tracker_key = modal.Secret.from_dict({"WANDB_API_KEY": os.environ.get("WANDB_API_KEY", "")})
PROJECT = "halo-competition"


def workspace_files(root: Path = Path("/workspace")) -> dict[str, str]:
    """Every file under `root` but git's and bytecode, by its relative path, with its SHA-256."""
    import hashlib

    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts}


def imported_halo() -> dict:
    import importlib.metadata as metadata

    import halo

    names = ("transformers", "torch", "peft", "trl", "liger_kernel", "datasets")
    versions = {name: metadata.version(name) for name in names}
    return {"halo_file": halo.__file__, "halo_dist": metadata.version("halo"), **versions}


def eval_inputs(processor, images: list, text: str):
    """`varloop_passes_base.click`'s forced prompt over `images`, one image part each, then `text`, processed."""
    content = [*({"type": "image"} for _ in images), {"type": "text", "text": text}]
    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
    prompt += "<|message_model|><|content_text|>"
    return processor(images=list(images), text=[prompt], return_tensors="pt")


def folded(tok, image_token_id: int, ids: list[int]) -> list[str]:
    """`ids` as `id:token`, each run of image tokens folded into one `token xN` entry."""
    out = []
    for i in ids:
        if out and i == image_token_id and out[-1][0] == i:
            out[-1][1] += 1
        else:
            out.append([i, 1])
    return [f"{tok.convert_ids_to_tokens(i)} x{n}" if n > 1 else f"{i}:{tok.convert_ids_to_tokens(i)}" for i, n in out]


@app.function(image=halo_image, timeout=600)
def image_listing() -> dict[str, str]:
    return workspace_files()


@app.function(image=image, timeout=600)
def mounted_listing() -> dict:
    return {"files": workspace_files(), **imported_halo()}


@app.function(image=image, cpu=4, memory=32768, volumes={str(SCRATCH): volume}, timeout=1800)
def token_check() -> dict:
    """The first row's training ids and labels from Halo's own map and collator, and its evaluation prompt's ids."""
    import datasets
    import transformers
    import yaml

    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor, vlm_map_features

    config = yaml.safe_load(Path("/workspace", CONFIG).read_text())
    model = config["model_name_or_path"]
    processor = transformers.AutoProcessor.from_pretrained(model)
    tok = processor.tokenizer
    hf_config = transformers.AutoConfig.from_pretrained(model)
    generation_config = transformers.GenerationConfig.from_pretrained(model)
    row = json.loads(ROWS.read_text().splitlines()[0])

    process_row = build_vlm_row_processor(config["conversation_field"],
                                          reasoning_effort_field=config["reasoning_effort_field"])
    mapped = datasets.Dataset.from_list([process_row(row)], features=vlm_map_features())[0]
    collator = VLMDataCollator(processor, tok, config["max_length"], train_on_completions_only=True,
                               response_prompt_template=config["assistant_message_template"],
                               model_config=hf_config, generation_config=generation_config)
    batch = collator([mapped])
    train_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()

    enc = eval_inputs(processor, [mapped["images"][0].convert("RGB")], row["prompt"][0]["content"][1]["text"])
    eval_ids = enc["input_ids"][0].tolist()

    def runs(ids):
        return folded(tok, processor.image_token_id, ids)

    trained = [i for i, label in zip(train_ids, labels, strict=True) if label != -100]
    result = {
        "row_id": row["id"],
        "answer": row["prompt"][1]["content"],
        "train_len": len(train_ids),
        "eval_len": len(eval_ids),
        "train_tokens": runs(train_ids),
        "eval_tokens": runs(eval_ids),
        "trained_tokens": runs(trained),
        "trained_text": tok.decode(trained),
        "eval_is_train_prefix": train_ids[: len(eval_ids)] == eval_ids,
        "train_after_eval_prompt": tok.decode(train_ids[len(eval_ids):]),
        "first_trained_position": next(n for n, label in enumerate(labels) if label != -100),
        "pixel_values_equal": bool((batch["pixel_values"].float() == enc["pixel_values"].float()).all()),
        "image_grid_thw": [batch["image_grid_thw"].tolist(), enc["image_grid_thw"].tolist()],
        "batch_shapes": {key: list(value.shape) for key, value in sorted(batch.items())},
    }
    (SMOKE / "tokens.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


def run_logged(commands: list[list[str]], job: Path) -> list[int]:
    """Each command in /workspace in turn, its output also in `<job>/train.log`, with `nvidia-smi` sampled every 5 s
    into `<job>/nvidia_smi.csv`; the return codes, also in `<job>/exit.json`."""
    for sub in ("hf/datasets", "tmp"):
        (SCRATCH / sub).mkdir(parents=True, exist_ok=True)
    job.mkdir(parents=True, exist_ok=True)
    (job / "halo.json").write_text(json.dumps(imported_halo()))
    started, returncodes = time.time(), []
    with open(job / "nvidia_smi.csv", "w") as smi, open(job / "train.log", "w") as log:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader", "-l", "5"], stdout=smi)
        for command in commands:
            process = subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            returncodes.append(process.wait())
        sampler.terminate()
    (job / "exit.json").write_text(json.dumps({"returncodes": returncodes, "seconds": time.time() - started}))
    volume.commit()
    return returncodes


@app.function(image=image, gpu="H200", cpu=16, memory=131072, volumes={str(SCRATCH): volume}, timeout=90 * 60)
def train_run() -> int:
    """`sft.py` on the smoke config, logged into `smoke/job/`."""
    return run_logged([["python", "scripts/training/sft.py", CONFIG, "--report_to=none"]], JOB)[0]


@app.function(image=image, gpu="H200", cpu=8, memory=98304, volumes={str(SCRATCH): volume}, timeout=45 * 60)
def compare_run(adapter: str, n_rows: int, seed: int) -> dict:
    """Per row, the forced click and the answer's log-probability, from the base model and from base plus adapter."""
    import re

    import torch
    import transformers
    import yaml
    from peft import PeftModel
    from PIL import Image

    config = yaml.safe_load(Path("/workspace", CONFIG).read_text())
    model_id = config["model_name_or_path"]
    stop_id = 200006  # <|content_model_end_sampling|>, varloop_passes_base.STOP_ID
    processor = transformers.AutoProcessor.from_pretrained(model_id)
    tok = processor.tokenizer
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    ).eval()
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()][:n_rows]

    def ask(row: dict, sample: bool) -> dict:
        shown = Image.open(row["prompt"][0]["content"][0]["image"]).convert("RGB")
        target = tok(row["prompt"][1]["content"] + "<|end_message|><|content_model_end_sampling|>",
                     add_special_tokens=False)["input_ids"]
        enc = eval_inputs(processor, [shown], row["prompt"][0]["content"][1]["text"])
        enc = {k: v.to("cuda") for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(model.dtype)
        n_prompt = enc["input_ids"].shape[1]
        with torch.no_grad():
            full = torch.cat([enc["input_ids"], torch.tensor([target], device="cuda")], dim=1)
            vision = {"pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"]}
            logits = model(input_ids=full, **vision).logits
            logprobs = logits[0, n_prompt - 1 : -1].float().log_softmax(-1)
            answer_logprob = logprobs.gather(-1, full[0, n_prompt:, None]).sum().item()
            torch.manual_seed(seed)
            sampling = {"do_sample": True, "temperature": 1.0, "top_p": 1.0} if sample else {"do_sample": False}
            gen = model.generate(**enc, **sampling, max_new_tokens=24, eos_token_id=stop_id,
                                 pad_token_id=tok.pad_token_id)
        final = tok.decode(gen[0, n_prompt:].tolist(), skip_special_tokens=False).split("<|end_message|>")[0].strip()
        numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", final)][:2]
        w, h = shown.size
        size, box = row["size"], row["bbox"]
        point = (numbers[0] * size[0] / w, numbers[1] * size[1] / h) if len(numbers) == 2 else None
        hit = point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]
        return {"final": final[:60], "hit": hit, "answer_logprob": round(answer_logprob, 3)}

    def sweep() -> list[dict]:
        return [{"id": row["id"], "answer": row["prompt"][1]["content"], "sampled": ask(row, True),
                 "greedy": ask(row, False)} for row in rows]

    passes = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel").config.loop_num_passes
    result = {"adapter": adapter, "seed": seed, "loop_num_passes": passes, "liger_ce": liger_ce_check(),
              "base": sweep()}
    model = PeftModel.from_pretrained(model, adapter).eval()
    result["adapted"] = sweep()
    result["lora_modules"] = sum(1 for name, _ in model.named_modules() if name.endswith("lora_A"))
    (SMOKE / "compare.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


@app.function(image=image, cpu=8, memory=65536, volumes={str(SCRATCH): volume}, timeout=1800)
def views_check() -> dict:
    """The crop game's rows on Halo's own SFT data path, under the views config, on the dev episodes."""
    import sys

    import transformers
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.conversation import template_column_kwargs
    from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
    from halo.data.sources.loading import load_datasets_auto
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.data.vlm_render import apply_image_pixel_bounds

    sys.path.insert(0, "/workspace/competition/train")
    import rows as game_rows

    out_dir = SMOKE / "views"
    out_dir.mkdir(parents=True, exist_ok=True)
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    args, sft_config, model_args, _ = parser.parse_dict(
        parser.load_values([f"/workspace/{VIEWS_CONFIG}", f"--output_dir={out_dir}/out", "--bf16=false"]))  # no GPU
    processor = transformers.AutoProcessor.from_pretrained(model_args.model_name_or_path)
    tok = processor.tokenizer
    hf_config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path)
    generation_config = transformers.GenerationConfig.from_pretrained(model_args.model_name_or_path)
    eos = resolve_eos_token_ids(tok, hf_config, generation_config)
    image_id = processor.image_token_id
    result = {"max_length": sft_config.max_length}

    # (b) the strings a move may start with, alone between <|content_text|> and <|end_message|>
    strings = [str(n) for n in range(1, 10)] + list("abcdefghi") + list("ABCDEFGHI") + ["+", "=", "("]
    result["single_tokens"] = {}
    for string in strings:
        ids = tok(f"<|content_text|>{string}<|end_message|>", add_special_tokens=False)["input_ids"]
        result["single_tokens"][string] = ids[1:-1]
    result["click_ids"] = tok("<|content_text|>(1096, 250)<|end_message|>", add_special_tokens=False)["input_ids"]

    games = [json.loads(line) for line in Path(TRAINSET, "episodes_dev.jsonl").read_text().splitlines()]
    three = next(g for g in games if len(g["passes"]) >= 3 and len({p["image"] for p in g["passes"][:3]}) == 3)
    five = next(g for g in games if len(g["passes"]) == 5)
    rows = game_rows.game_rows(three, TRAINSET, [3]) + game_rows.game_rows(five, TRAINSET)
    rows_path = out_dir / "rows_check.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def mapped_split(max_length: int):
        ds, _ = load_datasets_auto(str(rows_path), None, None, conversation_field=args.conversation_field,
                                   template_columns=template_column_kwargs(args))
        return prepare_vlm_dataset(ds, args, processor, tok, max_length, 1, eos_token_ids=eos)["train"]

    def collator(max_length: int):
        return VLMDataCollator(processor, tok, max_length, train_on_completions_only=args.train_on_completions_only,
                               response_prompt_template=args.assistant_message_template, model_config=hf_config,
                               generation_config=generation_config)

    train = mapped_split(sft_config.max_length)
    by_id = {row["id"]: n for n, row in enumerate(rows)}
    result["rows_after_map"] = len(train)

    def described(batch) -> dict:
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        return {"shapes": {key: list(value.shape) for key, value in sorted(batch.items())},
                "length": len(ids), "image_tokens": ids.count(image_id), "layout": folded(tok, image_id, ids),
                "trained": tok.decode([i for i, label in zip(ids, labels, strict=True) if label != -100])}

    # (a) a row of 3 views, as trained and as the evaluation prefills it
    row3 = train[by_id[f"{three['id']}-3"]]
    batch3 = collator(sft_config.max_length)([row3])
    views3 = [image.convert("RGB") for image in row3["images"]]
    enc3 = eval_inputs(processor, views3, rows[0]["prompt"][0]["content"][-1]["text"])
    eval_ids = enc3["input_ids"][0].tolist()
    train_ids = batch3["input_ids"][0].tolist()
    starts = [n for n, i in enumerate(train_ids) if i == image_id and train_ids[n - 1] != image_id]
    ends = [n for n, i in enumerate(train_ids) if i == image_id and train_ids[n + 1] != image_id]
    result["three"] = {
        "game": three["id"], "views": [p["image"] for p in three["passes"][:3]], **described(batch3),
        "eval_length": len(eval_ids), "eval_layout": folded(tok, image_id, eval_ids),
        "eval_is_train_prefix": train_ids[: len(eval_ids)] == eval_ids,
        "pixel_values_equal": bool((batch3["pixel_values"] == enc3["pixel_values"]).all()),
        "blocks": [{"before": tok.convert_ids_to_tokens(train_ids[a - 2 : a]), "tokens": b - a + 1,
                    "after": tok.convert_ids_to_tokens(train_ids[b + 1 : b + 2])}
                   for a, b in zip(starts, ends, strict=True)],
        "grid": batch3["image_grid_thw"].tolist(),
    }

    # a row of 5 views, alone and padded beside its game's row of 4
    row5, row4 = train[by_id[f"{five['id']}-5"]], train[by_id[f"{five['id']}-4"]]
    batch5 = collator(sft_config.max_length)([row5])
    result["five"] = {"game": five["id"], "render": five["render"], **described(batch5)}
    pair = collator(sft_config.max_length)([row4, row5])
    result["four_and_five"] = {"shapes": {key: list(value.shape) for key, value in sorted(pair.items())},
                               "attended": pair["attention_mask"].sum(-1).tolist()}
    # the same rows at the smoke run's max_length: the map's filter counts text alone, the collator the whole row
    result["at_2048"] = {"rows_after_map": len(mapped_split(2048))}
    try:
        collator(2048)([row5])
        result["at_2048"]["collator"] = "accepted"
    except ValueError as error:
        result["at_2048"]["collator"] = str(error)[:300]
    try:
        apply_image_pixel_bounds(processor, None, 1_000_000)
        result["max_pixels"] = "accepted"
    except ValueError as error:
        result["max_pixels"] = str(error)[:300]
    (out_dir / "check.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


VIEWS = SMOKE / "views"
TIME_GAMES = 600  # the first games of the train episodes, one row each, for the timed run
DATASET_LINE = "- /mnt/halo/trainset/v1/rows_train.jsonl\n"
GC_LINES = "gradient_checkpointing_kwargs:\n  use_reentrant: true\n"
REPORT_LINE = "report_to: none\n"


def config_on(source: str, dataset_line: str, name: str, rows: Path, gradient_checkpointing: bool = True,
              report_to: str = "none") -> Path:
    """The config `source` on `rows` in place of its `dataset_line`, with checkpointing on as it ships or off, and
    reporting to `report_to` (a key the offline GRPO script takes from the YAML only), written to
    `smoke/views/<name>.yaml`."""
    text = Path("/workspace", source).read_text()
    if dataset_line not in text or REPORT_LINE not in text or (not gradient_checkpointing and GC_LINES not in text):
        raise ValueError(f"{source} no longer holds the lines this job rewrites")
    text = text.replace(dataset_line, f"- {rows}\n").replace(REPORT_LINE, f"report_to: {report_to}\n")
    if not gradient_checkpointing:
        text = text.replace(GC_LINES, "gradient_checkpointing: false\n")
    path = VIEWS / f"{name}.yaml"
    path.write_text(text)
    return path


def views_config(name: str, rows: Path, gradient_checkpointing: bool = True) -> Path:
    return config_on(VIEWS_CONFIG, DATASET_LINE, name, rows, gradient_checkpointing)


@app.function(image=image, cpu=4, memory=16384, volumes={str(SCRATCH): volume}, timeout=1200)
def views_prep() -> dict:
    """The rows and configs of the views checks, from the train episodes: `grad_rows.jsonl` (a row of one view, then
    that view twice and three times) and `rows_600.jsonl` (`rows.py --rows-per-game 1` on the first games), with the
    longest row any game's views give at three looks."""
    import math
    import sys

    sys.path.insert(0, "/workspace/competition/train")
    import rows as game_rows

    VIEWS.mkdir(parents=True, exist_ok=True)
    lines = Path(TRAINSET, "episodes_train.jsonl").read_text().splitlines()
    games = [json.loads(line) for line in lines]
    one = game_rows.game_rows(games[0], TRAINSET, [1])[0]
    images, text = one["prompt"][0]["content"][:-1], one["prompt"][0]["content"][-1]
    check_rows = []
    for looks in (1, 2, 3):
        row = json.loads(json.dumps(one))
        row["prompt"][0]["content"] = [*images * looks, text]
        row["id"] += f"-x{looks}"
        check_rows.append(row)
    (VIEWS / "grad_rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in check_rows))
    (VIEWS / "episodes_head.jsonl").write_text("\n".join(lines[:TIME_GAMES]) + "\n")
    result = subprocess.run(["python", "competition/train/rows.py", "--episodes", str(VIEWS / "episodes_head.jsonl"),
                             "--out", str(VIEWS / "rows_600.jsonl"), "--rows-per-game", "1"], cwd="/workspace",
                            capture_output=True, text=True, check=True)
    widest = max(math.ceil(g["render"][0] / 40) * math.ceil(g["render"][1] / 40) for g in games)
    configs = [views_config("grad-gc", VIEWS / "grad_rows.jsonl"),
               views_config("grad-nogc", VIEWS / "grad_rows.jsonl", gradient_checkpointing=False),
               views_config("time", VIEWS / "rows_600.jsonl")]
    volume.commit()
    return {"game": games[0]["id"], "grad_rows": [row["id"] for row in check_rows], "rows_600": result.stdout.strip(),
            "image_tokens_per_view_max": widest, "configs": [str(path) for path in configs]}


GRPO_CONFIG = "competition/train/varloop-grpo-lora.yaml"
GRPO_DATASET_LINE = "- /mnt/halo/rl/groups_train.jsonl\n"
WARMUP_ADAPTER = "/mnt/halo/runs/a/out/checkpoint-1000"


@app.function(image=image, cpu=4, memory=16384, volumes={str(SCRATCH): volume}, timeout=1200)
def grpo_prep(groups: int) -> dict:
    """`smoke_groups.py` on the train episodes into `smoke/views/groups.jsonl`, and the GRPO config on it."""
    VIEWS.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["python", "competition/train/smoke_groups.py", "--episodes",
                             str(Path(TRAINSET, "episodes_train.jsonl")), "--image-root", TRAINSET,
                             "--out", str(VIEWS / "groups.jsonl"), "--groups", str(groups)],
                            cwd="/workspace", capture_output=True, text=True, check=True)
    configs = [config_on(GRPO_CONFIG, GRPO_DATASET_LINE, name, VIEWS / "groups.jsonl", report_to=report_to)
               for name, report_to in (("grpo", "none"), ("grpo-wandb", "wandb"))]
    volume.commit()
    return {"groups": result.stdout.strip(), "configs": [str(config) for config in configs]}


def tracked(command: list[str], tag: str, track: bool, in_yaml: bool = False) -> list[str]:
    """`command` logging to Weights & Biases as run `tag` of the project, or nowhere; `in_yaml` where the command's
    config sets `report_to` itself."""
    if not track:
        return command if in_yaml else [*command, "--report_to=none"]
    if not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not set: load .env first, or pass --no-track to log nowhere")
    return [*command, *([] if in_yaml else ["--report_to=wandb"]), f"--project_name={PROJECT}", f"--run_name={tag}"]


@app.function(image=image, gpu="H200", cpu=16, memory=131072, volumes={str(SCRATCH): volume}, secrets=[tracker_key],
              timeout=90 * 60)
def views_gpu(commands: list[list[str]], tag: str) -> list[int]:
    """The commands in turn on one H200, logged into `smoke/views/<tag>/`, whose output directories must be new."""
    return run_logged(commands, VIEWS / tag)


def liger_ce_check() -> dict:
    """Whether the cross-entropy Halo routes `transformers.loss.loss_utils` through overwrites fp32 logits it is handed,
    as the model's own fp32 `.logits` are: the SFT trainer's entropy and token-accuracy metrics read them after it."""
    import torch

    from halo.model_loading.liger.cross_entropy import liger_cross_entropy

    logits = torch.randn(8, 200058, device="cuda", requires_grad=True) * 3
    kept = logits.detach().clone()
    targets = torch.randint(0, 200058, (8,), device="cuda")
    loss = liger_cross_entropy(logits, targets)
    torch_loss = torch.nn.functional.cross_entropy(kept, targets)
    return {"liger_loss": loss.item(), "torch_loss": torch_loss.item(),
            "logits_changed": not torch.equal(logits.detach(), kept),
            "max_abs_logit_after": logits.detach().abs().max().item(), "max_abs_logit_before": kept.abs().max().item()}


@app.local_entrypoint()
def listing() -> None:
    image_files, mounted = image_listing.remote(), mounted_listing.remote()
    files = mounted.pop("files")
    print(json.dumps(mounted, indent=1))
    stale = sorted(set(image_files) - set(files))
    changed = sorted(path for path in set(image_files) & set(files) if image_files[path] != files[path])
    local = workspace_files(Path(checkout))
    extra = sorted(path for path in files if path not in local)
    differ = sorted(path for path in files if path in local and local[path] != files[path])
    print(f"{len(image_files)} files in the image's /workspace, {len(files)} in the container's. Of the image's, "
          f"{len(stale)} are not in the container ({stale[:10]}) and {len(changed)} differ there "
          f"({changed[:10]}). {len(differ)} container files differ from the checkout ({differ[:10]}), and "
          f"{len(extra)} are not in it, under {sorted({path.split('/')[0] for path in extra})}.")


@app.local_entrypoint()
def tokens() -> None:
    print(json.dumps(token_check.remote(), indent=1))


@app.local_entrypoint()
def views() -> None:
    print(json.dumps(views_check.remote(), indent=1))


@app.local_entrypoint()
def views_rows() -> None:
    print(json.dumps(views_prep.remote(), indent=1))


@app.local_entrypoint()
def views_grad() -> None:
    """The gradient check, with checkpointing on, then off; `smoke/views/grad-{gc,nogc}.json`."""
    commands = [["python", "competition/train/check_views.py", "grad", str(VIEWS / f"grad-{name}.json"),
                 str(VIEWS / f"grad-{name}.yaml"), f"--output_dir={VIEWS}/grad-{name}-out", "--report_to=none"]
                for name in ("gc", "nogc")]
    print("spawned", views_gpu.spawn(commands, "grad").object_id)


@app.local_entrypoint()
def views_time(steps: int = 30) -> None:
    """A timed run of `steps` steps on `rows_600.jsonl`; per micro-batch records in `smoke/views/time.jsonl`."""
    command = ["python", "competition/train/check_views.py", "time", str(VIEWS / "time.jsonl"),
               str(VIEWS / "time.yaml"), f"--output_dir={VIEWS}/time-out", f"--max_steps={steps}", "--logging_steps=1",
               "--save_strategy=no", "--enable_efficiency_metrics=true", "--report_to=none"]
    print("spawned", views_gpu.spawn([command], "time").object_id)


@app.local_entrypoint()
def views_train(config: str = VIEWS_CONFIG, tag: str = "train", track: bool = True) -> None:
    """`sft_views.py` on `config` (the views warm-up by default), logged into `smoke/views/<tag>/` and to W&B."""
    command = tracked(["python", "competition/train/sft_views.py", config], tag, track)
    print("spawned", views_gpu.spawn([command], tag).object_id)


@app.local_entrypoint()
def grpo_groups(groups: int = 60) -> None:
    print(json.dumps(grpo_prep.remote(groups), indent=1))


@app.local_entrypoint()
def grpo_check(adapter: str = WARMUP_ADAPTER) -> None:
    """`check_grpo_views.py batch` on the smoke groups; `smoke/views/grpo-check.json`."""
    command = ["python", "competition/train/check_grpo_views.py", "batch", str(VIEWS / "grpo-check.json"), adapter,
               str(VIEWS / "grpo.yaml"), f"--output_dir={VIEWS}/grpo-check-out", "--report_to=none"]
    print("spawned", views_gpu.spawn([command], "grpo-check").object_id)


@app.local_entrypoint()
def grpo_smoke(adapter: str = WARMUP_ADAPTER, steps: int = 10, tag: str = "grpo-smoke", track: bool = True) -> None:
    """`check_grpo_views.py train` from `adapter` on the smoke groups for `steps` steps, logged to W&B as `tag`;
    `smoke/views/<tag>.json` and `<tag>-timing.jsonl`."""
    config = VIEWS / ("grpo-wandb.yaml" if track else "grpo.yaml")  # the script takes report_to from the YAML only
    command = ["python", "competition/train/check_grpo_views.py", "train", str(VIEWS / f"{tag}.json"),
               str(VIEWS / f"{tag}-timing.jsonl"), str(config), f"--init_adapter={adapter}",
               f"--output_dir={VIEWS}/{tag}-out", f"--max_steps={steps}", "--enable_efficiency_metrics=true"]
    print("spawned", views_gpu.spawn([tracked(command, tag, track, in_yaml=True)], tag).object_id)


@app.local_entrypoint()
def train() -> None:
    print("spawned", train_run.spawn().object_id)


@app.local_entrypoint()
def compare(adapter: str = str(RUN / "checkpoint-20"), n_rows: int = 8, seed: int = 7) -> None:
    print("spawned", compare_run.spawn(adapter, n_rows, seed).object_id)

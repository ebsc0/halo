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
  writes `smoke/compare.json`."""

import json
import subprocess
import time
from pathlib import Path

import modal

CONFIG = "competition/train/varloop-smoke-lora.yaml"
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


def workspace_files(root: Path = Path("/workspace")) -> dict[str, str]:
    """Every file under `root` but git's and bytecode, by its relative path, with its SHA-256."""
    import hashlib

    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts}


def imported_halo() -> dict:
    import importlib.metadata as metadata

    import halo

    versions = {name: metadata.version(name) for name in ("transformers", "torch", "peft", "trl", "liger_kernel")}
    return {"halo_file": halo.__file__, "halo_dist": metadata.version("halo"), **versions}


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

    # varloop_passes_base.click, on the image the row shows
    shown = mapped["images"][0].convert("RGB")
    text = row["prompt"][0]["content"][1]["text"]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
    prompt += "<|message_model|><|content_text|>"
    enc = processor(images=[shown], text=[prompt], return_tensors="pt")
    eval_ids = enc["input_ids"][0].tolist()

    def runs(ids):  # the ids with each run of image tokens folded into one entry
        out = []
        for i in ids:
            if out and i == processor.image_token_id and out[-1][0] == i:
                out[-1][1] += 1
            else:
                out.append([i, 1])
        return [f"{tok.convert_ids_to_tokens(i)} x{n}" if n > 1 else f"{i}:{tok.convert_ids_to_tokens(i)}"
                for i, n in out]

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


@app.function(image=image, gpu="H200", cpu=16, memory=131072, volumes={str(SCRATCH): volume}, timeout=90 * 60)
def train_run() -> int:
    """`sft.py` on the smoke config, its output also in `smoke/job/train.log`, with `nvidia-smi` sampled every 5 s."""
    for sub in ("hf/datasets", "tmp"):
        (SCRATCH / sub).mkdir(parents=True, exist_ok=True)
    JOB.mkdir(parents=True, exist_ok=True)
    (JOB / "halo.json").write_text(json.dumps(imported_halo()))
    started = time.time()
    with open(JOB / "nvidia_smi.csv", "w") as smi, open(JOB / "train.log", "w") as log:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader", "-l", "5"], stdout=smi)
        process = subprocess.Popen(["python", "scripts/training/sft.py", CONFIG, "--report_to=none"], cwd="/workspace",
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        returncode = process.wait()
        sampler.terminate()
    (JOB / "exit.json").write_text(json.dumps({"returncode": returncode, "seconds": time.time() - started}))
    volume.commit()
    return returncode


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
        text = row["prompt"][0]["content"][1]["text"]
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
        prompt += "<|message_model|><|content_text|>"
        target = tok(row["prompt"][1]["content"] + "<|end_message|><|content_model_end_sampling|>",
                     add_special_tokens=False)["input_ids"]
        enc = processor(images=[shown], text=[prompt], return_tensors="pt")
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
def train() -> None:
    print("spawned", train_run.spawn().object_id)


@app.local_entrypoint()
def compare(adapter: str = str(RUN / "checkpoint-20"), n_rows: int = 8, seed: int = 7) -> None:
    print("spawned", compare_run.spawn(adapter, n_rows, seed).object_id)

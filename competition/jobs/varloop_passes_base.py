"""Base TML-d24-varloop-research on ScreenSpot-Pro at 1 to 5 passes through its looped layers, before any training:
clicks on the whole screenshot and on a half-size window that holds the target, both shown at one image-token
budget, plus the full-size screenshot at 3 passes. Answers are forced without written reasoning. Inference only, on
the Halo 1.3.0 image. `modal run --detach competition/jobs/varloop_passes_base.py --tag base`, then fetch
`ssp/varloop-<tag>.json` from the `halo-runs` volume."""

import json
import math
import random
import re
import time
from pathlib import Path

import modal

MODEL = "thinkingmachines/TML-d24-varloop-research"
SSP = "likaixin/ScreenSpot-Pro"
SCRATCH = "/mnt/halo"
STOP_ID = 200006  # <|content_model_end_sampling|>
PATCH, MAX_SIDE, BUDGET, MAX_UPSCALE = 40, 4096, 960, 4.0
PASSES = (1, 2, 3, 4, 5)
PROMPT = ("Task: {instruction}\n\nThe image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to "
          "click, as (x, y).")

app = modal.App("inkling-varloop-passes-base")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": f"{SCRATCH}/hf", "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets", "TMPDIR": f"{SCRATCH}/tmp",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def holds(window, box) -> bool:
    return window[0] <= box[0] and window[1] <= box[1] and window[2] >= box[2] and window[3] >= box[3]


def oracle_window(parent, box, rng):
    """One of `parent`'s nine overlapping half-size windows that holds `box`, drawn at random; None when none does.
    The same draw as `recursive_crop_ceiling.py`, so both scripts show the same windows."""
    w, h = (parent[2] - parent[0]) / 2, (parent[3] - parent[1]) / 2
    grid = [(parent[0] + c * w / 2, parent[1] + r * h / 2, parent[0] + c * w / 2 + w, parent[1] + r * h / 2 + h)
            for r in range(3) for c in range(3)]
    options = [window for window in grid if holds(window, box)]
    return rng.choice(options) if options else None


@app.function(image=image, gpu="H200", cpu=8, memory=98304, volumes={SCRATCH: volume}, timeout=75 * 60)
def run(tag: str, n_items: int, offset: int, seed: int, wall_cap_min: float) -> dict:
    import gc

    import torch
    import transformers
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    for sub in ("hf/datasets", "tmp", "ssp"):
        Path(SCRATCH, sub).mkdir(parents=True, exist_ok=True)
    started = time.time()
    out_path = Path(SCRATCH, "ssp", f"varloop-{tag}.json")
    log = {"tag": tag, "model": MODEL, "seed": seed, "transformers": transformers.__version__, "errors": []}
    processor = transformers.AutoProcessor.from_pretrained(MODEL)
    tok = processor.tokenizer
    t0 = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    ).eval()
    log["load_s"] = round(time.time() - t0, 1)
    text_model = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel")
    log["loop_num_passes_loaded"] = text_model.config.loop_num_passes
    log["layer_calls_by_passes"] = {}
    pad_id = tok.pad_token_id
    result = {"log": log, "rows": []}

    def save() -> None:
        out_path.write_text(json.dumps(result))
        volume.commit()

    def set_passes(passes: int) -> None:
        text_model.config.loop_num_passes = passes
        assert text_model.config.loop_num_passes == passes
        looped = text_model.config.loop_layer_index_end - text_model.config.loop_layer_index_start
        log["layer_calls_by_passes"][passes] = text_model.config.num_hidden_layers + (passes - 1) * looped

    def fit(img, scale: float):
        w = max(PATCH, round(img.width * scale / PATCH) * PATCH)
        h = max(PATCH, round(img.height * scale / PATCH) * PATCH)
        if (w, h) == img.size:
            return img, 1.0, 1.0
        return img.resize((w, h), Image.LANCZOS), w / img.width, h / img.height

    def click(img, window, scale_cap, instruction: str, passes: int, item_seed: int) -> dict:
        """The forced click on `window` of `img`, in the screenshot's pixels, at `passes` passes."""
        x0, y0 = round(window[0]), round(window[1])
        crop = img.crop((x0, y0, round(window[2]), round(window[3])))
        shown, fx, fy = fit(crop, scale_cap(crop))
        text = PROMPT.format(instruction=instruction, w=shown.width, h=shown.height)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
        prompt += "<|message_model|><|content_text|>"  # forces the answer, as the maker's no-CoT evaluations do
        enc = processor(images=[shown], text=[prompt], return_tensors="pt")
        tokens = int((enc["input_ids"][0] == processor.image_token_id).sum())
        enc = {k: v.to("cuda") for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(model.dtype)
        set_passes(passes)
        torch.manual_seed(item_seed)
        t1 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=24,
                                 eos_token_id=STOP_ID, pad_token_id=pad_id)
        seconds = time.time() - t1
        ids = gen[0, enc["input_ids"].shape[1]:].tolist()
        final = tok.decode(ids, skip_special_tokens=False).split("<|end_message|>")[0].strip()
        numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", final)][:2]
        point = (x0 + numbers[0] / fx, y0 + numbers[1] / fy) if len(numbers) == 2 else None
        del gen, enc
        return {"point": point, "final": final[:60], "image_tokens": tokens, "seconds": round(seconds, 2)}

    def to_budget(crop) -> float:
        return min(MAX_UPSCALE, math.sqrt(BUDGET * PATCH * PATCH / (crop.width * crop.height)))

    def to_full(crop) -> float:
        return min(1.0, MAX_SIDE / max(crop.size))

    items = []
    for name in sorted(f for f in list_repo_files(SSP, repo_type="dataset") if f.startswith("annotations/")):
        items += json.loads(Path(hf_hub_download(SSP, name, repo_type="dataset")).read_text())
    random.Random(seed).shuffle(items)
    for n in range(offset, offset + n_items):
        if (time.time() - started) / 60 > wall_cap_min:
            log["stopped_at"] = n
            break
        item = items[n]
        gc.collect()
        torch.cuda.empty_cache()
        try:
            img = Image.open(hf_hub_download(SSP, f"images/{item['img_filename']}", repo_type="dataset")).convert("RGB")
            box, item_seed = item["bbox"], seed * 1000 + n
            full = (0, 0, img.width, img.height)
            half = oracle_window(full, box, random.Random(item_seed))
            row = {"id": item["id"], "n": n, "ui_type": item.get("ui_type"), "size": img.size, "bbox": box,
                   "whole": {}, "half": {}}
            for passes in PASSES:
                for name, window in (("whole", full), ("half", half)):
                    if window is None:
                        continue
                    answer = click(img, window, to_budget, item["instruction"], passes, item_seed)
                    p = answer["point"]
                    answer["hit"] = p is not None and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
                    row[name][passes] = answer
            answer = click(img, full, to_full, item["instruction"], 3, item_seed)
            p = answer["point"]
            answer["hit"] = p is not None and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
            row["full_size_3"] = answer
            result["rows"].append(row)
        except Exception as error:  # noqa: BLE001
            log["errors"].append(f"{item['id']}: {error!r}"[:400])
        if len(result["rows"]) % 5 == 0:
            done = result["rows"]
            line = " ".join(f"{p}p:{sum(r['whole'][p]['hit'] for r in done)}/{sum(r['half'].get(p, {}).get('hit', False) for r in done)}"
                            for p in PASSES)
            print(f"{len(done)} items {(time.time() - started) / 60:.1f} min | whole/half hits {line}", flush=True)
            save()
    log["minutes"] = round((time.time() - started) / 60, 1)
    save()
    return result


@app.local_entrypoint()
def main(tag: str = "base", n_items: int = 80, offset: int = 12, seed: int = 7, wall_cap_min: float = 50.0,
         wait: bool = False) -> None:
    if wait:  # a short attached run, for a smoke test
        result = run.remote(tag, n_items, offset, seed, wall_cap_min)
        print(json.dumps(result["log"], indent=1))
        for row in result["rows"]:
            print(row["id"], {p: (row["whole"][p]["final"], row["whole"][p]["hit"], row["whole"][p]["seconds"])
                              for p in row["whole"]})
            print("   half", {p: (row["half"][p]["final"], row["half"][p]["hit"], row["half"][p]["seconds"])
                              for p in row["half"]}, "| full", row["full_size_3"])
    else:  # `spawn`: a call the local process waits on is cancelled when that process loses its connection
        print("spawned", run.spawn(tag, n_items, offset, seed, wall_cap_min).object_id)

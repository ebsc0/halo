"""Base measurements of Inkling-2-Mini before any training: ScreenSpot-Pro clicks in one pass at full size, in one
pass on a shrunk screenshot, and after one zoom on the first click, plus a BabyVision sample. Inference only, on the
Halo 1.3.0 image. From the root of the checkout: `modal run competition/jobs/screenspot_pro_base.py --tag base`."""

import json
import math
import random
import re
import time
from pathlib import Path

import modal

MODEL = "thinkingmachines/Inkling-2-Mini"
SSP = "likaixin/ScreenSpot-Pro"
BABY = "UnipatAI/BabyVision"
SCRATCH = "/mnt/halo"
STOP_ID = 200006  # <|content_model_end_sampling|>
PATCH = 40  # one image token covers PATCH x PATCH pixels
MAX_SIDE = 4096  # the model card's upper bound for an image side
SHRUNK_TOKENS = 960  # image-token budget of the shrunk arm, inside the 1,024-token local attention window
CROP_FRACTION = 1 / 3  # side of the zoom window, as a fraction of the screenshot's side
ZOOM = 2.0  # magnification of the zoom window

FORMATS = {
    "px": "The image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to click, as (x, y).",
    "k1000": ("Reply with only the point to click, as (x, y): x is the horizontal position from 0 (left edge) to 1000 "
              "(right edge) and y the vertical position from 0 (top edge) to 1000 (bottom edge)."),
    "frac": ("Reply with only the point to click, as (x, y): x is the horizontal position from 0.0 (left edge) to 1.0 "
             "(right edge) and y the vertical position from 0.0 (top edge) to 1.0 (bottom edge)."),
}
READINGS = ("px", "k1000", "frac")

app = modal.App("inkling-screenspot-pro-base")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "HF_HOME": f"{SCRATCH}/hf",
        "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
        "TMPDIR": f"{SCRATCH}/tmp",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def rate(flags) -> dict:
    flags = [f for f in flags if f is not None]
    k = sum(flags)
    return {"n": len(flags), "acc": round(100 * k / len(flags), 1) if flags else None, "ci95": wilson(k, len(flags))}


def to_point(numbers, reading: str, size):
    """The click in the pixels of the image the model saw (`size`), under one reading of its two numbers."""
    if len(numbers) < 2:
        return None
    x, y = numbers[0], numbers[1]
    if reading == "k1000":
        return x / 1000 * size[0], y / 1000 * size[1]
    if reading == "frac":
        return x * size[0], y * size[1]
    return x, y


def inside(point, box) -> bool:
    return point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


@app.function(image=image, gpu="H200", cpu=8, memory=98304, volumes={SCRATCH: volume}, timeout=110 * 60)
def run(tag: str, n_pilot: int, n_main: int, n_think: int, n_baby: int, n_baby_think: int, samples: int, seed: int,
        wall_cap_min: float) -> dict:
    import gc

    import torch
    import transformers
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    for sub in ("hf/datasets", "tmp", "ssp"):
        Path(SCRATCH, sub).mkdir(parents=True, exist_ok=True)
    started = time.time()
    log = {"tag": tag, "seed": seed, "transformers": transformers.__version__, "errors": []}
    out_path = Path(SCRATCH, "ssp", f"results-{tag}.json")

    def minutes() -> float:
        return (time.time() - started) / 60

    def save(result: dict) -> None:
        out_path.write_text(json.dumps(result))
        volume.commit()

    processor = transformers.AutoProcessor.from_pretrained(MODEL)
    tok = processor.tokenizer
    tok.padding_side = "left"
    t0 = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    ).eval()
    log["load_s"] = round(time.time() - t0, 1)
    text_model = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel")
    log["loop_num_passes_loaded"] = text_model.config.loop_num_passes
    assert text_model.config.loop_num_passes == 3, text_model.config.loop_num_passes
    pad_id = tok.pad_token_id

    def generate(img, user_text: str, effort: str, max_new_tokens: int, copies: int, item_seed: int):
        """`copies` sampled answers to one image and one user text, one call each: transformers' eager attention
        for this model builds index tensors of the squared length per head, so a batch of 4K screenshots does not
        fit one H200. Each answer holds its final text, its mean token log-prob and its raw text."""
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
        # At effort "none" the model still opens a thinking block, so the answer is forced the way the maker's
        # no-CoT evaluations do it: the reply is prefilled up to the start of its text.
        forced = effort == "none"
        prompt = processor.apply_chat_template(messages, tokenize=False, reasoning_effort=effort) + "<|message_model|>"
        prompt += "<|content_text|>" if forced else ""
        enc = processor(images=[img], text=[prompt], return_tensors="pt")
        n_image_tokens = int((enc["input_ids"][0] == processor.image_token_id).sum())
        enc = {k: v.to("cuda") for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(model.dtype)
        answers, seconds = [], 0.0
        for copy in range(copies):
            torch.manual_seed(item_seed * 31 + copy)
            t1 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=max_new_tokens,
                                     eos_token_id=STOP_ID, pad_token_id=pad_id, output_scores=True,
                                     return_dict_in_generate=True)
            seconds += time.time() - t1
            ids = gen.sequences[0, enc["input_ids"].shape[1]:].tolist()
            length = ids.index(STOP_ID) + 1 if STOP_ID in ids else len([t for t in ids if t != pad_id])
            # The head scores the unpadded vocabulary, which `compute_transition_scores` does not expect.
            steps = torch.stack([s[0] for s in gen.scores[:length]]).float().log_softmax(-1) if length else None
            chosen = torch.tensor(ids[:length], device=steps.device).clamp(max=steps.shape[-1] - 1) if length else None
            logprob = float(steps.gather(1, chosen[:, None]).mean()) if length else None
            raw = tok.decode(ids[:length], skip_special_tokens=False)
            parts = raw.split("<|content_text|>")
            if forced:
                final = raw.split("<|end_message|>")[0]
            elif len(parts) > 1:
                final = parts[-1].split("<|end_message|>")[0]
            else:  # the thinking block ran into the token cap: no answer
                final = ""
            answers.append({"final": final.strip(), "logprob": logprob, "raw": raw, "new_tokens": length,
                            "finished": STOP_ID in ids})
            del gen, steps, chosen
        del enc
        return answers, n_image_tokens, seconds

    def free() -> None:
        gc.collect()
        torch.cuda.empty_cache()

    def generate_safe(img, user_text, effort, max_new_tokens, copies, item_seed):
        return generate(img, user_text, effort, max_new_tokens, copies, item_seed)

    def fit(img, scale: float):
        """`img` resized by `scale` to whole patches, with the factors that map its pixels back."""
        w = max(PATCH, round(img.width * scale / PATCH) * PATCH)
        h = max(PATCH, round(img.height * scale / PATCH) * PATCH)
        if (w, h) == img.size:
            return img, 1.0, 1.0
        return img.resize((w, h), Image.LANCZOS), w / img.width, h / img.height

    def click(img, instruction: str, fmt: str, effort: str, max_new_tokens: int, copies: int, item_seed: int):
        user_text = f"Task: {instruction}\n\n" + FORMATS[fmt].format(w=img.width, h=img.height)
        answers, n_image_tokens, seconds = generate_safe(img, user_text, effort, max_new_tokens, copies, item_seed)
        for a in answers:
            a["numbers"] = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", a["final"])][:4]
        return answers, n_image_tokens, seconds

    # ScreenSpot-Pro items.
    items = []
    for name in sorted(f for f in list_repo_files(SSP, repo_type="dataset") if f.startswith("annotations/")):
        items += json.loads(Path(hf_hub_download(SSP, name, repo_type="dataset")).read_text())
    log["ssp_total"] = len(items)
    random.Random(seed).shuffle(items)
    pilot_items, main_items = items[:n_pilot], items[n_pilot:n_pilot + n_main]

    def load(item):
        img = Image.open(hf_hub_download(SSP, f"images/{item['img_filename']}", repo_type="dataset")).convert("RGB")
        native, sx, sy = fit(img, min(1.0, MAX_SIDE / max(img.size)))
        return img, native, sx, sy

    # Pilot: which wording, and which reading of the two numbers, this model answers in.
    pilot = []
    for n, item in enumerate(pilot_items):
        free()
        try:
            img, native, sx, sy = load(item)
            row = {"id": item["id"], "size": img.size}
            for fmt in FORMATS:
                answers, _, _ = click(native, item["instruction"], fmt, "none", 24, 1, seed * 1000 + n)
                a = answers[0]
                hits = {}
                for reading in READINGS:
                    p = to_point(a["numbers"], reading, native.size)
                    hits[reading] = inside((p[0] / sx, p[1] / sy) if p else None, item["bbox"])
                row[fmt] = {"final": a["final"], "raw": a["raw"] if n < 3 else None, "hits": hits}
            pilot.append(row)
            print(f"pilot {n + 1}/{len(pilot_items)} {minutes():.1f} min", flush=True)
        except Exception as error:  # noqa: BLE001
            log["errors"].append(f"pilot {item['id']}: {error!r}"[:400])
    table = {f"{fmt}/{reading}": sum(r[fmt]["hits"][reading] for r in pilot) for fmt in FORMATS for reading in READINGS}
    best = max(table, key=table.get)
    fmt, reading = best.split("/")
    log["pilot_hits"] = table
    log["pilot_n"] = len(pilot)
    log["chosen"] = {"format": fmt, "reading": reading}
    print("pilot hits", table, "chosen", best, flush=True)
    result = {"log": log, "pilot": pilot, "main": [], "think": [], "baby": [], "baby_think": []}
    save(result)

    def zoom_view(img, centre, box):
        """The window around `centre`, magnified, with its factors, its origin and whether it holds the target."""
        cw, ch = img.width * CROP_FRACTION, img.height * CROP_FRACTION
        x0 = round(min(max(centre[0] - cw / 2, 0), img.width - cw))
        y0 = round(min(max(centre[1] - ch / 2, 0), img.height - ch))
        crop = img.crop((x0, y0, round(x0 + cw), round(y0 + ch)))
        zoomed, zx, zy = fit(crop, min(ZOOM, MAX_SIDE / max(crop.size)))
        holds = box[0] >= x0 and box[1] >= y0 and box[2] <= x0 + cw and box[3] <= y0 + ch
        return zoomed, zx, zy, x0, y0, bool(holds)

    def point_of(answer, seen_size, sx, sy):
        p = to_point(answer["numbers"], reading, seen_size)
        return (p[0] / sx, p[1] / sy) if p else None

    # Main arms, item by item, so that a wall-clock cap leaves every arm with the same items.
    budget_main = wall_cap_min * 0.50
    for n, item in enumerate(main_items):
        if minutes() > budget_main:
            log["main_stopped_at"] = n
            break
        free()
        try:
            img, native, sx, sy = load(item)
            box = item["bbox"]
            row = {"id": item["id"], "ui_type": item.get("ui_type"), "group": item.get("group"),
                   "application": item.get("application"), "size": img.size, "bbox": box,
                   "instruction": item["instruction"]}
            answers, tokens, seconds = click(native, item["instruction"], fmt, "none", 24, samples, seed * 1000 + n)
            points = [point_of(a, native.size, sx, sy) for a in answers]
            row["full"] = {"points": points, "hits": [inside(p, box) for p in points],
                           "logprobs": [a["logprob"] for a in answers], "finals": [a["final"] for a in answers],
                           "image_tokens": tokens, "seconds": round(seconds, 2), "copies": len(answers)}

            small, ssx, ssy = fit(img, min(1.0, math.sqrt(SHRUNK_TOKENS * PATCH * PATCH / (img.width * img.height))))
            answers, tokens, seconds = click(small, item["instruction"], fmt, "none", 24, 1, seed * 1000 + n)
            p = point_of(answers[0], small.size, ssx, ssy)
            row["shrunk"] = {"point": p, "hit": inside(p, box), "final": answers[0]["final"], "image_tokens": tokens,
                             "seconds": round(seconds, 2), "seen_size": small.size,
                             "logprob": answers[0]["logprob"]}

            first = points[0]
            if first is not None:
                zoomed, zx, zy, x0, y0, target_in_crop = zoom_view(img, first, box)
                answers, tokens, seconds = click(zoomed, item["instruction"], fmt, "none", 24, 1, seed * 1000 + n)
                q = point_of(answers[0], zoomed.size, zx, zy)
                p = (x0 + q[0], y0 + q[1]) if q else None
                row["zoom"] = {"point": p, "hit": inside(p, box), "final": answers[0]["final"], "image_tokens": tokens,
                               "seconds": round(seconds, 2), "seen_size": zoomed.size,
                               "target_in_crop": target_in_crop, "logprob": answers[0]["logprob"]}
            else:
                row["zoom"] = {"point": None, "hit": False, "target_in_crop": False, "image_tokens": 0, "seconds": 0.0}
            result["main"].append(row)
            if (n + 1) % 10 == 0:
                done = result["main"]
                print(f"main {n + 1}/{len(main_items)} {minutes():.1f} min | full "
                      f"{rate([r['full']['hits'][0] for r in done])['acc']} shrunk "
                      f"{rate([r['shrunk']['hit'] for r in done])['acc']} zoom "
                      f"{rate([r['zoom']['hit'] for r in done])['acc']}", flush=True)
                save(result)
        except Exception as error:  # noqa: BLE001
            log["errors"].append(f"main {item['id']}: {error!r}"[:400])
    save(result)

    # With written reasoning, on the first items of the main set.
    budget_think = budget_main + wall_cap_min * 0.30
    for n, item in enumerate(main_items[:n_think]):
        if minutes() > budget_think:
            break
        free()
        try:
            img, native, sx, sy = load(item)
            box = item["bbox"]
            answers, tokens, seconds = click(native, item["instruction"], fmt, "low", 512, 1, seed * 1000 + n)
            first = point_of(answers[0], native.size, sx, sy)
            row = {"id": item["id"], "hit": inside(first, box), "final": answers[0]["final"],
                   "new_tokens": answers[0]["new_tokens"], "finished": answers[0]["finished"],
                   "seconds": round(seconds, 2), "raw": answers[0]["raw"] if n < 2 else None, "zoom_hit": False,
                   "zoom_new_tokens": 0, "zoom_seconds": 0.0}
            if first is not None:
                zoomed, zx, zy, x0, y0, _ = zoom_view(img, first, box)
                answers, _, seconds = click(zoomed, item["instruction"], fmt, "low", 512, 1, seed * 1000 + n)
                q = point_of(answers[0], zoomed.size, zx, zy)
                row.update({"zoom_hit": inside((x0 + q[0], y0 + q[1]) if q else None, box),
                            "zoom_new_tokens": answers[0]["new_tokens"], "zoom_seconds": round(seconds, 2),
                            "zoom_final": answers[0]["final"]})
            result["think"].append(row)
            print(f"think {n + 1} {minutes():.1f} min", flush=True)
        except Exception as error:  # noqa: BLE001
            log["errors"].append(f"think {item['id']}: {error!r}"[:400])
    save(result)

    # BabyVision sample: strict string match, which is harsher than the benchmark's own grading of blanks.
    baby = list(load_dataset(BABY, split="train"))
    log["baby_total"] = len(baby)
    log["baby_choice_values"] = sorted({r["choiceAns"] for r in baby if r["choiceAns"] is not None})
    random.Random(seed).shuffle(baby)

    def ask_baby(row, effort: str, max_new_tokens: int, n: int):
        img, _, _ = fit(row["image"].convert("RGB"), min(1.0, MAX_SIDE / max(row["image"].size)))
        if row["ansType"] == "choice":
            letters = "ABCDEFGH"[:len(row["options"])]
            options = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(row["options"]))
            text = f"{row['question']}\n\n{options}\n\nReply with only the letter of the correct option."
        else:
            text = f"{row['question']}\n\nReply with only the final answer."
        answers, tokens, seconds = generate_safe(img, text, effort, max_new_tokens, 1, seed * 1000 + n)
        return {"taskId": row["taskId"], "type": row["type"], "subtype": row["subtype"], "ansType": row["ansType"],
                "choiceAns": row["choiceAns"], "blankAns": row["blankAns"], "n_options": len(row["options"] or []),
                "final": answers[0]["final"], "image_tokens": tokens, "seconds": round(seconds, 2),
                "size": row["image"].size, "new_tokens": answers[0]["new_tokens"]}

    budget_baby = budget_think + wall_cap_min * 0.07
    for n, row in enumerate(baby[:n_baby]):
        if minutes() > budget_baby:
            break
        free()
        try:
            result["baby"].append(ask_baby(row, "none", 24, n))
        except Exception as error:  # noqa: BLE001
            log["errors"].append(f"baby {row['taskId']}: {error!r}"[:400])
    save(result)
    for n, row in enumerate(baby[:n_baby_think]):
        if minutes() > wall_cap_min:
            break
        free()
        try:
            result["baby_think"].append(ask_baby(row, "low", 512, n))
        except Exception as error:  # noqa: BLE001
            log["errors"].append(f"baby_think {row['taskId']}: {error!r}"[:400])
    log["minutes"] = round(minutes(), 1)
    save(result)
    return result


def baby_hit(row: dict) -> bool:
    """Strict match: the option letter (`choiceAns` counts from 0) or the blank's answer without spaces."""
    final = row["final"].strip()
    if row["ansType"] == "choice":
        letter = re.search(r"[A-H]", final.upper())
        return bool(letter) and letter.group(0) == "ABCDEFGH"[row["choiceAns"]]

    def norm(text) -> str:
        return re.sub(r"[\s.$]", "", str(text).lower())

    return norm(final) == norm(row["blankAns"])


def summarise(result: dict) -> dict:
    main = result["main"]
    full = [r["full"]["hits"][0] for r in main]
    zoom = [r["zoom"]["hit"] for r in main]
    summary = {
        "chosen": result["log"].get("chosen"), "pilot_hits": result["log"].get("pilot_hits"),
        "full_first_sample": rate(full),
        "full_any_of_samples": rate([any(r["full"]["hits"]) for r in main]),
        "shrunk": rate([r["shrunk"]["hit"] for r in main]),
        "always_zoom": rate(zoom),
        "hindsight_best_of_full_and_zoom": rate([a or b for a, b in zip(full, zoom, strict=True)]),
        "target_in_crop": rate([r["zoom"]["target_in_crop"] for r in main]),
        "zoom_fixed_a_miss": sum(1 for a, b in zip(full, zoom, strict=True) if b and not a),
        "zoom_broke_a_hit": sum(1 for a, b in zip(full, zoom, strict=True) if a and not b),
        "with_reasoning_full": rate([r["hit"] for r in result["think"]]),
        "with_reasoning_zoom": rate([r["zoom_hit"] for r in result["think"]]),
        "no_reasoning_full_same_items": rate(full[:len(result["think"])]),
        "no_reasoning_zoom_same_items": rate(zoom[:len(result["think"])]),
        "reasoning_unfinished": sum(1 for r in result["think"] if not r["finished"]),
        "reasoning_mean_new_tokens": round(sum(r["new_tokens"] for r in result["think"]) / max(len(result["think"]), 1)),
        "babyvision_no_reasoning": rate([baby_hit(r) for r in result["baby"]]),
        "babyvision_with_reasoning": rate([baby_hit(r) for r in result["baby_think"]]),
        "babyvision_no_reasoning_same_items": rate([baby_hit(r) for r in result["baby"][:len(result["baby_think"])]]),
        "by_ui_type": {t: {"full": rate([r["full"]["hits"][0] for r in main if r["ui_type"] == t]),
                           "zoom": rate([r["zoom"]["hit"] for r in main if r["ui_type"] == t])}
                       for t in sorted({r["ui_type"] for r in main if r["ui_type"]})},
        "mean_image_tokens": {arm: round(sum(r[arm]["image_tokens"] for r in main) / max(len(main), 1))
                              for arm in ("full", "shrunk", "zoom")},
        "mean_seconds": {arm: round(sum(r[arm]["seconds"] for r in main) / max(len(main), 1), 2)
                         for arm in ("full", "shrunk", "zoom")},
        "errors": len(result["log"].get("errors", [])), "minutes": result["log"].get("minutes"),
        "load_s": result["log"].get("load_s"),
    }
    # Zoom only when unsure: accuracy against the share of items zoomed, for two signals of doubt.
    def disagreement(r):
        """Distance between the full-size click and the shrunk-screenshot click, as a share of the diagonal."""
        a, b = r["full"]["points"][0], r["shrunk"]["point"]
        return math.dist(a, b) / math.hypot(*r["size"]) if a and b else float("inf")

    def doubt(r):
        return -r["full"]["logprobs"][0] if r["full"]["logprobs"][0] is not None else float("inf")

    for name, signal in (("gate_by_full_vs_shrunk_distance", disagreement), ("gate_by_token_logprob", doubt)):
        ranked = sorted(range(len(main)), key=lambda i: -signal(main[i]))
        summary[name] = {}
        for share in (0.25, 0.5, 0.75):
            zoomed = set(ranked[:round(share * len(main))])
            summary[name][f"zoom_{int(share * 100)}pct"] = rate(
                [zoom[i] if i in zoomed else full[i] for i in range(len(main))])["acc"]
    return summary


@app.local_entrypoint()
def main(tag: str = "base", n_pilot: int = 12, n_main: int = 150, n_think: int = 12, n_baby: int = 80,
         n_baby_think: int = 8, samples: int = 1, seed: int = 7, wall_cap_min: float = 85.0,
         out: str = "/tmp/ssp") -> None:
    result = run.remote(tag, n_pilot, n_main, n_think, n_baby, n_baby_think, samples, seed, wall_cap_min)
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, f"results-{tag}.json").write_text(json.dumps(result))
    print(json.dumps(summarise(result), indent=1))
    print("errors:", result["log"].get("errors", [])[:5])

"""Before any training: does the base variable-loop model use a new view between passes? On games of our own
development split (never the benchmark), with the teacher's views from the true box, it clicks after one pass per
view of the teacher's path, with and without one more look at the last view, and that is compared with the same
number of passes on the last view alone and with three passes on the whole canvas. The messages of the pass before
a new view go to all positions, to the text positions only, or to none (`competition/zoom/views.py`). A diagnostic,
not a result. `modal run --detach competition/jobs/views_probe.py --tag v0`, then fetch `probe/views-<tag>-*.json`
from the `halo-runs` volume."""

import json
import random
import re
import time
from pathlib import Path

import modal

MODEL = "thinkingmachines/TML-d24-varloop-research"
SCRATCH = "/mnt/halo"
STOP_ID = 200006  # <|content_model_end_sampling|>
PROMPT = ("Task: {instruction}\n\nThe image is {w}x{h} pixels. Reply with only the pixel coordinates of the point to "
          "click, as (x, y).")
HERE = Path(__file__).resolve().parent

app = modal.App("inkling-views-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": f"{SCRATCH}/hf", "TMPDIR": f"{SCRATCH}/tmp", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
if modal.is_local():
    image = image.add_local_file(str(HERE.parent / "zoom" / "views.py"), "/root/views.py")
    image = image.add_local_file(str(HERE.parent / "zoom" / "game.py"), "/root/game.py")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", cpu=8, memory=98304, volumes={SCRATCH: volume}, timeout=110 * 60)
def run(tag: str, n_items: int, shard: int, shards: int, seed: int, trainset: str) -> str:
    import sys

    import torch
    import transformers
    from PIL import Image

    sys.path.insert(0, "/root")
    import game
    import views

    Path(SCRATCH, "probe").mkdir(parents=True, exist_ok=True)
    Path(SCRATCH, "tmp").mkdir(parents=True, exist_ok=True)
    out_path = Path(SCRATCH, "probe", f"views-{tag}-{shard}.json")
    root = Path(SCRATCH, trainset)
    games = [json.loads(line) for line in (root / "episodes_dev.jsonl").read_text().splitlines()]
    games = [g for g in games if g["start"] == "whole" and len({tuple(p["path"]) for p in g["passes"]}) > 1]
    random.Random(seed).shuffle(games)
    games = games[:n_items][shard::shards]

    processor = transformers.AutoProcessor.from_pretrained(MODEL)
    tok = processor.tokenizer
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
    ).eval()
    views.install()
    result = {"log": {"tag": tag, "model": MODEL, "seed": seed, "trainset": trainset, "games": len(games),
                      "transformers": transformers.__version__}, "rows": []}

    def click(pictures: list, instruction: str, item_seed: int) -> dict:
        """The sampled click after one pass per picture, in the pixels of the last picture."""
        text = PROMPT.format(instruction=instruction, w=pictures[-1].width, h=pictures[-1].height)
        messages = [{"role": "user", "content": [{"type": "image"}] * len(pictures) + [{"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
        prompt += "<|message_model|><|content_text|>"  # forces the answer, as the maker's no-CoT evaluations do
        enc = processor(images=pictures, text=[prompt], return_tensors="pt").to("cuda")
        ids = enc["input_ids"]
        generator = torch.Generator(device="cuda").manual_seed(item_seed)
        with torch.no_grad():
            features = model.model.get_image_features(enc["pixel_values"].to(model.dtype), enc["image_grid_thw"],
                                                      return_dict=True)
            new = []
            for _ in range(24):
                logits = model(input_ids=ids, mm_encoder_outputs={"image": features}, use_cache=False).logits[0, -1]
                token = torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=generator)
                if token.item() == STOP_ID:
                    break
                new.append(token.item())
                ids = torch.cat([ids, token.view(1, 1)], dim=1)
        final = tok.decode(new, skip_special_tokens=False).split("<|end_message|>")[0].strip()
        numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", final)][:2]
        return {"point": numbers if len(numbers) == 2 else None, "final": final[:60]}

    started = time.time()
    for n, episode in enumerate(games):
        size, box = episode["canvas"]["size"], episode["target"]["box"]
        path, seen = [], set()
        for step in episode["passes"]:  # the teacher's distinct views, in order
            if tuple(step["path"]) not in seen:
                seen.add(tuple(step["path"]))
                path.append((step["path"], Image.open(root / step["image"]).convert("RGB")))
        whole, last, last_path = path[0][1], path[-1][1], path[-1][0]
        along = [picture for _, picture in path]
        plays = {"whole x3": ("all", [whole] * 3, ()), "last x1": ("all", [last], last_path),
                 "last x2": ("all", [last] * 2, last_path), "last x3": ("all", [last] * 3, last_path)}
        for mode in ("all", "text") + (("none",) if n < 6 else ()):  # "none" equals last x1 and last x2: a check
            plays[f"path, {mode}"] = (mode, along, last_path)
            plays[f"path + again, {mode}"] = (mode, [*along, last], last_path)
        row = {"id": episode["id"], "icon_like": episode["target"]["icon_like"], "depth": len(last_path), "plays": {}}
        for name, (mode, pictures, view_path) in plays.items():
            views.MESSAGES = mode
            answer = click(pictures, episode["instruction"], seed * 100000 + n)
            point = answer["point"] and game.to_screen(size, view_path, answer["point"])
            answer["hit"] = bool(point) and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]
            row["plays"][name] = answer
        views.MESSAGES = "all"
        result["rows"].append(row)
        if n % 5 == 4 or n == len(games) - 1:
            result["log"]["minutes"] = round((time.time() - started) / 60, 1)
            out_path.write_text(json.dumps(result))
            volume.commit()
    return f"{len(result['rows'])} games in {result['log'].get('minutes')} min"


@app.local_entrypoint()
def main(tag: str = "v0", n_items: int = 150, shards: int = 2, seed: int = 7, trainset: str = "trainset/v0") -> None:
    # `spawn`: a call the local process waits on is cancelled when that process loses its connection.
    for shard in range(shards):
        print("spawned", run.spawn(tag, n_items, shard, shards, seed, trainset).object_id)

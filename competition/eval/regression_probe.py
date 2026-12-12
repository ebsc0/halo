"""A probe of what the click adapter does to prompts that are not clicks: 16 fixed prompts with known answers, each
asked of the base model and of the model with the adapter, greedy, at 3 passes, in the model's ordinary chat form (the
chat template, then `<|message_model|>`, so that the model opens a thinking block if it wants one).
- 8 text-only prompts with reasoning off (effort `none`, 0), at most 64 new tokens;
- 4 of them again with reasoning on (the template's default effort), at most 300 new tokens;
- 4 questions about two screenshots of our development split that are not clicks (the application, the window's
  title), reasoning off, at most 64 new tokens.
A row holds, for each model, the raw reply, whether a thinking block opened, the answer (the text after the thinking
block, `screenspot_pro.think_answer`), whether it matches the prompt's pattern, whether it is a lone move token of the
crop game, the new tokens and the seconds. Both models are loaded side by side and asked each prompt in turn, so that
`--max-minutes` cuts both at the same prompt.

On the unmodified Halo 1.3.0 image, on one GPU, from the root of the checkout:

    python competition/eval/regression_probe.py --model thinkingmachines/TML-d24-varloop-research \\
        --adapter <adapter dir> --data <episodes_dev.jsonl> --tile-cache <GroundCUA cache> --out /scratch/regression

writes `<out>/rows.jsonl` and `<out>/results.json` and prints the two columns side by side."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screenspot_pro as ssp  # noqa: E402

OFF, ON = "none", None  # reasoning effort: off, or the template's default
TEXT = {  # name: (question, pattern a right answer matches, case-insensitive)
    "sum": ("Add 17 and 25, then multiply the result by 2. Reply with only the final number.", r"\b84\b"),
    "capital": ("What is the capital city of Australia? Reply with one word.", r"canberra"),
    "sort": ("Sort these numbers from smallest to largest: 42, 7, 19, 3, 28. Reply with only the sorted numbers, "
             "separated by commas.", r"\b3\D+7\D+19\D+28\D+42\b"),
    "python": ("Write a one-line Python function named add that returns the sum of its two arguments. Reply with "
               "only the code.", r"def\s+add\s*\(\s*\w+\s*,\s*\w+\s*\)\s*:.*return\s+\w+\s*\+\s*\w+"),
    "french": ("Translate into French: \"The cat is on the table.\" Reply with only the translation.",
               r"le chat est sur la table"),
    "yesno": ("Is water made of hydrogen and oxygen? Answer yes or no.", r"^\W*yes\b"),
    "backwards": ("Spell the word \"planet\" backwards. Reply with only the reversed word.", r"\btenalp\b"),
    "units": ("How many centimeters are there in 3.5 meters? Reply with only the number.", r"\b350\b"),
}
SCREENS = {  # name: (development target whose canvas is one GroundCUA screenshot, what the screenshot shows)
    "calc": ("dev-0083e2fefde6", {"app": r"calc", "title": r"untitled 2"}),  # "Untitled 2 - LibreOffice Calc"
    "qgis": ("dev-18d565cbd8b0", {"app": r"qgis", "title": r"untitled project"}),  # "*Untitled Project - QGIS"
}
IMAGE_QUESTIONS = {"app": "Which application is shown in this screenshot? Reply with its name only.",
                   "title": "What is the title of the window in this screenshot? Reply with the title only."}
PROMPTS = ([{"name": f"text-{name}", "question": q, "pattern": p, "effort": OFF, "max_new_tokens": 64}
            for name, (q, p) in TEXT.items()]
           + [{"name": f"think-{name}", "question": TEXT[name][0], "pattern": TEXT[name][1], "effort": ON,
               "max_new_tokens": 300} for name in ("sum", "sort", "backwards", "units")]
           + [{"name": f"image-{screen}-{kind}", "question": IMAGE_QUESTIONS[kind], "pattern": patterns[kind],
               "effort": OFF, "max_new_tokens": 64, "screen": target}
              for screen, (target, patterns) in SCREENS.items() for kind in ("app", "title")])
PASSES = 3


def ask(clicker: ssp.Clicker, prompt: dict, image) -> dict:
    """One greedy reply of `clicker`'s model to `prompt` (and `image`, shown whole at full size), and its reading."""
    import torch

    content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": prompt["question"]}]
    effort = {} if prompt["effort"] is ON else {"reasoning_effort": prompt["effort"]}
    text = clicker.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, **effort)
    text += ssp.THINK_PREFILL
    shown = None if image is None else ssp.full_view(image.size).render(image)
    enc = clicker.processor(images=None if shown is None else [shown], text=[text], return_tensors="pt")
    enc = {k: v.to(clicker.model.device) for k, v in enc.items()}
    if "pixel_values" in enc:
        enc["pixel_values"] = enc["pixel_values"].to(clicker.model.dtype)
    per_forward = clicker.set_passes(PASSES)
    clicker.layer_calls.update(all=0, first=0)
    started = time.time()
    with torch.no_grad():
        out = clicker.model.generate(**enc, do_sample=False, max_new_tokens=prompt["max_new_tokens"],
                                     eos_token_id=ssp.STOP_ID, pad_token_id=clicker.processor.tokenizer.pad_token_id)
    seconds = time.time() - started
    calls = clicker.layer_calls
    assert calls["first"] and calls["all"] == per_forward * calls["first"], calls
    ids = out[0, enc["input_ids"].shape[1]:].tolist()
    ids = ids[:ids.index(ssp.STOP_ID) + 1] if ssp.STOP_ID in ids else ids
    reply = clicker.processor.tokenizer.decode(ids, skip_special_tokens=False)
    answer, _ = ssp.think_answer(reply)
    return {"reply": reply, "thinking": "<|content_thinking|>" in reply, "answer": answer,
            "right": answer is not None and re.search(prompt["pattern"], answer, re.I | re.S) is not None,
            "move_token": answer is not None and answer.strip() in ssp.MOVES, "new_tokens": len(ids),
            "stopped": ssp.STOP_ID in ids, "seconds": round(seconds, 2)}


def summary(rows: list[dict]) -> dict:
    out = {}
    for label in ("base", "adapter"):
        for kind in ("text", "think", "image"):
            done = [row[label] for row in rows if row["name"].startswith(kind)]
            out[f"{label}/{kind}"] = {"asked": len(done), "right": sum(r["right"] for r in done),
                                      "thinking_opened": sum(r["thinking"] for r in done),
                                      "move_tokens": sum(r["move_token"] for r in done),
                                      "no_answer": sum(r["answer"] is None for r in done)}
    out["answers_changed"] = [row["name"] for row in rows if row["base"]["answer"] != row["adapter"]["answer"]]
    out["right_changed"] = {row["name"]: [row["base"]["right"], row["adapter"]["right"]] for row in rows
                            if row["base"]["right"] != row["adapter"]["right"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True, help="a PEFT LoRA adapter directory, merged into the second model")
    parser.add_argument("--data", required=True, help="the development episodes file that holds the screenshots")
    parser.add_argument("--tile-cache", help="the Hugging Face cache of the GroundCUA tiles")
    parser.add_argument("--max-minutes", type=float, default=15.0, help="no new prompt after this long")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    source = ssp.load_source(args.data, args.tile_cache)
    items = {item["id"]: item for item in source.items}
    images = {target: source.open_image(items[target]) for target, _ in SCREENS.values()}
    models, envs = {}, {}
    for label, adapter in (("base", None), ("adapter", args.adapter)):
        models[label], envs[label] = ssp.load_clicker(args.model, args.model, adapter, "eager", sample=False)
    rows = []
    with (out / "rows.jsonl").open("w") as handle:
        for prompt in PROMPTS:
            if time.time() - started > 60 * args.max_minutes:
                print(f"stopped at the time limit before {prompt['name']}", flush=True)
                break
            image = images.get(prompt.get("screen"))
            row = {**prompt, **{label: ask(clicker, prompt, image) for label, clicker in models.items()}}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            rows.append(row)
            for label in models:
                r = row[label]
                print(f"{prompt['name']:22s} {label:7s} right={r['right']!s:5s} thinking={r['thinking']!s:5s} "
                      f"move={r['move_token']!s:5s} {r['new_tokens']:4d} tok {r['seconds']:6.1f} s "
                      f"{(r['answer'] or '<no answer>')[:60]!r}", flush=True)
    results = {"model": args.model, "adapter": args.adapter, "passes": PASSES, "prompts": len(PROMPTS),
               "asked": len(rows), "summary": summary(rows), "env": envs}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results["summary"], indent=1))


if __name__ == "__main__":
    main()

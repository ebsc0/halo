"""Free checks around Muse Ember 1.1 as the instruction writer, measured against the judge's grades of the rewrite
pilot: (A) Ember verifies a phrase against the outlined element, with and without the label; (B) Ember picks the
element a phrase means among numbered neighbours; (C) Ember writes a second phrase without seeing the label, and a
text-only call says whether two phrases ask for the same thing; (D) Ember writes at higher reasoning effort.
Needs META_API_KEY. `python competition/data/ember_checks.py --work ~/halo-competition-work`"""

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import rewrite_pilot as rp  # noqa: E402

VERIFY = """The image shows part of the application "{app}". One element is outlined in red.{label_line}

Instruction: "{phrase}"

Is this a correct instruction for the outlined element? It is correct only if a user who gave it would want exactly \
this element clicked, and clicking this element would do what the instruction says in this application. If another \
element on the screen fits the instruction better, or the element does something else, it is not correct.

Reply with one word: yes or no."""

WRITE_BLIND = """The image shows part of the application "{app}". One element is outlined in red.

Write the instruction a user would give an assistant so that it clicks this element. Rules:
- a short action phrase of 2 to 7 words that starts with a verb, in lowercase;
- say what the element does or what the user wants done, in this application's terms;
- do not say where it is on the screen, what it looks like, or the words "button", "icon" or "click".

Reply with the instruction only."""

SAME = """Two instructions were written for the same element of the application "{app}".

1: "{a}"
2: "{b}"

Do they ask for the same action on the same element? Small differences of wording do not matter; a different action, \
a different object or a different element does. Reply with one word: yes or no."""


def ember(prompt, image=None, effort="low", max_tokens=2500, temperature=0.0):
    content = prompt
    if image is not None:
        import base64
        import io
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}},
                   {"type": "text", "text": prompt}]
    body = {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature, "reasoning_effort": effort}
    reply = rp.http_json(rp.META, {"Authorization": f"Bearer {os.environ['META_API_KEY']}",
                                    "Content-Type": "application/json"}, body)
    return (reply["choices"][0]["message"].get("content") or "").strip()


def yes(text: str):
    word = re.sub(r"[^a-z]", "", text.lower()[:12])
    return True if word.startswith("yes") else False if word.startswith("no") else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default=os.path.expanduser("~/halo-competition-work"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    work = Path(args.work)
    out = work / "pilot-ember-checks"
    out.mkdir(exist_ok=True)
    items = json.loads((work / "pilot-rewrite" / "items.json").read_text())
    by_n = {i["n"]: i for i in items}
    phrases, grades = {}, {}
    for folder in ("pilot-rewrite", "pilot-rewrite-2"):
        for line in (work / folder / "phrases.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("phrase"):
                phrases[row["key"]] = row["phrase"]
        for line in (work / folder / "judge.jsonl").read_text().splitlines():
            row = json.loads(line)
            for writer, grade in row["grades"].items():
                grades[f"{row['key']}|{writer}"] = grade
    keep_writers = ("ember11", "gptluna", "glm53flash", "minimax31flash", "kimi31pro", "gptsol")
    graded = [k for k in phrases if grades.get(k) and k.split("|")[1] in keep_writers]
    print(len(graded), "graded phrases;", sum(k.endswith("|ember11") for k in graded), "of them Ember's", flush=True)
    screens = {}

    def screen(item):
        if item["screen"] not in screens:
            screens[item["screen"]] = Image.open(item["screen"]).convert("RGB")
        return screens[item["screen"]]

    def cached(name, keys, work_fn):
        path = out / f"{name}.jsonl"
        done = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                done[row["key"]] = row["value"]
        todo = [k for k in keys if k not in done]

        def run(key):
            try:
                return key, work_fn(key), None
            except Exception as error:  # noqa: BLE001
                return key, None, repr(error)[:200]

        errors = 0
        with ThreadPoolExecutor(args.workers) as pool, path.open("a") as handle:
            for count, (key, value, error) in enumerate(pool.map(run, todo), 1):
                if error is None:
                    handle.write(json.dumps({"key": key, "value": value}) + "\n")
                    handle.flush()
                    done[key] = value
                else:
                    errors += 1
                    if errors <= 3:
                        print(name, "error", key, error, flush=True)
                if count % 200 == 0:
                    print(f"{name}: {count}/{len(todo)}", flush=True)
        print(f"{name}: {len(done)} done, {errors} errors", flush=True)
        return done

    # (A) Ember verifies, with the label and without it.
    def verify(key, with_label, effort):
        n, _ = key.split("|")
        item = by_n[int(n)]
        image, _ = rp.view(screen(item), item["bbox"])
        label_line = f' Its label in the interface is "{item["label"]}".' if with_label else ""
        return yes(ember(VERIFY.format(app=item["app"], label_line=label_line, phrase=phrases[key]), image, effort))

    ember_keys = [k for k in graded if k.endswith("|ember11")]
    results = {
        "verify_label_low": cached("verify_label_low", graded, lambda k: verify(k, True, "low")),
        "verify_blind_low": cached("verify_blind_low", graded, lambda k: verify(k, False, "low")),
        "verify_label_high": cached("verify_label_high", ember_keys, lambda k: verify(k, True, "high")),
    }

    # (B) Ember picks the element among numbered neighbours.
    def ground(key):
        n, _ = key.split("|")
        item = by_n[int(n)]
        rng = random.Random(int(n) * 7 + 1)
        boxes = [item["bbox"]] + [e["bbox"] for e in item["neighbours"]]
        order = list(range(len(boxes)))
        rng.shuffle(order)
        image, _ = rp.view(screen(item), item["bbox"], numbered=[boxes[k] for k in order])
        text = ember(rp.CHECK_PROMPT.format(app=item["app"], phrase=phrases[key]), image)
        picked = re.search(r"\d+", text)
        return bool(picked) and int(picked.group(0)) == order.index(0) + 1

    results["ground"] = cached("ground", graded, ground)

    # (C) A second phrase written without the label, then a text-only comparison.
    def blind(key):
        item = by_n[int(key)]
        image, _ = rp.view(screen(item), item["bbox"])
        return rp.clean(ember(WRITE_BLIND.format(app=item["app"]), image, temperature=0.3))

    blind_phrase = cached("blind_phrase", [str(i["n"]) for i in items], blind)

    def same(key, other):
        n, _ = key.split("|")
        b = other(n)
        if not b:
            return None
        return yes(ember(SAME.format(app=by_n[int(n)]["app"], a=phrases[key], b=b)))

    results["same_as_blind"] = cached("same_as_blind", ember_keys, lambda k: same(k, lambda n: blind_phrase.get(n)))
    for partner in ("glm53flash", "gptluna", "minimax31flash"):
        results[f"same_as_{partner}"] = cached(f"same_as_{partner}", ember_keys,
                                               lambda k, p=partner: same(k, lambda n: phrases.get(f"{n}|{p}")))

    # (D) Ember writes at higher reasoning effort (graded later, only where the phrase changes).
    def write(key, effort):
        item = by_n[int(key)]
        image, _ = rp.view(screen(item), item["bbox"])
        return rp.clean(ember(rp.WRITE_PROMPT.format(app=item["app"], label=item["label"]), image, effort,
                              max_tokens=6000, temperature=0.3))

    for effort in ("high", "max"):
        cached(f"write_{effort}", [str(i["n"]) for i in items], lambda k, e=effort: write(k, e))

    # Report.
    def pct(k, n):
        return f"{100 * k / n:5.1f}%" if n else "    -"

    print("\nAs a filter on Ember's own phrases (judge's grades as truth):")
    base_wrong = sum(grades[k] == "wrong" for k in ember_keys)
    print(f"  no filter: {len(ember_keys)} phrases, wrong {pct(base_wrong, len(ember_keys))}")

    def report(name, keep):
        kept = [k for k in ember_keys if keep(k)]
        wrong = sum(grades[k] == "wrong" for k in kept)
        icons = [k for k in kept if by_n[int(k.split('|')[0])]["icon_like"]]
        wrong_icons = sum(grades[k] == "wrong" for k in icons)
        print(f"  {name:44} kept {pct(len(kept), len(ember_keys))} | wrong among kept {pct(wrong, len(kept))} "
              f"(icons {pct(wrong_icons, len(icons))}) | caught {base_wrong - wrong} of {base_wrong} wrong")

    for name, values in results.items():
        report(name, lambda k, v=values: v.get(k) is True)
    combos = {"verify_label_low + verify_blind_low": ("verify_label_low", "verify_blind_low"),
              "verify_label_low + ground": ("verify_label_low", "ground"),
              "verify_blind_low + ground": ("verify_blind_low", "ground"),
              "verify_label_low + same_as_blind": ("verify_label_low", "same_as_blind"),
              "verify_label_low + same_as_glm53flash": ("verify_label_low", "same_as_glm53flash"),
              "verify_blind_low + same_as_glm53flash": ("verify_blind_low", "same_as_glm53flash"),
              "all three verify/ground": ("verify_label_low", "verify_blind_low", "ground")}
    for name, parts in combos.items():
        report(name, lambda k, ps=parts: all(results[p].get(k) is True for p in ps))

    print("\nAs a judge of any writer's phrase (all graded phrases):")
    for name in ("verify_label_low", "verify_blind_low", "ground"):
        values = results[name]
        correct = [k for k in graded if grades[k] == "correct" and k in values]
        wrong = [k for k in graded if grades[k] == "wrong" and k in values]
        print(f"  {name:20} accepts {pct(sum(values[k] is True for k in correct), len(correct))} of correct phrases, "
              f"{pct(sum(values[k] is True for k in wrong), len(wrong))} of wrong ones (n {len(correct)} / {len(wrong)})")


if __name__ == "__main__":
    main()

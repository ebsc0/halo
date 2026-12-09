"""Checks of Halo's offline GRPO on the crop game's groups with `views.py`'s forward (`grpo_views.py`), under Halo's own
load. Run from the root of the checkout inside the Halo image, `<config>` and its overrides as `offline.py` takes them:

- `python competition/train/check_grpo_views.py batch <out.json> <adapter> <config> [--key=value ...]` builds the
  trainer and trains nothing. It checks, on the config's first group:
  - the prompt and the teacher's completion as the trainer tokenized them against the `rows.py` row of the same game
    and pass as Halo's SFT collator builds it with the release's template, token for token;
  - each completion's log-probabilities with the run's fresh LoRA, then with `<adapter>` restored, the way
    `--init_adapter` restores it;
  - the group as one batch against each row alone, and batches of two groups: one pair with the same images and
    prompts of other lengths (left padding), one pair with other image counts.
- `python competition/train/check_grpo_views.py train <out.json> <timing.jsonl> <config> --init_adapter=<dir> ...`
  trains with every micro-batch timed, and writes the log-probabilities of every group's rewarded and unrewarded
  completions before and after the training."""

import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import check_views  # noqa: E402
import grpo_views  # noqa: E402

DECISION = 2  # the completion token after `<|message_model|><|content_text|>`: the move, or the `(` of a click


@torch.no_grad()
def row_logps(trainer, features: list[dict]) -> list[dict]:
    """Per row of one batch: the completion's per-token log-probabilities, their sum and the decision token's."""
    model = trainer.model
    model.eval()
    batch = trainer._prepare_inputs(trainer.data_collator(features))
    input_ids, attention_mask, logits_to_keep, vision = trainer._joined_rows(batch)
    logps = trainer._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision).float()
    mask = batch["completion_attention_mask"].bool()
    out = []
    for row in range(len(features)):
        kept = logps[row][mask[row]]
        out.append({"tokens": kept.tolist(), "sum": kept.sum().item(), "decision": kept[DECISION].item(),
                    "advantage": float(batch["advantage"][row]), "logits_to_keep": logits_to_keep,
                    "width": int(input_ids.shape[1])})
    model.train()
    return out


def differences(got: dict, expected: dict) -> dict:
    """The largest per-token difference of two scorings of one completion, where it is, and both values there."""
    diffs = [abs(a - b) for a, b in zip(got["tokens"], expected["tokens"], strict=True)]
    at = max(range(len(diffs)), key=diffs.__getitem__)
    return {"max": diffs[at], "token": at, "got": got["tokens"][at], "expected": expected["tokens"][at]}


def groups_of(dataset) -> dict[int, list[int]]:
    found: dict[int, list[int]] = {}
    for index, group_id in enumerate(dataset["group_id"]):
        found.setdefault(group_id, []).append(index)
    return found


def token_check(trainer, config_path: str, first: dict) -> dict:
    """The first group's prompt and teacher completion against the `rows.py` row of its game and pass, built by
    Halo's SFT row map and collator with the release's own processor and template at effort `none`."""
    import datasets
    import rows as game_rows
    import transformers

    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor, vlm_map_features

    config = yaml.safe_load(Path(config_path).read_text())
    raw = json.loads(Path(config["dataset"][0]).read_text().splitlines()[first["group_id"]])
    game_id, _, k = raw["id"].rpartition("-")
    episodes = Path(raw["prompt"][0]["content"][0]["image"].split("/views/")[0], "episodes_train.jsonl")
    head = f'{{"id": "{game_id}"'
    one = next(json.loads(line) for line in episodes.read_text().splitlines() if line.startswith(head))
    sft_row = game_rows.game_rows(one, str(episodes.parent), [int(k)])[0]
    processor = transformers.AutoProcessor.from_pretrained(config["model_name_or_path"])
    model_config = trainer.model.config
    mapped = datasets.Dataset.from_list(
        [build_vlm_row_processor("prompt", reasoning_effort_field="reasoning_effort")(sft_row)],
        features=vlm_map_features())[0]
    collator = VLMDataCollator(processor, processor.tokenizer, 8192, train_on_completions_only=True,
                               response_prompt_template="<|message_model|><|content_text|>",
                               model_config=model_config, generation_config=trainer.model.generation_config)
    sft_ids = collator([mapped])["input_ids"][0].tolist()
    grpo_ids = list(first["prompt_input_ids"]) + list(first["completion_input_ids"])
    tok = processor.tokenizer
    return {"group": raw["id"], "teacher": sft_row["prompt"][1]["content"][0]["text"],
            "equal": grpo_ids == sft_ids, "sft_length": len(sft_ids), "grpo_length": len(grpo_ids),
            "prompt_length": len(first["prompt_input_ids"]),
            "prompt_head": tok.decode(first["prompt_input_ids"][:12]),
            "completion": tok.convert_ids_to_tokens(list(first["completion_input_ids"])),
            "shipped_template_default": "else 0.9" in processor.chat_template,
            "run_template_default": "else 0.0" in trainer.processing_class.chat_template}


def batch_check(out: Path, adapter: str, config_path: str):
    def check(trainer, context, **kwargs):
        rows, groups = trainer.train_dataset, groups_of(trainer.train_dataset)
        first_group = groups[min(groups)]
        result = {"token_check": token_check(trainer, config_path, rows[first_group[0]])}
        features = [rows[i] for i in first_group]
        fresh = row_logps(trainer, features)
        grpo_views.restore_init_adapter(trainer, adapter)
        restored = row_logps(trainer, features)
        result["adapter"] = [{"advantage": f["advantage"], "fresh_sum": f["sum"], "restored_sum": r["sum"],
                              "fresh_decision": f["decision"], "restored_decision": r["decision"]}
                             for f, r in zip(fresh, restored, strict=True)]
        alone = [row_logps(trainer, [row])[0] for row in features]
        result["group_batch"] = {"rows": len(features), "width": restored[0]["width"],
                                 "logits_to_keep": restored[0]["logits_to_keep"],
                                 "per_row_max_abs_diff": [differences(x, y) for x, y in zip(restored, alone,
                                                                                              strict=True)],
                                 "completion_tokens": [len(x["tokens"]) for x in alone]}
        # The same row six times (no padding) and the rows of the shortest completions together (no right padding).
        same_row = row_logps(trainer, [features[0]] * len(features))
        result["one_row_six_times"] = [differences(x, alone[0]) for x in same_row]
        shortest = min(len(x["tokens"]) for x in alone)
        short = [index for index, x in enumerate(alone) if len(x["tokens"]) == shortest]
        result["unpadded_rows_together"] = {
            "rows": short, "per_row_max_abs_diff": [differences(x, alone[i]) for x, i in zip(
                row_logps(trainer, [features[i] for i in short]), short, strict=True)]}

        def images_and_length(index):
            return (len(rows[index]["images"]), len(rows[index]["prompt_input_ids"]))

        firsts = [members[0] for members in groups.values()]
        same = next(((a, b) for a in firsts for b in firsts if images_and_length(a)[0] == images_and_length(b)[0]
                     and rows[a]["images"][0].size == rows[b]["images"][0].size
                     and images_and_length(a)[1] != images_and_length(b)[1]), None)
        if same is not None:
            pair = row_logps(trainer, [rows[i] for i in same])
            singles = [row_logps(trainer, [rows[i]])[0] for i in same]
            result["left_padded_pair"] = {
                "prompt_lengths": [images_and_length(i)[1] for i in same], "width": pair[0]["width"],
                "per_row_max_abs_diff": [differences(x, y) for x, y in zip(pair, singles, strict=True)]}
        other = next(((a, b) for a in firsts for b in firsts if images_and_length(a)[0] != images_and_length(b)[0]),
                     None)
        if other is not None:
            try:
                row_logps(trainer, [rows[i] for i in other])
                result["other_images_pair"] = "accepted"
            except ValueError as error:
                result["other_images_pair"] = str(error)[:200]
        out.write_text(json.dumps(result, indent=1))

    return check


def probe(trainer) -> dict:
    """Every group's completions one row at a time: the mean summed and decision log-probability of the rewarded
    (positive advantage) and unrewarded rows, and each group's total probability on its rewarded completions."""
    rows, sums = trainer.train_dataset, {"rewarded": [], "unrewarded": []}
    decisions, mass = {"rewarded": [], "unrewarded": []}, []
    for members in groups_of(rows).values():
        scored = [row_logps(trainer, [rows[i]])[0] for i in members]
        for one in scored:
            side = "rewarded" if one["advantage"] > 0 else "unrewarded"
            sums[side].append(one["sum"])
            decisions[side].append(one["decision"])
        mass.append(sum(torch.tensor(one["sum"]).exp().item() for one in scored if one["advantage"] > 0))
    return {side: {"mean_sum": sum(values) / len(values), "mean_decision": sum(decisions[side]) / len(values),
                   "rows": len(values)} for side, values in sums.items()} | {"rewarded_mass": mass}


def main() -> None:
    mode = sys.argv[1]
    if mode == "batch":
        import halo.entrypoints.script as script

        out, adapter, argv = Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
        script.run_trainer = batch_check(out, adapter, argv[0])
        grpo_views.run_offline_grpo(argv)
    elif mode == "train":
        from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

        out, timing, argv = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
        timing.write_text("")
        check_views.timed(timing, OfflineGRPOTrainer, lambda inputs: {
            "rows": int(inputs["prompt_input_ids"].shape[0]),
            "images": int(inputs["vision_inputs"]["image_grid_thw"].shape[0]),
            "tokens": int(inputs["prompt_input_ids"].shape[1] + inputs["completion_input_ids"].shape[1])})
        result = {}
        grpo_views.run_offline_grpo(argv, before=lambda trainer: result.update(before=probe(trainer)),
                                    after=lambda trainer: (result.update(after=probe(trainer)),
                                                           out.write_text(json.dumps(result, indent=1))))
    else:
        raise SystemExit(f"mode is batch or train, not {mode!r}")


if __name__ == "__main__":
    main()

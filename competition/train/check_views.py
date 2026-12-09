"""Checks of `competition/zoom/views.py` under Halo's own SFT load (its family patches, `inkling2_relative_flex`, the EP
layer at ep_size 1, reentrant gradient checkpointing as the config sets it), through `sft_views.run_sft`. Run from the
root of the checkout inside the Halo image, `<config>` and its overrides as `sft.py` takes them:

- `python competition/train/check_views.py grad <out.json> <config> [--key=value ...]`: builds the trainer and trains
  nothing. The config's rows must be one row with one image, then that row with the image twice, three times and so
  on. Each check is one loss and backward through the trainer's own collator and `compute_loss`, and records the
  loss, the LoRA gradients, and each decoder layer's calls in the forward and in the backward (a checkpoint
  recompute, counted on the layer's attention). For each K, the row with K copies runs the installed forward and the
  one-image row the stock forward at K passes. At the largest K three controls run: the stock forward again (the
  run-to-run noise), `passes_only` (the installed forward's passes without its folding) and `folded_stock` (its
  folding around the stock forward). With checkpointing on, every pair runs again with it turned off, which also
  gives the difference between two exact computations of one gradient.
- `python competition/train/check_views.py time <out.jsonl> <config> [--key=value ...]`: trains with the installed
  forward and writes, per micro-batch, its images, tokens, seconds (synchronized) and peak allocated memory."""

import json
import sys
import time
from pathlib import Path

import torch
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

sys.path.insert(0, str(Path(__file__).parent))
import sft_views  # noqa: E402

STOCK = modeling.Inkling2LoopModel.forward
sft_views.views.install()
INSTALLED = modeling.Inkling2LoopModel.forward
# Before the loop, its first and last layer, after it; each layer's q_proj and o_proj adapters.
WATCHED = [f"layers.{n}.self_attn.{proj}.linear.lora_{ab}"
           for n in (0, 5, 6, 17, 18, 23) for proj in ("q_proj", "o_proj") for ab in "AB"]


class LayerCalls:
    """Each decoder layer's calls, by phase: hooks on the layers count every call, a checkpoint recompute included."""

    def __init__(self, model):
        self.phase, self.calls = "forward", {}
        self.text_model = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel")
        # On the attention: a checkpointed layer's recompute runs its forward but not its own call.
        for index, layer in enumerate(self.text_model.layers):
            layer.self_attn.register_forward_pre_hook(lambda *_, index=index: self.count(index))

    def count(self, index: int) -> None:
        phase = self.calls.setdefault(self.phase, {})
        phase[index] = phase.get(index, 0) + 1

    def summary(self) -> dict:
        """Per phase, the calls of layers 0-5, 6-17 and 18-23 (each block's layers are called alike or listed)."""
        out = {}
        for phase, calls in self.calls.items():
            out[phase] = {}
            for name, block in (("0-5", range(0, 6)), ("6-17", range(6, 18)), ("18-23", range(18, 24))):
                counts = {calls.get(n, 0) for n in block}
                out[phase][name] = counts.pop() if len(counts) == 1 else {n: calls.get(n, 0) for n in block}
        return out


def one_step(trainer, calls: LayerCalls, row, forward) -> dict:
    modeling.Inkling2LoopModel.forward = forward
    model = trainer.model
    model.train()
    batch = trainer._prepare_inputs(trainer.data_collator([row]))
    images = int(batch["image_grid_thw"].shape[0])
    model.zero_grad(set_to_none=True)
    calls.calls, calls.phase = {}, "forward"
    loss = trainer.compute_loss(model, dict(batch))
    calls.phase = "backward"
    loss.backward()
    grads = {name: param.grad.detach().float().clone() for name, param in model.named_parameters()
             if param.requires_grad and param.grad is not None}
    model.zero_grad(set_to_none=True)
    return {"images": images, "length": int(batch["input_ids"].shape[1]), "loss": loss.item(), "grads": grads,
            "calls": calls.summary()}


def folded_stock(self, input_ids=None, pixel_values=None, image_grid_thw=None, attention_mask=None, **kwargs):
    """The stock forward on one row with its image messages after the first left out and only the first image, its
    output put back at the row's length with zeros where they were: the installed forward's folding, upstream's
    passes."""
    spans = sft_views.views.image_messages(input_ids[0], self.config.image_token_id)
    keep = torch.ones_like(input_ids, dtype=torch.bool)
    for start, end in spans[1:]:
        keep[0, start:end] = False
    kept = keep.nonzero()[:, 1].view(1, -1)
    first = int(image_grid_thw[0].prod())
    hidden = STOCK(self, input_ids=input_ids.gather(1, kept), pixel_values=pixel_values[:first],
                   image_grid_thw=image_grid_thw[:1], attention_mask=attention_mask.gather(1, kept),
                   **kwargs).last_hidden_state
    unfolded = hidden.new_zeros(1, input_ids.shape[1], hidden.shape[-1])
    unfolded = unfolded.scatter(1, kept.unsqueeze(-1).expand_as(hidden), hidden)
    return modeling.Inkling2LoopModelOutputWithPast(last_hidden_state=unfolded)


def passes_only(self, input_ids=None, pixel_values=None, image_grid_thw=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None, mm_encoder_outputs=None, **kwargs):
    """`views.run_passes` at the config's passes on a one-image row, its one image every pass: the installed forward's
    passes with no folding."""
    embeds = self.get_input_embeddings()(input_ids)
    image = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
    features = torch.cat(image.pooler_output).to(embeds.device, embeds.dtype)
    embeds = embeds.masked_scatter((input_ids == self.config.image_token_id).unsqueeze(-1), features)
    passes = self.language_model.config.loop_num_passes
    hidden = sft_views.views.run_passes(self.language_model, [embeds] * passes, [False] + [True] * (passes - 1), None,
                                        attention_mask, **kwargs)
    return modeling.Inkling2LoopModelOutputWithPast(last_hidden_state=hidden)


def compared(got: dict, expected: dict) -> dict:
    names = sorted(expected["grads"])
    flat_got = torch.cat([got["grads"][n].flatten() for n in names])
    flat_expected = torch.cat([expected["grads"][n].flatten() for n in names])
    watched = {}
    for fragment in WATCHED:
        name = next(n for n in names if n.endswith(fragment + ".default.weight"))
        a, b = got["grads"][name], expected["grads"][name]
        watched[fragment] = {"norm": a.norm().item(), "expected_norm": b.norm().item(),
                             "max_abs_diff": (a - b).abs().max().item()}
    return {"loss": got["loss"], "expected_loss": expected["loss"], "loss_diff": got["loss"] - expected["loss"],
            "tensors": len(names), "grad_norm": flat_got.norm().item(),
            "expected_grad_norm": flat_expected.norm().item(),
            "relative_diff": ((flat_got - flat_expected).norm() / flat_expected.norm()).item(),
            "cosine": torch.nn.functional.cosine_similarity(flat_got, flat_expected, dim=0).item(), "watched": watched}


def grad_check(out: Path):
    def check(trainer, context, **kwargs):
        rows, calls = trainer.train_dataset, LayerCalls(trainer.model)
        config = calls.text_model.config
        shipped = config.loop_num_passes
        checkpointed = [m for m in calls.text_model.layers if getattr(m, "gradient_checkpointing", False)]

        def at_passes(passes: int, row, forward) -> dict:
            config.loop_num_passes = passes  # what the stock forward reads; the installed one counts the images
            try:
                return one_step(trainer, calls, row, forward)
            finally:
                config.loop_num_passes = shipped

        result = {"checkpointed_layers": len(checkpointed), "shipped_passes": shipped, "by_passes": {}}
        stocks = {}
        for passes in range(1, len(rows) + 1):
            stock = stocks[passes] = at_passes(passes, rows[0], STOCK)
            installed = at_passes(passes, rows[passes - 1], INSTALLED)
            entry = {"lengths": {"stock": stock["length"], "installed": installed["length"]},
                     "calls": {"stock": stock["calls"], "installed": installed["calls"]},
                     "installed_vs_stock": compared(installed, stock)}
            if passes == len(rows):
                entry["stock_again_vs_stock"] = compared(at_passes(passes, rows[0], STOCK), stock)
                entry["passes_only_vs_stock"] = compared(at_passes(passes, rows[0], passes_only), stock)
                entry["installed_vs_folded_stock"] = compared(installed, at_passes(passes, rows[-1], folded_stock))
            result["by_passes"][passes] = entry
        if checkpointed:
            trainer.model.gradient_checkpointing_disable()
            result["unchecked"] = {}
            for passes in range(1, len(rows) + 1):
                stock = at_passes(passes, rows[0], STOCK)
                result["unchecked"][passes] = {
                    "calls": stock["calls"], "stock_vs_checked_stock": compared(stock, stocks[passes]),
                    "installed_vs_stock": compared(at_passes(passes, rows[passes - 1], INSTALLED), stock)}
        out.write_text(json.dumps(result, indent=1))

    return check


def timed(out: Path, trainer_cls, describe) -> None:
    """Every call of `trainer_cls.training_step` (one micro-batch's forward and backward), synchronized and timed, with
    the micro-batch's peak allocated memory and `describe(inputs)`, one line each in `out`."""
    step = trainer_cls.training_step

    def training_step(self, model, inputs, num_items_in_batch=None):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        loss = step(self, model, inputs, num_items_in_batch)
        torch.cuda.synchronize()
        record = {"step": self.state.global_step, **describe(inputs), "seconds": time.perf_counter() - started,
                  "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        with out.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        return loss

    trainer_cls.training_step = training_step


def main() -> None:
    mode, out, argv = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    if mode == "grad":
        import halo.entrypoints.script as script

        script.run_trainer = grad_check(out)  # sft.py imports it by name when runpy runs it
    elif mode == "time":
        from halo.trainers.sft import DistributedSFTTrainer

        out.write_text("")
        timed(out, DistributedSFTTrainer, lambda inputs: {"images": int(inputs["image_grid_thw"].shape[0]),
                                                          "tokens": int(inputs["input_ids"].shape[1])})
    else:
        raise SystemExit(f"mode is grad or time, not {mode!r}")
    sft_views.run_sft(argv)


if __name__ == "__main__":
    main()

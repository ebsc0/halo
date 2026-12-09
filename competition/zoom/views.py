"""One image per pass, for the looped Inkling 2 models.

Upstream runs the looped layers `loop_num_passes` times over one input. After `install()`, a row that holds K
images runs K passes, and pass k looks at image k: the K image messages share the token positions of the first, so
the sequence the layers see is as long as a row with one image. Every pass after the first restarts from the states
that the layers before the loop compute for its own image. A pass on the image of the pass before it takes that
pass's messages, as upstream's passes do, so a row with one image repeated K times is upstream's forward at K
passes. A pass on a new image takes no messages and so starts afresh (`MESSAGES`): the base model clicks far worse
when the messages of a pass on another view reach it (`competition/jobs/views_probe.py`). A row with no image runs
upstream's forward unchanged.

The output keeps the row's own length, with zeros at the positions of the images after the first, so labels, the
loss and `logits_to_keep` work as they do upstream. Nothing is cached: a caller that generates decodes one token
per call. `python -m pytest competition/zoom/test_views.py` checks the forward against upstream on a tiny model."""

import contextlib
import functools

import torch
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

BEFORE, AFTER = 2, 1  # tokens of an image message around its image tokens: two that open it and one that closes it
# Which positions take the last pass's messages when the image changes: "none", "text" or "all". "refuse" raises on a
# row that changes its image, for a run whose rows each show one view.
MESSAGES = "none"


def image_messages(row: torch.Tensor, image_token_id: int) -> list[tuple[int, int]]:
    """The (start, end) of each image message of one row of token ids, wrapper tokens included."""
    is_image = (row == image_token_id).tolist()
    spans, start = [], None
    for position, flag in enumerate([*is_image, False]):
        if flag and start is None:
            start = position
        elif not flag and start is not None:
            spans.append((start - BEFORE, position + AFTER))
            start = None
    return spans


@contextlib.contextmanager
def _no_message_at(positions: torch.Tensor | None):
    """While open, the message gates leave the `positions` of a row (a bool mask) as they were. A checkpointed
    layer would replay its forward outside this block, so "text" is for runs without gradient checkpointing."""
    if positions is None:
        yield
        return
    gate, current = modeling.Inkling2LoopMessageGate, modeling.Inkling2LoopMessageGate.forward

    def forward(self, hidden_states, message):
        return torch.where(positions.unsqueeze(-1), hidden_states.float(), current(self, hidden_states, message))

    gate.forward = forward
    try:
        yield
    finally:
        gate.forward = current


def run_passes(text_model, pass_embeds: list, repeats: list, image_positions=None, attention_mask=None, **kwargs):
    """`Inkling2LoopTextModel.forward` without a cache, one input per pass. `repeats[k]` says that pass k looks at
    the image of pass k - 1, whose states before the loop it then reuses."""
    config, first = text_model.config, pass_embeds[0]
    position_ids = torch.arange(first.shape[1], device=first.device).unsqueeze(0)
    mask_kwargs = {"config": config, "inputs_embeds": first, "attention_mask": attention_mask, "cache": None,
                   "position_ids": position_ids}
    masks = {"full_attention": modeling.create_causal_mask(**mask_kwargs),
             "sliding_attention": modeling.create_sliding_window_causal_mask(**mask_kwargs),
             "linear_attention": modeling.create_recurrent_attention_mask(**mask_kwargs)}
    distance = {"full_attention": modeling.get_relative_distance(first, None, is_sliding=False),
                "sliding_attention": modeling.get_relative_distance(first, None, is_sliding=True)}
    start, end = config.loop_layer_index_start, config.loop_layer_index_end

    def run(layers, hidden, blocks, messages_of=None):
        for index, layer in enumerate(layers):
            inputs = (hidden, blocks) if messages_of is None else (hidden, blocks, messages_of(index))
            new_hidden = layer(*inputs, attention_mask=masks[layer.attention_type],
                               relative_distance=distance[layer.attention_type], conv_mask=masks["linear_attention"],
                               cache=None, position_ids=position_ids, **kwargs)
            if layer.is_block_boundary:
                blocks = torch.cat([blocks.to(hidden.device), hidden.unsqueeze(-2)], dim=-2)
            hidden = new_hidden
        return hidden, blocks

    previous = None
    for index, embeds in enumerate(pass_embeds):
        if not repeats[index]:
            before_loop = run(text_model.layers[:start], embeds, embeds.new_zeros(*embeds.shape[:-1], 0, embeds.shape[-1]))
        changed = index > 0 and not repeats[index]
        if previous is None or (changed and MESSAGES == "none"):
            hidden, blocks = run(text_model.layers[start:end], *before_loop)
        else:
            last_hidden, last_blocks = previous
            inside = last_blocks[..., before_loop[1].shape[-2] + 1:, :]  # the blocks the last pass added in the loop

            def messages_of(layer_index, inside=inside, last_hidden=last_hidden):
                return text_model.message_input(inside, last_hidden, layer_index)

            with _no_message_at(image_positions if changed and MESSAGES == "text" else None):
                hidden, blocks = run(text_model.layers[start:end], *before_loop, messages_of)
        previous = (hidden, blocks)
    hidden, blocks = run(text_model.layers[end:], hidden, blocks)
    hidden = text_model.final_input(blocks, hidden)[0]
    return text_model.norm(hidden).to(first.dtype)


def install() -> None:
    """Replaces `Inkling2LoopModel.forward` for the process. Halo's patches of this family leave that forward
    alone, so the order of this call and of a Halo load does not matter."""
    upstream = modeling.Inkling2LoopModel.forward
    if getattr(upstream, "one_image_per_pass", False):
        return

    @functools.wraps(upstream)
    def forward(self, input_ids=None, pixel_values=None, image_grid_thw=None, attention_mask=None,
                position_ids=None, cache=None, inputs_embeds=None, use_cache=None, mm_encoder_outputs=None, **kwargs):
        spans = [] if input_ids is None else [image_messages(row, self.config.image_token_id) for row in input_ids]
        if not any(spans):
            return upstream(self, input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                            attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                            inputs_embeds=inputs_embeds, use_cache=use_cache, mm_encoder_outputs=mm_encoder_outputs,
                            **kwargs)
        if cache is not None or use_cache or position_ids is not None:
            raise ValueError("one image per pass runs without a cache or position_ids: call it with use_cache=False "
                             "and decode one token per call")
        passes, width = len(spans[0]), spans[0][0][1] - spans[0][0][0]
        if any(len(row) != passes or any(end - start != width for start, end in row) for row in spans):
            raise ValueError(f"every row of a batch must hold the same number of images of one size, got {spans}")
        rows, length = input_ids.shape
        keep = torch.ones(rows, length, dtype=torch.bool, device=input_ids.device)
        for row, row_spans in enumerate(spans):
            first = input_ids[row, row_spans[0][0]:row_spans[0][1]]
            for start, end in row_spans[1:]:
                if not torch.equal(input_ids[row, start:end], first):
                    raise ValueError("the image messages of a row must be the same tokens")
                keep[row, start:end] = False
        kept = keep.nonzero()[:, 1].view(rows, -1)  # the positions the layers see, per row
        folded_ids = input_ids.gather(1, kept)
        is_image = folded_ids == self.config.image_token_id
        embeds = self.get_input_embeddings()(folded_ids)
        image = (mm_encoder_outputs or {}).get("image")  # a caller that decodes embeds the images once
        if image is None:
            image = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
        features = [feature.to(embeds.device, embeds.dtype) for feature in image.pooler_output]
        by_pass = [torch.cat(features[index::passes]) for index in range(passes)]  # pass k: image k of every row
        # A pass repeats the image before it when the pixels are the same; the features are compared only when a
        # caller hands them in without the pixels.
        shown = by_pass if pixel_values is None else [
            torch.cat(pixel_values.split([len(feature) for feature in features])[index::passes]) for index in range(passes)]
        repeats = [index > 0 and torch.equal(shown[index], shown[index - 1]) for index in range(passes)]
        if MESSAGES == "refuse" and not all(repeats[1:]):
            raise ValueError("a row changes its image between passes, in a run that shows one view per row")
        pass_embeds = []
        for index, feature in enumerate(by_pass):
            if repeats[index]:
                pass_embeds.append(pass_embeds[-1])
            else:
                pass_embeds.append(embeds.masked_scatter(is_image.unsqueeze(-1), feature))
        folded_mask = None if attention_mask is None else attention_mask.gather(1, kept)
        hidden = run_passes(self.language_model, pass_embeds, repeats, is_image, folded_mask, **kwargs)
        unfolded = hidden.new_zeros(rows, length, hidden.shape[-1])
        unfolded.scatter_(1, kept.unsqueeze(-1).expand_as(hidden), hidden)
        return modeling.Inkling2LoopModelOutputWithPast(last_hidden_state=unfolded, image_outputs=image)

    forward.one_image_per_pass = True
    modeling.Inkling2LoopModel.forward = forward

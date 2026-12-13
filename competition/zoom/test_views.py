"""CPU tests of the one-image-per-pass forward against upstream, on a tiny looped Inkling 2.
`uv run --no-config --no-project --with torch --with transformers==5.24.1 --with pytest python -m pytest competition/zoom/test_views.py`"""

import inspect

import pytest
import torch
import views
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

IMAGE, OPEN_A, OPEN_B, CLOSE = 499, 490, 491, 492  # the image token and the three tokens that wrap an image message
GRID = (1, 2, 3)  # one image of 2 x 3 tokens
TEXT = {"hidden_size": 128, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "swa_head_dim": 32, "n_routed_experts": 8,
        "num_experts_per_tok": 2, "moe_intermediate_size": 64, "vocab_size": 512, "unpadded_vocab_size": 500,
        "sliding_window_size": 16, "rel_extent": 16, "d_rel": 4, "n_layers_per_attn_res_block": 2, "eos_token_id": 2,
        "loop_layer_index_start": 2, "loop_layer_index_end": 6, "loop_num_passes": 3, "loop_gate_rank": 8}
VISION = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "text_hidden_size": 128,
          "projection_hidden_dim": 32}


@pytest.fixture(scope="module")
def upstream_forward():
    return modeling.Inkling2LoopModel.forward


@pytest.fixture(scope="module")
def model(upstream_forward):
    torch.manual_seed(0)
    config = Inkling2LoopConfig(text_config=dict(TEXT), vision_config=dict(VISION), image_token_id=IMAGE)
    model = modeling.Inkling2LoopForConditionalGeneration(config).eval()
    with torch.no_grad():  # the release's message queries and gates start at zero, which keeps messages out
        for name, param in model.named_parameters():
            if name.endswith("message_input.query"):
                param.normal_()
            elif "_message_gate." in name and "_gate_proj." in name:
                param.normal_(std=0.2)
    # Transformers captures the CUDA extension even for CPU inputs. Both sides of this CPU comparison
    # use the same upstream PyTorch convolution, with no change to training or GPU dispatch.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(modeling, "causal_conv1d_fn", inspect.unwrap(modeling.causal_conv1d_fn))
        patch.setattr(modeling.Inkling2LoopModel, "forward", upstream_forward)
        views.install()
        yield model


def row(images: int, tail=(7, 8, 9, 10, 11)) -> torch.Tensor:
    tokens = GRID[1] * GRID[2]
    message = [OPEN_A, OPEN_B, *[IMAGE] * tokens, CLOSE]
    return torch.tensor([[3, 4, 5, *message * images, *tail]])


def pixels(seed: int) -> torch.Tensor:
    return torch.randn(GRID[1] * GRID[2], 40, 40, 3, generator=torch.Generator().manual_seed(seed))


def grid(images: int) -> torch.Tensor:
    return torch.tensor([GRID] * images)


def upstream_logits(model, upstream_forward, picture, passes: int) -> torch.Tensor:
    patched, modeling.Inkling2LoopModel.forward = modeling.Inkling2LoopModel.forward, upstream_forward
    model.config.text_config.loop_num_passes = passes
    try:
        with torch.no_grad():
            return model(input_ids=row(1), pixel_values=picture, image_grid_thw=grid(1), use_cache=False).logits
    finally:
        modeling.Inkling2LoopModel.forward = patched
        model.config.text_config.loop_num_passes = 1  # the patched forward must not read it


def kept(logits: torch.Tensor, images: int) -> torch.Tensor:
    width = len(row(1)[0]) - 8
    return torch.cat([logits[:, :3 + width], logits[:, 3 + width * images:]], dim=1)


@pytest.mark.parametrize("passes", [1, 2, 3, 5])
def test_one_image_k_times_is_upstream_at_k_passes(model, upstream_forward, passes):
    picture = pixels(1)
    expected = upstream_logits(model, upstream_forward, picture, passes)
    with torch.no_grad():
        got = model(input_ids=row(passes), pixel_values=torch.cat([picture] * passes), image_grid_thw=grid(passes),
                    use_cache=False).logits
    assert got.shape[1] == row(passes).shape[1]
    torch.testing.assert_close(kept(got, passes), expected, atol=1e-5, rtol=1e-5)


def test_with_messages_every_image_reaches_the_output(model, upstream_forward, monkeypatch):
    first, second = pixels(1), pixels(2)
    monkeypatch.setattr(views, "MESSAGES", "all")

    def run(*pictures):
        with torch.no_grad():
            return kept(model(input_ids=row(len(pictures)), pixel_values=torch.cat(pictures),
                              image_grid_thw=grid(len(pictures)), use_cache=False).logits, len(pictures))

    both = run(first, second)
    assert not torch.allclose(both, run(second, second), atol=1e-4)  # the first pass's image reaches the output
    assert not torch.allclose(both, run(first, first), atol=1e-4)  # and so does the second's
    assert not torch.allclose(both, upstream_logits(model, upstream_forward, second, 1), atol=1e-4)


def test_a_new_image_starts_afresh(model, upstream_forward):
    first, second = pixels(1), pixels(2)
    assert views.MESSAGES == "none"
    with torch.no_grad():
        got = model(input_ids=row(3), pixel_values=torch.cat([first, second, second]), image_grid_thw=grid(3),
                    use_cache=False).logits
    torch.testing.assert_close(kept(got, 3), upstream_logits(model, upstream_forward, second, 2), atol=1e-5, rtol=1e-5)


def test_messages_at_text_positions_only_is_its_own_forward(model, monkeypatch):
    first, second = pixels(1), pixels(2)
    outputs = {}
    for mode in ("all", "text", "none"):
        monkeypatch.setattr(views, "MESSAGES", mode)
        with torch.no_grad():
            outputs[mode] = model(input_ids=row(2), pixel_values=torch.cat([first, second]), image_grid_thw=grid(2),
                                  use_cache=False).logits
    assert not torch.allclose(outputs["text"], outputs["all"], atol=1e-4)
    assert not torch.allclose(outputs["text"], outputs["none"], atol=1e-4)
    assert modeling.Inkling2LoopMessageGate.forward.__qualname__.startswith("Inkling2LoopMessageGate")


def test_the_loss_and_its_gradient_match_upstream(model, upstream_forward):
    picture, passes = pixels(3), 3
    labels = row(passes).clone()
    labels[:, :-3] = -100
    model.zero_grad()
    loss = model(input_ids=row(passes), pixel_values=torch.cat([picture] * passes), image_grid_thw=grid(passes),
                 labels=labels, use_cache=False).loss
    loss.backward()
    name, param = next((n, p) for n, p in model.named_parameters() if n.endswith("layers.3.self_attn.q_proj.linear.weight"))
    got = param.grad.clone()
    model.zero_grad()
    patched, modeling.Inkling2LoopModel.forward = modeling.Inkling2LoopModel.forward, upstream_forward
    model.config.text_config.loop_num_passes = passes
    try:
        short = row(1).clone()
        short_labels = short.clone()
        short_labels[:, :-3] = -100
        expected = model(input_ids=short, pixel_values=picture, image_grid_thw=grid(1), labels=short_labels,
                         use_cache=False).loss
        expected.backward()
    finally:
        modeling.Inkling2LoopModel.forward = patched
        model.config.text_config.loop_num_passes = 1
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got, param.grad, atol=1e-5, rtol=1e-4)


def test_a_batch_folds_each_row(model):
    first, second = pixels(1), pixels(2)
    with torch.no_grad():
        one = model(input_ids=row(2), pixel_values=torch.cat([first, second]), image_grid_thw=grid(2), use_cache=False).logits
        other = model(input_ids=row(2, tail=(12, 13, 14, 15, 16)), pixel_values=torch.cat([second, first]),
                      image_grid_thw=grid(2), use_cache=False).logits
        both = model(input_ids=torch.cat([row(2), row(2, tail=(12, 13, 14, 15, 16))]),
                     pixel_values=torch.cat([first, second, second, first]), image_grid_thw=grid(4), use_cache=False).logits
    torch.testing.assert_close(both, torch.cat([one, other]), atol=1e-5, rtol=1e-5)


def test_a_run_of_one_view_per_row_refuses_a_second_view(model, monkeypatch):
    first, second = pixels(1), pixels(2)
    monkeypatch.setattr(views, "MESSAGES", "refuse")
    with torch.no_grad():
        model(input_ids=row(2), pixel_values=torch.cat([first, first]), image_grid_thw=grid(2), use_cache=False)
    with pytest.raises(ValueError, match="changes its image"):
        model(input_ids=row(2), pixel_values=torch.cat([first, second]), image_grid_thw=grid(2), use_cache=False)


def test_image_features_can_be_computed_once(model):
    first, second = pixels(1), pixels(2)
    with torch.no_grad():
        image = model.model.get_image_features(torch.cat([first, second]), grid(2), return_dict=True)
        got = model(input_ids=row(2), mm_encoder_outputs={"image": image}, use_cache=False).logits
        expected = model(input_ids=row(2), pixel_values=torch.cat([first, second]), image_grid_thw=grid(2),
                         use_cache=False).logits
    torch.testing.assert_close(got, expected)


def test_a_row_without_an_image_runs_upstream(model, upstream_forward):
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]])
    model.config.text_config.loop_num_passes = 2
    with torch.no_grad():
        got = model(input_ids=ids, use_cache=False).logits
        patched, modeling.Inkling2LoopModel.forward = modeling.Inkling2LoopModel.forward, upstream_forward
        try:
            expected = model(input_ids=ids, use_cache=False).logits
        finally:
            modeling.Inkling2LoopModel.forward = patched
    model.config.text_config.loop_num_passes = 1
    torch.testing.assert_close(got, expected)


def test_it_refuses_what_it_cannot_run(model):
    picture = pixels(1)
    with pytest.raises(ValueError, match="without a cache"):
        model(input_ids=row(1), pixel_values=picture, image_grid_thw=grid(1), use_cache=True)
    ragged = torch.cat([row(2), torch.cat([row(1), torch.full((1, len(row(2)[0]) - len(row(1)[0])), 6)], dim=1)])
    with pytest.raises(ValueError, match="same number of images"):
        model(input_ids=ragged, pixel_values=torch.cat([picture] * 3), image_grid_thw=grid(3), use_cache=False)

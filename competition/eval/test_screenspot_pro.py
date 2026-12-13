"""CPU tests of the ScreenSpot-Pro eval: scoring, the views and their coordinate mapping, the policies, resuming and
the summary. No model, GPU or benchmark is needed. `pytest competition/eval/test_screenspot_pro.py`"""

import json
from types import SimpleNamespace

import pytest
import screenspot_pro as ssp
from PIL import Image, ImageChops, ImageDraw

game = ssp.game  # competition/zoom/game.py, which screenspot_pro puts on the path

SIZES = [(2560, 1440), (3840, 2160), (3840, 1080), (3456, 2234), (2160, 1440), (2880, 1800), (5120, 2880),
         (5120, 1440), (3456, 2160), (2560, 1664), (1920, 1080), (6016, 3384), (2992, 1870), (2560, 1600)]


class MarkerClicker(ssp.Clicker):
    """Clicks the centre of the red pixels it is shown, as a perfect model would, and keeps what it saw."""

    def __init__(self):
        super().__init__(None, None, None)
        self.seen = []

    def answers(self, image, instruction, passes, seed, first=None, n=1, sample=None, **options):
        replies = [self.answer(image, instruction, passes, seed, first) for _ in range(n)]
        self.seen[-1]["options"] = options
        return replies

    def answer(self, image, instruction, passes, seed, first=None):
        self.seen.append({"size": image.size, "passes": passes, "seed": seed, "first": first})
        red, green, _ = image.split()
        reddish = red.point(lambda v: 255 if v > 180 else 0), green.point(lambda v: 255 if v < 120 else 0)
        mask = ImageChops.multiply(*reddish)
        box = mask.getbbox()
        point = None if box is None else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return {"text": str(point), "first": "(", "point": point, "new_tokens": 1, "stopped": True, "seconds": 0.0,
                "image_tokens": image.width * image.height // game.PATCH**2}


def screen(size, box):
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=(230, 20, 20))
    return image


def item(n, size, box, ui_type="icon", group="Dev"):
    return {"id": f"app_{n}", "instruction": "press the red button", "bbox": list(box), "img_size": list(size),
            "ui_type": ui_type, "group": group, "application": "app", "img_filename": f"{n}.png"}


def test_a_click_hits_inside_the_box_and_on_its_edge():
    box = [10, 20, 30, 40]
    assert ssp.hit((10, 20), box) and ssp.hit((30, 40), box) and ssp.hit((15.5, 33.2), box)
    assert not ssp.hit((9.9, 25), box) and not ssp.hit((15, 40.1), box) and not ssp.hit(None, box)


@pytest.mark.parametrize("text, point", [("(192, 297)", (192, 297)), ("(12.5,-3)", (12.5, -3)),
                                         ("x=7 y=8 z=9", (7, 8)), ("(42)", None), ("", None)])
def test_the_first_two_numbers_are_the_click(text, point):
    assert ssp.parse_point(text) == point


@pytest.mark.parametrize("size", SIZES)
def test_game_views_map_as_the_game_does(size):
    for path in ((), (5,), (1, 9), (3, 7, 2)):
        view = ssp.game_view(size, path)
        assert view.shown == game.render_size(size)
        for shown_point in ((0, 0), (123.4, 56.7), view.shown):
            assert view.to_screen(shown_point) == pytest.approx(game.to_screen(size, path, shown_point))


@pytest.mark.parametrize("size", SIZES)
def test_the_full_view_is_the_whole_screen_within_4096_pixels(size):
    view = ssp.full_view(size)
    assert view.box == (0, 0, *size)
    assert max(view.shown) <= ssp.MAX_SIDE and all(side % game.PATCH == 0 for side in view.shown)
    assert abs(view.shown[0] / view.shown[1] - size[0] / size[1]) < 0.02 * size[0] / size[1]
    if max(size) <= ssp.MAX_SIDE:
        assert all(abs(a - b) <= game.PATCH / 2 for a, b in zip(view.shown, size, strict=True))
    assert view.to_screen(view.shown) == pytest.approx(size)


@pytest.mark.parametrize("policy, size, box", [("single", (3840, 2160), (1000, 600, 1060, 640)),
                                               ("full", (5120, 2880), (4000, 2500, 4030, 2520)),
                                               ("oracle-zoom", (3840, 2160), (1000, 1000, 1028, 1028)),
                                               ("think", (5120, 2880), (4000, 2500, 4030, 2520))])
def test_a_perfect_clicker_hits_through_each_policy(policy, size, box):
    clicker = MarkerClicker()
    played = ssp.POLICIES[policy](clicker, screen(size, box), item(0, size, box), 3, 100)
    assert ssp.hit(played["point"], box), played
    assert all(seen["passes"] == 3 for seen in clicker.seen)
    assert [seen["seed"] for seen in clicker.seen] == list(range(100, 100 + len(played["calls"])))
    expected = {"single": game.render_size(size), "full": ssp.full_view(size).shown,
                "think": ssp.full_view(size).shown}.get(policy, game.render_size(size))
    assert all(seen["size"] == expected for seen in clicker.seen)
    thinks = {"think": True, "max_new_tokens": ssp.THINK_MAX_NEW_TOKENS} if policy == "think" else {}
    assert all(seen["options"] == thinks for seen in clicker.seen)


@pytest.mark.parametrize("reply, answer, point", [
    ("<|content_thinking|>Maybe (10, 20), or (30, 40).<|end_message|><|message_model|><|content_text|>(192, 297)"
     "<|end_message|><|content_model_end_sampling|>", "(192, 297)", (192, 297)),
    ("<|content_thinking|>x<|end_message|><|message_model|><|content_text|>[12.5, -3]<|content_model_end_sampling|>",
     "[12.5, -3]", (12.5, -3)),
    ("<|content_text|>first (1, 2), then ( 3 , 4 )<|end_message|>", "first (1, 2), then ( 3 , 4 )", (3, 4)),
    ("<|content_thinking|>x<|end_message|><|message_model|><|content_text|>x=7 y=8<|end_message|>", "x=7 y=8", None),
    ("<|content_thinking|>It is at (5, 6) and the", None, None)])  # cut at the cap inside its thinking
def test_a_reply_with_reasoning_clicks_on_the_last_point_after_its_thinking(reply, answer, point):
    assert ssp.think_answer(reply) == (answer, point)


def test_a_reply_with_reasoning_is_prompted_and_read_through_a_real_answers_call():
    torch = pytest.importorskip("torch")
    vocab = {1: "<|content_thinking|>", 2: "The red button. (9, 9)", 3: "<|end_message|>", 4: "<|message_model|>",
             5: "<|content_text|>", 6: "(40, 50)", ssp.STOP_ID: "<|content_model_end_sampling|>"}
    seen = {}

    class Processor:
        image_token_id = 99
        tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **_: "".join(vocab[i] for i in ids))

        def apply_chat_template(self, messages, **options):
            seen["template"] = options
            effort = options.get("reasoning_effort", 0.9)
            return f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_user|>"

        def __call__(self, images, text, return_tensors):
            seen["prompt"] = text[0]
            return {"input_ids": torch.tensor([[7, 99, 99, 8]] * len(text)), "pixel_values": torch.zeros(len(text), 3)}

    class TextModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(4))
            self.config = SimpleNamespace(num_hidden_layers=4, loop_layer_index_start=1, loop_layer_index_end=3)

    class Model:
        device, dtype = "cpu", torch.float32

        def generate(self, input_ids, pixel_values, max_new_tokens, **options):
            seen["max_new_tokens"] = max_new_tokens
            reply = [1, 2, 3, 4, 5, 6, ssp.STOP_ID][:max_new_tokens]
            order = [0, *[1, 2] * text_model.config.loop_num_passes, 3]  # the layers one forward calls
            for _ in reply:
                for n in order:
                    text_model.layers[n](input_ids)
            return torch.cat([input_ids, torch.tensor([reply] * len(input_ids))], 1)

    text_model = TextModel()
    clicker = ssp.Clicker(Model(), Processor(), text_model)
    reply = clicker.answer(Image.new("RGB", (80, 40)), "press it", 3, 0)
    assert seen["template"] == {"tokenize": False, "reasoning_effort": "none"} and seen["prompt"].endswith(ssp.PREFILL)
    assert seen["max_new_tokens"] == ssp.MAX_NEW_TOKENS and "no_answer" not in reply
    reply = clicker.answers(Image.new("RGB", (80, 40)), "press it", 3, 0, think=True, max_new_tokens=100)[0]
    assert seen["template"] == {"tokenize": False} and seen["prompt"].endswith("<|message_user|>" + ssp.THINK_PREFILL)
    assert seen["max_new_tokens"] == 100 and reply["effort"] == "0.9"
    assert (reply["point"], reply["text"], reply["no_answer"], reply["stopped"], reply["new_tokens"]) == (
        (40, 50), "(40, 50)", False, True, 7)
    cut = clicker.answers(Image.new("RGB", (80, 40)), "press it", 3, 0, think=True, max_new_tokens=3)[0]
    assert (cut["point"], cut["no_answer"], cut["stopped"], cut["new_tokens"]) == (None, True, False, 3)


def test_the_summary_counts_the_length_and_the_missing_answers_of_replies_with_reasoning():
    def row(n, point, tokens):
        call = {"point": point, "stopped": point is not None, "new_tokens": tokens, "no_answer": point is None}
        return {"id": f"a{n}", "ui_type": "text", "group": "Dev", "hit": point is not None, "image_tokens": 10,
                "seconds": 2.0, "wall_seconds": 2.5, "calls": [call]}

    rows = [row(0, (1, 1), 300), row(1, None, 2048), row(2, (5, 5), 400)]
    cost = ssp.summarize({0: rows}, 3, ("ui_type", "group"))["cost"]
    assert cost["no_answer"] == 1 and cost["new_tokens_per_item"] == 916.0 and cost["unstopped_calls"] == 1
    plain = ssp.summarize({0: [{**row(0, (1, 1), 3), "calls": [{"point": (1, 1), "stopped": True}]}]}, 1,
                          ("ui_type", "group"))
    assert "no_answer" not in plain["cost"] and "new_tokens_per_item" not in plain["cost"]


def test_oracle_zoom_looks_at_the_teachers_views_and_clicks_on_the_last():
    size, box = (3840, 2160), (1000, 1000, 1028, 1028)
    played = ssp.POLICIES["oracle-zoom"](MarkerClicker(), screen(size, box), item(0, size, box), 3, 0)
    paths = [list(path) for path, _ in game.teacher(size, box)]
    assert [call["path"] for call in played["calls"]] == paths and len(paths) == 4
    assert played["point"] == played["calls"][-1]["point"]
    assert all(call["view"] == pytest.approx(game.window(size, call["path"]), abs=0.01) for call in played["calls"])
    assert "oracle-zoom" in ssp.DIAGNOSTICS and not {"single", "full"} & ssp.DIAGNOSTICS


def test_oracle_zoom_plays_to_the_part_of_a_box_on_the_screen():
    size, box = (3840, 2160), (3820, 1000, 3850, 1028)  # past the right edge, as a few benchmark boxes are
    played = ssp.POLICIES["oracle-zoom"](MarkerClicker(), screen(size, box), item(0, size, box), 3, 0)
    on_screen = game.teacher(size, (3820, 1000, 3840, 1028))
    assert [call["path"] for call in played["calls"]] == [list(path) for path, _ in on_screen]


def test_item_seeds_depend_on_the_seed_and_the_item_only():
    assert ssp.item_seed(0, "a_1") == ssp.item_seed(0, "a_1")
    assert len({ssp.item_seed(s, i) for s in range(3) for i in ("a_1", "a_2", "b_1")}) == 9


def test_select_takes_ids_in_their_order_then_the_limit():
    items = [item(n, (100, 100), (0, 0, 10, 10)) for n in range(5)]
    assert [i["id"] for i in ssp.select(items, None, 2)] == ["app_0", "app_1"]


def test_select_reads_an_ids_file(tmp_path):
    items = [item(n, (100, 100), (0, 0, 10, 10)) for n in range(5)]
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(["app_3", "app_1", "app_4"]))
    assert [i["id"] for i in ssp.select(items, str(ids), 2)] == ["app_3", "app_1"]
    ids.write_text(json.dumps(["app_3", "nope"]))
    with pytest.raises(AssertionError):
        ssp.select(items, str(ids), None)


def marked_items(count, size=(1920, 1080)):
    items = [item(n, size, (100 * n, 100, 100 * n + 80, 160)) for n in range(1, count + 1)]
    images = {i["id"]: screen(size, i["bbox"]) for i in items}
    return items, lambda i: images[i["id"]]


def test_a_rerun_plays_only_the_items_not_done(tmp_path):
    items, open_image = marked_items(4)
    clicker = MarkerClicker()
    ssp.run_seed(clicker, ssp.POLICIES["single"], items[:2], 3, 0, tmp_path, open_image=open_image)
    with (tmp_path / "rows-s0.jsonl").open("a") as handle:
        handle.write('{"id": "app_3", "trunc')  # a run stopped while writing its last row
    assert ssp.run_seed(clicker, ssp.POLICIES["single"], items, 3, 0, tmp_path, open_image=open_image)
    rows = [json.loads(line) for line in (tmp_path / "rows-s0.jsonl").read_text().splitlines()]
    assert [row["id"] for row in rows] == ["app_1", "app_2", "app_3", "app_4"] and len(clicker.seen) == 4
    assert all(row["hit"] and row["calls"][0]["hit"] for row in rows)
    assert rows[0]["image_tokens"] == clicker.seen[0]["size"][0] * clicker.seen[0]["size"][1] // game.PATCH**2


def test_shards_of_a_seed_split_its_items_and_add_up(tmp_path):
    items, open_image = marked_items(5)
    ssp.run_seed(MarkerClicker(), ssp.POLICIES["single"], items[:1], 3, 1, tmp_path, open_image=open_image)
    for k in range(2):
        ssp.run_seed(MarkerClicker(), ssp.POLICIES["single"], items, 3, 1, tmp_path, (k, 2), open_image)
    shard0 = [json.loads(line)["id"] for line in (tmp_path / "rows-s1-shard0of2.jsonl").read_text().splitlines()]
    assert shard0 == ["app_3", "app_5"]  # app_1, its first item, was done before
    assert sorted(ssp.seed_rows(tmp_path, 1)) == [i["id"] for i in items] and not ssp.seed_rows(tmp_path, 0)


def test_a_run_stops_at_its_time_limit(tmp_path):
    items, open_image = marked_items(3)
    assert not ssp.run_seed(MarkerClicker(), ssp.POLICIES["single"], items, 3, 0, tmp_path, open_image=open_image,
                            stop_at=0)
    assert not ssp.seed_rows(tmp_path, 0)


def rows_for(seed, hits_text, hits_icon):
    rows = []
    for ui_type, hits in (("text", hits_text), ("icon", hits_icon)):
        for n, h in enumerate(hits):
            rows.append({"id": f"{ui_type}_{n}", "hit": h, "ui_type": ui_type, "group": "CAD" if n % 2 else "Dev",
                         "image_tokens": 960, "seconds": 1.0, "wall_seconds": 1.5,
                         "calls": [{"point": (1, 1) if h else None, "stopped": True}]})
    return rows


def test_the_summary_averages_over_the_seeds_that_finished():
    rows_by_seed = {0: rows_for(0, [1, 1, 0, 0], [1, 0]), 1: rows_for(1, [1, 1, 1, 0], [0, 0]),
                    2: rows_for(2, [1], [])}
    summary = ssp.summarize(rows_by_seed, 6, ("ui_type", "group"))
    assert summary["complete_seeds"] == [0, 1]
    assert summary["per_seed"][0]["overall"] == {"n": 6, "hits": 3, "acc": 50.0}
    assert summary["per_seed"][1]["ui_type"]["text"] == {"n": 4, "hits": 3, "acc": 75.0}
    assert summary["per_seed"][2]["overall"]["n"] == 1
    overall = summary["over_seeds"]["overall"]
    assert overall["mean"] == 50.0 and overall["std"] == 0.0 and overall["seeds"] == 2
    icon = summary["over_seeds"]["ui_type"]["icon"]
    assert (icon["mean"], icon["min"], icon["max"], icon["std"]) == (25.0, 0.0, 50.0, 35.36)
    assert set(summary["over_seeds"]["group"]) == {"CAD", "Dev"}
    assert summary["cost"]["seconds_per_item"] == 1.0 and summary["cost"]["unparsed_calls"] == 6


def test_the_same_command_keeps_each_models_results_separate(monkeypatch, tmp_path):
    outputs = []
    monkeypatch.setattr(ssp, "load_source", lambda *_: SimpleNamespace(items=[], keys=()))
    monkeypatch.setattr(ssp, "report", lambda out, *_: outputs.append(out))
    for name in ["org/model", "user/adapter"]:
        monkeypatch.setattr("sys.argv", ["eval", "--report", "--model", name, "--out-root", str(tmp_path)])
        ssp.main()
    assert outputs == [tmp_path.resolve() / "model", tmp_path.resolve() / "adapter"]


def test_results_stay_outside_the_repository(monkeypatch):
    monkeypatch.setattr("sys.argv", ["screenspot_pro.py", "--report", "--out", str(ssp.REPO / "competition" / "x")])
    with pytest.raises(SystemExit, match="inside the repository"):
        ssp.main()


def write_episodes(tmp_path, monkeypatch):
    """An episodes file of five targets in two applications, each on a canvas of its own tile and one plain tile drawn
    at 0.75 of its size, with the target drawn red; GroundCUA reads are pointed at the tiles on disk."""
    monkeypatch.setattr(ssp.trainset_builder(), "fetch", lambda path, cache: str(tmp_path / path))
    (tmp_path / "images").mkdir()
    Image.new("RGB", (600, 400), "white").save(tmp_path / "images" / "plain.png")
    games = []
    for n, app in enumerate(["Calc", "Calc", "Calc", "Bash", "Bash"]):
        box = (100 + 40 * n, 120, 160 + 40 * n, 150)
        screen((800, 600), box).save(tmp_path / "images" / f"t{n}.png")
        tiles = [{"image": f"images/t{n}.png", "app": app, "offset": [0, 0], "size": [800, 600],
                  "source_size": [800, 600]},
                 {"image": "images/plain.png", "app": "Other", "offset": [800, 100], "size": [450, 300],
                  "source_size": [600, 400]}]
        canvas = {"id": f"c{n}", "layout": "2x1", "size": [1250, 600], "background": [24, 64, 112], "tiles": tiles,
                  "target_tile": 0}
        whole = {"id": f"dev-{n}-whole", "app": app, "instruction": "press the red button", "canvas": canvas,
                 "target": {"box": list(box), "icon_like": n % 2 == 0}, "start": "whole"}
        games += [whole, {**whole, "id": f"dev-{n}-inside", "start": "inside"}]
    path = tmp_path / "episodes_dev.jsonl"
    path.write_text("".join(json.dumps(g) + "\n" for g in games))
    return path


def test_episode_targets_are_scored_once_each_spread_over_applications(tmp_path, monkeypatch):
    source = ssp.load_source(str(write_episodes(tmp_path, monkeypatch)), "cache")
    assert source.keys == ("icon_like", "application") and len(source.items) == 5
    assert sorted(i["id"] for i in source.items) == [f"dev-{n}" for n in range(5)]
    assert [i["application"] for i in source.items] == ["Bash", "Calc", "Bash", "Calc", "Calc"]
    assert source.revision == ssp.load_source(str(tmp_path / "episodes_dev.jsonl"), "cache").revision


def test_a_perfect_clicker_hits_every_rebuilt_canvas(tmp_path, monkeypatch):
    source = ssp.load_source(str(write_episodes(tmp_path, monkeypatch)), "cache")
    assert source.open_image(source.items[0]).size == (1250, 600)
    for policy in ("single", "full", "oracle-zoom", "zoom"):
        out = tmp_path / policy
        out.mkdir()
        ssp.run_seed(MarkerClicker(), ssp.POLICIES[policy], source.items, 3, 0, out, open_image=source.open_image)
        rows = list(ssp.seed_rows(out, 0).values())
        assert len(rows) == 5 and all(row["hit"] for row in rows), policy
        summary = ssp.summarize({0: rows}, 5, source.keys)
        assert summary["per_seed"][0]["application"]["Calc"] == {"n": 3, "hits": 3, "acc": 100.0}
        assert summary["per_seed"][0]["icon_like"][True]["n"] == 3


class ScriptedClicker(MarkerClicker):
    """Plays the first tokens of `script` in turn, as a model under the game's limits would: a scripted token the
    limits forbid gives way to `(`, or else to `=`, as the mask leaves the likeliest allowed token. A click clicks the
    red target as `MarkerClicker` does."""

    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    def answer(self, image, instruction, passes, seed, first=None):
        click = super().answer(image, instruction, passes, seed, first)
        wanted = self.script.pop(0)
        token = next(t for t in (wanted, "(", "=") if t not in first.forbidden
                     and (first.allowed is None or t in first.allowed))
        self.seen[-1]["token"] = token
        if token not in ssp.MOVES:
            return click
        return {**click, "text": token, "first": token, "point": None}


def play_zoom(script, size=(3840, 2160), box=(1000, 1000, 1028, 1028), **options):
    clicker = ScriptedClicker(script)
    played = ssp.POLICIES["zoom"](clicker, screen(size, box), item(0, size, box), 3, 50, **options)
    return played, clicker


def test_the_game_limits_the_first_token():
    size = (3840, 2160)
    whole = ssp.zoom_limits(size, (), 1, 1, None, None)
    assert whole.forbidden >= ssp.SIDES and not ssp.ZOOMS & whole.forbidden and "=" not in whole.forbidden
    assert whole.allowed is None and whole.stop_after == ssp.MOVES
    assert ssp.zoom_limits(size, (5,), 1, game.MAX_PASSES, None, None).forbidden == ssp.MOVES  # the last pass clicks
    deepest = (1,) * game.max_depth(size)
    assert ssp.zoom_limits(size, deepest, 1, 2, None, None).forbidden >= ssp.ZOOMS
    sideways = ssp.zoom_limits(size, (5,), 1, 2, 3, None).forbidden
    assert sideways & ssp.SIDES == {"E", "C"}  # not the current window, not back to the one just left
    assert "=" in ssp.zoom_limits(size, (5,), ssp.MAX_LOOKS, 4, None, None).forbidden
    early = ssp.zoom_limits(size, (5,), 1, 2, None, 2)
    assert early.allowed == ssp.MOVES and "=" not in early.forbidden  # before its second look: no click
    at_it = ssp.zoom_limits(size, (5,), 2, 3, None, 2)
    assert "=" in at_it.forbidden and at_it.allowed is None  # at its second look: a click or a move, no third look
    assert ssp.zoom_limits(size, (5,), 1, 4, None, 3).forbidden >= ssp.ZOOMS | ssp.SIDES  # 4 + 3 passes > 6


def test_zoom_plays_the_teachers_moves_and_hits():
    size, box = (3840, 2160), (1000, 1000, 1028, 1028)
    taught = game.teacher(size, box, again=1)
    script = [moves_text(move) for _, move in taught]
    played, clicker = play_zoom(script, size, box)
    assert played["moves"] == [move for _, move in taught] and ssp.hit(played["point"], box)
    assert [c["path"] for c in played["calls"]] == [list(path) for path, _ in taught]
    assert [s["passes"] for s in clicker.seen] == [c["looks"] for c in played["calls"]] == [1, 1, 1, 1, 2]
    assert [s["seed"] for s in clicker.seen] == [50, 51, 52, 53, 54]
    assert played["passes"] == 5 and played["loop_passes"] == 6 and not played["lost"]
    assert all(c["in_view"] for c in played["calls"])


def moves_text(move):
    return "(" if move == "click" else ssp.moves.text_of(move)


def test_a_sideways_step_finds_a_lost_target_and_cannot_go_back():
    size, box = (3840, 2160), (300, 300, 340, 330)  # in window 1 of the whole screen, not in window 9
    played, clicker = play_zoom(["9", "A", "I", "("], size, box)  # "I" would go back to window 9
    assert played["moves"] == ["zoom:9", "side:1", "click"] and clicker.seen[2]["token"] == "("
    assert [c["in_view"] for c in played["calls"]] == [True, False, True] and played["calls"][2]["path"] == [1]
    assert {"A", "I"} <= clicker.seen[2]["first"].forbidden  # the current window and the one just left
    assert ssp.hit(played["point"], box) and not played["lost"]


def test_a_lost_target_is_told_apart_from_a_missed_click():
    size, box = (3840, 2160), (300, 300, 340, 330)
    played, _ = play_zoom(["9", "("], size, box)
    assert played["lost"] and not ssp.hit(played["point"], box)
    row = {"id": "a", "hit": False, "ui_type": "icon", "group": "Dev", "image_tokens": 1, "seconds": 1.0,
           "wall_seconds": 1.0, "calls": played["calls"], **{k: v for k, v in played.items() if k != "calls"}}
    summary = ssp.summarize({0: [row]}, 1, ("ui_type", "group"))
    assert summary["cost"]["game"]["lost_target"] == 1 and summary["cost"]["game"]["missed_click"] == 0
    assert summary["cost"]["game"]["moves"] == {"zoom": 1, "click": 1}


def test_the_last_pass_clicks_whatever_the_model_wants():
    played, clicker = play_zoom(["5", "=", "=", "5", "=", "="])  # the sixth "=" gives way to a click
    assert played["moves"] == ["zoom:5", "again", "again", "zoom:5", "again", "click"]
    assert clicker.seen[-1]["token"] == "(" and played["passes"] == game.MAX_PASSES


def test_fixed_looks_click_on_exactly_that_look():
    played, clicker = play_zoom(["(", "(", "("], looks="2")  # the first click gives way to a look again
    assert played["moves"] == ["again", "click"] and [s["passes"] for s in clicker.seen] == [1, 2]
    played, _ = play_zoom(["(", "("], looks="1")
    assert played["moves"] == ["click"]


def test_greedy_moves_ask_for_the_likeliest_allowed_token():
    _, clicker = play_zoom(["("], moves_by="greedy")
    assert clicker.seen[0]["first"].greedy


def test_the_first_token_hooks_hold_a_real_generate_to_the_limits():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=40)).eval()
    names = {c: i for i, c in enumerate("()=123456789ABCDEFGHI")}
    PAD = 39  # noqa: N806 - generate would mask this id in an input without an attention mask
    prompt = torch.tensor([[30, 31, 32]])

    def generate(first, seed, sample=True):
        limit, stop = ssp.first_token_hooks(first, prompt.shape[1], names.__getitem__)
        torch.manual_seed(seed)
        drawn = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample else {"do_sample": False}
        out = model.generate(prompt, **drawn, max_new_tokens=5, logits_processor=[limit], stopping_criteria=[stop],
                             pad_token_id=PAD)
        return out[0, prompt.shape[1]:].tolist()

    moves_only = ssp.FirstToken(forbidden=frozenset("1"), allowed=frozenset("12="), stop_after=ssp.MOVES)
    firsts = [generate(moves_only, seed) for seed in range(40)]
    assert {ids[0] for ids in firsts} <= {names["2"], names["="]} and all(len(ids) == 1 for ids in firsts)
    clicks = [generate(ssp.FirstToken(forbidden=ssp.MOVES, stop_after=ssp.MOVES), seed) for seed in range(40)]
    assert not {ids[0] for ids in clicks} & {names[t] for t in ssp.MOVES} and any(len(ids) > 1 for ids in clicks)
    with torch.no_grad():
        logits = model(prompt).logits[0, -1]
    best = max("12=", key=lambda t: logits[names[t]])
    greedy = ssp.FirstToken(allowed=frozenset("12="), greedy=True, stop_after=ssp.MOVES)
    assert {generate(greedy, seed)[0] for seed in range(10)} == {names[best]}
    # a batch of rows: each row whose first token is a move ends there, the others go on
    limit, stop = ssp.first_token_hooks(ssp.FirstToken(allowed=frozenset("1("), stop_after=ssp.MOVES),
                                        prompt.shape[1], names.__getitem__)
    torch.manual_seed(3)
    batch = prompt.repeat(16, 1)
    out = model.generate(batch, attention_mask=torch.ones_like(batch), do_sample=True, top_k=0, max_new_tokens=5,
                         logits_processor=[limit], stopping_criteria=[stop], pad_token_id=PAD)[:, prompt.shape[1]:]
    moved, clicked = out[out[:, 0] == names["1"]], out[out[:, 0] == names["("]]
    assert len(moved) and len(clicked) and len(moved) + len(clicked) == 16
    assert (moved[:, 1:] == PAD).all() and (clicked[:, 1:] != PAD).any()
    # a greedy click: the first token is still drawn under the limits, and the rest is the argmax after it
    greedy_rest = [generate(ssp.FirstToken(forbidden=ssp.MOVES), seed, sample=False) for seed in range(40)]
    firsts = {ids[0] for ids in greedy_rest}
    assert len(firsts) > 1 and not firsts & {names[t] for t in ssp.MOVES}
    for ids in greedy_rest:
        given = torch.tensor([[30, 31, 32, ids[0]]])
        rest = model.generate(given, attention_mask=torch.ones_like(given), do_sample=False, max_new_tokens=4,
                              pad_token_id=PAD)
        assert ids[1:] == rest[0, 4:].tolist()


def test_the_prompt_is_the_one_training_rows_use():
    import ast

    source = (ssp.REPO / "competition" / "jobs" / "varloop_passes_base.py").read_text()
    prompt = next(node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                  and getattr(node.targets[0], "id", None) == "PROMPT")
    assert ast.literal_eval(prompt) == ssp.PROMPT  # competition/train/rows.py imports it from there


def test_the_nearest_window_takes_the_lowest_index_on_a_tie():
    size = (3840, 2160)
    assert ssp.nearest_window(size, (), (1920, 1080)) == 5 and ssp.nearest_window(size, (), (0, 0)) == 1
    assert ssp.nearest_window(size, (), (1440, 540)) == 1  # as near window 1's centre as window 2's
    assert ssp.nearest_window(size, (9,), (3839, 2159)) == 9


def test_click_zoom_follows_the_models_own_clicks():
    size, box = (3840, 2160), (1000, 1000, 1028, 1028)
    clicker = MarkerClicker()
    played = ssp.POLICIES["click-zoom"](clicker, screen(size, box), item(0, size, box), 3, 10, looks="2", depth=2)
    assert [m.split(":")[0] for m in played["moves"]] == ["zoom", "zoom", "click"] and ssp.hit(played["point"], box)
    assert [s["passes"] for s in clicker.seen] == [2, 2, 2] and played["passes"] == 6 and not played["lost"]
    assert [s["seed"] for s in clicker.seen] == [10, 11, 12] and clicker.seen[0]["first"] is None
    first_zoom = int(played["moves"][0].split(":")[1])
    assert first_zoom == ssp.nearest_window(size, (), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    with pytest.raises(SystemExit):
        ssp.POLICIES["click-zoom"](clicker, screen(size, box), item(0, size, box), 3, 10, looks="2", depth=3)


def test_click_zoom_stops_at_the_deepest_view():
    size, box = (1280, 720), (600, 300, 640, 330)
    played = ssp.POLICIES["click-zoom"](MarkerClicker(), screen(size, box), item(0, size, box), 3, 0, looks="1",
                                        depth=5)
    assert len(played["moves"]) == game.max_depth(size) + 1 and played["moves"][-1] == "click"


def test_zoom_keeps_count_the_zooms_that_held_the_target():
    def call(depth, move, in_view):
        return {"path": [1] * depth, "move": move, "in_view": in_view}

    rows = [{"calls": [call(0, "zoom:1", True), call(1, "zoom:2", True), call(2, "click", True)]},
            {"calls": [call(0, "zoom:1", True), call(1, "side:2", False), call(1, "click", True)]},
            {"calls": [call(0, "zoom:3", False), call(1, "click", False)]}]
    assert ssp.zoom_keeps(rows) == {0: {"zooms": 2, "kept": 0.5}, 1: {"zooms": 1, "kept": 1.0}}


@pytest.mark.parametrize("sample", [False, True])
def test_click_zoom_can_forbid_the_move_tokens_of_a_trained_model(sample):
    size, box = (3840, 2160), (1000, 1000, 1028, 1028)
    clicker = MarkerClicker()
    clicker.sample = sample
    played = ssp.POLICIES["click-zoom"](clicker, screen(size, box), item(0, size, box), 3, 0, looks="1", depth=2,
                                        forbid_moves=True)
    assert all(seen["first"].forbidden == ssp.MOVES and seen["first"].allowed is None for seen in clicker.seen)
    assert all(seen["first"].greedy == (not sample) for seen in clicker.seen)
    assert ssp.hit(played["point"], box) and len(clicker.seen) == 3


def test_a_model_that_is_an_adapter_stands_for_its_base(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "some/base"}))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert ssp.resolve_model(str(adapter), None) == ("some/base", str(adapter))
    assert ssp.resolve_model(str(plain), None) == (str(plain), None)
    assert ssp.resolve_model(str(plain), str(adapter)) == (str(plain), str(adapter))


def test_the_default_play_is_the_one_each_score_was_measured_with():
    assert ssp.default_play(True) == {"policy": "zoom", "looks": "model", "moves_by": "greedy", "click": "greedy"}
    assert ssp.default_play(False) == {"policy": "click-zoom", "depth": 2, "looks": "2", "click": "greedy"}
    assert ssp.default_play(True) is not ssp.POST_TRAINED  # a copy: a caller may change it

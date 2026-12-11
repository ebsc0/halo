"""CPU tests of the GRPO sampler: the returns of a group, one greedy game per distinct state, the prompts that
`rows.py` writes, the refusal of development targets and the merged stats. A scripted policy stands in for the model.
`pytest competition/train/test_groups.py`"""

import json

import groups
import pytest
from PIL import Image, ImageDraw

ssp, game = groups.ssp, groups.game
SIZE, BOX = (3840, 2160), (1900, 1060, 1940, 1100)  # in window 5 of the whole screen, not in window 1


def centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class ScriptedPolicy:
    """Draws the answers `script[0]`, `script[1]`, ... at the sampled draws of a game's states: `(hit)` clicks the
    target's centre, `(miss)` the screen's corner, any other text is a move. Played greedily, it clicks the target's
    centre when its view holds the target and the screen's corner when not."""

    def __init__(self, script):
        self.script, self.greedy_calls = list(script), []

    def looks(self, image, view, instruction, passes, seed, first, n, sample):
        if not sample:
            self.greedy_calls.append(view.box)
            return [reply("(hit)" if game.holds(view.box, BOX) else "(miss)")]
        drawn = self.script.pop(0)
        assert len(drawn) == n and not {text[0] for text in drawn} & first.forbidden, (drawn, first.forbidden)
        return [reply(text) for text in drawn]


def reply(text):
    point = {"(hit)": centre(BOX), "(miss)": (0.0, 0.0)}.get(text)
    return {"first": text[0], "text": text, "point": point}


def episodes(tmp_path, monkeypatch, split="train"):
    monkeypatch.setattr(ssp.trainset_builder(), "fetch", lambda path, cache: str(tmp_path / path))
    (tmp_path / "images").mkdir()
    shot = Image.new("RGB", SIZE, "white")
    ImageDraw.Draw(shot).rectangle(BOX, fill=(230, 20, 20))
    shot.save(tmp_path / "images" / "t.png")
    canvas = {"id": "c", "layout": "1x1", "size": list(SIZE), "background": [0, 0, 0], "target_tile": 0,
              "tiles": [{"image": "images/t.png", "app": "Calc", "offset": [0, 0], "size": list(SIZE),
                         "source_size": list(SIZE)}]}
    one = {"id": f"{split}-abc-whole", "app": "Calc", "instruction": "press it", "canvas": canvas,
           "target": {"box": list(BOX), "icon_like": True}, "start": "whole"}
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(one) + "\n" + json.dumps({**one, "id": f"{split}-abc-inside", "start": "inside"}) + "\n")
    return str(path)


def play(tmp_path, monkeypatch, script, group=5):
    targets, source = groups.training_targets(episodes(tmp_path, monkeypatch), None, 40, 0)
    policy = ScriptedPolicy(script)
    out = tmp_path / "out"
    played = groups.play(policy, targets[0], source.open_image(targets[0]), 0, out, group, 0.02)
    return played, policy, out


def test_a_group_returns_clicks_and_greedy_games_once_per_state(tmp_path, monkeypatch):
    played, policy, out = play(tmp_path, monkeypatch, [["5", "(hit)", "(miss)", "1", "5"], ["(hit)"] * 5])
    one, two = played["states"]
    assert one["moves"] == ["zoom:5", "click", "click", "zoom:1", "zoom:5"]
    assert one["returns"] == [0.96, 0.98, -0.02, -0.04, 0.96] and one["kept"]
    assert len(policy.greedy_calls) == 2  # window 5 and window 1, each played once
    assert two["path"] == [5] and two["returns"] == [0.96] * 5 and not two["kept"]  # all equal: dropped
    assert played["moves"] == ["zoom:5", "click"] and played["hit"] and not policy.script


def test_prompts_are_the_rows_that_training_reads(tmp_path, monkeypatch):
    played, _, out = play(tmp_path, monkeypatch, [["=", "(hit)", "(hit)"], ["(hit)", "5", "(miss)"]], group=3)
    one, two = (state["group"] for state in played["states"])
    text = ssp.PROMPT.format(instruction="press it", w=game.render_size(SIZE)[0], h=game.render_size(SIZE)[1])
    assert one["prompt"] == [{"role": "user", "content": [
        {"type": "image", "image": f"{out}/views/train-abc/whole.png"}, {"type": "text", "text": text}]}]
    images = [part.get("image") for part in two["prompt"][0]["content"]]
    assert images == [f"{out}/views/train-abc/whole.png"] * 2 + [None]  # the view once per look
    assert two["completions"][1] == [{"role": "assistant", "content": [{"type": "text", "text": "5"}]}]
    assert set(one) == {"id", "prompt", "completions", "rewards"} and played["states"][1]["looks"] == 2
    shown = Image.open(out / "views" / "train-abc" / "whole.png")
    assert shown.size == game.render_size(SIZE)


def test_development_targets_are_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="outside the training split"):
        groups.training_targets(episodes(tmp_path, monkeypatch, split="dev"), None, 40, 0)


def test_the_merge_keeps_the_groups_that_teach_and_counts_the_rest(tmp_path, monkeypatch):
    played, _, out = play(tmp_path, monkeypatch, [["5", "(hit)", "(miss)", "1", "5"], ["(hit)"] * 5])
    (out / "targets-shard0of1.jsonl").write_text(json.dumps(played) + "\n")
    stats = groups.merge(out)
    kept = [json.loads(line) for line in (out / "groups.jsonl").read_text().splitlines()]
    assert len(kept) == 1 and kept[0]["rewards"] == [0.96, 0.98, -0.02, -0.04, 0.96]
    assert stats["groups_kept"] == 1 and stats["groups_dropped"] == 1 and stats["states"] == 2
    assert stats["moves_drawn"] == {"click": 7, "zoom": 3}
    assert stats["mean_return_by_move"]["zoom"] == round((0.96 - 0.04 + 0.96) / 3, 4)
    assert stats["states_with_the_target_lost"] == 0.0 and stats["game_hit"] == 1.0


def test_views_are_named_where_training_reads_them(tmp_path, monkeypatch):
    targets, source = groups.training_targets(episodes(tmp_path, monkeypatch), None, 40, 0)
    out = tmp_path / "local"
    played = groups.play(ScriptedPolicy([["(hit)"] * 3]), targets[0], source.open_image(targets[0]), 0, out, 3, 0.02,
                         image_root="/mnt/halo/rl/r9")
    image = played["states"][0]["group"]["prompt"][0]["content"][0]["image"]
    assert image == "/mnt/halo/rl/r9/views/train-abc/whole.png"
    assert (out / "views" / "train-abc" / "whole.png").exists()
    (out / "targets-shard0of1.jsonl").write_text(json.dumps(played) + "\n")
    groups.merge(out, tmp_path / "merged")
    assert (tmp_path / "merged" / "stats.json").exists() and not (out / "stats.json").exists()

"""Audit invariants: compare by id, count misses once, never filter a close string out of the search."""

import gzip
import json
import random
from difflib import SequenceMatcher

import paired
import pytest


def test_partial_visibility_is_not_a_miss_when_the_click_lands(tmp_path):
    item = {"bbox": [45, 5, 60, 35], "img_size": [100, 100]}
    row = {"id": "x", "seed": 0, "bbox": item["bbox"], "size": item["img_size"], "hit": True, "lost": True,
           "calls": [{"path": [1], "shown": [200, 200], "text": "(192, 80)", "new_tokens": 7}],
           "point": [48, 20], "seconds": 1.0}
    with gzip.open(tmp_path / "rows-s0.jsonl.gz", "wt") as f:
        f.write(json.dumps(row))
    data = paired.score(tmp_path, {"x": item})
    desc = paired.describe(data.values())
    assert desc["hits"] == desc["hits_not_contained"] == 1
    assert desc["miss_contained"] == desc["miss_not_contained"] == 0
    with pytest.raises(ValueError, match="mismatched item"):
        paired.score(tmp_path, {"x": {**item, "bbox": [46, 5, 60, 35]}})


def test_two_side_steps_in_one_game_can_recover_the_box_but_miss_the_click():
    calls = [{"path": [], "move": "zoom:1", "in_view": True, "looks": 1},
             {"path": [1], "move": "side:2", "in_view": False, "looks": 1},
             {"path": [2], "move": "side:3", "in_view": False, "looks": 1},
             {"path": [3], "move": "again", "in_view": True, "looks": 1},
             {"path": [3], "move": "click", "in_view": True, "looks": 2}]
    counts = paired.moves_by_game([{"calls": calls, "hit": False}])
    assert counts["actions"]["side"] == 2
    assert counts["games_with_side_moves"] == counts["games_recovering_by_side_move"] == 1
    assert counts["hits_after_recovery"] == 0
    assert counts["maximum_looks"] == {2: 1}
    assert counts["final_depth"] == {1: 1}


def test_look_control_verifies_actual_passes_even_when_config_says_one(tmp_path, monkeypatch):
    monkeypatch.setattr(paired, "RUNS", tmp_path)
    for run, looks in [(paired.ADAPTER, "model"), ("adapter-crop-game-one-look", "1")]:
        (tmp_path / run).mkdir()
        (tmp_path / run / "config.json").write_text(json.dumps({"options": {"looks": looks}}))
    bad_rows = {"a": {"calls": [{"move": "click", "looks": 2}]}}
    monkeypatch.setattr(paired, "score", lambda *_: bad_rows)
    with pytest.raises(ValueError, match="extra pass"):
        paired.one_look_control({}, {})


def test_same_marginal_score_can_hide_different_predictions():
    first = {"a": {"hit": True}, "b": {"hit": False}}
    other = {"b": {"hit": True}, "a": {"hit": False}}
    result = paired.compare(first, other, first.keys())
    assert result["gained"] == result["lost"] == 1
    assert result["both"] == result["neither"] == result["delta_pp"] == 0


def test_similarity_matches_exhaustive_search_even_for_short_queries():
    rng = random.Random(17)
    words = ["".join(rng.choices("abcde ", k=k)) for k in range(1, 50)]
    queries = dict(enumerate(words + [w[1:] + "z" for w in words]))
    phrases = set(words[::2])
    assert paired.near_matches(queries, phrases) == {
        i for i, s in queries.items() if any(SequenceMatcher(None, s, t).ratio() >= 0.9 for t in phrases)}
    assert paired.normalize("File / NEW… tab!") == "file new tab"


def test_visual_check_excludes_the_whole_canvas_for_a_similar_distractor(tmp_path, monkeypatch):
    monkeypatch.setattr(paired, "RUNS", tmp_path / "eval/screenspot-pro")
    root = tmp_path / "overlap"
    root.mkdir()
    neighbours = [{"paths": ["same", "alias"], "rmse": 0.1}, {"paths": ["other"], "rmse": 20}]
    (root / "nearest-64-dev-sft.jsonl").write_text("".join(json.dumps(n) + "\n" for n in neighbours))
    episodes = tmp_path / "episodes.jsonl"
    with episodes.open("w") as out:
        for name, paths in (("a", ["other", "alias"]), ("b", ["other"])):
            row = {"id": name + "-whole", "start": "whole", "canvas": {"tiles": [{"image": p} for p in paths]}}
            print(json.dumps(row), file=out)
    for run in ("round1-crop-game-greedy", paired.ADAPTER, "grpo-round1-step100", "grpo-corrected-step200"):
        path = tmp_path / "eval/development" / run
        path.mkdir(parents=True)
        with gzip.open(path / "rows-s0.jsonl.gz", "wt") as f:
            for name in ("a", "b"):
                print(json.dumps({"id": name, "hit": name == "b"}), file=f)
    scores = paired.development_sensitivity(episodes)[paired.ADAPTER]
    assert scores["min_rmse_ge_0"]["pct"] == 50
    assert scores["min_rmse_ge_2"] == {"n": 1, "hits": 1, "pct": 100}

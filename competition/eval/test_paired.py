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

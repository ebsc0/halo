"""CPU tests of the moves' text, both ways. `pytest competition/zoom/test_moves.py`"""

import random

import pytest

import game
import moves

ALL_MOVES = [f"zoom:{n}" for n in range(1, 10)] + [f"side:{n}" for n in range(1, 10)] + ["again"]


def test_every_move_but_a_click_reads_back_from_one_character():
    texts = [moves.text_of(move) for move in ALL_MOVES]
    assert texts == list("123456789") + list("ABCDEFGHI") + ["="]
    for move, text in zip(ALL_MOVES, texts, strict=True):
        assert moves.move_of(text) == (move, None)


def test_a_click_is_whole_pixels_and_reads_back():
    assert moves.text_of("click", (580.2, 127.5)) == "(580, 128)"
    assert moves.text_of("click", (0, 0)) == "(0, 0)"
    assert moves.move_of("(580, 128)") == ("click", (580, 128))
    assert moves.move_of(moves.text_of("click", (1919.6, 1079.4))) == ("click", (1920, 1079))


def test_each_kind_of_move_starts_with_its_own_character():
    firsts = {moves.text_of(move)[0] for move in ALL_MOVES} | {moves.text_of("click", (1, 2))[0]}
    assert len(firsts) == len(ALL_MOVES) + 1


def test_the_teachers_games_write_and_read_back():
    rng = random.Random(3)
    for _ in range(200):
        size = rng.choice(((3840, 2160), (1920, 1080), (5120, 1440), (2560, 1600)))
        x, y = rng.uniform(0, size[0] - 40), rng.uniform(0, size[1] - 30)
        box = (x, y, x + rng.uniform(8, 40), y + rng.uniform(8, 30))
        played = game.episode(size, box, rng, again=rng.randint(0, 2))
        for one in played["passes"][:-1]:
            assert moves.move_of(moves.text_of(one["move"])) == (one["move"], None)
        click = moves.text_of("click", played["click"])
        assert moves.move_of(click) == ("click", tuple(round(v) for v in played["click"]))


@pytest.mark.parametrize("move", ["zoom:0", "zoom:10", "side:0", "side:x", "click", "stop", "zoom"])
def test_no_text_for_what_is_no_move(move):
    with pytest.raises(ValueError):
        moves.text_of(move)


@pytest.mark.parametrize("text", ["", "0", "J", "a", "==", " 1", "1 ", "(1,2)", "(1, 2", "(-1, 2)", "(1.5, 2)",
                                  "zoom:1"])
def test_no_move_for_other_text(text):
    with pytest.raises(ValueError):
        moves.move_of(text)


def test_only_a_click_takes_a_point():
    with pytest.raises(ValueError):
        moves.text_of("zoom:1", (1, 2))
    with pytest.raises(ValueError):
        moves.text_of("click", (-3, 2))

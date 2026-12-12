"""CPU tests of the crop game's geometry and teacher. `pytest competition/zoom/test_game.py`"""

import random

import game
import pytest


def test_windows_are_half_size_and_a_quarter_apart():
    size = (3840, 2160)
    assert game.window(size, ()) == (0, 0, 3840, 2160)
    assert game.window(size, (1,)) == (0, 0, 1920, 1080)
    assert game.window(size, (5,)) == (960, 540, 2880, 1620)
    assert game.window(size, (9,)) == (1920, 1080, 3840, 2160)
    assert game.window(size, (5, 9)) == (1920, 1080, 2880, 1620)


def test_every_view_of_a_screen_is_shown_at_one_size():
    for size in ((3840, 2160), (1920, 1080), (2560, 1600), (1440, 900), (5120, 1440)):
        shown = game.render_size(size)
        assert shown[0] % game.PATCH == 0 and shown[1] % game.PATCH == 0
        assert abs(shown[0] * shown[1] / game.PATCH**2 - game.BUDGET) <= 0.08 * game.BUDGET
        assert abs(shown[0] / shown[1] - size[0] / size[1]) <= 0.05 * size[0] / size[1]
        deepest = game.window(size, (1,) * game.max_depth(size))
        assert shown[0] / (deepest[2] - deepest[0]) <= game.MAX_UPSCALE


def test_points_map_to_a_view_and_back():
    size, path = (2560, 1440), (5, 3)
    shown = game.to_view(size, path, (1900.0, 700.0))
    assert game.to_screen(size, path, shown) == pytest.approx((1900.0, 700.0))


@pytest.mark.parametrize("start", ["whole", "inside", "wrong"])
def test_the_teacher_ends_on_the_target(start):
    rng, made = random.Random(3), 0
    for _ in range(400):
        size = rng.choice([(3840, 2160), (1920, 1080), (2560, 1600), (3840, 1080)])
        w, h = rng.choice([(24, 24), (60, 20), (140, 30), (400, 300)])
        x, y = rng.uniform(0, size[0] - w), rng.uniform(0, size[1] - h)
        box = (x, y, x + w, y + h)
        game_ = game.episode(size, box, rng, start=start, again=rng.choice([0, 1, 2]), centred=rng.random() < 0.5)
        if game_ is None:
            continue
        made += 1
        passes = game_["passes"]
        assert 1 <= len(passes) <= game.MAX_PASSES and passes[-1]["move"] == "click"
        assert [p["move"] for p in passes].count("click") == 1
        for before, after in zip(passes, passes[1:], strict=False):
            kind, _, n = before["move"].partition(":")
            expected = {"zoom": [*before["path"], int(n or 0)], "side": [*before["path"][:-1], int(n or 0)],
                        "again": before["path"]}[kind]
            assert after["path"] == expected
        assert (start == "wrong") == (not game.holds(passes[0]["view"], box))
        assert all(game.holds(p["view"], box) for p in passes[1:])
        back = game.to_screen(size, passes[-1]["path"], game_["click"])
        assert box[0] <= back[0] <= box[2] and box[1] <= back[1] <= box[3]
    assert made > 100


def test_the_teacher_zooms_until_the_target_is_large_enough():
    size, icon = (3840, 2160), (1000.0, 1000.0, 1028.0, 1028.0)
    moves = [move.split(":")[0] for _, move in game.teacher(size, icon)]
    assert moves == ["zoom", "zoom", "zoom", "click"]
    last_path = game.teacher(size, icon)[-1][0]
    assert game.large_enough(size, last_path, icon)
    thin = (1000.0, 1000.0, 1260.0, 1020.0)  # a text label: long enough in the whole view, too thin to read there
    assert game.shown_px(size, (), thin) >= game.MIN_TARGET_PX and not game.large_enough(size, (), thin)
    assert [move.split(":")[0] for _, move in game.teacher(size, thin)] == ["zoom", "zoom", "click"]
    wide = (100.0, 100.0, 3000.0, 2000.0)
    assert [move for _, move in game.teacher(size, wide, again=1)] == ["again", "click"]

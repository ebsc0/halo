"""CPU tests of the ScreenSpot-Pro eval: scoring, the views and their coordinate mapping, the policies, resuming and
the summary. No model, GPU or benchmark is needed. `pytest competition/eval/test_screenspot_pro.py`"""

import json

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

    def answer(self, image, instruction, passes, seed):
        self.seen.append({"size": image.size, "passes": passes, "seed": seed})
        red, green, _ = image.split()
        reddish = red.point(lambda v: 255 if v > 180 else 0), green.point(lambda v: 255 if v < 120 else 0)
        mask = ImageChops.multiply(*reddish)
        box = mask.getbbox()
        point = None if box is None else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return {"text": str(point), "point": point, "image_tokens": image.width * image.height // game.PATCH**2,
                "new_tokens": 1, "stopped": True, "seconds": 0.0}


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
                                               ("oracle-zoom", (3840, 2160), (1000, 1000, 1028, 1028))])
def test_a_perfect_clicker_hits_through_each_policy(policy, size, box):
    clicker = MarkerClicker()
    played = ssp.POLICIES[policy](clicker, screen(size, box), item(0, size, box), 3, 100)
    assert ssp.hit(played["point"], box), played
    assert all(seen["passes"] == 3 for seen in clicker.seen)
    assert [seen["seed"] for seen in clicker.seen] == list(range(100, 100 + len(played["calls"])))
    expected = {"single": game.render_size(size), "full": ssp.full_view(size).shown}.get(policy, game.render_size(size))
    assert all(seen["size"] == expected for seen in clicker.seen)


def test_oracle_zoom_looks_at_the_teachers_views_and_clicks_on_the_last():
    size, box = (3840, 2160), (1000, 1000, 1028, 1028)
    played = ssp.POLICIES["oracle-zoom"](MarkerClicker(), screen(size, box), item(0, size, box), 3, 0)
    paths = [list(path) for path, _ in game.teacher(size, box)]
    assert [call["path"] for call in played["calls"]] == paths and len(paths) == 4
    assert played["point"] == played["calls"][-1]["point"]
    assert all(call["view"] == pytest.approx(game.window(size, call["path"]), abs=0.01) for call in played["calls"])
    assert "oracle-zoom" in ssp.DIAGNOSTICS and not {"single", "full"} & ssp.DIAGNOSTICS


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
    summary = ssp.summarize(rows_by_seed, 6)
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


def test_results_stay_outside_the_repository(monkeypatch):
    monkeypatch.setattr("sys.argv", ["screenspot_pro.py", "--report", "--out", str(ssp.REPO / "competition" / "x")])
    with pytest.raises(SystemExit, match="inside the repository"):
        ssp.main()

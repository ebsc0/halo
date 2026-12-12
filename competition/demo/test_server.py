"""CPU test of the demo's model server: a stub model behind the real HTTP handler and the eval's `zoom` policy.
No model or GPU is needed. `pytest competition/demo/test_server.py`"""

import base64
import io
import itertools
import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest
import server
from PIL import Image, ImageChops, ImageDraw

ssp = server.ssp


class StubClicker(ssp.Clicker):
    """Zooms into the window of each view that holds the red square, until it is shown large, then clicks its centre."""

    def __init__(self):
        super().__init__(None, None, None)

    def answers(self, image, instruction, passes, seed, first=None, n=1, sample=None, **_):
        red, green, _ = image.split()
        mask = ImageChops.multiply(red.point(lambda v: 255 if v > 180 else 0), green.point(lambda v: 255 if v < 120 else 0))
        box = mask.getbbox()
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        token = "5" if box[2] - box[0] < 60 and "5" not in first.forbidden else "("
        reply = {"text": token if token == "5" else f"({centre[0]:.0f}, {centre[1]:.0f})", "first": token,
                 "point": None if token == "5" else centre, "image_tokens": 960, "new_tokens": 1, "stopped": True,
                 "seconds": 0.0}
        return [reply] * n


@pytest.fixture
def url():
    answer = lambda image, instruction: server.play(StubClicker(), "zoom", 1, image, instruction)  # noqa: E731
    httpd = HTTPServer(("127.0.0.1", 0), server.handler(answer, {"model": "stub"}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def post(url, body):
    request = urllib.request.Request(f"{url}/click", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def png(size, box):
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=(230, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_the_server_answers_with_the_zoom_path_and_a_click_in_screen_pixels(url):
    size, box = (2560, 1440), (1270, 710, 1290, 730)  # a small square at the centre: window 5 holds it at each depth
    answer = post(url, {"image": png(size, box), "instruction": "press the red button"})
    assert answer["moves"][-1] == "click" and set(answer["moves"][:-1]) == {"zoom:5"}
    assert answer["passes"] == len(answer["moves"]) == len(answer["views"]) == len(answer["replies"])
    assert answer["views"][0] == [0, 0, 2560, 1440]
    for outer, inner in itertools.pairwise(answer["views"]):  # each view lies inside the one before it
        assert outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]
    assert ssp.hit(answer["point"], box) and answer["size"] == list(size)
    assert "in_view" not in json.dumps(answer) and "lost" not in answer


def test_the_server_refuses_a_request_without_an_image(url):
    with pytest.raises(urllib.error.HTTPError) as refused:
        post(url, {"instruction": "press the red button"})
    assert refused.value.code == 400
    with urllib.request.urlopen(f"{url}/health") as response:
        assert json.loads(response.read()) == {"ok": True, "model": "stub"}

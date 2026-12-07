"""WebEnv on a local static page (needs headless Chrome; skipped when it cannot start)."""

import functools
import http.server
import threading

import pytest

from ddcu.env.web_env import MOBILE, WebEnv
from ddcu.types import Action, ActionType

PAGE = """<!DOCTYPE html>
<html><head><title>t</title><style>
  body { margin: 0; font: 16px sans-serif; }
  #box { position: absolute; left: 20px; top: 300px; width: 60px; height: 60px; background: #c33; cursor: grab; }
  #cover { position: absolute; left: 20px; top: 120px; width: 120px; height: 40px; }
  #tall { height: 2000px; }
</style></head><body>
<input id="name" placeholder="Your name">
<select id="size"><option>Small</option><option>Large</option></select>
<button id="add" onclick="document.getElementById('out').textContent = 'hello ' + document.getElementById('name').value">Add</button>
<button id="covered" style="position:absolute;left:20px;top:120px;width:120px;height:40px"
        onclick="document.getElementById('out').textContent = 'covered clicked'">Covered</button>
<div id="cover"></div>
<button id="boom" style="position:absolute;left:200px;top:120px" onclick="setTimeout(function(){ throw new Error('boom'); }, 0)">Boom</button>
<button id="five" style="position:absolute;left:300px;top:120px" onclick="fetch('/missing', {method: 'POST'})">Fail</button>
<p id="out">idle</p>
<div id="box"></div>
<div id="tall"></div>
<script>
  var box = document.getElementById('box'), grabbed = false;
  box.addEventListener('mousedown', function () { grabbed = true; });
  window.addEventListener('mousemove', function (e) { if (grabbed) box.style.left = (e.clientX - 30) + 'px'; });
  window.addEventListener('mouseup', function () { grabbed = false; });
</script>
</body></html>"""


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    root = tmp_path_factory.mktemp("site")
    (root / "index.html").write_text(PAGE)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module")
def env():
    try:
        with WebEnv() as env:
            yield env
    except Exception as exc:  # no Chrome available
        pytest.skip(f"headless Chrome unavailable: {exc}")


def test_observation_has_viewport_screenshot_and_candidates(env, url):
    obs = env.reset(url, "Type 'Ada' and press Add")
    assert obs.screenshot.size == (1280, 800)
    assert [c.index for c in obs.candidates] == list(range(len(obs.candidates)))
    roles = {c.role for c in obs.candidates}
    assert {"input_text", "select", "button"} <= roles
    assert obs.text_options == ["Ada"]  # a select's options stay on the select
    assert "Large" in next(c for c in obs.candidates if c.role == "select").options
    for c in obs.candidates:
        assert 0 <= c.bbox[0] < c.bbox[2] <= 1280 and 0 <= c.bbox[1] < c.bbox[3] <= 800


def test_click_type_select_and_history(env, url):
    env.reset(url, "x")
    env.step(Action(ActionType.TYPE, candidate=env.locate("#name"), text="Ada"))
    env.step(Action(ActionType.TYPE, candidate=env.locate("#size"), text="Large"))
    obs, _, terminated, _, info = env.step(Action(ActionType.CLICK, candidate=env.locate("#add")))
    assert env.evaluate("return document.getElementById('out').textContent") == "hello Ada"
    assert env.evaluate("return document.getElementById('size').value") == "Large"
    assert not terminated and info["telemetry"] == []
    assert len(obs.history) == 3 and obs.step == 3
    _, _, terminated, _, _ = env.step(Action(ActionType.DONE))
    assert terminated


def test_scroll_and_drag(env, url):
    obs = env.reset(url, "x")
    page = next(c.index for c in obs.candidates if c.role == "page")
    assert obs.candidates[page].scrollable
    env.step(Action(ActionType.SCROLL, candidate=page, text="down"))
    assert env.evaluate("return window.scrollY") > 0
    env.reset(url, "x")
    box = env.locate("#box")
    env.step(Action(ActionType.DRAG, candidate=box, point=(400.0, 330.0)))
    assert env.evaluate("return parseInt(document.getElementById('box').style.left)") > 300


def test_telemetry_console_http_and_covered_click(env, url):
    env.reset(url, "x")
    _, _, _, _, info = env.step(Action(ActionType.CLICK, candidate=env.locate("#boom")))
    assert [e["kind"] for e in info["telemetry"]] == ["console_error"]
    _, _, _, _, info = env.step(Action(ActionType.CLICK, candidate=env.locate("#five")))
    assert [(e["kind"], e["status"]) for e in info["telemetry"]] == [("http_error", 501)]
    _, _, _, _, info = env.step(Action(ActionType.CLICK, candidate=env.locate("#covered")))
    assert [e["kind"] for e in info["telemetry"]] == ["click_intercepted"]
    assert env.evaluate("return document.getElementById('out').textContent") == "idle"


def test_mobile_viewport_and_init_scripts(env, url):
    obs = env.reset(url, "x", viewport=MOBILE, init_scripts=["window.__seen = 42;"], css="#add { color: red; }")
    assert obs.screenshot.size == (390, 844)
    assert env.evaluate("return window.__seen") == 42
    assert env.evaluate("return getComputedStyle(document.getElementById('add')).color") == "rgb(255, 0, 0)"

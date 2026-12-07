"""Generic browser environment: any URL at a fixed viewport, speaking `ddcu.types`.

Selenium + headless Chrome (the same stack as MiniWoB). Each observation is a viewport
screenshot plus `Candidate`s built from the live DOM by `ddcu.env.miniwob_env.build_candidates`
(the DOM is converted to the dict format that function reads). Actions are CLICK, TYPE, SCROLL,
PRESS_KEY, DRAG and DONE, performed with real input events (CDP mouse, Selenium keys), so a
control covered by an overlay really does not react.

A `select` candidate lists its options (`Candidate.options`), and TYPE into it chooses the
option with that text (a native popup is not visible in screenshots). Other TYPE actions click the target and then type; they append to
what is there (clear with Ctrl+A, Backspace).

Telemetry ("tier 0" bug signals) is collected per step from Chrome's logs:
- console_error: uncaught exceptions and `console.error` output;
- http_error: responses with status >= 400 (`type` is the resource type, e.g. Fetch, Script);
- request_failed: requests that failed outright (not aborted ones);
- navigation: main-frame navigations, hash changes included;
- page_overflow: the page became wider than the viewport (horizontal scroll);
- click_intercepted: a CLICK/TYPE/DRAG target was covered by another element.
Requests to other hosts than the app's are ignored, as are favicon requests.
"""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from PIL import Image
from selenium import webdriver
from selenium.webdriver import ActionChains
from selenium.webdriver.common.keys import Keys

from ddcu.env.browser_slots import BrowserSlot
from ddcu.env.history import History
from ddcu.env.miniwob_env import (  # importing also pins the Chrome build, see miniwob_env
    DRAG_DISTANCE,
    DRAG_MOVES,
    build_candidates,
    build_text_options,
)
from ddcu.types import DRAG_DIRECTIONS, KEYS, Action, ActionType, Candidate, Observation


@dataclass(frozen=True)
class Viewport:
    width: int
    height: int
    mobile: bool = False


DESKTOP = Viewport(1280, 800)
MOBILE = Viewport(390, 844, mobile=True)

# After each action, wait until the page is quiet: no DOM change for QUIET_S, no running finite
# CSS animation or transition, and no in-flight fetch/XHR. At least MIN_SETTLE_S (handlers
# scheduled with a short timeout), at most MAX_SETTLE_S (pages that never go quiet).
MIN_SETTLE_S = 0.1
QUIET_S = 0.1
MAX_SETTLE_S = 2.25
SETTLE_POLL_S = 0.03
SCROLL_PIXELS = 400
MAX_CANDIDATES = 70
_DRAG_OFFSETS = {"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}
assert set(_DRAG_OFFSETS) == set(DRAG_DIRECTIONS)

_SELENIUM_KEYS = {
    "Enter": Keys.ENTER, "Tab": Keys.TAB, "Backspace": Keys.BACKSPACE, "Escape": Keys.ESCAPE,
    "Space": " ", "ArrowUp": Keys.ARROW_UP, "ArrowDown": Keys.ARROW_DOWN,
    "ArrowLeft": Keys.ARROW_LEFT, "ArrowRight": Keys.ARROW_RIGHT,
}
_CTRL_KEYS = {"Ctrl+A": "a", "Ctrl+C": "c", "Ctrl+V": "v"}
assert set(_SELENIUM_KEYS) | set(_CTRL_KEYS) == set(KEYS)
# Beyond `ddcu.types.KEYS`, so not offered to the current model: reload the page. Scripted
# solvers use it for flows that check state across a reload.
RELOAD_KEYS = ("F5", "Ctrl+R")

_QUOTED = re.compile(r"(?<!\w)'([^']+)'(?!\w)" + r'|"([^"]+)"')

# Runs before every page script (also after reloads): counts in-flight fetch/XHR calls and
# records the time of the last DOM change, so that `_settle` can wait for a quiet page.
_PENDING_TRACKER_JS = """
(function () {
  window.__ddcuPending = 0;
  window.__ddcuChanged = performance.now();
  new MutationObserver(function () { window.__ddcuChanged = performance.now(); })
    .observe(document, {subtree: true, childList: true, attributes: true, characterData: true});
  var done = function () { window.__ddcuPending = Math.max(0, window.__ddcuPending - 1); };
  var realFetch = window.fetch;
  if (realFetch) {
    window.fetch = function () {
      window.__ddcuPending++;
      return realFetch.apply(this, arguments).finally(done);
    };
  }
  var realSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function () {
    window.__ddcuPending++;
    this.addEventListener('loadend', done);
    return realSend.apply(this, arguments);
  };
})();
"""

# True once nothing is loading, animating or changing (arguments[0]: required quiet ms). Pages
# without the tracker (e.g. after a failed load) count as quiet.
_QUIET_JS = """
if (window.__ddcuChanged === undefined) return true;
if (window.__ddcuPending) return false;
if (performance.now() - window.__ddcuChanged < arguments[0]) return false;
return !document.getAnimations().some(function (a) {
  return a.playState === 'running' && a.effect && a.effect.getTiming().iterations !== Infinity;
});
"""

# Returns [elements, scrollable refs, draggable refs, page info]. Elements are dicts in the
# shape `build_candidates` reads (miniwob's DOM element format).
_EXTRACT_JS = """
var maxCandidates = arguments[0];
window.__ddcuNext = window.__ddcuNext || 0;
var registry = window.__ddcuEls = {};
var refOf = function (el) {
  if (!el.__ddcuRef) el.__ddcuRef = ++window.__ddcuNext;
  registry[el.__ddcuRef] = el;
  return el.__ddcuRef;
};
var vw = window.innerWidth, vh = window.innerHeight;
var SKIP = {SCRIPT: 1, STYLE: 1, NOSCRIPT: 1, TEMPLATE: 1, HEAD: 1, META: 1, LINK: 1, TITLE: 1,
            BR: 1, HR: 1, OPTION: 1, OPTGROUP: 1, DATALIST: 1, SOURCE: 1, TRACK: 1};
var INTERACTIVE = 'a[href],button,input:not([type=hidden]),select,textarea,summary,' +
  '[role=button],[role=link],[role=tab],[role=menuitem],[role=checkbox],[role=switch],' +
  '[role=option],[onclick],[contenteditable=""],[contenteditable=true]';
var clean = function (s) { return (s || '').replace(/\\s+/g, ' ').trim().slice(0, 120); };
var ownText = function (el) {
  var s = '';
  el.childNodes.forEach(function (n) { if (n.nodeType === 3) s += n.nodeValue + ' '; });
  return clean(s);
};
var labelOf = function (el) {
  var l = el.labels && el.labels.length ? el.labels[0].innerText : '';
  return clean(l || el.getAttribute('aria-label') || '');
};
var describe = function (el, tag) {
  if (tag === 'select') {
    var o = el.options[el.selectedIndex];
    return {text: o ? clean(o.text) : '', value: '',
            options: Array.prototype.map.call(el.options, function (x) { return clean(x.text); })};
  }
  if (tag === 'input_checkbox' || tag === 'input_radio') {
    return {text: labelOf(el), value: el.checked ? 'True' : 'False'};
  }
  if (tag === 'input_submit' || tag === 'input_button') return {text: clean(el.value), value: ''};
  if (tag.indexOf('input_') === 0 || tag === 'textarea') return {text: '', value: clean(el.value)};
  if (tag === 'img') return {text: clean(el.alt || el.title), value: ''};
  return {text: clean(el.innerText || el.textContent || el.getAttribute('aria-label')), value: ''};
};
var hintOf = function (el) {
  var h = el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.title ||
          (el.labels && el.labels.length ? clean(el.labels[0].innerText) : '') ||
          el.getAttribute('name') || '';
  return h || (typeof el.className === 'string' ? el.className : '');
};
var tagOf = function (el) {
  var t = el.tagName.toLowerCase();
  if (t === 'input') return 'input_' + (el.type || 'text');
  if (el.isContentEditable && t !== 'body') return 'textarea';
  return t;
};
var leaves = [], containers = [], scrollable = [], draggable = [];
var add = function (list, el, rect, leaf, interactive) {
  var d = describe(el, tagOf(el));
  list.push({ref: refOf(el), tag: tagOf(el), left: rect.left, top: rect.top, width: rect.width,
             height: rect.height, text: d.text, value: d.value, classes: hintOf(el),
             id: el.id || '', flags: [el === document.activeElement, false, false, leaf],
             interactive: interactive, options: d.options || []});
};
// The part of `rect` not clipped by an ancestor's overflow (fixed elements escape ancestors).
var clipTo = function (el, rect) {
  var r = {left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom};
  for (var a = el; a.parentElement && a.parentElement !== document.body; a = a.parentElement) {
    if (getComputedStyle(a).position === 'fixed') break;
    var parent = a.parentElement, ps = getComputedStyle(parent);
    if (ps.overflowX !== 'visible' || ps.overflowY !== 'visible') {
      var pr = parent.getBoundingClientRect();
      r.left = Math.max(r.left, pr.left); r.top = Math.max(r.top, pr.top);
      r.right = Math.min(r.right, pr.right); r.bottom = Math.min(r.bottom, pr.bottom);
    }
  }
  r.left = Math.max(r.left, 0); r.top = Math.max(r.top, 0);
  r.right = Math.min(r.right, vw); r.bottom = Math.min(r.bottom, vh);
  r.width = r.right - r.left; r.height = r.bottom - r.top;
  return r;
};
var walk = function (el) {
  if (SKIP[el.tagName]) return;
  var cs = getComputedStyle(el);
  if (cs.display === 'none' || cs.visibility === 'hidden') return;
  var isCheck = el.type === 'checkbox' || el.type === 'radio';
  if (parseFloat(cs.opacity) < 0.05 && !isCheck) return;
  var rect = clipTo(el, el.getBoundingClientRect());
  var inView = rect.width >= 4 && rect.height >= 4;
  var overflowY = cs.overflowY;
  if (inView && (overflowY === 'auto' || overflowY === 'scroll') && el !== document.body &&
      el.scrollHeight > el.clientHeight + 1) {
    add(containers, el, rect, false, false);
    scrollable.push(el.__ddcuRef);
  }
  if (inView && (el.getAttribute('draggable') === 'true' || el.classList.contains('ui-draggable') ||
                 cs.cursor === 'grab' || cs.cursor === 'move')) {
    draggable.push(refOf(el));
    if (!containers.some(function (c) { return c.ref === el.__ddcuRef; })) {
      add(containers, el, rect, false, false);
    }
  }
  // A contenteditable region with element children (a list of notes, say) is walked, so its
  // children stay individually available; it is a candidate itself only while focused.
  var editorWithChildren = el.isContentEditable && el.children.length > 0 && el.matches('[contenteditable]');
  if (!editorWithChildren && el.matches(INTERACTIVE)) {
    if (inView) add(leaves, el, rect, true, true);
    return;
  }
  var kids = Array.prototype.filter.call(el.children, function (k) { return !SKIP[k.tagName]; });
  if (kids.length === 0) {
    var text = el.tagName === 'IMG' ? clean(el.alt || el.title) : clean(el.innerText || el.textContent);
    var pointer = cs.cursor === 'pointer';
    if (inView && (text || pointer || el.tagName === 'IMG' || el.tagName === 'I' || el.tagName === 'svg') && rect.width * rect.height >= 16) {
      add(leaves, el, rect, true, pointer);
    }
    return;
  }
  var own = ownText(el);
  if (inView && own) {
    add(leaves, el, rect, true, false);
    leaves[leaves.length - 1].text = own;
  }
  kids.forEach(walk);
};
walk(document.body);
var page = document.scrollingElement;
if (page && page.scrollHeight > vh + 1) {
  add(containers, document.documentElement, {left: 0, top: 0, width: vw, height: vh}, false, false);
  containers[containers.length - 1].tag = 'page';
  containers[containers.length - 1].classes = 'page';
  scrollable.push(document.documentElement.__ddcuRef);
}
containers.forEach(function (c) { c.text = ''; });  // their text is in the leaves
if (leaves.length > maxCandidates) {
  var interactive = leaves.filter(function (e) { return e.interactive; });
  var others = leaves.filter(function (e) { return !e.interactive; });
  var keep = new Set(interactive.concat(others.slice(0, Math.max(0, maxCandidates - interactive.length))));
  leaves = leaves.filter(function (e) { return keep.has(e); }).slice(0, maxCandidates);
}
return [leaves.concat(containers), scrollable, draggable,
        {overflow_x: document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
         url: location.href}];
"""

# Which element a pointer at (x, y) would hit, relative to the candidate with this ref.
_HIT_TEST_JS = """
var el = window.__ddcuEls && window.__ddcuEls[arguments[0]];
var top = document.elementFromPoint(arguments[1], arguments[2]);
if (!el || !top) return true;
if (el === top || el.contains(top) || top.contains(el)) return true;
// A label and the control it labels forward clicks to each other.
return (el.control === top) || (top.labels && Array.prototype.indexOf.call(top.labels, el) >= 0);
"""

_LOCATE_JS = """
var sel = arguments[0], text = (arguments[1] || '').toLowerCase();
return (arguments[2] || []).filter(function (ref) {
  var el = window.__ddcuEls[ref];
  if (!el || !el.closest(sel)) return false;
  var t = (el.innerText || el.value || el.textContent || '').toLowerCase();
  return !text || t.indexOf(text) >= 0;
});
"""

_SELECT_OPTION_JS = """
var el = window.__ddcuEls[arguments[0]], want = arguments[1].toLowerCase();
var opts = Array.prototype.slice.call(el.options);
var hit = opts.find(function (o) { return o.text.trim().toLowerCase() === want; }) ||
          opts.find(function (o) { return o.text.trim().toLowerCase().indexOf(want) === 0; });
if (!hit) return false;
el.value = hit.value;
el.dispatchEvent(new Event('input', {bubbles: true}));
el.dispatchEvent(new Event('change', {bubbles: true}));
return true;
"""


def _center(bbox) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


class WebEnv:
    def __init__(self, viewport: Viewport = DESKTOP, headless: bool = True, history: str = "v2",
                 previous_screen: bool = False):
        """`history`: action history style (ddcu.env.history). `previous_screen`: observations also
        carry the screen before the last action (Observation.previous_screenshot)."""
        self.viewport = viewport
        self.history_style = history
        self.previous_screen = previous_screen
        self._previous: Image.Image | None = None
        self.headless = headless
        self.telemetry: list[dict[str, Any]] = []
        self.task = ""
        self._driver: webdriver.Chrome | None = None
        self._slot = BrowserSlot()
        self._obs: Observation | None = None
        self._history = History(history)
        self._origin = ""
        self._requests: dict[str, dict] = {}
        self._overflowing = False
        self._page: dict = {}
        self._script_ids: list[str] = []

    # --- lifecycle ---------------------------------------------------------
    def reset(self, url: str, task: str, viewport: Viewport | None = None,
              init_scripts: list[str] | None = None, css: str = "") -> Observation:
        """Load `url` in a fresh page. `init_scripts` run before the page's own scripts on every
        load (also reloads); `css` is injected as a style sheet on every load."""
        self.viewport = viewport or self.viewport
        driver = self._ensure_driver()
        self._install_scripts([], "")  # the previous run's scripts must not run on about:blank
        driver.get("about:blank")
        self._apply_viewport()
        self._install_scripts([_PENDING_TRACKER_JS, *(init_scripts or [])], css)
        driver.delete_all_cookies()
        self.telemetry, self._history, self._requests = [], History(self.history_style), {}
        self._overflowing = False
        self.task = task
        self._origin = urlparse(url).netloc
        driver.get(url)
        self._settle()
        self._drain_logs(step=0)
        self._previous = None
        self._obs = self._observe(step=0)
        return self._obs

    def close(self) -> None:
        if self._driver is not None:
            self._driver.quit()
        self._slot.release()
        self._driver, self._obs = None, None

    def __enter__(self) -> WebEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ensure_driver(self) -> webdriver.Chrome:
        if self._driver is None:
            self._slot.acquire()
            options = webdriver.ChromeOptions()
            if self.headless:
                options.add_argument("--headless=new")
            for flag in ("--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--disable-dev-shm-usage",
                         "--force-device-scale-factor=1", "--disable-extensions",
                         "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"):
                options.add_argument(flag)
            options.set_capability("goog:loggingPrefs", {"browser": "ALL", "performance": "ALL"})
            options.set_capability("goog:perfLoggingPrefs", {"enableNetwork": True, "enablePage": True})
            self._driver = webdriver.Chrome(options=options)
        return self._driver

    def _apply_viewport(self) -> None:
        v = self.viewport
        self._cdp("Emulation.setDeviceMetricsOverride",
                  {"width": v.width, "height": v.height, "deviceScaleFactor": 1, "mobile": v.mobile})

    def _install_scripts(self, scripts: list[str], css: str) -> None:
        if css:
            # At document start there is no <html> yet: add the style sheet once there is one.
            scripts = [*scripts, "(function(){var css=" + json.dumps(css) + ";var add=function(){"
                       "var root=document.documentElement;if(!root)return false;"
                       "var s=document.createElement('style');s.textContent=css;root.appendChild(s);return true;};"
                       "if(!add()){var o=new MutationObserver(function(){if(add())o.disconnect();});"
                       "o.observe(document,{childList:true});}})();"]
        for identifier in self._script_ids:
            self._cdp("Page.removeScriptToEvaluateOnNewDocument", {"identifier": identifier})
        self._script_ids = [
            self._cdp("Page.addScriptToEvaluateOnNewDocument", {"source": s})["identifier"] for s in scripts
        ]

    def _cdp(self, command: str, params: dict | None = None) -> dict:
        return self._driver.execute_cdp_cmd(command, params or {})

    # --- stepping ----------------------------------------------------------
    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Perform `action`. Reward is always 0 (success is judged by `evaluate`); the episode
        terminates on DONE. `info["telemetry"]` holds the events this step produced."""
        if self._obs is None:
            raise RuntimeError("call reset() first")
        step = self._obs.step + 1
        before = len(self.telemetry)
        self._history.add(action, self._obs.candidates)
        self._previous = self._obs.screenshot
        self._perform(action, step)
        self._settle()
        self._drain_logs(step)
        self._obs = self._observe(step)
        self._note_overflow(step)
        return self._obs, 0.0, action.type == ActionType.DONE, False, {"telemetry": self.telemetry[before:]}

    def actions(self) -> list[str]:
        """This episode's actions, one description each (the history merges repeats)."""
        return self._history.actions()

    def evaluate(self, script: str) -> Any:
        """Run a JS function body in the page and return its value (a success check)."""
        return self._driver.execute_script(script)

    def current_url(self) -> str:
        return self._driver.current_url

    def locate(self, selector: str, text: str = "", nth: int = 0) -> int | None:
        """Index of the `nth` candidate inside an element matching `selector` (and containing
        `text`, case-insensitive), or None. For scripted solvers and tests."""
        refs = [c.ref for c in self._obs.candidates]
        hits = set(self._driver.execute_script(_LOCATE_JS, selector, text, refs))
        matches = [c.index for c in self._obs.candidates if c.ref in hits]
        return matches[nth] if nth < len(matches) else None

    def _perform(self, action: Action, step: int) -> None:
        candidates = self._obs.candidates
        if action.type == ActionType.DONE:
            return
        if action.type == ActionType.PRESS_KEY:
            self._press_key(action.text)
            return
        target = self._candidate(action.candidate, candidates)
        point = _center(target.bbox) if target else action.point
        if action.type == ActionType.SCROLL:
            if action.text not in ("down", "up") or point is None:
                raise ValueError("SCROLL needs a candidate or point and a direction 'down' or 'up'")
            delta = SCROLL_PIXELS if action.text == "down" else -SCROLL_PIXELS
            self._mouse("mouseWheel", point, deltaX=0, deltaY=delta)
            return
        if point is None:
            raise ValueError(f"{action.type} needs a candidate or a point")
        if target is not None:
            self._check_hit(target, point, step)
        if action.type == ActionType.CLICK:
            self._click(point)
        elif action.type == ActionType.TYPE:
            self._type(target, point, action.text or "")
        elif action.type == ActionType.DRAG:
            self._drag(point, self._drag_destination(action, point, candidates))
        else:
            raise ValueError(f"unknown action type {action.type}")

    @staticmethod
    def _candidate(index: int | None, candidates: list[Candidate]) -> Candidate | None:
        if index is None:
            return None
        if not 0 <= index < len(candidates):
            raise ValueError(f"candidate {index} not in 0..{len(candidates) - 1}")
        return candidates[index]

    def _check_hit(self, target: Candidate, point, step: int) -> None:
        if not self._driver.execute_script(_HIT_TEST_JS, target.ref, point[0], point[1]):
            self.telemetry.append({"kind": "click_intercepted", "step": step,
                                   "message": f'{target.role} "{target.text}" is covered by another element'})

    def _mouse(self, kind: str, point, **extra) -> None:
        self._cdp("Input.dispatchMouseEvent", {"type": kind, "x": point[0], "y": point[1], **extra})

    def _click(self, point) -> None:
        self._mouse("mouseMoved", point)
        self._mouse("mousePressed", point, button="left", clickCount=1)
        self._mouse("mouseReleased", point, button="left", clickCount=1)

    def _type(self, target: Candidate | None, point, text: str) -> None:
        if target is not None and target.role == "select":
            if not self._driver.execute_script(_SELECT_OPTION_JS, target.ref, text):
                raise ValueError(f"select has no option {text!r}")
            return
        self._click(point)
        ActionChains(self._driver).send_keys(text).perform()

    def _press_key(self, key: str | None) -> None:
        if key in RELOAD_KEYS:
            self._driver.refresh()
            return
        chain = ActionChains(self._driver)
        if key in _CTRL_KEYS:
            chain.key_down(Keys.CONTROL).send_keys(_CTRL_KEYS[key]).key_up(Keys.CONTROL)
        elif key in _SELENIUM_KEYS:
            chain.send_keys(_SELENIUM_KEYS[key])
        else:
            raise ValueError(f"PRESS_KEY key must be one of {list(KEYS)} (or {list(RELOAD_KEYS)}), got {key!r}")
        chain.perform()

    def _drag_destination(self, action: Action, start, candidates: list[Candidate]) -> tuple[float, float]:
        if action.target is not None:
            return _center(self._candidate(action.target, candidates).bbox)
        if action.point is not None:
            return action.point
        if action.text not in _DRAG_OFFSETS:
            raise ValueError(f"DRAG needs a target, a point or a direction in {list(_DRAG_OFFSETS)}")
        dx, dy = _DRAG_OFFSETS[action.text]
        return (min(max(start[0] + dx * DRAG_DISTANCE, 0.0), self.viewport.width - 1.0),
                min(max(start[1] + dy * DRAG_DISTANCE, 0.0), self.viewport.height - 1.0))

    def _drag(self, start, end) -> None:
        self._mouse("mouseMoved", start)
        self._mouse("mousePressed", start, button="left", clickCount=1)
        for i in range(1, DRAG_MOVES + 1):
            self._mouse("mouseMoved", (start[0] + (end[0] - start[0]) * i / DRAG_MOVES,
                                       start[1] + (end[1] - start[1]) * i / DRAG_MOVES), buttons=1)
        self._mouse("mouseReleased", end, button="left", clickCount=1)

    # --- observation -------------------------------------------------------
    def _settle(self) -> None:
        time.sleep(MIN_SETTLE_S)
        deadline = time.monotonic() + MAX_SETTLE_S - MIN_SETTLE_S
        while time.monotonic() < deadline:
            if self._driver.execute_script(_QUIET_JS, QUIET_S * 1000):
                return
            time.sleep(SETTLE_POLL_S)

    def _observe(self, step: int) -> Observation:
        screenshot = Image.open(io.BytesIO(self._driver.get_screenshot_as_png())).convert("RGB")
        elements, scrollable, draggable, page = self._driver.execute_script(_EXTRACT_JS, MAX_CANDIDATES)
        for el in elements:
            for key in ("left", "top", "width", "height"):
                el[key] = [el[key]]
        self._page = page
        candidates = build_candidates(
            elements, *screenshot.size, scrollable_refs=frozenset(scrollable),
            draggable_refs=frozenset(draggable))
        self._history.settle(candidates)
        quoted = [a or b for a, b in _QUOTED.findall(self.task)]
        text_options = build_text_options(self.task, [("", q) for q in quoted])
        return Observation(task=self.task, screenshot=screenshot, candidates=candidates,
                           text_options=text_options, step=step, history=self._history.lines(),
                           previous_screenshot=self._previous if self.previous_screen else None)

    def _note_overflow(self, step: int) -> None:
        overflowing = bool(self._page["overflow_x"])
        if overflowing and not self._overflowing:
            self.telemetry.append({"kind": "page_overflow", "step": step,
                                   "message": "page is wider than the viewport"})
        self._overflowing = overflowing

    # --- telemetry ---------------------------------------------------------
    def _local(self, url: str) -> bool:
        host = urlparse(url).netloc
        return host == self._origin or url.startswith(("about:", "data:", "blob:"))

    def _drain_logs(self, step: int) -> None:
        for entry in self._driver.get_log("browser"):
            message = entry["message"]
            if entry["level"] != "SEVERE" or "Failed to load resource" in message:
                continue  # failed loads are reported from the network log
            if re.search(r"https?://", message) and not self._local(re.search(r"https?://\S+", message).group()):
                continue
            self.telemetry.append({"kind": "console_error", "step": step, "message": message})
        for entry in self._driver.get_log("performance"):
            self._network_event(json.loads(entry["message"])["message"], step)

    def _network_event(self, event: dict, step: int) -> None:
        method, params = event["method"], event["params"]
        if method == "Network.requestWillBeSent":
            self._requests[params["requestId"]] = {"method": params["request"]["method"],
                                                   "url": params["request"]["url"]}
        elif method == "Network.responseReceived":
            response, url = params["response"], params["response"]["url"]
            if response["status"] >= 400 and self._local(url) and not url.endswith("/favicon.ico"):
                self.telemetry.append({
                    "kind": "http_error", "step": step, "status": int(response["status"]), "url": url,
                    "type": params.get("type", ""),
                    "method": self._requests.get(params["requestId"], {}).get("method", "GET")})
        elif method == "Network.loadingFailed":
            request = self._requests.get(params["requestId"], {})
            url = request.get("url", "")
            if (not params.get("canceled") and self._local(url) and not url.endswith("/favicon.ico")
                    and params.get("errorText") != "net::ERR_ABORTED"):
                self.telemetry.append({"kind": "request_failed", "step": step, "url": url,
                                       "message": params.get("errorText", "")})
        elif method in ("Page.frameNavigated", "Page.navigatedWithinDocument"):
            frame = params.get("frame", params)
            url = frame.get("url", "")
            if not frame.get("parentId") and url != "about:blank":
                self.telemetry.append({"kind": "navigation", "step": step, "url": url,
                                       "same_document": method == "Page.navigatedWithinDocument"})

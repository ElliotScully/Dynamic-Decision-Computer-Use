"""Seeded fault injection into a running MiniWoB page, plus benign look-alikes.

An `Injection` is bound to one trigger element (a candidate of the current
observation) and installed through JS right before the action under test, after
reset and the replayed prefix. It hooks capture-phase listeners on `window`, so
it sees the trigger's events before the task's own handlers, and it only acts on
events whose target is inside the trigger: actions on other elements stay clean.

Bug families (`Injection.is_bug`):
- dead_control/swallow: clicks and keys on the trigger are swallowed.
- wrong_target/neighbor: the click (or typing) goes to a neighbouring element.
- stale_state/late: the effect appears only after LATE_MS, past the deadline.
- stale_state/frozen: typed text is stored but never drawn.
- wrong_value/truncate, /case: typed text is cut short or has its case swapped.
- wrong_value/wrong_row: clicking a checkbox toggles the next row instead.
- layout/occluder, /shift: after the action a box covers a neighbouring
  control, or a neighbour moves and overlaps others.
- navigation/nowhere: a button or link does nothing and resets the form fields.
- navigation/wrong_view: a button or link shows a "Page not found" view.

Benign mutations (hard negatives, never bugs):
- benign/delay: the correct effect arrives after BENIGN_DELAY_MS, within the deadline.
- benign/validation: submitting with an empty text field shows a validation
  message instead (the app is right; the agent submitted too early).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from ddcu.env.miniwob_env import CHECKABLE_TAGS, MiniWoBEnv
from ddcu.types import Action, ActionType, Candidate

# The verdict looks at the screen DEADLINE_MS after an action.
DEADLINE_MS = 400
BENIGN_DELAY_MS = 150
LATE_MS = 1200
SHIFT_PX = (6, 12)

BUG_FAMILIES = ("dead_control", "wrong_target", "stale_state", "wrong_value", "layout", "navigation")
NAV_ROLES = frozenset({"button", "a", "input_submit", "input_button"})
SUBMIT_WORDS = ("submit", "next", "ok", "search", "login", "log in", "go", "send", "done")


@dataclass(frozen=True)
class Injection:
    family: str  # a BUG_FAMILIES entry, or "benign"
    variant: str
    trigger_ref: int  # Candidate.ref of the element that fires it
    description: str  # exact label of what goes wrong when it fires
    affected_ref: int | None = None  # the other element it touches, if any
    params: dict = field(default_factory=dict)

    @property
    def is_bug(self) -> bool:
        return self.family != "benign"

    @property
    def label(self) -> str:
        return f"bug:{self.family}"

    def to_dict(self) -> dict:
        return asdict(self)


def install(env: MiniWoBEnv, injection: Injection) -> bool:
    """Bind `injection` to its trigger in the current page. False if the
    trigger element is gone (refs come from the latest observation)."""
    spec = {"variant": f"{injection.family}/{injection.variant}", "trigger": injection.trigger_ref,
            "affected": injection.affected_ref, "params": injection.params}
    return bool(env.execute_script(_INSTALL_JS, spec))


def fired(env: MiniWoBEnv) -> bool:
    """Whether the installed injection's trigger has been hit."""
    return bool(env.execute_script("return Boolean(window.__ddcu && window.__ddcu.fired);"))


def stabilize_page(env: MiniWoBEnv) -> None:
    """Make two screenshots of the same state identical. Call after every reset
    (clean and bugged runs alike):
    - hide the blinking text caret;
    - mark href="#" links (most MiniWoB links) as visited. Browser history
      outlives page refreshes, so otherwise they look unvisited only until a
      run first clicks one."""
    env.execute_script(_STABILIZE_JS)


def target_candidate(action: Action, candidates: list[Candidate]) -> Candidate | None:
    """The element a CLICK or TYPE acts on; other actions get no injections."""
    if action.type not in (ActionType.CLICK, ActionType.TYPE) or action.candidate is None:
        return None
    return candidates[action.candidate]


def bug_options(action: Action, candidates: list[Candidate], rng: random.Random) -> list[Injection]:
    """One bug per family that applies to `action`, with a seeded variant."""
    target = target_candidate(action, candidates)
    if target is None:
        return []
    typing = action.type == ActionType.TYPE
    text = action.text or ""
    neighbor = nearest(candidates, target, lambda c: c.editable) if typing else lookalike(candidates, target)
    near = nearest(candidates, target)
    what = describe(target)
    options = [Injection("dead_control", "swallow", target.ref, f"{_verb(action)} {what} has no effect")]
    if neighbor is not None:
        effect = f'"{text}" is typed into' if typing else "the click lands on"
        options.append(Injection("wrong_target", "neighbor", target.ref,
                                 f"{_verb(action)} {what}: {effect} {describe(neighbor)} instead",
                                 affected_ref=neighbor.ref))

    # "frozen" keeps an empty field looking empty; on a filled one it would blank it.
    stale = rng.choice(["late", "frozen"]) if typing and not target.text else "late"
    options.append(_stale(stale, target, action))

    value = _wrong_value(action, candidates, target, rng)
    if value is not None:
        options.append(value)

    if near is not None:
        variant = rng.choice(["occluder", "shift"])
        if variant == "occluder":
            options.append(Injection("layout", "occluder", target.ref,
                                     f"after {_verb(action)} {what}, a box covers {describe(near)}",
                                     affected_ref=near.ref))
        else:
            dx, dy = SHIFT_PX
            options.append(Injection("layout", "shift", target.ref,
                                     f"after {_verb(action)} {what}, {describe(near)} shifts by ({dx}, {dy}) px",
                                     affected_ref=near.ref, params={"dx": dx, "dy": dy}))

    if not typing and is_nav_control(target):
        variant = rng.choice(["nowhere", "wrong_view"])
        description = (f"clicking {what} goes nowhere (the form is reset)" if variant == "nowhere"
                       else f'clicking {what} opens a "Page not found" view')
        options.append(Injection("navigation", variant, target.ref, description))
    return options


def benign_delay(action: Action, candidates: list[Candidate]) -> Injection | None:
    target = target_candidate(action, candidates)
    if target is None:
        return None
    return Injection("benign", "delay", target.ref,
                     f"the effect of {_verb(action)} {describe(target)} arrives after {BENIGN_DELAY_MS} ms",
                     params={"delay_ms": BENIGN_DELAY_MS, "typing": action.type == ActionType.TYPE})


def premature_submit(action: Action, candidates: list[Candidate]) -> tuple[Action, Injection] | None:
    """When the gold action types into an empty field and a submit button is on
    screen, clicking submit now is an agent mistake that a validating app
    answers with a message. Returns (that click, the validation mutation)."""
    target = target_candidate(action, candidates)
    if target is None or action.type != ActionType.TYPE or target.text:
        return None
    submit = next((c for c in candidates if is_nav_control(c) and _is_submit(c)), None)
    if submit is None:
        return None
    validation = Injection("benign", "validation", submit.ref,
                           f"clicking {describe(submit)} with an empty field shows a validation message")
    return Action(ActionType.CLICK, candidate=submit.index), validation


def mistake_action(action: Action, candidates: list[Candidate]) -> Action | None:
    """The same kind of action on a look-alike of the gold target."""
    target = target_candidate(action, candidates)
    if target is None:
        return None
    if action.type == ActionType.TYPE:
        other = nearest(candidates, target, lambda c: c.editable)
        return None if other is None else Action(ActionType.TYPE, candidate=other.index, text=action.text)
    other = lookalike(candidates, target)
    return None if other is None else Action(ActionType.CLICK, candidate=other.index)


def lookalike(candidates: list[Candidate], target: Candidate) -> Candidate | None:
    """The nearest element of the same role, else the nearest element."""
    return nearest(candidates, target, lambda c: c.role == target.role) or nearest(candidates, target)


def nearest(candidates: list[Candidate], target: Candidate, keep=lambda c: True) -> Candidate | None:
    """Closest other leaf-like candidate by box centre, skipping elements that
    contain or sit inside the target (its own parent or label text)."""
    others = [c for c in candidates
              if c.ref != target.ref and keep(c) and not _nested(c.bbox, target.bbox)]
    return min(others, key=lambda c: _distance(c.bbox, target.bbox), default=None)


def is_nav_control(c: Candidate) -> bool:
    return c.role in NAV_ROLES


def describe(c: Candidate) -> str:
    text = c.text if len(c.text) <= 30 else c.text[:30] + "..."
    return f'{c.role} "{text}"' if text else f"{c.role} ({c.hint or 'no text'})"


def _is_submit(c: Candidate) -> bool:
    return c.role in ("input_submit",) or c.text.strip().lower() in SUBMIT_WORDS


def _verb(action: Action) -> str:
    return "typing into" if action.type == ActionType.TYPE else "clicking"


def _stale(variant: str, target: Candidate, action: Action) -> Injection:
    what = describe(target)
    if variant == "frozen":
        return Injection("stale_state", "frozen", target.ref,
                         f'"{action.text}" is stored in {what} but the field still looks unchanged')
    return Injection("stale_state", "late", target.ref,
                     f"the effect of {_verb(action)} {what} shows only after {LATE_MS} ms, past the "
                     f"{DEADLINE_MS} ms deadline",
                     params={"delay_ms": LATE_MS, "typing": action.type == ActionType.TYPE})


def _wrong_value(action: Action, candidates: list[Candidate], target: Candidate,
                 rng: random.Random) -> Injection | None:
    what = describe(target)
    text = action.text or ""
    if action.type == ActionType.TYPE and text:
        variants = ["truncate"] + (["case"] if text.swapcase() != text else [])
        variant = rng.choice(variants) if len(text) > 1 else "case"
        if variant == "case" and text.swapcase() == text:
            return None
        if variant == "truncate":
            keep = max(1, len(text) - rng.randint(1, min(3, len(text) - 1)))
            return Injection("wrong_value", "truncate", target.ref,
                             f'typing "{text}" into {what} stores "{text[:keep]}"', params={"keep": keep})
        return Injection("wrong_value", "case", target.ref,
                         f'typing "{text}" into {what} stores "{text.swapcase()}"')
    if action.type == ActionType.CLICK and target.role in CHECKABLE_TAGS:
        boxes = [c for c in candidates if c.role == target.role]
        position = boxes.index(target)
        if len(boxes) < 2:
            return None
        other = boxes[position + 1] if position + 1 < len(boxes) else boxes[position - 1]
        return Injection("wrong_value", "wrong_row", target.ref,
                         f"clicking {what} toggles the adjacent row {describe(other)} instead",
                         affected_ref=other.ref)
    return None


def _distance(a, b) -> float:
    (ax, ay), (bx, by) = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _nested(a, b) -> bool:
    def inside(p, q):
        return p[0] >= q[0] and p[1] >= q[1] and p[2] <= q[2] and p[3] <= q[3]
    return inside(a, b) or inside(b, a)


_STABILIZE_JS = r"""
var style = document.createElement('style');
style.textContent = '* { caret-color: transparent !important; }';
document.head.appendChild(style);
// Visiting "#" once marks every href="#" link as visited from the first run on.
if (location.hash !== '#') history.pushState(null, '', '#');
"""

# arguments[0] = {variant, trigger, affected, params}. Returns false if the
# trigger is not in the page. window.__ddcu.fired records that it went off.
_INSTALL_JS = r"""
var spec = arguments[0];
function elementFor(ref) {
  if (ref === null || ref === undefined) return null;
  var node = core.previousDOMInfo[ref];
  if (!node) return null;
  return node instanceof Element ? node : node.parentElement;  // text pseudo-elements
}
var trigger = elementFor(spec.trigger), other = elementFor(spec.affected);
if (!trigger) return false;
var state = window.__ddcu = {fired: false, replaying: false};
var MOUSE = ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click', 'dblclick'];
var KEYS = ['keydown', 'keypress', 'beforeinput', 'input', 'keyup'];

function hits(e) {
  return !state.replaying && e.target instanceof Node && trigger.contains(e.target);
}
// Listen in the capture phase on window, so this runs before the page's handlers.
function on(types, fn) {
  types.forEach(function (type) {
    window.addEventListener(type, function (e) {
      if (!hits(e)) return;
      state.fired = true;
      fn(e);
    }, true);
  });
}
function swallow(e) { e.preventDefault(); e.stopImmediatePropagation(); }
// Click an element the way core.elementClick does, without re-triggering.
function clickOn(el) {
  state.replaying = true;
  try {
    if (el instanceof SVGElement) {
      ['mousedown', 'mouseup', 'click'].forEach(function (t) { el.dispatchEvent(new Event(t)); });
    } else {
      el.click();
    }
  } finally { state.replaying = false; }
}
// Swallow the trigger's mouse events; on its click, run `fn` instead.
function intercept(fn) {
  on(MOUSE, function (e) {
    swallow(e);
    if (e.type === 'click') fn(e);
  });
}
function onClick(fn) { on(['click'], fn); }
function rect(el) { return el.getBoundingClientRect(); }
function hideText(el) {
  el.style.color = 'transparent';
  el.style.webkitTextFillColor = 'transparent';
}
function showText(el) {
  el.style.color = '';
  el.style.webkitTextFillColor = '';
}
function area() { return document.getElementById('area'); }

switch (spec.variant) {
  case 'dead_control/swallow':
    on(MOUSE.concat(KEYS), swallow);
    on(['focus'], function () { trigger.blur(); });
    break;

  case 'wrong_target/neighbor':
    if (!other) return false;
    intercept(function () { clickOn(other); });
    on(['focus'], function () { other.focus(); });  // typing follows the focus
    break;

  case 'wrong_value/wrong_row':
    if (!other) return false;
    intercept(function () { clickOn(other); });
    break;

  case 'stale_state/late':
  case 'benign/delay':
    if (spec.params.typing) {
      // Text is typed now but drawn only after the delay.
      var timer = null;
      on(['focus', 'input'], function () {
        hideText(trigger);
        clearTimeout(timer);
        timer = setTimeout(function () { showText(trigger); }, spec.params.delay_ms);
      });
    } else {
      intercept(function () {
        var previous = document.activeElement;
        setTimeout(function () {
          clickOn(trigger);
          // core.elementClick focuses after clicking, a no-op if the click
          // removed the element; replay that order.
          (trigger.isConnected ? trigger : previous).focus();
        }, spec.params.delay_ms);
      });
    }
    break;

  case 'stale_state/frozen':
    on(['focus', 'input'], function () { hideText(trigger); });
    break;

  case 'wrong_value/truncate':
    trigger.maxLength = spec.params.keep;
    on(['keydown'], function () {});
    break;

  case 'wrong_value/case':
    on(['input'], function () {
      trigger.value = trigger.value.replace(/[a-zA-Z]/g, function (ch) {
        return ch === ch.toUpperCase() ? ch.toLowerCase() : ch.toUpperCase();
      });
    });
    break;

  case 'layout/occluder':
    if (!other) return false;
    onClick(function () {
      var r = rect(other);
      setTimeout(function () {
        var box = document.createElement('div');
        box.style.cssText = 'position:fixed;z-index:9999;background:#c8c8c8;border:1px solid #999;'
          + 'left:' + (r.left - 2) + 'px;top:' + (r.top - 2) + 'px;'
          + 'width:' + (r.width + 4) + 'px;height:' + (r.height + 4) + 'px;';
        document.body.appendChild(box);
      }, 0);
    });
    break;

  case 'layout/shift':
    if (!other) return false;
    onClick(function () {
      setTimeout(function () {
        other.style.position = 'relative';
        other.style.left = spec.params.dx + 'px';
        other.style.top = spec.params.dy + 'px';
      }, 0);
    });
    break;

  case 'navigation/nowhere':
    intercept(function () {
      area().querySelectorAll('input, textarea').forEach(function (el) {
        if (el.type === 'checkbox' || el.type === 'radio') el.checked = false;
        else if (el.type !== 'button' && el.type !== 'submit') el.value = '';
      });
    });
    break;

  case 'navigation/wrong_view':
    intercept(function () {
      area().innerHTML = '<div style="padding:30px 10px;text-align:center;font-size:14px">'
        + '<b>404</b><br>Page not found</div>';
    });
    break;

  case 'benign/validation':
    var shown = false;
    on(MOUSE, function (e) {
      var empty = Array.prototype.some.call(
        area().querySelectorAll('input[type=text], input[type=password], input:not([type]), textarea'),
        function (el) { return !el.value; });
      if (!empty) return;
      swallow(e);
      if (e.type !== 'click' || shown) return;
      shown = true;
      var msg = document.createElement('div');
      msg.textContent = 'Please fill in all fields.';
      msg.style.cssText = 'color:#c00;font-size:11px;margin:2px 0;';
      trigger.parentNode.insertBefore(msg, trigger.nextSibling);
    });
    break;

  default:
    throw new Error('unknown injection ' + spec.variant);
}
return true;
"""

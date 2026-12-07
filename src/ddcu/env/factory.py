"""App factory: small synthetic web apps run through MiniWoB's `core.js` machinery.

An app is one file, `apps/factory/<name>.html`, that uses `../core/core.js` and
`../common/...` like the files in `miniwob/html/miniwob/`. Its task name is
`factory/<name>` (see `FACTORY_PREFIX`); `MiniWoBEnv.reset("factory/<name>", seed)`
builds the env with `make_env`.

Serving: a throwaway directory (in the system temp dir, so it also works when the
repo mount is read-only, e.g. on Modal) holds symlinks `core`, `common` (the
installed miniwob package) and `factory` (the apps), so the apps' `../core/` paths
resolve. The page is loaded over file://.

Metadata: every app has a JSON block `<script type="application/json" id="ddcu-app">`
with `size` (see `SIZES`), `skills` (see `SKILLS`) and `recoverable`. `standard` is
MiniWoB's 160x210 task area with the query bar inside it. `app` (375x667, the area of
MiniWoB's flight tasks) and `desktop` (800x600) keep the query outside the screenshot.

Text options: a value the model types must appear in double quotes in the
utterance (`Type "Ada Lovelace" into the name field`). Every double-quoted
substring of the utterance becomes a field, and so a text option
(`ddcu.env.miniwob_env.build_text_options`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import miniwob
from miniwob.action import ActionSpaceConfig
from miniwob.constants import (
    FLIGHT_TASK_HEIGHT,
    FLIGHT_TASK_WIDTH,
    FLIGHT_WINDOW_HEIGHT,
    FLIGHT_WINDOW_WIDTH,
    TASK_HEIGHT,
    TASK_WIDTH,
)
from miniwob.environment import MiniWoBEnvironment
from miniwob.selenium_instance import SeleniumInstance

FACTORY_PREFIX = "factory/"
APPS_DIR_ENV = "DDCU_FACTORY_DIR"
# size -> (task area = screenshot size, browser viewport or None for Chrome's default).
# The viewport is wider than the task area so the query can sit to its right, outside the screenshot.
SIZES: dict[str, tuple[tuple[int, int], tuple[int, int] | None]] = {
    "standard": ((TASK_WIDTH, TASK_HEIGHT), None),
    "app": ((FLIGHT_TASK_WIDTH, FLIGHT_TASK_HEIGHT), (FLIGHT_WINDOW_WIDTH, FLIGHT_WINDOW_HEIGHT)),
    "desktop": ((800, 600), (1050, 700)),
}
# What an app exercises, for choosing and balancing apps (described in apps/factory/AUTHORING.md).
SKILLS = (
    "click", "type", "select-dropdown", "checkbox", "radio", "date-picker", "keyboard-shortcut",
    "copy-paste", "drag", "scroll", "tabs", "modal-dialog", "search-filter", "table", "multi-page-nav",
)

# One bucket in `HELDOUT_PERCENT` percent of app families is held out, by a fixed
# hash of the family (the name without a trailing `-2`, `-3`, ...).
HELDOUT_SALT = "ddcu-factory-heldout-0"
HELDOUT_PERCENT = 15

_META_BLOCK = re.compile(r'<script[^>]*id=["\']ddcu-app["\'][^>]*>(.*?)</script>', re.DOTALL | re.IGNORECASE)
_TITLE = re.compile(r"<title>(.*?)</title>", re.DOTALL | re.IGNORECASE)
_QUOTED = re.compile(r'"([^"]+)"')


# Deferred episode end (`MiniWoBEnv.reset(..., defer_end=True)`): `core.endEpisode` only records its
# reward, so the page stays on the success screen until `FINISH_EPISODE_JS` ends the episode for real.
# The first call wins, as in core.js (later calls and the time-out are ignored), and a call with no
# running episode (core's `force_stop` on a fresh page) is ignored too.
DEFER_END_JS = """
if (!core.ddcuRealEndEpisode) {
  core.ddcuRealEndEpisode = core.endEpisode;
  window.ddcuPending = null;
  core.endEpisode = function (reward, timeProportional, reason) {
    if (core.EP_TIMER === null || window.ddcuPending !== null) return;
    window.ddcuPending = {reward: reward, args: [reward, timeProportional, reason]};
  };
}
"""
PENDING_REWARD_JS = "return window.ddcuPending ? window.ddcuPending.reward : null;"
FINISH_EPISODE_JS = """
var pending = window.ddcuPending;
window.ddcuPending = null;
if (pending) core.ddcuRealEndEpisode.apply(core, pending.args);
"""


def is_factory_task(task: str) -> bool:
    return task.startswith(FACTORY_PREFIX)


def app_name(task: str) -> str:
    return task.removeprefix(FACTORY_PREFIX)


def apps_dir() -> Path:
    """`$DDCU_FACTORY_DIR`, else `apps/factory` of this checkout, else `/root/apps/factory` (Modal)."""
    candidates = [
        Path(os.environ[APPS_DIR_ENV]) if APPS_DIR_ENV in os.environ else None,
        Path(__file__).resolve().parents[3] / "apps" / "factory",
        Path("/root/apps/factory"),
    ]
    for path in candidates:
        if path is not None and path.is_dir():
            return path
    raise FileNotFoundError(f"no factory apps directory; set ${APPS_DIR_ENV}")


def app_path(name: str) -> Path:
    path = apps_dir() / f"{name}.html"
    if not path.exists():
        raise FileNotFoundError(f"no factory app {name!r} at {path}")
    return path


def list_apps() -> list[str]:
    """Names of all apps, sorted. Files starting with `_` are not apps."""
    return sorted(p.stem for p in apps_dir().glob("*.html") if not p.name.startswith("_"))


@dataclass(frozen=True)
class AppMeta:
    size: str
    skills: tuple[str, ...]
    recoverable: bool  # the oracle can finish from the state after any wrong action
    title: str


def app_meta(name: str) -> AppMeta:
    """The app's `ddcu-app` JSON block, checked for shape. Raises ValueError with what is wrong."""
    html = app_path(name).read_text()
    match = _META_BLOCK.search(html)
    if match is None:
        raise ValueError(f'{name}.html has no <script type="application/json" id="ddcu-app"> block')
    try:
        meta = json.loads(match.group(1))
    except json.JSONDecodeError as e:
        raise ValueError(f"{name}.html: ddcu-app block is not valid JSON ({e})") from None
    if meta.get("size") not in SIZES:
        raise ValueError(f"{name}.html: ddcu-app size must be one of {list(SIZES)}, got {meta.get('size')!r}")
    skills = meta.get("skills")
    if not isinstance(skills, list) or not skills or any(s not in SKILLS for s in skills):
        raise ValueError(f"{name}.html: ddcu-app skills must be a non-empty list from {list(SKILLS)}, got {skills!r}")
    if not isinstance(meta.get("recoverable"), bool):
        raise ValueError(f"{name}.html: ddcu-app recoverable must be true or false")
    title = _TITLE.search(html)
    return AppMeta(meta["size"], tuple(skills), meta["recoverable"], title.group(1).strip() if title else "")


def app_size(name: str) -> str:
    return app_meta(name).size


def app_family(name: str) -> str:
    """`checkout-2` -> `checkout`, so variants of one app share a split."""
    return re.sub(r"-\d+$", "", name)


def is_heldout_app(name: str) -> bool:
    digest = hashlib.sha256(f"{HELDOUT_SALT}:{app_family(name)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100 < HELDOUT_PERCENT


def quoted_fields(utterance: str) -> list[tuple[str, str]]:
    """Every double-quoted substring of the utterance, as miniwob fields."""
    return [(f"quoted{i}", text) for i, text in enumerate(_QUOTED.findall(utterance))]


def serving_root() -> Path:
    """Directory with `core`, `common` and `factory` symlinks; recreated if a link points elsewhere."""
    html = Path(miniwob.__file__).parent / "html"
    links = {"core": html / "core", "common": html / "common", "factory": apps_dir()}
    key = hashlib.sha256("|".join(f"{k}={v}" for k, v in sorted(links.items())).encode()).hexdigest()[:12]
    root = Path(tempfile.gettempdir()) / f"ddcu-factory-{key}"
    root.mkdir(exist_ok=True)
    for name, target in links.items():
        link = root / name
        if not link.is_symlink():
            try:
                link.symlink_to(target, target_is_directory=True)
            except FileExistsError:  # another process created it first
                pass
    return root


def base_url() -> str:
    return (serving_root() / "factory").as_uri() + "/"


class _FactoryInstance(SeleniumInstance):
    """A Selenium instance whose task area and browser window follow the app's size."""

    def __init__(self, size: str, **kwargs):
        super().__init__(**kwargs)
        self.size = size
        self.task_width, self.task_height = SIZES[size][0]

    def create_driver(self):
        super().create_driver()
        viewport = SIZES[self.size][1]
        if viewport is not None:
            # Headless Chrome's viewport is 800x600 and set_window_size does not
            # make it taller, so a 667-high task area would be cut off.
            self.driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
                "width": viewport[0], "height": viewport[1], "deviceScaleFactor": 1, "mobile": False,
            })
            self.inner_width, self.inner_height = self.driver.execute_script(
                "return [window.innerWidth, window.innerHeight];"
            )


class FactoryEnvironment(MiniWoBEnvironment):
    def __init__(self, size: str, **kwargs):
        self.size = size
        super().__init__(**kwargs)

    def _hard_reset_instance(self):
        if getattr(self, "instance", None):
            self.instance.close()
        self.instance = _FactoryInstance(self.size, index=0, **self.instance_kwargs)
        self.instance.start()
        self.instance.wait()


def make_env(task: str, action_space_config: ActionSpaceConfig, reward_processor) -> FactoryEnvironment:
    """The miniwob env for `factory/<name>`."""
    name = app_name(task)
    return FactoryEnvironment(
        size=app_size(name),
        subdomain=name,
        base_url=base_url(),
        # Each env sets the screen size on its config, so envs must not share one.
        action_space_config=copy.copy(action_space_config),
        field_extractor=quoted_fields,
        reward_processor=reward_processor,
    )

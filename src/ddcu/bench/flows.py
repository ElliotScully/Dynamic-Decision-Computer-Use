"""Written test flows: a natural-language instruction, a success check and a solver.

Flow files are `bench/flows/*.yaml`, each a list of mappings:

    - id: todomvc-add-complete
      apps: [todomvc-es5, todomvc-jquery]   # one instance per app
      instruction: "Add a todo 'buy milk' and mark it done."
      max_steps: 8
      viewport: desktop                     # or mobile (390x844); default desktop
      start: "/"                            # path appended to the app URL
      setup: "localStorage.setItem(...)"    # JS run before the page's scripts on every load (start state)
      check: {js: "return ...;", url: "regex"}   # all given conditions must hold at the end
      oracle: [{type: ".new-todo", text: "buy milk"}, {key: Enter}, {click: ".toggle"}]

Oracle steps (see `ddcu.bench.oracle`): click, type, key, scroll, drag. A flow instance is one
(flow, app, variant) with id "<flow id>@<app>", or "<flow id>~<k>@<app>" for variant k >= 1.

Variants rerun a flow with other values. `vars` holds variant 0's values and `variants` lists
the others; `{{name}}` in any field (instruction, check, oracle, setup, start, viewport...) is
replaced by them:

    vars: {desc: Salary, amount: "1500"}
    variants: [{desc: Bonus, amount: "250"}]
    instruction: "Add the income '{{desc}}' of '{{amount}}'."
"""

from __future__ import annotations

import re
from typing import Any
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from selenium.common.exceptions import JavascriptException

from ddcu.bench.paths import bench_dir
from ddcu.env.web_env import DESKTOP, MOBILE, RELOAD_KEYS, Viewport

VIEWPORTS = {"desktop": DESKTOP, "mobile": MOBILE}


@dataclass(frozen=True)
class Flow:
    id: str  # "<flow id>@<app>"
    flow: str
    app: str
    variant: int
    instruction: str
    max_steps: int
    check_js: str | None
    check_url: str | None
    oracle: list[dict] = field(default_factory=list)
    viewport: Viewport = DESKTOP
    start: str = "/"
    setup_js: str = ""

    @property
    def needs_reload(self) -> bool:
        """The solver reloads the page, which the model's action space cannot do yet."""
        return any(step.get("key") in RELOAD_KEYS for step in self.oracle)

    def passed(self, env) -> bool:
        """Whether the final page state satisfies the check."""
        if self.check_url and not re.search(self.check_url, env.current_url()):
            return False
        if not self.check_js:
            return True
        try:
            return bool(env.evaluate(self.check_js))
        except JavascriptException:  # the expected element is missing, so the state is wrong
            return False


_VAR = re.compile(r"\{\{(\w+)\}\}")


def _fill(value: Any, values: dict[str, Any]) -> Any:
    """`value` with every {{name}} replaced, through nested lists and mappings."""
    if isinstance(value, str):
        return _VAR.sub(lambda m: str(values.get(m.group(1), m.group(0))), value)
    if isinstance(value, list):
        return [_fill(v, values) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, values) for k, v in value.items()}
    return value


def _variants(spec: dict) -> list[dict]:
    """The spec once per variant, placeholders filled in (variant 0 first)."""
    base = {k: v for k, v in spec.items() if k not in ("vars", "variants")}
    defaults = spec.get("vars", {})
    filled = [_fill(base, {**defaults, **values}) for values in [{}, *spec.get("variants", [])]]
    for f in filled:
        if left := _VAR.findall(str(f)):
            raise ValueError(f"flow {spec['id']}: no value for {sorted(set(left))}")
    return filled


def load_flows(flow_dir: Path | None = None, only: list[str] | None = None) -> list[Flow]:
    """All flow instances. `only` filters by flow id, instance id or app name."""
    flows = []
    for path in sorted((flow_dir or bench_dir() / "flows").glob("*.yaml")):
        for raw in yaml.safe_load(path.read_text()) or []:
            for variant, spec in enumerate(_variants(raw)):
                for app in spec["apps"]:
                    check = spec.get("check", {})
                    suffix = f"~{variant}" if variant else ""
                    flows.append(Flow(
                        id=f"{spec['id']}{suffix}@{app}", flow=spec["id"], app=app, variant=variant,
                        instruction=spec["instruction"], max_steps=spec["max_steps"],
                        check_js=check.get("js"), check_url=check.get("url"), oracle=spec.get("oracle", []),
                        viewport=VIEWPORTS[spec.get("viewport", "desktop")], start=spec.get("start", "/"),
                        setup_js=spec.get("setup", "")))
    ids = [f.id for f in flows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate flow ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    if only:
        flows = [f for f in flows if {f.id, f.flow, f.app} & set(only)]
    return flows

"""Injected bugs: a patch for one app plus metadata, tied to the flows that exercise it.

Bug files are `bench/bugs/*.yaml`, each a list of mappings:

    - id: es5-toggle-dead
      app: todomvc-es5
      family: dead_control            # one of BUG_FAMILIES
      description: "Clicking a todo's checkbox does nothing."
      flows: [todomvc-add-complete]   # flow ids (not instances) that exercise it
      patch:
        source: [{file: controller.js, find: "...", replace: "..."}]   # served file rewritten
        js: "ddcuBug.swallow('.toggle');"   # runs before the page's scripts on every load; the
                                      # helpers in bench/bugs/helpers.js (ddcuBug.*) come first
        css: "..."                    # injected style sheet
        faults: [{match: "POST /api/articles", status: 500}]   # server answers with that status
      visual_only: false              # true if the effect shows only on screen, not in DOM/telemetry

Families (WebTestPilot-style labels plus the ones that need browser telemetry):
dead_control (click does nothing), wrong_target (acts on another item), stale_display (the screen
is not updated), wrong_value (wrong number or text), layout (overlap, overflow, clipping),
wrong_navigation (goes to the wrong place), console_error (uncaught exception or 5xx), and
state_lost (data lost on reload).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ddcu.bench.paths import bench_dir

BUG_FAMILIES = ("dead_control", "wrong_target", "stale_display", "wrong_value", "layout",
                "wrong_navigation", "console_error", "state_lost")


@dataclass(frozen=True)
class Bug:
    id: str
    app: str
    family: str
    description: str
    flows: list[str]
    source: list[dict] = field(default_factory=list)
    js: str = ""
    css: str = ""
    faults: list[dict] = field(default_factory=list)
    visual_only: bool = False


def load_bugs(bug_dir: Path | None = None) -> list[Bug]:
    bug_dir = bug_dir or bench_dir() / "bugs"
    helpers = (bug_dir / "helpers.js").read_text()
    bugs = []
    for path in sorted(bug_dir.glob("*.yaml")):
        for spec in yaml.safe_load(path.read_text()) or []:
            patch = spec.get("patch", {})
            if spec["family"] not in BUG_FAMILIES:
                raise ValueError(f"{spec['id']}: unknown family {spec['family']!r}")
            js = patch.get("js", "")
            bugs.append(Bug(
                id=spec["id"], app=spec["app"], family=spec["family"], description=spec["description"],
                flows=spec["flows"], source=patch.get("source", []), js=helpers + js if js else "",
                css=patch.get("css", ""), faults=patch.get("faults", []),
                visual_only=spec.get("visual_only", False)))
    ids = [b.id for b in bugs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate bug ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    return bugs

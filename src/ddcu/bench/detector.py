"""Telemetry-only bug detector: the free "tier 0" rules, no vision and no model.

A run is reported as buggy when browser telemetry shows any of: an uncaught exception or
console error, a 5xx response, a 4xx on a page resource (script, stylesheet, image, document;
4xx on fetch/XHR are normal app answers such as a failed login), a failed request, a page that
became wider than the viewport, or a click that hit a covering element.
"""

from __future__ import annotations

from dataclasses import dataclass, field

API_TYPES = frozenset({"Fetch", "XHR"})


@dataclass
class BugReport:
    bug: bool
    reasons: list[str] = field(default_factory=list)


def telemetry_report(events: list[dict]) -> BugReport:
    reasons = []
    for event in events:
        kind = event["kind"]
        if kind == "console_error":
            reasons.append(f"console error: {event['message'][:160]}")
        elif kind == "http_error" and (event["status"] >= 500 or event["type"] not in API_TYPES):
            reasons.append(f"HTTP {event['status']}: {event['method']} {event['url']}")
        elif kind == "request_failed":
            reasons.append(f"request failed: {event['url']} {event['message']}")
        elif kind in ("page_overflow", "click_intercepted"):
            reasons.append(f"{kind}: {event['message']}")
    return BugReport(bug=bool(reasons), reasons=reasons)

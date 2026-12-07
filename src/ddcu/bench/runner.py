"""Run flows on clean and bugged apps and record what happened.

A run is one (flow instance, bug or None) pair: start the app server (with the bug's source
patches and faults), open the page (with the bug's JS/CSS injected), let the policy act until
it says DONE, `max_steps` is reached or it gets stuck, then evaluate the flow's check.

Two reports are recorded per run: `detector` (telemetry rules only, see `ddcu.bench.detector`)
and `report` (the agent's own). The oracle reports a bug when the telemetry rules fire or when
its flawless solver fails, which on a clean app cannot happen; the other policies report from
telemetry only, until a verdict head exists.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict

from ddcu.bench.bugs import Bug
from ddcu.bench.detector import BugReport, telemetry_report
from ddcu.bench.flows import Flow
from ddcu.bench.oracle import OraclePolicy, StepFailed
from ddcu.bench.server import AppServer
from ddcu.env.web_env import WebEnv
from ddcu.types import ActionType, Policy

PolicyFactory = Callable[[WebEnv, Flow], Policy]


def run_flow(env: WebEnv, flow: Flow, bug: Bug | None, make_policy: PolicyFactory) -> dict:
    """One run; returns a JSON-serialisable record."""
    start = time.perf_counter()
    patches, faults = (bug.source, bug.faults) if bug else ([], [])
    error, steps, latency, passed_at = None, 0, 0.0, None
    with AppServer(flow.app, patches=patches, faults=faults) as server:
        scripts = [js for js in (flow.setup_js, bug.js if bug else "") if js]
        obs = env.reset(server.url + flow.start.lstrip("/"), flow.instruction, viewport=flow.viewport,
                        init_scripts=scripts, css=bug.css if bug else "")
        policy = make_policy(env, flow)
        policy.reset()
        try:
            for _ in range(flow.max_steps):
                decision = policy.act(obs)
                latency += decision.latency_s
                obs, _, terminated, _, _ = env.step(decision.action)
                steps += 1
                # Our models were trained on MiniWoB, where an episode ends by itself on
                # success, so they rarely emit DONE: note the first step the check passes.
                if passed_at is None and flow.passed(env):
                    passed_at = steps
                if terminated or decision.action.type == ActionType.DONE:
                    break
        except StepFailed as exc:
            error = f"stuck: {exc}"
        except Exception as exc:  # an invalid action from a model must not stop the benchmark
            error = f"{type(exc).__name__}: {exc}"
        success = error is None and flow.passed(env)
        telemetry = list(env.telemetry)
        actions = env.actions()
    detector = telemetry_report(telemetry)
    report = _agent_report(policy, detector, success, error)
    return {
        "flow": flow.id, "app": flow.app, "bug": bug.id if bug else None, "family": bug.family if bug else None,
        "success": success, "passed_at": passed_at, "steps": steps, "actions": actions, "latency_s": latency, "wall_s": time.perf_counter() - start,
        "error": error, "telemetry": telemetry, "detector": asdict(detector), "report": asdict(report),
    }


def _agent_report(policy: Policy, detector: BugReport, success: bool, error: str | None) -> BugReport:
    if not isinstance(policy, OraclePolicy):
        return detector
    reasons = list(detector.reasons)
    if not success:
        reasons.append(error or "flow check failed after a complete, correct run of the steps")
    return BugReport(bug=bool(reasons), reasons=reasons)

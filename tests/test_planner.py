"""Two-clock planner policy: plan parsing and replan triggers, with HTTP and the actor stubbed (CPU)."""

from PIL import Image

from ddcu.model import planner
from ddcu.teacher import api
from ddcu.types import Action, ActionType, Candidate, Decision, Observation

PLAN = '```json\n[{"do": "click the OK button", "expect": "a dialog closes"}, {"do": "click Submit", "expect": "done"}]\n```'


def _obs(color="white", step=0):
    return Observation(
        task="Click OK, then Submit.",
        screenshot=Image.new("RGB", (160, 210), color),
        candidates=[Candidate(index=0, ref=10, role="button", text="OK", bbox=(0, 0, 50, 20))],
        step=step,
    )


def test_parse_plan_accepts_fenced_list_and_wrapped_dict_and_rejects_junk():
    assert planner.parse_plan(PLAN) == [
        planner.Subgoal("click the OK button", "a dialog closes"), planner.Subgoal("click Submit", "done")]
    assert planner.parse_plan('Plan: {"subgoals": [{"do": "press Enter"}, {"expect": "no do"}]}') == [
        planner.Subgoal("press Enter", "")]
    assert planner.parse_plan("I cannot help") == [] and planner.parse_plan("[not json]") == []


def test_replans_on_start_failed_check_and_unchanged_screen(monkeypatch):
    prompts_sent = []

    def fake_post(url, headers, body):
        prompts_sent.append(body["messages"][0]["content"][0]["text"])
        return {"choices": [{"message": {"content": PLAN}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 50, "cost": 0.001}}

    acting_tasks = []

    def fake_decide(backbone, remote, threshold, obs):
        acting_tasks.append(obs.task)
        return Decision(Action(ActionType.CLICK, candidate=0), confidence=0.95, path="decide"), 0.95

    class Checker:
        cost_usd = 0.0
        answers = [False]

        def check(self, obs, expect):
            return self.answers.pop(0)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(api, "_post", fake_post)
    monkeypatch.setattr(planner, "decide_or_escalate", fake_decide)
    policy = planner.PlannerPolicy(None, planner.Planner(api.OpenRouterTeacher()), checker=Checker())

    policy.act(_obs())  # start: plan, act on subgoal 1
    policy.act(_obs("gray", 1))  # screen changed but the check says no: replan
    policy.act(_obs("gray", 2))  # same screen as before the last action: replan

    assert [r["replan"] for r in policy.step_log] == [
        "start", "the screen does not show: a dialog closes", "the screen did not change after the action"]
    assert "Previous plan" not in prompts_sent[0]
    assert "Step 1 went wrong: the screen does not show: a dialog closes." in prompts_sent[1]
    assert acting_tasks[0] == "Click OK, then Submit.\nCurrent step: click the OK button"
    assert policy.planner.calls == 3 and policy.remote_cost_usd == 0.003

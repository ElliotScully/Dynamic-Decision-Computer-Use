import threading
import time

from PIL import Image

from ddcu.eval.rollout import run_suite
from ddcu.types import Action, ActionType, Decision, Observation


class FakeEnv:
    """Succeeds when the policy clicks on the step equal to seed % 3; actions take time."""

    def reset(self, task, seed, defer_end=False):
        self.task, self.seed, self.step_no = task, seed, 0
        return Observation(task=task, screenshot=Image.new("RGB", (4, 4)), candidates=[])

    def step(self, action):
        time.sleep(0.01)
        self.step_no += 1
        done = self.step_no > self.seed % 3
        return self.reset(self.task, self.seed) if not done else None, float(done), done, False, {}

    def close(self):
        pass


class CountingPolicy:
    """Fails the test if two threads are inside `act` at once."""

    active = 0

    def reset(self):
        pass

    def act(self, obs):
        CountingPolicy.active += 1
        assert CountingPolicy.active == 1, "policy calls overlapped"
        time.sleep(0.002)
        CountingPolicy.active -= 1
        return Decision(action=Action(type=ActionType.CLICK, candidate=0), confidence=1.0, path="decide")


def test_parallel_suite_matches_serial_order_and_never_overlaps_policy_calls():
    tasks, seeds = [f"task-{i}" for i in range(6)], range(4)
    serial, _, _ = run_suite(FakeEnv, CountingPolicy, tasks, seeds, max_steps=5)
    threads_before = threading.active_count()
    parallel, summary, policies = run_suite(FakeEnv, CountingPolicy, tasks, seeds, max_steps=5, workers=3)

    key = lambda r: (r.task_name, r.seed, r.success, len(r.decisions))  # noqa: E731
    assert [key(r) for r in parallel] == [key(r) for r in serial]
    assert summary["episodes"] == 24 and len(policies) == 3
    assert threading.active_count() == threads_before

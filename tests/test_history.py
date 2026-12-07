from ddcu.env.history import History, rewrite_episode_histories
from ddcu.env.storage import action_to_dict, observation_to_dict
from ddcu.types import Action, ActionType, Candidate, Observation


def box(i, text="", checked=None, role="input_checkbox", y=0):
    return Candidate(index=i, ref=i, role=role, text=text, bbox=(0, 10 * i + y, 10, 10 * i + y + 8), checked=checked)


def click(i):
    return Action(ActionType.CLICK, candidate=i)


def screens():
    """Tick two different empty checkboxes, then press "Next" three times with no effect."""
    first = [box(0, checked=False), box(1, checked=False), box(2, "Next", role="button")]
    second = [box(0, checked=True), box(1, checked=False), box(2, "Next", role="button")]
    third = [box(0, checked=True), box(1, checked=True), box(2, "Next", role="button")]
    return [first, second, third, third, third, third], [click(0), click(1), click(2), click(2), click(2)]


def test_history_tells_apart_same_named_elements_and_merges_actions_that_change_nothing():
    cands, actions = screens()
    history = History()
    for before, action, after in zip(cands, actions, cands[1:]):
        history.add(action, before)
        history.settle(after)
    assert history.lines() == [
        'click input_checkbox "" @(5,4)',
        'click input_checkbox "" @(5,14)',
        'click button "Next" -> no change (x3)',
    ]
    assert len(history.actions()) == 5


def test_rewritten_trace_history_matches_the_live_history():
    cands, actions = screens()
    records = [{"step": k, "observation": observation_to_dict(Observation("t", None, c, step=k, history=["old"] * k)),
                "action": action_to_dict(a)} for k, (c, a) in enumerate(zip(cands, actions + [Action(ActionType.DONE)]))]
    assert rewrite_episode_histories(records) == len(records)

    history = History()
    for k, (before, action, after) in enumerate(zip(cands, actions, cands[1:]), 1):
        history.add(action, before)
        history.settle(after)
        assert records[k]["observation"]["history"] == history.lines()


def test_rewrite_keeps_history_whose_earlier_steps_are_missing():
    cands, actions = screens()
    records = [{"step": k, "observation": observation_to_dict(Observation("t", None, cands[k], step=k, history=["old"] * k)),
                "action": action_to_dict(actions[k])} for k in (2, 3)]
    assert rewrite_episode_histories(records) == 0
    assert records[1]["observation"]["history"] == ["old"] * 3

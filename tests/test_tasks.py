"""The v2 task suite and its held-out split."""

from collections import Counter

from ddcu.env.tasks import (
    HELDOUT_TASKS,
    NON_REPLAYABLE_TASKS,
    TASK_GROUPS,
    TRAIN_TASKS,
    is_heldout,
    task_family,
)

# Pinned so a change to the split rule, the salt or the task names shows up here.
EXPECTED_HELDOUT = [
    "click-button", "click-link", "click-test-transfer", "click-dialog-2", "focus-text",
    "click-shades", "click-checkboxes-soft", "tic-tac-toe", "login-user", "enter-text",
    "email-inbox-forward-nl", "daily-calendar", "social-media", "social-media-some",
    "scroll-text-2", "book-flight", "book-flight-nodelay", "copy-paste-2",
    "drag-sort-numbers", "drag-shapes",
]


def test_heldout_split_is_stable():
    assert HELDOUT_TASKS == EXPECTED_HELDOUT


def test_split_is_disjoint_and_covers_every_task():
    assert not set(TRAIN_TASKS) & set(HELDOUT_TASKS)
    assert sorted(TRAIN_TASKS + HELDOUT_TASKS) == sorted(TASK_GROUPS)


def test_heldout_is_about_a_fifth_and_spread_over_groups():
    assert 0.15 <= len(HELDOUT_TASKS) / len(TASK_GROUPS) <= 0.25
    assert set(Counter(TASK_GROUPS[t] for t in HELDOUT_TASKS)) == set(TASK_GROUPS.values())


def test_variants_share_a_split():
    assert task_family("click-tab-2-hard") == "click-tab-2"
    assert task_family("click-collapsible-2-nodelay") == "click-collapsible-2"
    splits = {}
    for task in TASK_GROUPS:
        splits.setdefault(task_family(task), set()).add(is_heldout(task))
    assert all(len(s) == 1 for s in splits.values())
    assert is_heldout("book-flight") and is_heldout("book-flight-nodelay")


def test_suite_size_and_replay_list():
    assert len(TASK_GROUPS) >= 60
    assert NON_REPLAYABLE_TASKS <= set(TASK_GROUPS)

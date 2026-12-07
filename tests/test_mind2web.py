"""Mind2Web adapter: a fake dataset row -> Observation, gold action, SFT record, metrics."""

import io
import json
import random

import pytest
from PIL import Image

from ddcu.data import mind2web, rank
from ddcu.eval.mind2web import parse_screenshot_action, score_screenshot_step, score_step
from ddcu.model.backbone import BackboneConfig, load_processor
from ddcu.model.prompts import build_choices, label_token_ids
from ddcu.teacher.export import write_jsonl
from ddcu.train import sft_data
from ddcu.types import Action, ActionType


@pytest.fixture(scope="module")
def processor():
    return load_processor(BackboneConfig())


def _candidate(node_id: str, tag: str, box: tuple[int, int, int, int], **attrs) -> str:
    attributes = {"backend_node_id": node_id, "bounding_box_rect": ",".join(map(str, box)), **attrs}
    return json.dumps({"tag": tag, "attributes": json.dumps(attributes), "backend_node_id": node_id})


def _row(op: str = "TYPE", value: str = "Boston") -> dict:
    """A 1280x3000 page whose target input sits far below the first screen."""
    page = io.BytesIO()
    Image.new("RGB", (1280, 3000), "white").save(page, format="PNG")
    html = ('<html backend_node_id="1"><body backend_node_id="2">'
            '<a backend_node_id="10"><text backend_node_id="11">Home</text></a>'
            '<label backend_node_id="20">City<input backend_node_id="21" type="text" placeholder="City"/></label>'
            '<button backend_node_id="30">Search <b backend_node_id="31">flights</b></button>'
            '<div backend_node_id="40"><span backend_node_id="41">Search flights</span></div>'
            '</body></html>')
    return {
        "action_uid": "uid-1", "annotation_id": "task-1", "website": "example", "domain": "Travel",
        "confirmed_task": "Find flights from New York to Boston on May 3",
        "operation": json.dumps({"op": op, "original_op": op, "value": value}),
        "pos_candidates": [_candidate("21", "input", (100, 2000, 300, 40), type="text", placeholder="City")],
        "neg_candidates": [
            _candidate("1", "html", (0, 0, 1280, 3000)),             # page-sized container: dropped
            _candidate("10", "a", (20, 20, 80, 20)),                 # outside the window: dropped
            _candidate("30", "button", (500, 2050, 120, 40)),
            _candidate("41", "span", (900, 1990, 100, 20), aria_label="unused"),
        ],
        "cleaned_html": html,
        "screenshot": {"bytes": page.getvalue(), "path": None},
        "action_reprs": ["[textbox] From -> TYPE: New York", "[textbox] City -> TYPE: Boston",
                         "[button] Search -> CLICK"],
        "target_action_index": "1",
    }


def test_row_becomes_observation_with_gold_among_single_token_choices(processor):
    obs, action = mind2web.convert_row(_row())
    assert obs.screenshot.size == (mind2web.VIEW_W, mind2web.VIEW_H)
    by_ref = {c.ref: c for c in obs.candidates}
    assert set(by_ref) == {21, 30, 41}
    assert (by_ref[30].role, by_ref[30].text) == ("button", "Search flights")
    assert (by_ref[21].role, by_ref[21].text, by_ref[21].editable) == ("input_text", "City", True)
    for c in obs.candidates:  # boxes are in cropped-screenshot pixels
        assert 0 <= c.bbox[0] < c.bbox[2] <= mind2web.VIEW_W and 0 <= c.bbox[1] < c.bbox[3] <= mind2web.VIEW_H
    assert action == Action(ActionType.TYPE, candidate=by_ref[21].index, text="Boston")
    assert {"Boston", "New York"} <= set(obs.text_options) and len(obs.text_options) >= 3
    assert obs.history == ["[textbox] From -> TYPE: New York"] and obs.step == 1

    choices = build_choices(obs, processor.tokenizer)
    assert any(c.action == action for c in choices)
    assert len(label_token_ids(processor.tokenizer, choices)) == len(choices)

    # SELECT becomes typing the option into the <select>; CLICK stays a click.
    assert mind2web.convert_row(_row("SELECT", "Boston"))[1] == action
    assert mind2web.convert_row(_row("CLICK", ""))[1] == Action(ActionType.CLICK, candidate=action.candidate)


def test_text_options_hold_only_what_the_agent_can_know(processor):
    # The lowercased gold matches the task's "Boston"; the action types the option's string.
    obs, action = mind2web.convert_row(_row(value="boston"))
    assert action.text == "Boston" and set(obs.text_options) == {"New York", "Boston", "May 3", "3"}
    # A value from nowhere is not offered: the step is kept but marked unsolvable.
    row = _row(value="Chicago")
    obs, action = mind2web.convert_row(row)
    assert "Chicago" not in obs.text_options
    assert not mind2web.to_record(row, obs, action, "s.jpg", "test_task", processor.tokenizer)["solvable"]
    # <select> options count, matched up to case and punctuation.
    options = mind2web.text_options("Pick up at 9 am", [], ["midnight", "9:00 AM"], random.Random(0))
    assert mind2web.matching_option("9 00 am", options) == "9:00 AM"


def test_record_round_trips_as_decide_only_sft_example(processor, tmp_path):
    row = _row()
    obs, action = mind2web.convert_row(row)
    obs.screenshot.save(tmp_path / "step.jpg")
    record = mind2web.to_record(row, obs, action, "step.jpg", "train", processor.tokenizer)
    write_jsonl([record], tmp_path / "train.jsonl")
    [loaded] = sft_data.load_records([tmp_path / "train.jsonl"], data_root=tmp_path)

    dataset = sft_data.SFTDataset([loaded], processor)  # both kinds asked for
    assert [kind for _, kind in dataset.items] == ["decide"]  # no reasoning -> no reason example
    example = dataset[0]
    label_id = example["label_ids"][example["target"]]
    assert example["input_ids"][-1] == label_id == example["labels"][-1]


def test_step_metrics():
    gold = Action(ActionType.TYPE, candidate=2, text="New York")
    assert score_step(gold, gold) == {"element": True, "op_f1": 1.0, "step_success": True}
    wrong_value = score_step(Action(ActionType.TYPE, candidate=2, text="York"), gold)
    assert wrong_value["element"] and not wrong_value["step_success"] and 0 < wrong_value["op_f1"] < 1
    assert score_step(Action(ActionType.CLICK, candidate=3), gold) == {"element": False, "op_f1": 0.0,
                                                                       "step_success": False}


def test_screenshot_protocol_parses_answers_and_scores_like_seeclick():
    size = (1000, 500)
    assert parse_screenshot_action('{"action": "type", "point_2d": [300, 400], "value": "Boston"}', size) == (
        "TYPE", (300.0, 200.0), "Boston")
    # Broken JSON still yields what the regexes find; no point -> None.
    assert parse_screenshot_action('{"action": "CLICK", "point_2d": [100, 100], "value": ""', size) == (
        "CLICK", (100.0, 50.0), "")
    assert parse_screenshot_action("I would click the button", size) == (None, None, "")

    box = (250, 150, 350, 250)
    hit = score_screenshot_step("SELECT", (300, 200), "may 3", "SELECT", "May 3", box)
    assert hit == {"element": True, "op_f1": 1.0, "step_success": True}  # values compared lowercased
    assert score_screenshot_step("CLICK", (300, 200), "", "HOVER", "", box)["step_success"]  # HOVER counts as CLICK
    miss = score_screenshot_step("TYPE", (10, 10), "Boston", "TYPE", "Boston", box)
    assert not miss["element"] and miss["op_f1"] == 1.0 and not miss["step_success"]


def test_full_page_elements_ranked_into_an_observation():
    row = _row()
    elements = mind2web.page_elements(row)
    assert {pe.element.node_id: pe.positive for pe in elements} == {"21": True, "1": False, "10": False,
                                                                     "30": False, "41": False}
    shown = mind2web.in_window(elements, mind2web.step_window(row))
    assert {pe.element.node_id for pe in shown} == {"21", "30", "41"}  # same pool as convert_row

    docs = [rank.element_doc(pe.role, pe.text, pe.element.attrs) for pe in shown]
    order = rank.rank(rank.BM25Ranker(), row["confirmed_task"], mind2web.row_history(row), docs)
    obs, _ = mind2web.convert_row(row)
    ranked, positives = mind2web.ranked_observation(obs, [shown[i] for i in order[:2]], mind2web.step_window(row))
    assert [c.ref for c in ranked.candidates] == [int(shown[i].element.node_id) for i in order[:2]]
    assert positives == {i for i, c in enumerate(ranked.candidates) if c.ref == 21}
    assert score_step(Action(ActionType.CLICK, candidate=0), Action(ActionType.CLICK), positives={0})["element"]

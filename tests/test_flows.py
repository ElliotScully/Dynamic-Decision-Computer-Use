import pytest

from ddcu.bench.flows import load_flows

FLOW = """
- id: add-item
  apps: [todo, notes]
  vars: {item: milk, count: "1"}
  variants:
    - {item: bread}
    - {item: eggs, count: "2"}
  instruction: "Add '{{item}}'."
  max_steps: 5
  check: {js: "return document.querySelectorAll('li').length === {{count}} && /{{item}}/.test(document.body.innerText);"}
  oracle: [{type: "#new", text: "{{item}}"}, {key: Enter}]
"""


def write(tmp_path, text):
    (tmp_path / "flows.yaml").write_text(text)
    return tmp_path


def test_variants_fill_every_field_and_keep_variant_zero_ids(tmp_path):
    flows = {f.id: f for f in load_flows(write(tmp_path, FLOW))}
    assert sorted(flows) == ["add-item@notes", "add-item@todo", "add-item~1@notes", "add-item~1@todo",
                             "add-item~2@notes", "add-item~2@todo"]
    first, eggs = flows["add-item@todo"], flows["add-item~2@todo"]
    assert (first.variant, first.instruction, first.oracle[0]["text"]) == (0, "Add 'milk'.", "milk")
    assert eggs.variant == 2 and "=== 2" in eggs.check_js and "/eggs/" in eggs.check_js
    assert "=== 1" in flows["add-item~1@todo"].check_js  # unset values come from vars
    assert {f.id for f in load_flows(tmp_path, only=["add-item"])} == set(flows)


def test_missing_value_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="count"):
        load_flows(write(tmp_path, FLOW.replace(', count: "1"', "")))

"""Step-level correctness labels for the gate and calibration.

`label_record` runs the decide and reason paths on a trace record (a teacher or
self step with a gold label, format of ddcu.teacher.export) and returns one row:
gate features, raw decide logits, and whether each path picked the gold choice.
"""

from __future__ import annotations

import numpy as np

from ddcu.gate.features import state_features
from ddcu.model.backbone import Backbone
from ddcu.model.decide import decide_readout
from ddcu.model.reason import reason
from ddcu.teacher.export import record_choices, record_observation


def label_record(
    backbone: Backbone, record: dict, run_reason: bool = True, max_new_tokens: int = 256
) -> tuple[dict, np.ndarray]:
    """One labelled row for a trace record, plus the readout hidden state (float16).

    Raises ValueError if the record's choices no longer match the current prompts.
    """
    obs = record_observation(record)
    choices = record_choices(record, obs, backbone.tokenizer)
    gold = next(i for i, c in enumerate(choices) if c.label == record["label"])
    readout = decide_readout(backbone, obs, with_hidden=True)
    decide_index = int(readout.logits.argmax())
    row = {
        "task": record["task"],
        "group": record.get("group"),
        "seed": record["seed"],
        "step": record["step"],
        "source": record.get("source"),
        "gold": gold,
        "logits": [round(float(z), 4) for z in readout.logits],
        "decide_index": decide_index,
        "decide_correct": decide_index == gold,
        "reason_correct": None,
        "reason_tokens": None,
        "features": state_features(readout.logits, choices, obs),
    }
    if run_reason:
        slow = reason(backbone, obs, max_new_tokens)
        row["reason_correct"] = slow.action == choices[gold].action
        row["reason_tokens"] = slow.tokens_generated
    return row, readout.hidden.numpy().astype(np.float16)

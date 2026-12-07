"""Run the three baseline policies on synthetic screens (plus data/samples if present).

Usage: uv run python scripts/smoke_model.py [--4bit] [--threshold 0.9]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ddcu.model.backbone import Backbone, BackboneConfig
from ddcu.model.decide import decide_readout
from ddcu.model.policies import AlwaysDecidePolicy, AlwaysReasonPolicy, ThresholdCascadePolicy
from ddcu.model.synthetic import synthetic_observation
from ddcu.env.storage import load_observation
from ddcu.types import Observation

SAMPLES_DIR = Path("data/samples")



def first_sample_per_task() -> list[Observation]:
    """One step-0 observation per MiniWoB task, if the env has dumped samples."""
    firsts = {p.name.split("_")[0]: p for p in sorted(SAMPLES_DIR.glob("*_0_0.json"), reverse=True)}
    return [load_observation(p) for p in sorted(firsts.values())]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--4bit", dest="load_in_4bit", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    backbone = Backbone(BackboneConfig(load_in_4bit=args.load_in_4bit))
    print(f"loaded {backbone.config.model_id}: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    observations = [
        synthetic_observation("Click the Submit button."),
        synthetic_observation('Enter "Alice" in the text box.', text_options=["Alice", "Bob"]),
        *first_sample_per_task(),
    ]
    policies = {
        "always-decide": AlwaysDecidePolicy(backbone),
        "always-reason": AlwaysReasonPolicy(backbone, args.max_new_tokens),
        f"cascade@{args.threshold}": ThresholdCascadePolicy(backbone, args.threshold, args.max_new_tokens),
    }

    # Warm-up so the first timed call doesn't include CUDA/kernel init.
    decide_readout(backbone, observations[0])

    for obs in observations:
        print(f"\n=== {obs.task}")
        readout = decide_readout(backbone, obs)
        for choice, p in zip(readout.choices, readout.probs.tolist()):
            print(f"  {choice.label}: {choice.description:<28} p={p:.3f}")
        for name, policy in policies.items():
            torch.cuda.reset_peak_memory_stats()
            d = policy.act(obs)
            print(
                f"  {name:<16} path={d.path:<6} action={d.action} conf={d.confidence:.3f} "
                f"latency={d.latency_s * 1000:.0f}ms gen={d.tokens_generated} in={d.input_tokens} "
                f"vis={d.visual_tokens} peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB"
            )
            if d.reasoning:
                print("    reasoning:", d.reasoning.replace("\n", " ")[:400])


if __name__ == "__main__":
    main()

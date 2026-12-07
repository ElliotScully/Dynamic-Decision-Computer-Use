"""Write the teacher work queue: one (task, seed) per line, prompt filled in.

    uv run scripts/teacher_batch.py                          # 15 seeds/eval task, 40/multistep task
    uv run scripts/teacher_batch.py --tasks login-user --multistep-seeds 5

Seeds stay below 1000 (evaluation uses 1000+). Tasks get seeds 0..N-1, and
sessions that already exist are skipped, so raising N extends the queue.
Hard multistep tasks get more seeds (SPEC §7: prioritize them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ddcu.env.tasks import NON_REPLAYABLE_TASKS, TASK_GROUPS, TRAIN_TASKS
from ddcu.teacher.session import EPISODE_FILE, default_session_dir

PROMPT_DOC = Path("docs/teacher.md")
QUEUE_PATH = Path("data/teacher/queue.jsonl")
TRAIN_SEED_LIMIT = 1000



def render_prompt(template: str, task: str, seed: int, session_dir: Path) -> str:
    return (template.replace("{task}", task).replace("{seed}", str(seed))
            .replace("{session_dir}", str(session_dir)))


def prompt_template(doc: Path = PROMPT_DOC) -> str:
    text = doc.read_text()
    return text.split("<!-- prompt:start -->\n", 1)[1].split("<!-- prompt:end -->", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-seeds", type=int, default=15, help="seeds per evaluation task")
    parser.add_argument("--multistep-seeds", type=int, default=40, help="seeds per multistep task")
    parser.add_argument("--tasks", nargs="*", default=TRAIN_TASKS)
    parser.add_argument("--out", type=Path, default=QUEUE_PATH)
    args = parser.parse_args()

    seeds_per_group = {"evaluation": args.eval_seeds, "multistep": args.multistep_seeds}
    if max(seeds_per_group.values()) > TRAIN_SEED_LIMIT:
        parser.error(f"training seeds must stay below {TRAIN_SEED_LIMIT}")
    template = prompt_template()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    queued = skipped = 0
    with args.out.open("w") as f:
        for task in args.tasks:
            if task in NON_REPLAYABLE_TASKS:
                print(f"excluded (non-deterministic replay): {task}")
                continue
            # Keyboard and drag tasks are multi-step too.
            group = TASK_GROUPS[task] if TASK_GROUPS[task] == "evaluation" else "multistep"
            for seed in range(seeds_per_group[group]):
                session_dir = default_session_dir(task, seed)
                if (session_dir / EPISODE_FILE).exists():
                    skipped += 1
                    continue
                prompt = render_prompt(template, task, seed, session_dir)
                f.write(json.dumps({"task": task, "seed": seed, "group": TASK_GROUPS[task],
                                    "session_dir": str(session_dir), "prompt": prompt}) + "\n")
                queued += 1
    print(f"queued {queued} episodes ({skipped} existing sessions skipped) -> {args.out}")


if __name__ == "__main__":
    main()

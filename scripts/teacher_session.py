"""Drive one teacher episode, one step per command (see docs/teacher.md).

    uv run scripts/teacher_session.py start --task login-user --seed 3
    uv run scripts/teacher_session.py act --session-dir data/teacher/sessions/login-user_3 \
        --label B --reasoning-file - <<'EOF'
    The username field [2] is empty, so ...
    EOF
    uv run scripts/teacher_session.py status --session-dir data/teacher/sessions/login-user_3

With DDCU_TEACHER_BROKER=<dir> set, commands are executed by a running broker
(`uv run scripts/teacher_broker.py <dir>`) instead of starting Chrome here.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.teacher import broker, session


def _reasoning(args) -> str:
    if args.reasoning is not None:
        return args.reasoning
    if args.reasoning_file == "-":
        return sys.stdin.read()
    return Path(args.reasoning_file).read_text()


def _request(args) -> dict:
    request = {"command": args.command,
               "session_dir": str(args.session_dir.resolve()) if args.session_dir else None}
    if args.command == "start":
        request.update(task=args.task, seed=args.seed, max_steps=args.max_steps)
        if request["session_dir"] is None:  # resolve here so the broker's cwd doesn't matter
            request["session_dir"] = str(session.default_session_dir(args.task, args.seed).resolve())
    elif args.command == "act":
        request.update(label=args.label, reasoning=_reasoning(args))
    return request


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("start", help="reset the task and write step_000.png/.md")
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--session-dir", type=Path, help="default: data/teacher/sessions/<task>_<seed>")
    p.add_argument("--max-steps", type=int, default=session.MAX_STEPS)

    p = sub.add_parser("act", help="apply the chosen label for the current step")
    p.add_argument("--session-dir", type=Path, required=True)
    p.add_argument("--label", required=True)
    text = p.add_mutually_exclusive_group(required=True)
    text.add_argument("--reasoning")
    text.add_argument("--reasoning-file", help="path, or - for stdin")

    p = sub.add_parser("status", help="print the current state")
    p.add_argument("--session-dir", type=Path, required=True)

    args = parser.parse_args()
    request = _request(args)

    broker_dir = os.environ.get("DDCU_TEACHER_BROKER")
    if broker_dir:
        response = broker.call(Path(broker_dir), request)
        if not response["ok"]:
            sys.exit(response["output"])
        print(response["output"])
        return

    warnings.filterwarnings("ignore")  # miniwob/gymnasium warnings drown the output
    try:
        if args.command == "status":
            print(broker.handle(request, None, None))
        else:
            with MiniWoBEnv() as env:
                print(broker.handle(request, env, session.load_tokenizer()))
    except broker.EXPECTED_ERRORS as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()

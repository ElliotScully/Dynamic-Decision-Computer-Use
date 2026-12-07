"""Run teacher-session commands for clients that can't start Chrome themselves.

Some agent sandboxes kill Chrome on launch. The broker owns one MiniWoBEnv and
executes `start` / `act` / `status` requests that clients drop as JSON files:

    <broker_dir>/requests/<id>.json   -> written by the client (atomic rename)
    <broker_dir>/responses/<id>.json  -> {"ok": bool, "output": str}

`handle` is also what the CLI runs directly when no broker is configured, so
both paths execute the same code.
"""

from __future__ import annotations

import json
import os
import time
import uuid
import warnings
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.teacher import session

CLIENT_TIMEOUT_S = 600.0
POLL_S = 0.2
EXPECTED_ERRORS = (ValueError, FileExistsError, FileNotFoundError, session.ReplayError)


def handle(request: dict, env: MiniWoBEnv | None, tokenizer) -> str:
    """Execute one command; returns the text the CLI prints."""
    command = request["command"]
    session_dir = Path(request["session_dir"]) if request.get("session_dir") else None
    if command == "status":
        episode = session.load_episode(session_dir)
    elif command == "start":
        session_dir = session_dir or session.default_session_dir(request["task"], request["seed"])
        episode = session.start(env, tokenizer, request["task"], request["seed"], session_dir,
                                request["max_steps"])
    elif command == "act":
        episode = session.act(env, tokenizer, session_dir, request["label"], request["reasoning"])
    else:
        raise ValueError(f"unknown command {command!r}")
    return session.describe(session_dir, episode)


def serve(broker_dir: Path) -> None:
    """Process requests forever, one at a time, with a single browser."""
    warnings.filterwarnings("ignore")
    requests, responses = broker_dir / "requests", broker_dir / "responses"
    requests.mkdir(parents=True, exist_ok=True)
    responses.mkdir(parents=True, exist_ok=True)
    tokenizer = session.load_tokenizer()
    print(f"teacher broker serving {broker_dir}", flush=True)
    with MiniWoBEnv() as env:
        while True:
            for path in sorted(requests.glob("*.json"), key=lambda p: p.stat().st_mtime):
                request = json.loads(path.read_text())
                try:
                    response = {"ok": True, "output": handle(request, env, tokenizer)}
                except EXPECTED_ERRORS as exc:
                    response = {"ok": False, "output": f"error: {exc}"}
                except Exception as exc:  # keep serving; report to the client
                    response = {"ok": False, "output": f"broker error: {type(exc).__name__}: {exc}"}
                _write_atomic(responses / path.name, response)
                path.unlink()
                print(f"{request['command']} {request.get('session_dir')}: ok={response['ok']}", flush=True)
            time.sleep(POLL_S)


def call(broker_dir: Path, request: dict) -> dict:
    """Send one request and wait for its response."""
    name = f"{time.time():.6f}-{uuid.uuid4().hex[:8]}.json"
    _write_atomic(broker_dir / "requests" / name, request)
    response_path = broker_dir / "responses" / name
    deadline = time.monotonic() + CLIENT_TIMEOUT_S
    while time.monotonic() < deadline:
        if response_path.exists():
            response = json.loads(response_path.read_text())
            response_path.unlink()
            return response
        time.sleep(POLL_S)
    raise TimeoutError(f"no broker response after {CLIENT_TIMEOUT_S:.0f}s; is the broker running?")


def _write_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)

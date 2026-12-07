"""Serve teacher-session commands with one local browser (see ddcu.teacher.broker).

    uv run scripts/teacher_broker.py data/teacher/broker
    # clients: DDCU_TEACHER_BROKER=data/teacher/broker uv run scripts/teacher_session.py ...
"""

import sys
from pathlib import Path

from ddcu.teacher.broker import serve

if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())

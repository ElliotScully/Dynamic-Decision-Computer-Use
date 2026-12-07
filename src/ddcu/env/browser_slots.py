"""Machine-wide cap on concurrent browsers.

Many agents run validators, harvesters and benchmarks on this machine at once. Unbounded
Chrome instances once filled RAM and swap and crashed it. Each browser holds one of
`DDCU_BROWSER_SLOTS` (default 2) file locks for its lifetime, and opens only while at least
`DDCU_MIN_FREE_MB` (default 8192) of memory is available. A crashed process releases its lock
automatically. Set DDCU_BROWSER_SLOTS higher on dedicated machines such as Modal containers.
"""

from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

SLOT_DIR = Path(os.environ.get("DDCU_SLOT_DIR", "/tmp/ddcu-browser-slots"))
POLL_S = 2.0


def available_mb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 1 << 30  # not Linux: no limit


class BrowserSlot:
    def __init__(self):
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        slots = int(os.environ.get("DDCU_BROWSER_SLOTS", "2"))
        min_free = int(os.environ.get("DDCU_MIN_FREE_MB", "8192"))
        SLOT_DIR.mkdir(parents=True, exist_ok=True)
        waited = False
        while True:
            if available_mb() >= min_free:
                for i in range(slots):
                    fd = os.open(SLOT_DIR / f"slot{i}", os.O_CREAT | os.O_RDWR, 0o666)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        os.close(fd)
                        continue
                    self._fd = fd
                    return
            if not waited:
                print(f"waiting for a browser slot ({slots} max, {min_free} MB free needed)", flush=True)
                waited = True
            time.sleep(POLL_S)

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # closing drops the lock
            self._fd = None

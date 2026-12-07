"""Exit when a spawned Modal call returns or raises (a preempted call that Modal restarts keeps waiting)."""
import sys

import modal

fc = modal.FunctionCall.from_id(sys.argv[1])
while True:
    try:
        print("finished:", fc.get(timeout=50))
        break
    except TimeoutError:
        continue
    except Exception as e:
        print("failed:", type(e).__name__, str(e)[-800:])
        sys.exit(1)

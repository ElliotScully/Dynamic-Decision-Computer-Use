"""Cancel a spawned SFT call once its step-N checkpoint is on the volume (to train only that far).

    uv run python ops/stop_at_step.py <run> <step> <function call id>
"""
import subprocess
import sys
import time

import modal

run, step, call_id = sys.argv[1], sys.argv[2], sys.argv[3]
fc = modal.FunctionCall.from_id(call_id)
while True:
    listing = subprocess.run(["uv", "run", "modal", "volume", "ls", "ddcu", f"checkpoints/sft/{run}/step{step}"],
                             capture_output=True, text=True).stdout
    if "adapter_model.safetensors" in listing:
        time.sleep(90)  # let the trainer state and val metrics land too
        fc.cancel()
        print(f"step {step} saved; cancelled {call_id}")
        break
    try:
        print("finished:", fc.get(timeout=60))
        break
    except TimeoutError:
        continue

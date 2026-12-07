# Modal run helpers

Shell helpers to wait for Modal runs and chain evals. Run them from the repo root.

- `wait_call.py <fc-id>`: block until a spawned Modal function call returns or fails.
- `gpu_slot.sh`: source it, then call `gpu_slot` before a launch. It waits while 8 or more Modal containers are running; the workspace limit is 10 GPUs.
- `eval_run.sh <run> [adapter|step<N>]`: merge, then run held-out MiniWoB ×10 (decide, and our own planner), ScreenSpot 300 and honest Mind2Web.
- `eval_factory.sh <run>`: held-out factory apps ×5 (`factory_heldout.txt`).
- `after_sft.sh <run> [fc-id]`: optionally wait for training, pick the best validated step, then run every eval plus TestBench clean flows.
- `harvest_dagger.sh <round> <merged model>`: DAgger harvest on 4 A10 shards (6 browsers each), merged to `data/dagger/r<round>/traces_train.jsonl`.
- `sft_probe.sh`: 60-step training-speed probes (results in docs/results.md).
- `select_step.sh <run> <steps...>`: merge each step and pick the best by held-out factory success with the model required to stop; `after_sft.sh` then uses it.
- `stop_at_step.py <run> <step> <call id>`: cancel a spawned SFT run once its step-N checkpoint is saved (train only that far).
- `eval_completion.sh [head]`: SFT-f with the task-complete head at thresholds 0.7 / 0.9 (factory must-stop, TestBench), plus plain SFT-f on TestBench.

Local GPU (RTX 5060, shared with the display):
- `local_job.sh <cmd>`: run one heavy job in a RAM-capped systemd scope (`MEM_MAX`, no swap) under `gpu_watchdog.sh` (`LIMIT_MB`).
- `gpu_watchdog.sh <cmd>`: kill the job's process group when total GPU memory passes `LIMIT_MB`; prints the peak.
- `local_lib.sh`: shared steps for local QLoRA runs (`train`, `wait_step`, `eval_factory`, `eval_testbench`, `evaluate` in 4-bit with the unmerged adapter).
- `rft.sh [first] [last]`: self-training rounds: harvest the model's own must-stop successes (`scripts/harvest_rft.py`), retrain from SFT-f with them, evaluate.
- `overnight.sh`, `overnight2.sh`: the 2026-12-05 overnight A/B (history v2 vs. + previous screen); results in docs/results.md.

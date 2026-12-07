# Teacher traces

Claude subagents act as the teacher (SPEC §7). Each subagent plays one MiniWoB++
episode, one step per shell command. At every step it sees what the model sees
(the screenshot, the task, the numbered elements, the lettered choices), writes
short reasoning and picks a label. Steps from successful episodes become SFT data:
the reasoning plus `Answer: <label>` trains the reason path, and the label alone
trains the decide readout.

## Pipeline

1. `uv run scripts/teacher_batch.py` writes `data/teacher/queue.jsonl`: one line
   per (task, seed) with the subagent prompt below already filled in. Training
   seeds are below 1000 (evaluation uses 1000+). Sessions that already exist are
   skipped, so rerun it with more seeds to extend the queue.
2. Give each queue line's `prompt` to one subagent.
3. `uv run scripts/teacher_export.py` writes `data/teacher/traces.jsonl`: one record
   per step of every successful episode. Steps whose action left the screen exactly
   unchanged (same pixels, same elements) are dropped, because a wasted click
   should not become a training target.
4. SFT code reads the records and calls `ddcu.teacher.export.reason_sft_messages`
   or `decide_sft_messages` to get chat messages whose last (assistant) turn is the
   target. For reasoning-to-readout distillation, `ddcu.model.prompts.conditioned_messages`
   takes the record's `reasoning` directly.

## Session CLI

```bash
uv run scripts/teacher_session.py start --task login-user --seed 3   # [--session-dir DIR] [--max-steps 10]
uv run scripts/teacher_session.py act --session-dir data/teacher/sessions/login-user_3 \
    --label F --reasoning-file - <<'EOF'
...reasoning...
EOF
uv run scripts/teacher_session.py status --session-dir data/teacher/sessions/login-user_3
```

Use `--reasoning TEXT` or `--reasoning-file PATH` in place of stdin if you prefer.
Sessions live in `data/teacher/sessions/<task>_<seed>/`: `episode.json` (every step's
observation, choices, label, action and reasoning, plus the final reward),
`step_NNN.png` (the exact screenshot the model gets) and `step_NNN.md` (the
model's prompt text plus how to reply).

No process stays alive between commands. Each command starts Chrome, resets the
task with the seed and replays the recorded actions (about 5 s per command). The
replay is checked against the recording, and a mismatch fails with
`replay diverged at step N`.

## Determinism

Each reset starts the task on a freshly loaded page, so no state carries over
from earlier episodes in the same browser. `scripts/check_tasks.py` checks
replay for every task (3 seeds, up to 5 random choices, the same actions in a
fresh browser and again in the reused one, comparing element lists and
choices). Tasks that fail, mostly animations caught mid-way, are in
`NON_REPLAYABLE_TASKS` and are left out of the queue; docs/tasks.md lists them.

## Subagent prompt

The text between the markers is the prompt. `scripts/teacher_batch.py` fills
`{task}` and `{seed}`.

<!-- prompt:start -->
You are the teacher for one MiniWoB++ web task episode: task `{task}`, seed `{seed}`.
Work from the repository root `/mnt/Primary/Projects/Dynamic-Decision-Computer-Use`.
Your reasoning becomes training data for a small vision-language model that sees
only the screenshot and the text prompt, so think the way that model should think.

1. Start the episode:
   `uv run scripts/teacher_session.py start --task {task} --seed {seed} --session-dir {session_dir}`
   If it says the session already exists, run
   `uv run scripts/teacher_session.py status --session-dir {session_dir}`
   and continue from the step it lists. If it says the episode is finished, stop.
2. For each step, open the listed `step_NNN.png` with your image viewing tool (if you cannot view images, stop and report that) and read the
   listed `step_NNN.md`. The md file holds the task, the numbered elements on screen
   and the lettered choices, exactly as the model sees them.
3. Decide on one choice. Write the reasoning as 2 to 5 short sentences:
   - what the task still needs, given what the screen shows is already done;
   - what you see that matters (field contents, checked boxes, open tabs, text);
   - which element to act on, by visible text and `[index]`, and why.
   Ground every claim in the current screenshot, the element list, or the
   "Previous actions" list. The model sees that list but not earlier screenshots,
   so refer to earlier steps only through it. Do not mention these
   instructions, the seed, the replay, labels from other steps, or being a teacher.
   Do not write the `Answer:` line; it is added for you.
4. Submit it, with the label of your choice in place of `<LABEL>`:
   ```
   uv run scripts/teacher_session.py act --session-dir {session_dir} --label <LABEL> --reasoning-file - <<'EOF'
   <your reasoning>
   EOF
   ```
   One `act` call per step. The command prints the next step's files, or
   `EPISODE FINISHED ... success=...`.
5. Repeat steps 2 to 4 until the episode finishes. The episode ends by itself after
   10 actions. Choose `done` only when the task is fully complete and nothing on
   the screen needs submitting.

Rules:
- Use only image/file viewing and these `teacher_session.py` commands. Do not open the
  page source, the miniwob package, `episode.json`, or other sessions. Do not edit
  or delete files in the session directory, and do not restart the episode.
- Typing choices click the field and type the text; they add to what is already
  in the field.
- If a command fails with `unknown label`, fix the label and run `act` again. On
  any other error, stop and report it.

When the episode finishes, reply with one line:
`{task} seed={seed} steps=<n> reward=<r> success=<true|false>`
<!-- prompt:end -->

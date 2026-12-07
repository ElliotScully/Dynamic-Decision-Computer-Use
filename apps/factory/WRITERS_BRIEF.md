# Brief for app writers

You're one of 8 agents writing apps for our app factory in parallel. The apps become training environments for a small computer-use model. Each app's JS oracle produces exact gold actions, so app quality and variety are what matter.

## Read first
- `apps/factory/AUTHORING.md` is the rules. Follow it exactly.
- The three example apps in `apps/factory/` (`account-settings.html`, `shop-checkout.html`, `tag-editor.html`). Copy their structure.
- `~/.agents/skills/coding-preferences/SKILL.md`, for code style.

## Your job
- Write about **30 apps** in your assigned domain. Each is one self-contained HTML file named `apps/factory/<your-prefix>-<name>.html`. **Every file name starts with your prefix**, so nobody collides. Write only files with your prefix.
- **Make every app pass** `uv run scripts/validate_apps.py <app> --seeds 5`. Fix apps until they pass. Delete any you can't fix rather than leaving them broken.
- **Size mix:** mostly `app` (375x667) and `desktop` (800x600). Use `standard` (160x210) at most rarely.
- **Realism:** apps should look and behave like real product UI. That means headers and navigation, plausible content, distractor buttons and links, and several views or pages where it fits. Avoid toy layouts.
- **Length:** most apps take 3–10 oracle steps. Make about a third of them longer multi-page flows (6–10 steps).
- **Variety across seeds:** item names, order, layout details, labels and distractors change with the seed. Phrase the utterance several ways: imperative, goal-style ("Make sure…"), and with different detail. Some tasks need a small inference, like "the cheapest", "the one from last Tuesday", "the unread message from Sam", or "the item marked urgent".
- **Skill coverage:** across your 30 apps, use every skill on the AUTHORING list that fits your domain. Include at least 3 apps using `keyboard-shortcut` and 2 using `drag` or `copy-paste` where they fit. Include `select-dropdown`, `date-picker`, `tabs`, `modal-dialog`, `search-filter` and `table` where natural.
- **Recovery:** make apps `recoverable: true` when the domain allows it, with an oracle that recovers from wrong actions.
- **Step text:** return `step_text` (a short subgoal) from the oracle on every step, and `expect` where it's easy.
- **Don't copy benchmarks:** don't recreate any known web-agent benchmark task (MiniWoB, Mind2Web, WebArena and the like). Write original apps for your domain. If the validator prints a look-alike warning, rename and redesign the app.

## Constraints
- **No GPU use at all.** The local GPU drives the user's display. Everything here is CPU.
- **Run the validator one app at a time,** with no parallel runs. 10 agents share this machine's browsers.
- **Don't edit the harness:** that's `src/ddcu/`, `scripts/`, `AUTHORING.md`, the example apps, and other agents' apps. If you find a harness bug, work around it in your app and describe it in your report.
- **No git commits.** No network or CDN in apps.

## Report (short)
- The number of apps that pass, by size.
- Skill counts.
- Average oracle steps.
- Any harness problems you hit.
- Your list of app names.

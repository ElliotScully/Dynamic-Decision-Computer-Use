# Writing an app-factory app

An app is one self-contained HTML file, `apps/factory/<app-name>.html`, that generates a small
task from a seed, ends the episode with a reward, and ships an **oracle**: JavaScript that returns
the correct next action from the live page. The harness uses the oracle to check the app
(`scripts/validate_apps.py`), to record gold training traces (`scripts/harvest_factory.py`), and
later to label the states a trained model visits (DAgger). No teacher model is involved, so the
oracle must be exactly right.

Read `account-settings.html` (typing, checkboxes, scrolling, a confirm dialog), `shop-checkout.html`
(two views, radio buttons, an irreversible step) and `tag-editor.html` (small size, typing and
pressing Enter) first.

Don't copy tasks from the MiniWoB benchmark (the files under `miniwob/html/miniwob/`): it is our
evaluation set. Build realistic apps instead. The validator warns when the app name, title or an
utterance is close to a held-out benchmark task.

## File template (default: app size, 375x667)

```html
<!DOCTYPE html>
<html>
<head>
<title>App name</title>
<script type="application/json" id="ddcu-app">
  {"size": "app", "skills": ["click", "type"], "recoverable": true}
</script>
<link rel="stylesheet" type="text/css" href="../core/core.css">
<script src="../core/core.js"></script>
<script src="../core/d3.v3.min.js"></script>
<style>
  /* app size: 375x667 task area, query kept outside the screenshot (copy these 5 lines as is) */
  #wrap, #sync-task-cover { width: 375px; height: 667px; }
  #wrap { position: relative; overflow-x: hidden; overflow-y: auto; background: #fff; }
  #query { position: absolute; left: 380px; top: 0; width: 160px; height: auto; }
  #reward-display, #click-canvas { left: 380px; }
  #area { font-size: 14px; padding: 0; }
  /* ... your styles ... */
</style>
<script>
var target = null;                          // what the app must look like when the task is done

var genProblem = function() {               // runs on every reset: rebuild ALL state from core.* randomness
  d3.select('#area').html('');
  // ... build the page, choose the target, set handlers that call core.endEpisode(...) ...
  d3.select('#query').html('Type "Ada Quill" into the name field, then click Save.');
}

window.oracle = function() {                // next action that makes progress, from the live state
  // return {type: 'click', el: someElement, step_text: 'click Save', expect: 'The form is saved.'};
}

window.onload = function() { core.startEpisode(); }
</script>
</head>
<body>
<div id="query"></div>
<div id="wrap"><div id="area"></div></div>
</body>
</html>
```

The `ddcu-app` block must be valid JSON (no comments inside it). Put new apps' metadata there:

- `size`: see below.
- `skills`: a non-empty list from this fixed set, naming what the app makes the model do:
  `click`, `type`, `select-dropdown`, `checkbox`, `radio`, `date-picker`, `keyboard-shortcut`
  (any `press_key`), `copy-paste`, `drag`, `scroll`, `tabs`, `modal-dialog`, `search-filter`,
  `table`, `multi-page-nav`. The validator warns if the oracle types, scrolls or drags and the
  skill is missing.
- `recoverable`: see "Oracle must recover from mistakes".

Only `../core/` (`core.js`, `core.css`, `d3.v3.min.js`, `d3.v4.min.js`, `jquery-ui/`,
`jquery-ui-hacks.js`) and `../common/` (`ui_utils.js`, `shapes.js`) may be loaded. No CDN or
network. Files starting with `_` are not apps.

Names: lowercase-kebab, one app per file. `checkout-2` counts as a variant of `checkout` and
lands in the same train/held-out split, so use the suffix for near-copies only.

## Which size

Use **app** unless you have a reason not to.

- **app (375x667, default)**: a phone-sized page. The query is **not** in the screenshot (the
  model gets it as text). Content taller than 667 px scrolls inside `#wrap`, which the model sees
  as a scrollable container with SCROLL choices (100 px per scroll). Use the template above.
- **desktop (800x600)**: for layouts that need width (sidebar plus content, tables). Same
  template with `#wrap, #sync-task-cover { width: 800px; height: 600px; }`, `#query { left: 810px; }`
  and `#reward-display, #click-canvas { left: 810px; }`. It costs about three times the image
  tokens of **app**, so use it only when the layout requires it.
- **standard (160x210)**: one small widget only. Set `"size": "standard"`, drop the `<style>`
  block, and use `<div id="wrap"><div id="query"></div><div id="area"></div></div>`. The query bar
  (inside the screenshot) is 44 px high at 10 px font (about 3 lines of 30 characters); the area
  below it is about 160x166.

## Oracle API

```js
window.oracle = function() {
  return {type: 'click' | 'type' | 'press_key' | 'scroll' | 'drag' | 'done',
          el: <DOM element or null>, text: <string>, target: <DOM element>,
          step_text: <string>, expect: <string>};
}
```

| type        | `el`                    | `text`                           | notes                                              |
|-------------|-------------------------|----------------------------------|----------------------------------------------------|
| `click`     | element to click        | -                                |                                                    |
| `type`      | text input / textarea   | the text to type                 | focuses `el`, then types `text` (see text rule)    |
| `press_key` | -                       | `Enter`, `Tab`, `Backspace`, `Escape`, `Space`, `ArrowUp/Down/Left/Right`, `Ctrl+A/C/V` | goes to the focused element; only offered while something is focused (after a `type` or a click on an input) |
| `scroll`    | scrollable container    | `down` or `up`                   | `#wrap` (or any `overflow:auto` box) when its content overflows |
| `drag`      | element to drag         | `up`/`down`/`left`/`right`, or omit and pass `target` | mouse events; element must be a jQuery UI draggable, a d3 drag, or `draggable="true"` |
| `done`      | -                       | -                                | rarely right: end the episode with `core.endEpisode` instead |

`step_text` (optional but please give it) is this one step as a short instruction naming the
element by its visible text: `"toggle Weekly digest"`, `"scroll down to the save button"`.
`expect` (optional) is what the screen shows once the step is done: `"Weekly digest is checked."`.
Harvested records store both and they feed planner training, so keep them accurate and plain.
`step_text` and `expect` are not parsed, so they may contain quotes freely.

**What the model can act on.** Candidates are the visible *leaf* elements (no element children;
text-only elements and inputs), with their box clipped to the screenshot, plus scrollable,
draggable, droppable and focused containers. Therefore:

- An element that is off screen (below the fold, inside an unscrolled container), zero-size or
  `display:none` is not a candidate. Return `scroll` first. The validator reports this as
  "not a candidate".
- If `el` is not a candidate but exactly one candidate is inside it (a `<button>` around one text
  `<span>`, a `<label>` around one checkbox), that one is used. Zero or several candidates inside
  is an error.
- Clicks are performed with `element.click()` plus `focus()`: use `click` handlers. `mousedown`,
  hover, double-click, right-click, text selection and CSS `:hover` menus are not available.
- Checkboxes and radios show up as `input_checkbox` / `input_radio` candidates with a checked
  state; their label text is a separate text candidate.
- Empty elements (a spacer `<div>`, an empty `<p>`) with a size become text-less candidates and
  clutter the choices. Add elements only when they have content.

The validator also checks that the action is one the model is offered (`build_choices`): at most
552 choices per screen (clickable candidates + text options x text inputs + scroll/key/drag
choices). Keep screens under about 40 candidates.

### Oracle must recover from mistakes

The oracle runs on the **live state**, never a fixed script or step counter, and it must be pure
(no side effects). It must name a correct next step from every state a learner can reach: after
a wrong checkbox, after text typed twice, after a dialog opened by accident, after a wrong
product was added. Then we can let a model act and label each state it visits.

- Check state in the order: dialogs/modals open? wrong values to undo? what is still missing?
  the submit step last.
- Typing **appends**, so to correct a text field the oracle must clear it: click it (focus),
  `Ctrl+A`, `Backspace`, then type. Copy this helper into every app that types:

  ```js
  var typeInto = function(el, text, what) {   // null when el already holds text
    if (el.value === text) return null;
    if (el.value === '') return {type: 'type', el: el, text: text, step_text: 'type ' + text + ' into ' + what};
    if (document.activeElement !== el) return {type: 'click', el: el, step_text: 'click ' + what + ' to clear it'};
    if (el.selectionStart !== 0 || el.selectionEnd !== el.value.length) return {type: 'press_key', text: 'Ctrl+A'};
    return {type: 'press_key', text: 'Backspace'};
  }
  ```
- Prefer designs where wrong actions are harmless or undoable: a wrong save shows a message and
  the task goes on; a destructive button opens a "Cancel / Delete" dialog first; "Add" turns into
  "Remove". Make only the truly irreversible step end the episode with reward -1.
- `recoverable`: `true` when the oracle can finish after any 1-2 wrong actions. The validator
  checks it: it takes 1-2 random offered actions at the start of two seeds, then the oracle
  must still earn reward 1.0 (the random picks are fixed per app and seed, so a failure repeats;
  the message names the actions). Set `false` when a wrong action can end the episode or leave
  it unsolvable (a placed order cannot be taken back); then the oracle should still return the
  best fix it can (or `done`), and the check is skipped.

## Text rule: typed values must be quoted in the utterance

The model can only type strings from its **text options**, which are the double-quoted substrings
of the utterance (`#query` text). So:

- Every value the oracle types must appear in the utterance inside straight double quotes,
  exactly as typed: `Set the name to "Mira Stone"` and `{type: 'type', el: box, text: 'Mira Stone'}`.
  Not derived (no upper-casing, no sums), not read off the screen, no `"` inside the value.
- Quote **only** values to type. Labels and button names go unquoted (`click Save`), because every
  quoted string becomes a text option and bloats the choice list.
- A field the task types into must start empty (use `placeholder` for hints), because typing
  appends. Compare the whole value when checking success.
- The oracle types a whole value in one `type` action (keydown/keypress/input/keyup fire per
  character, so key handlers work). Then `press_key` Enter if the UI needs it (see `tag-editor`).

## Seeded randomness and variety

- Draw **all** randomness from `core.randi(min, max)` (max exclusive), `core.randf`, `core.sample(list)`,
  `core.shuffle(list)`. Miniwob seeds them per reset, so the same seed gives the same problem.
  Don't use the clock, timers, `fetch`, or CSS animations/transitions (a screenshot mid-animation
  is not reproducible). The validator resets seed 0 twice and fails if the first screens differ.
- `genProblem` runs on every reset and must rebuild everything, including variables you set at
  load time. Don't use `alert`, `confirm` or `prompt` (they block the browser).
- Make seeds differ in what a model must read and decide, not only in a value: vary the layout
  (section order, one column vs. rows, spacing), labels (use synonyms: "Save", "Apply", "Update
  settings"), item order, colors (accent, backgrounds), which items are targets, how many steps
  are needed, and add distractors.
- Phrase the utterance **several ways** (3+ templates picked with `core.sample`, with different
  word order and verbs), not one sentence with slots.
- Aim for tens of distinct problems, not 5. Check with `--seeds 10`.

## Rewards

- Success: `core.endEpisode(1.0)`. The oracle must reach reward 1.0 (harvest only keeps
  full-reward episodes; the validator fails partial reward).
- Failure that ends the task (an irreversible wrong action such as confirming a delete or placing
  the wrong order): `core.endEpisode(-1.0)`. Harmless wrong clicks should not end the episode.
- `core.endEpisode` only rewards once per episode, so calling it from several handlers is safe.
- The time limit is disabled, but the oracle has **10 steps** (scrolls and key presses count).
  Aim for 3-8.

## What makes an app useful for training

The goal is a model that can use real UIs. The model already solves one-click tasks.

- **Multi-step**: 3-8 actions with dependencies (add item, then check out, then fill the form).
  The validator warns when a seed is solved in one step.
- **Realistic**: looks like a product screen (settings, shop, inbox, calendar, booking, admin
  table, editor toolbar, onboarding wizard), not a grid of colored boxes. Use real-looking copy.
- **Distractors**: several buttons with the same text in different rows, similar labels, decoy
  sections, destructive buttons next to safe ones, controls that are already in the target state.
- **State changes**: views that switch, items that appear after an action, content below the fold.
- **Unambiguous**: exactly one correct way to finish, stated by the utterance. No tasks that need
  counting, arithmetic or reading a value to type, no free drawing, no timing.
- Don't tune an app to a specific model. A fixed hash of the app name decides which apps are
  held out (about 15%) for evaluation.

## Validate

```bash
uv run scripts/validate_apps.py my-app --seeds 5      # one app, well under a minute
uv run scripts/validate_apps.py --seeds 5             # all apps
```

Per seed it checks: the oracle earns reward 1.0 within 10 steps, every oracle action is an
element/action the model is offered, every screen has at least 2 candidates, and the console is
clean. Per app: metadata is valid, utterances differ across seeds, a repeated seed reproduces the
first screen, and (if `recoverable`) the oracle recovers from random actions. It warns about
one-step solutions, undeclared skills and look-alikes of held-out benchmark tasks. It prints a
PASS/FAIL table with the reasons and exits 1 on any failure. To look at a page in a normal
browser, open `<root>/factory/<name>.html`, where `<root>` is the output of
`uv run python -c "from ddcu.env.factory import serving_root; print(serving_root())"`
(it holds the `../core` and `../common` links the page needs).

Harvest (maintainers): `uv run scripts/harvest_factory.py --seeds 20` writes
`data/factory/traces_train.jsonl` (train apps only).

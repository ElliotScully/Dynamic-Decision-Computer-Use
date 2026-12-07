# Task suite v2

Source of truth: `src/ddcu/env/tasks.py` (`TASK_GROUPS`, `TRAIN_TASKS`,
`HELDOUT_TASKS`, `NON_REPLAYABLE_TASKS`). It also lists the MiniWoB tasks left
out and why. 94 of the 125 MiniWoB tasks are in the suite.

## Groups

- **evaluation**: the answer can be read off the first screen; one or two clicks.
- **multistep**: several dependent actions, typing, hidden state or a small inference step.
- **keyboard**: needs PRESS_KEY (copying text, opening an autocomplete list, nudging a slider).
- **drag**: needs DRAG.

| group | tasks | train | heldout |
|---|---|---|---|
| evaluation | 23 | 17 | 6 |
| multistep | 57 | 46 | 11 |
| keyboard | 6 | 5 | 1 |
| drag | 8 | 6 | 2 |
| all | 94 | 74 | 20 |

## Held-out split

A task is held out when the first 8 bytes of `sha256("ddcu-heldout-0:<family>")`,
read as an integer, are divisible by 5. The family is the task name without `-nodelay`, `-easy`, `-medium` or `-hard`. So a
task's split never depends on which other tasks are in the suite, and timing or
difficulty variants of a held-out task are held out with it. Held-out tasks
are never used for training data: the teacher queue (`scripts/teacher_batch.py`,
`scripts/teacher_api.py`), self-trace harvesting and screen collection default
to `TRAIN_TASKS`. Evaluation reports `success_rate_by_split`.

Held-out tasks were chosen by the hash alone, so some (click-button, login-user,
enter-text) were in the v1 training suite: models trained on v1 traces have
seen them.

## Replayability

`scripts/check_tasks.py` plays up to 5 random choices on seeds 0-2, replays the
same choices in a fresh browser and again in the reused one, and compares the
element lists and choices. Tasks that diverged in any run are not replayable
and are skipped by teacher sessions. Most of them animate (the collapsible
sections, the pie menu and the datepicker fade in), so the screen depends on
when it is captured. The `-nodelay` variants of those tasks replay fine.
email-inbox, email-inbox-forward, email-inbox-important and social-media each
diverged once while 20 browsers ran at the same time and replayed fine in every
other run.

## Tasks

"Needs" lists the action types a solution uses (DONE is always available).
"Max choices" is the largest number of typed choices seen during the replay
check; the label pool has 552 single-token labels.

| task | group | split | replayable | needs | max choices |
|---|---|---|---|---|---|
| click-button | evaluation | heldout | yes | click | 23 |
| click-link | evaluation | heldout | yes | click | 14 |
| click-tab | evaluation | train | yes | click | 5 |
| click-test | evaluation | train | yes | click | 2 |
| click-test-2 | evaluation | train | yes | click | 3 |
| click-test-transfer | evaluation | heldout | yes | click | 3 |
| click-dialog | evaluation | train | yes | click | 71 |
| click-dialog-2 | evaluation | heldout | yes | click | 73 |
| click-widget | evaluation | train | yes | click | 11 |
| click-color | evaluation | train | yes | click | 5 |
| click-shape | evaluation | train | yes | click | 10 |
| identify-shape | evaluation | train | yes | click | 7 |
| count-shape | evaluation | train | yes | click | 11 |
| count-sides | evaluation | train | yes | click | 7 |
| grid-coordinate | evaluation | train | yes | click | 26 |
| unicode-test | evaluation | train | yes | click | 23 |
| focus-text | evaluation | heldout | yes | click | 2 |
| focus-text-2 | evaluation | train | yes | click | 7 |
| click-option | evaluation | train | yes | click | 20 |
| click-checkboxes | evaluation | train | yes | click | 20 |
| click-checkboxes-transfer | evaluation | train | yes | click | 24 |
| click-shades | evaluation | heldout | yes | click | 14 |
| buy-ticket | evaluation | train | yes | click | 13 |
| click-checkboxes-soft | multistep | heldout | yes | click | 26 |
| click-tab-2 | multistep | train | yes | click | 28 |
| click-tab-2-easy | multistep | train | yes | click | 14 |
| click-tab-2-medium | multistep | train | yes | click | 15 |
| click-tab-2-hard | multistep | train | yes | click | 15 |
| click-collapsible | multistep | train | no | click | 16 |
| click-collapsible-nodelay | multistep | train | yes | click | 3 |
| click-collapsible-2 | multistep | train | no | click | 29 |
| click-collapsible-2-nodelay | multistep | train | yes | click | 29 |
| click-button-sequence | multistep | train | yes | click | 15 |
| click-menu | multistep | train | yes | click | 6 |
| click-menu-2 | multistep | train | yes | click | 25 |
| click-pie | multistep | train | no | click | 15 |
| click-pie-nodelay | multistep | train | yes | click | 15 |
| ascending-numbers | multistep | train | yes | click | 6 |
| find-greatest | multistep | train | yes | click | 2 |
| odd-or-even | multistep | train | yes | click | 23 |
| navigate-tree | multistep | train | yes | click | 11 |
| tic-tac-toe | multistep | heldout | yes | click | 10 |
| generate-number | multistep | train | yes | click | 16 |
| login-user | multistep | heldout | yes | click, type | 22 |
| login-user-popup | multistep | train | yes | click, type | 22 |
| enter-text | multistep | heldout | yes | click, type | 4 |
| enter-text-dynamic | multistep | train | yes | click, type | 16 |
| enter-password | multistep | train | yes | click, type | 20 |
| enter-text-2 | multistep | train | yes | click, type | 18 |
| enter-date | multistep | train | yes | click, type | 16 |
| enter-time | multistep | train | yes | click, type | 16 |
| form-sequence-2 | multistep | train | yes | click, type | 29 |
| form-sequence-3 | multistep | train | yes | click | 30 |
| use-spinner | multistep | train | yes | click | 19 |
| choose-date | multistep | train | no | click | 65 |
| choose-date-easy | multistep | train | no | click | 65 |
| choose-date-medium | multistep | train | no | click | 65 |
| choose-date-nodelay | multistep | train | yes | click | 65 |
| multi-layouts | multistep | train | yes | click, type | 29 |
| multi-orderings | multistep | train | yes | click, type | 30 |
| email-inbox | multistep | train | yes | click, type, scroll | 37 |
| email-inbox-noscroll | multistep | train | yes | click, type | 26 |
| email-inbox-delete | multistep | train | yes | click, scroll | 18 |
| email-inbox-forward | multistep | train | yes | click, type, scroll | 28 |
| email-inbox-forward-nl | multistep | heldout | yes | click, type, scroll | 18 |
| email-inbox-forward-nl-turk | multistep | train | yes | click, type, scroll | 25 |
| email-inbox-important | multistep | train | yes | click, scroll | 22 |
| email-inbox-nl-turk | multistep | train | yes | click, scroll | 26 |
| email-inbox-reply | multistep | train | yes | click, type, scroll | 24 |
| email-inbox-star-reply | multistep | train | yes | click, type, scroll | 26 |
| search-engine | multistep | train | yes | click, type | 17 |
| phone-book | multistep | train | yes | click | 22 |
| order-food | multistep | train | yes | click, scroll | 36 |
| daily-calendar | multistep | heldout | yes | click, type | 28 |
| social-media | multistep | heldout | yes | click, scroll | 27 |
| social-media-all | multistep | train | yes | click, scroll | 33 |
| social-media-some | multistep | heldout | yes | click, scroll | 43 |
| scroll-text-2 | multistep | heldout | yes | click, scroll | 18 |
| book-flight | multistep | heldout | yes | click, type | 31 |
| book-flight-nodelay | multistep | heldout | no | click, type | 77 |
| copy-paste | keyboard | train | yes | click, press_key | 18 |
| copy-paste-2 | keyboard | heldout | yes | click, press_key | 28 |
| use-autocomplete | keyboard | train | yes | click, type, press_key | 23 |
| use-autocomplete-nodelay | keyboard | train | yes | click, type, press_key | 19 |
| use-slider | keyboard | train | yes | click, press_key, drag | 20 |
| form-sequence | keyboard | train | yes | click, press_key, drag | 23 |
| drag-box | drag | train | yes | click, drag | 14 |
| drag-circle | drag | train | yes | click, drag | 7 |
| drag-single-shape | drag | train | yes | click, drag | 7 |
| drag-items | drag | train | yes | drag | 56 |
| drag-sort-numbers | drag | heldout | yes | drag, click | 42 |
| drag-shapes | drag | heldout | yes | click, drag | 39 |
| drag-shapes-2 | drag | train | yes | click, drag | 59 |
| resize-textarea | drag | train | yes | click, drag | 36 |

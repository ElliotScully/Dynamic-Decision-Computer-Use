# Benchmark apps

Eight real open-source web apps, served as plain static files by `ddcu.bench.server.AppServer`
(one server per run, so no state carries over). No Docker or container is needed to *run* them.
Each app's `build.sh` downloads one pinned upstream commit into `<app>/upstream/` (untrusted,
git-ignored, never executed) and copies the served files to `<app>/site/`. `site/` is kept in
the tree, so the benchmark runs without network. `build_all.sh` rebuilds everything; only
`conduit` needs `podman` (its front end is compiled in a `node:22-slim` container with
`pnpm install --ignore-scripts`).

| App | What it is | Upstream (pinned commit) | License |
|---|---|---|---|
| `todomvc-es5` | TodoMVC, vanilla ES5 build | https://github.com/tastejs/todomvc @ `ff43b02e` (`examples/javascript-es5/dist`) | MIT |
| `todomvc-jquery` | TodoMVC, jQuery + Handlebars + Director | same, `examples/jquery/dist` | MIT |
| `todomvc-vue` | TodoMVC, Vue 3 | same, `examples/vue/dist` | MIT |
| `conduit` | RealWorld "Conduit" blog (Vue 3 front end) | https://github.com/mutoe/vue3-realworld-example-app @ `741c215e` | MIT |
| `kards` | Kanban board (cards, tasks, boards) | https://github.com/waterrmalann/kards @ `790b31b8` | MIT |
| `notes` | Simple Note App (plain HTML/JS) | https://github.com/mohammedasker/NotesApp @ `346d89c8` | MIT |
| `expenses` | Expense Tracker (plain HTML/JS) | https://github.com/illostephanie4/expense-tracker @ `965561cd` | MIT |
| `sb-admin` | SB Admin 2, Bootstrap 4 admin/dashboard template | https://github.com/startbootstrap/startbootstrap-sb-admin-2 @ `f0309881` | MIT |

Bundled third-party code inside `site/`: Font Awesome 4.7 in `kards` (vendored from cdnjs; CSS
MIT, fonts SIL OFL 1.1); Bootstrap, jQuery, Chart.js, DataTables and Font Awesome Free in
`sb-admin` (MIT; Font Awesome Free fonts SIL OFL 1.1, icons CC BY 4.0), as shipped by upstream.

## Changes we make to the upstream builds
- `todomvc-*`: an empty `learn.json` stub, because `base.js` fetches it and the 404 would show up as noise.
  These builds keep todos in memory (upstream stubbed out localStorage), so there is no reload-persistence flow.
- `kards`: Font Awesome loaded from `vendor/` instead of a CDN (the benchmark browser blocks other hosts).
- `conduit`: built with an empty `VITE_API_HOST`, so the app calls `/api` on its own origin;
  `conduit/mock_api.py` (ours) is an in-memory RealWorld API with seeded users (`alice`, `bob`, password
  `password123`) and six articles. It is a test double, not a secure server.
- `sb-admin`: only the HTML pages, `css/`, `js/`, `img/` and the six `vendor/` libraries it uses.

Flows live in `bench/flows/`, injected bugs in `bench/bugs/`; both refer to these app names.

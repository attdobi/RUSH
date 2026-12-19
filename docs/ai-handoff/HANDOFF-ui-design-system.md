# Handoff: one design system across the whole site

Written 2026-12-19 by Claude (cloud thread "Revamp RUSH website UI") for Attila and for any agent that works on the web UI next. It follows [HANDOFF-ui-loop-hero.md](HANDOFF-ui-loop-hero.md) and builds on [HANDOFF-mini-live-build.md](HANDOFF-mini-live-build.md).

## Branch and base

- Branch: `claude/project-thread-q6v8xe`.
- Base: `claude/mini-live-build` at `07486c1`, the dark build that is live on the mini. The pull request targets that branch, not `main`.
- Nothing here has been deployed. The site runs from the mini, so the mini has to test this branch with real run data and then cut a release as [HANDOFF-mac-mini-rush-ui.md](HANDOFF-mac-mini-rush-ui.md) describes.
- The second round (below, "Second round: decision tree view and a more interactive graph") added two read-only GET routes to the web server, so the mini has to restart the web service when it takes this branch. Before that round the branch was front end only.

## What this round did

Every page (Overview, Run, Summary, Review, Benchmarks) was redesigned on one shared system. The work is front end only: no backend file, no catalog entry, no price, no model default and no experiment result changed. The pages still make the same requests to the same endpoints.

The base (`web/system.css`, `web/shell.js`, fonts, footer) was written first. Five agents then took one area each in parallel on their own branches, and their work was merged here without conflicts.

| Area | Files | Main changes |
| --- | --- | --- |
| Shared system | `web/system.css`, `web/shell.js`, `web/vendor/fonts/`, shell parts of `web/index.html` | Tokens, type (Geist and Geist Mono, self-hosted, OFL), sticky glass top bar, page titles, buttons, fields, cards, chips, tables, disclosure, empty and loading states, focus ring, motion, footer, scroll reveal. |
| Overview | `web/about.js`, `web/reference.js`, `web/overview.css`, `web/review.css`, `web/loop-hero.*`, `web/demo-showcase.css` | Hero entrance, walkthrough with numbered stage tabs, a "case file" evidence card and Previous and Next, "On this page" links, model cost table with provider marks and cost bars, technical reference folds. `web/loop-art.js` is deleted (it was unused). |
| Run setup | config part of `web/index.html`, `web/run-trigger.js` (rendering only), `web/run.css` | Four numbered steps (Judge panel, Loop settings, Advanced settings, Launch), presets as a segmented control, an estimate readout, judge tiles, a grouped price list in edit mode, field hints, a launch area with the consent tile and code field. |
| Run history | `web/experiment.js`, `web/history.css`, history part of `web/index.html` | Status chip and stat strip, rebuilt learning curve (theme colours, marker shapes, crosshair tooltip, legend toggles, keyboard support, data table), judge table, gate decisions as a timeline, cycle stepper, "changes since the first cycle" cards, confusion heatmap, loading, empty and offline states. |
| Policy graph | `web/policy-graph.js`, `web/policy.css`, `web/graph-light.css`, `web/provenance.js`, graph part of `web/index.html` | Deterministic radial layout in place of the force simulation, shapes and colours by node type, neighbour highlight, zoom and pan controls, keyboard navigation, "new since" badges, details panel, provenance disclosure with "Copy prompt". |
| Summary, Review, Benchmarks | `web/summary.js`, `web/adjudicate.js`, `web/benchmarks.js`, `web/justifications.js`, `web/results.css`, three sections of `web/index.html` | Shared toolbars, stat tiles, agreement bars, tier bar, pager, compact phone cards, benchmark rows with status chips, restyled evidence drawer with focus trap. `web/results-light.css` is now a three-line shell kept only because a test names it. |

Screenshots of the final tree, taken in a clone, are in [screenshots/design-system/](screenshots/design-system/): eleven desktop views at 1440 wide and one sheet of six phone views at 390 wide. The Benchmarks one shows dashes for scores because a clone has no run outputs.

## How the styles are layered

Order in `web/index.html`:

`styles.css`, `review.css`, `workspace.css`, `results-light.css`, `graph-light.css`, `interface.css` (the mini's colour tokens), `system.css`, `loop-hero.css`, `demo-showcase.css`, then one sheet per area: `overview.css`, `run.css`, `history.css`, `policy.css`, `results.css`.

Rules for whoever edits next:

- Colours come from `interface.css`. Everything else shared (spacing, radii, type, shadows, motion, the four stage colours `--stage-1` to `--stage-4`) comes from `system.css`. A page sheet should use those tokens and the `.ui-*` helpers (`.ui-btn`, `.ui-field`, `.ui-card`, `.ui-chip`, `.ui-kicker`, `.ui-empty`, `.ui-skeleton`, `.ui-sr`, `.ui-lift`) and should not declare its own.
- The header comment of `system.css` explains the selector prefixes it uses to win over the old sheets. In the tool views that is `main :is(#experiment,#summary,#adjudicate,#benchmarks)`. Field and select rules start with `html[data-theme]`.
- Both themes are supported. Light overrides sit on `html[data-theme="light"]`.
- `data-reveal` on an element fades it in on scroll. `shell.js` skips this when the visitor prefers reduced motion.
- The `?v=` string on every asset in `web/index.html` is now `rush-ui-r87`. Bump it with any asset change.
- `tree.css` is the last sheet, after `results.css`. `tree-view.js` loads after `policy-graph.js`.

## Copy and behaviour changes that need Attila's yes

These came with the redesign. Each is small, but they change words or behaviour that existed before, so they are listed rather than assumed.

Run setup:

- "Enter code to run" is now a field labelled "Launch code" with the placeholder "Enter code".
- The estimate note reads "Estimate for one pass" and "Excludes caching, drafting, retries and review."
- New one-line hints under the four loop fields, a helper under the consent box and a note in the launch area ("A live run calls the selected models and can incur charges. No model is called until you start the run.").
- "Dataset splits" now sits above "Evaluation". The group label "Gate and readouts" is "Gate".
- On phones in edit mode, the Compress and Reasoning switches appear once a judge is ticked.
- The Start button looks inactive until the consent box is ticked and a code is entered. It still responds to a click the same way as before.

Policy graph:

- A plain mouse wheel and a one-finger swipe now scroll the page. Zoom is by the buttons, Ctrl or Cmd plus wheel, or pinch. A double-click on empty canvas does nothing. A double-click on a node zooms to it (second round).
- The layout is deterministic, so the same version always draws the same picture.
- "New since" badges compare only against versions already loaded in the session (`PREFETCH_BASELINE = false` in `policy-graph.js`). Setting it to `true` makes one extra GET of `/api/policy/graph` so the badges are there on first load.

Summary, Review, Benchmarks:

- Review status chips name the state only (confirmed, overturned, uncertain, open) with the detail on the line below.
- Benchmarks reads "3 of 3 cycles accepted" where it read "3 accepted / 3". The gate reads Off, Metric rule, Metric + critic or Critic only.
- In the evidence drawer, "SME truth" is "Reference label" and "l2_label" is "Node".
- Summary: thumbnails open the evidence drawer, the "Misaligned" column is merged into "Agreement", and the row toggle is the last column.
- Some figures are now derived in the browser from data that was already shown: the gate F1 delta, split counts, the tier bar, the importance bar and the majority label.

Overview:

- The hero stages now use the walkthrough's names: Compare votes, Verify the label, Refine the rule, Check the impact.

One bug was fixed on the way: votes in the review queue were labelled "unknown model".

## Second round: decision tree view and a more interactive graph

Asked for by Attila on 2026-12-19, with a phone screenshot of the live site: fix formatting that is off, make the knowledge graph more interactive, and allow a decision tree view that can show that trees grow as deterministic decision paths, whether they converge, and whether they give the judge value in cost or in decision quality (recall and false positive rate).

### The formatting in the screenshot

The screenshot was the "Adjudication fields" table on the Overview, on a phone, with the first column wrapping one or two letters per line. That is the live build (`07486c1`). This branch already fixed it in the first round. Checked by running the live build's code and this branch side by side with a scan that looks for any word whose letters sit on more than one line: the live code has six such words at 320 and 390 wide, this branch has none on all five pages, both demos, with every fold open. Nothing more was needed, but it only reaches the site when the mini releases this branch.

### Decision tree view

On the Run page, the "Policy evolution" block has a switch: Knowledge graph or Decision tree. The link `#policy-tree` opens the tree directly.

| File | What it does |
| --- | --- |
| `web/tree-view.js`, `web/tree.css` | The whole view. No build step, d3 from `web/vendor/`. |
| `pipeline/web/handlers_tree.py` | Two read-only routes. `GET /api/tree-experiments[?area=]` lists tree runs, newest first. `GET /api/tree-experiments/{id}` returns one run with every accepted tree version and the knowledge graph runs it can be compared with. |
| `pipeline/web/handlers_runs.py` | Two lines of dispatch for those routes. |
| `tests/test_web_tree_api.py` | 14 tests for the routes. |
| `tests/smoke.cjs` | Allows the new GET path and opens the tree view once. |

What the view shows:

- The tree as a diagram (or as an outline, which reads better on a phone and for screen readers). Solid line for yes, dotted for no. Select a question to see where each answer leads. Select a leaf to see the full path of answers that always ends there.
- "Walk a decision": answer yes or no and follow one path to its label. This is the determinism shown directly.
- "Play growth": steps through `t0`, `t1`, ... and each accepted split grows out of the leaf it replaced. New nodes carry a green dot.
- Convergence card: system macro F1 after each accepted split, on the gate items and on the locked validation items, with a sentence that says only what the run shows (for example whether a split was still accepted in the final cycle). The chart has a crosshair, keyboard support and a data table.
- Tree versus knowledge graph card: recall, false positive rate, macro F1, cost per 1,000 decisions, model answers per decision, cost of the run, cycles to the best gate score and the flip rate on reruns. The graph column fills only when a knowledge graph run recorded the same `split_plan.fingerprint` as the tree run, so both arms saw the same items. It lists what makes a pair unfair (different seed, models or drafter, a dry run, an unfinished arm).

Where the data comes from: `data/tree-experiments/<texp-id>/experiment.json` and `trees/t<n>.json`, which is what `scripts/run_tree_experiment.py` writes on the tree arm branch (PR 3, `claude/project-thread-3uzc1s`, see `HANDOFF-decision-trees.md` there). That branch is not merged into this one. The view needs nothing from it at run time: it only reads those files when they exist.

Three states, and the rule for each:

1. **No tree run on disk** (the state of the live site today). The view shows a hand-written example tree with a clear "Example" banner and the option "Example tree (not a result)". It has no scores, and both cards say what they will show. The example trees are in `EXAMPLES` at the top of `tree-view.js`. They are illustrations, not results, and must stay labelled.
2. **A dry run or a simulated run.** The view shows it with a red "Simulated" or "Dry run" banner and the same chip on both cards, and costs read "No charge in a dry run". Do not remove these marks.
3. **A live run.** Shown as measured.

What the routes never send: `notes` (it holds a local path), fit, gate and validation item ids, and anything outside an allow list in `handlers_tree.py` (`_STATE_FIELDS` and the lists beside it). A new field in the run file does not reach the browser until it is added there. Run ids must match `texp-...`, and the run folder is not served as static files.

Not verified: a live tree run (none exists; the tree arm has only been run offline). The view was built against two offline simulated runs made with PR 3's `--simulate-accuracy` in a scratch checkout. They were not committed. The comparison columns were checked once with a throwaway knowledge graph fixture that was deleted.

### Knowledge graph

All in `web/policy-graph.js` and `web/policy.css`. No endpoint changed.

- **Search.** A field beside the guideline list. Every word typed has to appear in a guideline's id, short key, title or kind. Matches stay lit and the rest dim. Enter steps through the matches, Shift+Enter goes back, Escape clears.
- **Legend switches.** Each node kind and link kind in the legend is now a button that hides or shows it. "new since ..." dims everything that was already in the earlier version. "Show everything" appears when something is hidden. The root has no switch.
- **Play.** A Play button beside the version picker steps from the first policy version to the last, about two seconds each, with the existing transitions. Changing the version by hand stops it.
- **Zoom to selection.** A target button, the F key, or a double-click on a node frames that guideline and the ones it links to.
- **Full window.** The block is laid over the page (`.is-expanded`), with the same selection, zoom and version. Escape or the same button puts it back. The Tab key stays inside while it is open.

One shared rule changed for this: in `system.css` the view entry animation no longer keeps its end state (`backwards` in place of `both`). With the old value every view kept a transform after it faded in, and a `position:fixed` overlay inside a view was placed against the view instead of the window.

### Checks for the second round

| Check | Result |
| --- | --- |
| `RUSH_PORTABLE=1 python -m pytest -q tests` | 716 passed, 3 skipped, 1 failed (the same known failure as before). |
| `validate_foundation.py`, `validate_web_sampler.js`, `node --check` on every `web/*.js` | Passed. |
| `tests/smoke.cjs` at 390 and 1440 wide with `RUSH_SMOKE_NO_RUN_DATA=1` | Passed, including the new graph search, full window and decision tree steps. |
| `tests/layout.cjs` | Widths 320 to 1366 pass, then the expected stop at the Summary detail row. |
| Split-word scan at 320 and 390 wide, tree view and Run page, both demos | None. |
| Horizontal overflow at 320, 390, 768, 1024 and 1440, graph and tree | None. No page errors. |
| Tree view by hand in Chromium: example, simulated MNIST run with 11 versions, simulated GenAI run, both themes, keyboard, phone | Works. |

### Left for the next round

1. Run the two arms for real on one split plan and look at both cards with measured numbers. The convergence sentence and the pairing rules were only exercised on simulated numbers.
2. A knowledge graph run has no "cost per 1,000 decisions" in its record, so that cell reads "Not recorded" for the graph. `scripts/compare_policy_arms.py` on PR 3 computes it. Either record it in the run or have the route compute it the same way.
3. The Run page's cycle history above "Policy evolution" still describes the knowledge graph run when the tree is showing.
4. Tree runs cannot be started from the page. That is on purpose for now.

## Checks

Run on the final tree of the first round in a cloud clone, Chromium through Playwright:

| Check | Result |
| --- | --- |
| `RUSH_PORTABLE=1 python -m pytest -q tests` | 702 passed, 3 skipped, 1 failed. The failure is `tests/test_panel_defaults.py::test_run_trigger_default_panel_is_diverse_low_reasoning`, which also fails on the base `07486c1`. It is waiting on Attila's choice of the Gemini default and is not touched here. |
| `python scripts/validate_foundation.py` | Passed. |
| `node scripts/validate_web_sampler.js` | Passed. |
| `node --check` on every `web/*.js` | Passed. |
| `tests/smoke.cjs` at 390 and 1440 wide | Passed with `RUSH_SMOKE_NO_RUN_DATA=1` (see below). |
| `tests/layout.cjs` | Widths 320 to 1366 pass. It then stops at the Summary detail row, which needs run outputs that are not in a clone. |
| Horizontal overflow, 15 widths from 320 to 1920, five views, both demos | None. No page errors. |
| Deep links (`#about-prices`, `#about-details`, `#about-example`) and scroll reveal with motion on | Land under the sticky bar. Nothing stays hidden. |

The two browser tests now run outside the mini:

```
export NODE_PATH=$(npm root -g)          # if Playwright is installed globally
RUSH_SMOKE_NO_RUN_DATA=1 node tests/smoke.cjs http://127.0.0.1:8876 /tmp/smoke
RUSH_LAYOUT_DEMO=mnist RUSH_BASE_URL=http://127.0.0.1:8876 node tests/layout.cjs
```

`RUSH_SMOKE_NO_RUN_DATA=1` treats missing files under `/data/runs/` as optional. Leave it unset on the mini so the test stays strict there.

## Not verified. Please check on the mini before a release.

- **Real run data.** A clone has no `data/runs` outputs. Summary rows, benchmark scores, review resolutions and some evidence images were only seen with throwaway fixture data that was never committed. MNIST run history (six recorded runs) was seen with real data. GenAI has no recorded runs in a clone, so only its empty states were seen.
- Safari, Firefox, a physical phone and screen readers. All checks were Chromium.
- `tests/layout.cjs` to the end, and `tests/smoke.cjs` without `RUSH_SMOKE_NO_RUN_DATA`.
- No run was started and nothing was posted to the API, by design.

## What is left

1. Test on the mini with real data, then decide on the copy and behaviour changes above.
2. Dead rules. `styles.css`, `interface.css` and `workspace.css` still carry rules the new sheets override. They are harmless but can be pruned once this is settled.
3. Chart series colours in `history.css` are tuned by eye. A validated colour-blind-safe set of `--series-*` tokens in `system.css` would be better.
4. The GenAI policy graph is dense between about 768 and 1280 wide, and labels crowd. The cycle stepper scrolls sideways on phones when a run has many cycles.
5. The provenance links to `../docs/mnist-prompt-v0.md` and `../docs/llm-prompt-template.md` return 404 because the server does not serve `/docs/`. This was already the case on the base.
6. A few strings in `experiment.js` still use long dashes as placeholders for missing values.
7. The older handoff notes and `AGENTS.md` describe `web/loop-art.js` as present but unused. It is now deleted.
8. Attila has not confirmed that the second demo card (his public Claude artifact) is the demo he meant. See the loop hero note.

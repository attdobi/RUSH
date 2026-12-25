# Handoff: one design system across the whole site

Written 2026-12-19 by Claude (cloud thread "Revamp RUSH website UI") for Attila and for any agent that works on the web UI next. It follows [HANDOFF-ui-loop-hero.md](HANDOFF-ui-loop-hero.md) and builds on [HANDOFF-mini-live-build.md](HANDOFF-mini-live-build.md).

## Branch and base

- Branch: `claude/project-thread-q6v8xe`.
- Base: `claude/mini-live-build` at `07486c1`, the dark build that is live on the mini. The pull request targets that branch, not `main`.
- Deployed. PR 4 at `97feb7e` went live on rush.attiladobi.com on 2026-12-19 at 12:36 Pacific as build `20261219-2036-14f4`, after the mini tested it with real run data, and `main` was fast-forwarded to this branch the same day. The earlier lines of this note that say "not deployed" describe the state before that. The release itself is recorded in the mini's local RUSH-ui handoff. Commits after `97feb7e` (the sixth and seventh rounds below) need their own release on the mini.
- The second round (below, "Second round: decision tree view and a more interactive graph") added two read-only GET routes to the web server, so the mini has to restart the web service when it takes this branch. Before that round the branch was front end only.
- The third round (below, "Third round: Prompt lab tab and phone polish") moved the policy views into a new Prompt lab tab. It is front end only.
- The eighth round (below, "Eighth round: a new look and simpler pages") is the current state of the front end: light by default, new headline type, a four-item menu, one graph view. It is front end only, on this branch restarted from `main` at `2f9c677`, in a new pull request, and not released.
- The fourth round (below, "Fourth round: explorer views for the graph and the tree") added an Explore view, a Records table, metadata cards, a path finder and foldable tree branches. It is front end only and reads the same GET routes.
- The fifth round (below, "Fifth round: the Prompt lab prototype merged in") merged the branch `explore/prompt-lab` into this one. It added a learning sandbox as a fifth part of the Prompt lab. It is front end only and sends no request of its own.
- The sixth round (below, "Sixth round: nothing machine-specific in public") took home folders, user names, the service label and host commands out of the tracked files and out of what the web server returns. It changes `pipeline/web/handlers_runs.py` and `pipeline/web/handlers_experiment.py`, so it reaches the live site only with a release that carries those two files.
- Release rule from Attila, 2026-12-19: he asked by voice for finished work to be pushed to main and deployed so he can see it, then chose "Do not release yet" for this pull request. Nothing from this branch goes to `main` or to the site until he says so. `main` (`760841f`) is an ancestor of this branch, so it can be fast-forwarded when he does.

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
- A part that comes in after the page has loaded keeps its height free (`keepHeights` in `web/study-format.js`). After Back and Reload the reader comes back to the plain height on the page (`web/theme.js`), so nothing above that place may be lower than before.
- The `?v=` string on every asset in `web/index.html` is now `rush-ui-r114` (ninth round, fourth commit, its follow-ups, the set names, the flip check, the plainer Run and Results pages, the site-wide simplify pass, the honest-numbers fixes for the December runs their phone follow-up and the graph version label). Bump it with any asset change.
- `tree.css` comes after `results.css`, then `lab.css`, `prompt-lab.css` (the learning sandbox), and `explorer.css` is the last sheet. Scripts load in this order: `graph-path.js`, `policy-graph.js`, `graph-explorer.js`, `tree-view.js`, `tree-audit.js`, `lab.js`, `audit.js`, `decision-tree.js`, `prompt-lab.js`. `audit.css` comes right after `lab.css`.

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

The tree is one part of the Prompt lab (third round, below). In the second round it sat on the Run page beside the knowledge graph. The link `#policy-tree` still opens the tree directly.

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
3. Done in the third round: the cycle stepper and the run bar are hidden while the tree is showing.
4. Tree runs cannot be started from the page. That is on purpose for now.

## Third round: Prompt lab tab and phone polish

Asked for by Attila on 2026-12-19 (about 15:30 UTC), with two more iPhone screenshots of the live site: the decision tree view is not visible yet, formatting is still off in some expandable sections on the iPhone, and the policy (knowledge graph and decision tree) could move to its own "Prompt lab" tab, with his `attdobi/d-ai-trader` repository as inspiration. That repository was read only (its `templates/prompt_evolution.html`, `templates/policy_graph.html` and README). Nothing was copied from it and none of its code was run.

### The two screenshots

Both are the live build, which does not have this branch. On this branch at 402 wide (iPhone width):

- "Adjudication fields" was already a clean table. It now stacks on phones (name, then meaning across the full width), because the long formula in the Importance row still broke inside the narrow second column.
- The guideline details panel already shows whole code chips and one paragraph per paragraph (the live build splits a chip across lines and starts a new paragraph at every source line). All 14 MNIST and 18 GenAI guidelines were opened by script at 402 wide: no wrapped chip, no broken paragraph, no overflow. One flaw fixed: in a list, the bullet of a link that wraps sat beside its last line.
- Every fold on Overview, Run and Benchmarks was opened at 402 wide. The only one that scrolls sideways is the learning curve's data table, which is meant to.
- The decision tree view is not on the live site because this branch is not released. With no tree run on disk it shows the hand-written example.

### What the Prompt lab is

A sixth entry in the top bar, between Run and Summary. It holds everything about the policy itself, and the Run page is now about configuring and reading a run (about half as long as before).

| Part | Address | What it shows |
| --- | --- | --- |
| Knowledge graph | `#lab` | The graph block from the first two rounds, with a run picker and the selected run's cycle stepper above it. |
| Decision tree | `#policy-tree` | The tree view from the second round, unchanged. |
| Version history | `#lab-history` | "Changes since the first cycle" for the selected run: one card per changed guideline file with its diff and the images behind the accepted edit. It follows the cycle stepper. |
| Judge prompt | `#lab-prompt` | New. The compiled policy text of one version, full or compressed, with character and token counts, Copy, Download and "Open as plain text". Under it, the "Policy origin and initial prompt" fold that used to sit at the foot of the Run page. |

How it is built, for whoever edits next:

- **The lab is a view of the Run section, not a new section.** With `view-lab` on the body, `lab.css` hides every child of `#experiment` except `#policyEvolution`, and the Run view hides `#policyEvolution`. This was chosen because the shared button, field and table rules in `system.css`, `history.css` and `policy.css` are scoped to `#experiment`, and moving the block out would have dropped them. Do not move `#policyEvolution` out of `#experiment` without widening those selectors.
- `web/lab.js` owns the switch (`#policyMode`, four buttons with `data-policy-mode`), sets `data-lab-mode` on `#policyEvolution` and on the body, keeps the address in step with `history.replaceState`, mirrors the Run page's run picker (`#labRunSelect` follows `#experimentSelect`) and builds the Judge prompt part. `tree-view.js` no longer owns the switch. It exposes `rushTreeView.setActive(bool)`.
- `window.rushLab.open(part)` shows a part of the lab from any page and adds a history entry, so Back returns to where the reader was. "View v7.1" on a gate decision and a guideline cited in a justification (`rushOpenPolicyNode`) use it. `window.rushShowView(view)` in `experiment.js` switches views without touching the address.
- The router in `experiment.js` sends an address to the lab when it starts with `lab-`, is `policy-tree`, or names an element inside `#policyEvolution` or `#provenance`. So old links such as `#policyEvolution` and `#provenance` still work.
- `experiment.js` sends a `rush-run-changed` event (also kept on `window.rushRunContext`) when the selected run changes. The lab's run bar is drawn from it.
- The Judge prompt part reads the existing `GET /api/policy/render?area=&version=&render=full|compressed`. It fetches both renders to show both sizes, drops the server's size line from the text shown, and uses the server's own estimate of four characters per token. Its version picker mirrors the graph's picker, so the lab has one current version. No route was added in this round.
- Without the local API the Run section shows its one "API offline" notice in the lab too, and the origin fold stays readable under it.
- At 350 wide and under, the top bar shows "Lab" in place of "Prompt lab" (the button keeps `aria-label="Prompt lab"`), because six names do not fit.
- A fix that came out of this: the tree's version chips called `scrollIntoView`, which could scroll the whole page when the tree opened. They now scroll only their own row.

Copy changes in this round: the Run page jump "Policy graph" is now "Prompt lab", the gate decision buttons read "View v7.1" with an arrow to the right, the cycle stepper is labelled "Policy by cycle", and the Overview sentence under "Where to look for evidence" points to the Prompt lab.

Files: new `web/lab.js` and `web/lab.css`. Changed `web/index.html`, `web/experiment.js`, `web/tree-view.js`, `web/tree.css`, `web/policy-graph.js`, `web/policy.css`, `web/history.css`, `web/review.css`, `web/reference.js`, `web/provenance.js`, `tests/smoke.cjs`, `tests/layout.cjs`. No Python file changed.

Screenshots: `screenshots/design-system/prompt-lab-graph.jpg`, `prompt-lab-judge-prompt.jpg`, `prompt-lab-version-history.jpg`, `prompt-lab-phone.jpg` and `phone-adjudication-fields.jpg`.

### Checks for the third round

| Check | Result |
| --- | --- |
| `RUSH_PORTABLE=1 python -m pytest -q tests` | 716 passed, 3 skipped, 1 failed (the same known failure as before). |
| `validate_foundation.py`, `validate_web_sampler.js`, `node --check` on every `web/*.js` | Passed. |
| `tests/smoke.cjs` at 390 and 1440 wide with `RUSH_SMOKE_NO_RUN_DATA=1` | Passed. It now opens the lab, and checks graph search, full window, the tree, the version history and that the compressed policy text is shorter than the full one. |
| `tests/layout.cjs` | Widths 320 to 1366 pass with the lab and its four parts added, then the expected stop at the Summary detail row. Note that this stop comes before the test's final overflow assertion, so in a clone the overflow result comes from the sweep in the next row. |
| Overflow sweep: 11 widths from 320 to 1440, both demos, the four lab parts and the Run page | None. No page errors. |
| Split-word scan at 320, 390 and 402 wide: the four lab parts, Run and Overview, both demos, every fold open | None. |
| Scripted walk at 1280 and 402 wide: "View v7.1" from Run, Back and Forward, the switch, seven direct addresses, the run picker mirror, the version picker mirror, full and compressed text, Copy, dataset switch, a cited guideline opened from Summary, arrow keys on the switch | All as expected. No request other than GET was sent. |
| API blocked in the browser | The lab shows the offline notice and the origin fold. No page error. |
| Both themes, desktop and phone, by eye | Fine. |

### Left for the next round

1. The version history compares a run's first cycle with a later one. Comparing any two stored versions, with no run selected, would need the same diff outside `experiment.js`.
2. The Judge prompt part shows the policy text. The instruction template around it is shown only for MNIST (in the origin fold); for GenAI the fold links to `docs/llm-prompt-template.md`, which the server does not serve (already item 5 under "What is left").
3. `styles.css` still has the old rules that hide `#provenance` in four views. `lab.css` now covers every view, so they can go.
4. Proposing and approving policy edits from the lab (d-ai-trader's "Update prompts" flow) was left out on purpose: it would post to the API and can cost money.

## Fourth round: explorer views for the graph and the tree

Asked for by Attila on 2026-12-19 (about 16:23 UTC): "we can up our visualization game for the KG and trees. Make it epic!! Like the exploration of the Panama papers back in the day, with meta data and everything".

How that was read: the Panama Papers explorer (ICIJ Offshore Leaks) starts from one entity, opens its connections on a double-click, shows extra facts on hover and keeps a record page for each entity. So this round adds that way of reading the policy next to the fixed map, and gives every guideline, link, question and leaf a record made only of data the site already has. Nothing here is a result: no score, no measured value and no fixture number was added.

### Knowledge graph

The graph block now has three views, switched by "Map", "Explore" and "Records" above the canvas. Addresses: `#lab` (map), `#lab-explore`, `#lab-records`.

- **Explore.** Starts from one guideline (the root, or the selected one) with its direct connections. A double-click, the "+N" badge on a node, or the E key opens the connections that are still hidden, and the same action folds them away again. "Open all" shows everything, "Start over" goes back to the seed. Nodes can be dragged and stay where they are put until Reset. The layout is a d3 force simulation with a box collision on the labels, so it is not the same picture every time. The map stays deterministic.
- **Size by.** In Explore a node's size can show its number of connections, the length of its text, the number of versions that edited it, or nothing. The line under the canvas says which.
- **Metadata card.** Hovering a node (or moving keyboard focus to it) in the map or in Explore shows a card: type and polarity, title, id, link counts by kind, the version it joined the policy and the version that last edited it, text length and status. Hovering a link in Explore shows its type and, where the edge file records them, confidence, source and version. On a canvas narrower than 430px the card is a strip at the foot of the canvas.
- **Record in the details panel.** Under the title: a facts grid (links, in the policy since, last edited, length, status, coverage weight), "Explore from here", "Trace a path to…", and three folds. "Connection records" has one row per recorded edge with its direction, confidence, source and version. "History" has one bar per policy version by the length of the guideline, and a list of the versions that added, edited or removed it. A bar or a version button switches the whole view to that version. "Coverage and sources" shows the coverage targets and source anchors from the guideline file.
- **Path finder.** Shift-click a second node, or use "Trace a path to…" in the record. The shortest path through the links that are switched on in the legend is drawn in the map and in Explore, with moving dots along it, and listed in a bar above the canvas. "Avoid the root" looks for a path that does not pass through the root, which is usually the more telling one. "Clear path" removes it.
- **Records.** Every guideline in a sortable table: key, name and id, type, links, since, edits, characters. Search and the legend switches filter it, and a row opens the record. On a narrow canvas it keeps key, name and links.
- Search, the version picker, playback, the legend switches and the full window work in all three views. A search hit that is still hidden in Explore is brought into the picture.

Where the history comes from: one `GET /api/policy/render?area=&version=&render=full` per stored version (nine requests for the two demos together), fetched the first time a card or a record needs it, four at a time, and kept for the session. The text of each guideline is compared between versions in the browser. Edges with no confidence or source say so ("no confidence or source recorded"). A parent named in a guideline file with no edge behind it is labelled "child of, inferred".

### Decision tree

- **Hover card.** A question shows what it leads to (number of leaves and the labels they can end in) and, where a run recorded them, the fit answers that reached it, the cycle that accepted it, the impurity drop and router agreement. A leaf shows its label and the answers that reached it.
- **Record in the panel.** Depth, leaves under it, longest path below, labels it can end in, and the run's own provenance fields.
- **Folding.** A double-click on a question, the F key, or "Fold this branch" in the panel folds a branch into its question, which then carries a "+N" badge with the number of leaves inside. "Open all branches" in the legend opens everything. Selecting a node or walking a decision opens whatever is in the way.
- **Flow.** Only when a run recorded fit counts on its leaves: branches are drawn wider where more fit answers went, and each leaf has a small meter for the share of its answers that carry the leaf's own label. The hand-written example has no counts, so it keeps plain branches and no meters. That was checked with the two offline simulated runs from the second round (PR 3's `--simulate-accuracy` in dry run mode). They were never committed and carry the dry run banner in the view.

### How it is built

- `web/graph-explorer.js` (new) holds everything above for the graph. `web/policy-graph.js` stays the owner of the data, the map and the panel. It calls optional hooks on `window.rushGraphExplorer` (`shell`, `drawn`, `painted`, `panel`, `zoom`, `pathTo`, `linksMoved`) and shares its state and helpers as `window.rushPolicyGraph`. If `graph-explorer.js` is not loaded the map works as before.
- `web/explorer.css` (new, last sheet). The canvas that shows is chosen by `#policyGraphSvgWrap[data-graph-mode]`.
- `web/tree-view.js` and `web/tree.css` carry the tree changes. `web/lab.js` knows the two new addresses.
- No Python file changed and no route was added. Every request is a GET that existed before.

Things worth knowing before editing:

- The details panel carries `data-node-id` for its own node. The panel's click handler now ignores a click that resolves to the panel itself. Before, every click inside the panel filled it again, which closed a fold the moment it opened. Do not put `data-node-id` on a wrapper inside the panel unless a click on it should jump to that node.
- In `graph-explorer.js` the policy history object is named `history`, so the browser's is written `window.history`.
- A `toggle` event does not bubble and arrives after the fold has moved. The open folds are read from the page before the record is filled again.
- Link widths are set through the CSS variable `--pgx-w` (and `--tv-w` in the tree) so the path and trace styles can still override them.

Files: new `web/graph-explorer.js`, `web/explorer.css`. Changed `web/policy-graph.js`, `web/tree-view.js`, `web/tree.css`, `web/lab.js`, `web/index.html`, `tests/smoke.cjs`, `tests/layout.cjs`.

Screenshots: `screenshots/design-system/explorer-start.jpg`, `explorer-hover-card.jpg`, `explorer-record-and-path.jpg`, `explorer-records.jpg`, `explorer-light.jpg`, `explorer-phones.jpg`, `tree-hover-card.jpg` and `tree-folded-branch.jpg`. The tree ones show the hand-written example.

### Checks for the fourth round

| Check | Result |
| --- | --- |
| `RUSH_PORTABLE=1 python -m pytest -q tests` | 716 passed, 3 skipped, 1 failed (the same known failure as before). |
| `validate_foundation.py`, `validate_web_sampler.js`, `node --check` on every `web/*.js` and both browser tests | Passed. |
| `tests/smoke.cjs` at 390 and 1440 wide with `RUSH_SMOKE_NO_RUN_DATA=1` | Passed. It now also opens Explore, opens everything and starts over, sorts Records, opens a record and its History fold with a real click, traces a path, checks it on the map, clears it, and folds and reopens a tree branch. The real click is what found the fold bug described above. |
| `tests/layout.cjs` | Widths 320 to 1366 pass with the three graph views added, then the expected stop at the Summary detail row. |
| Overflow and split-word sweep: 11 widths from 320 to 1440, both demos, Explore with everything open, a record with every fold open, a traced path, Records, the map, a tree question, a folded branch and a leaf | None. No page errors. |
| Scripted walk of the graph at 1280 and 402 wide: direct address, double-click and badge, hover cards, record facts and folds, version buttons, shift-click path, "Avoid the root", path on the map, size by, search, keyboard, drag and Reset, Records sort, row and search, dataset switch | All as expected. No request other than GET was sent. |
| Scripted walk of the tree at 1280 and 402 wide on the example and on the two local simulated runs: hover card, fold by double-click, F and the panel button, "Open all branches", a walk through a folded branch, flow widths and meters only where counts exist | All as expected. |
| Playback in Explore, and the three addresses with the API blocked | Playback steps through the versions and marks new nodes. With the API blocked each view shows one notice and no page error. |
| Label overlap in Explore with everything open, both demos, at 1440, 1024 and 402 wide | None. |
| Both themes, desktop and phone, by eye | Fine. |

### Left for the next round

1. Explore positions are not saved. A reload or a version change lays the picture out again.
2. The history is compared in the browser from the full render of every version. With many versions that is one request each. A small server route that returns per-guideline history would be cheaper, and could carry the proposal that made each edit.
3. Most edges in the two demo policies record no confidence or source, so the link cards and the connection records are thin until the drafter writes those fields.
4. The tree's flow widths and meters have only been seen on simulated runs. Look at them again when the first real tree run is on disk.
5. Touch has no hover, so on a phone the card appears for the selected node only, and folding in Explore is a double-tap or the badge.

## Fifth round: the Prompt lab prototype merged in

Asked for by Attila on 2026-12-19 (about 18:04 UTC): "Once you finish, make sure to review and merge with this branch", naming `explore/prompt-lab` at `8016b7e`. He described it as a prototype inspired by d-ai-trader and the Panama Papers interface, with a knowledge graph, decision trees and a learning sandbox where changing a training label refits the tree.

### Where the prototype came from

The branch was not on GitHub. It was a local branch on the mini, made by another agent, in a repository whose history holds notes that are private to the mini. That history was not pushed. With Attila's yes (decision card, 2026-12-19 about 19:25 UTC) a clean copy went to GitHub instead, as the branch `explore/prompt-lab` (tip `59e15be`): the prototype's files as one commit on top of `claude/mini-live-build` at `07486c1`, plus its handoff note as a second commit. Its content is the same as `8016b7e`. Only the history differs.

On this branch the round is two commits. `7ab596b` carries the ported code, made while the clean copy was still on its way to GitHub. The merge commit after it names `explore/prompt-lab` as its second parent, so GitHub shows the prototype as merged, and brings the prototype's own two documents: [docs/prompt-lab.md](../prompt-lab.md), a guide for reviewers whose control names were updated for the merged page, and [HANDOFF-prompt-lab.md](HANDOFF-prompt-lab.md), its handoff note with a short preface.

### How "merge" was read

The prototype and the third and fourth rounds of this branch answer the same request twice. Both add a Prompt lab tab, both redraw the knowledge graph with search, a path finder and a details panel, and both show a decision tree. Keeping both would give the site two Prompt lab tabs and two graphs. So the merge keeps one Prompt lab, the one from this branch, and brings in what only the prototype had. Attila has not confirmed that reading. If he wants the prototype's page as it was, it is intact on `explore/prompt-lab`.

In git terms: the five files both branches changed (`web/index.html`, `web/experiment.js`, `web/policy-graph.js`, `tests/layout.cjs`, `tests/smoke.cjs`) were taken from this branch and then edited by hand. A line-by-line merge of those files produces a page that loads and is broken (two elements with one id, two click handlers on one button).

### What came across

- **Learning sandbox**, a fifth part of the Prompt lab between "Decision tree" and "Version history". Addresses: `#lab-sandbox`, and the prototype's `#prompt-lab` opens it too. It fits a small decision tree in the page from twelve synthetic examples (retouched portraits in the GenAI demo, handwritten 4 or 9 in MNIST). Changing a label count under "Training examples" refits the tree at once, lists the answer pairs whose outcome changed, and each of them can be replayed against the original tree. "Test a case" walks one case down the tree, a node opens its label distribution, Gini impurity and split gain, and "Max depth" switches between one and two questions. "Related guidelines" opens the matching guideline in the knowledge graph part.
- `web/decision-tree.js` (the learner) and `web/graph-path.js` (shortest path), byte for byte as the prototype had them, with their unit tests `tests/decision-tree.test.cjs` and `tests/graph-path.test.cjs` (`node --test tests/*.test.cjs`, 9 tests).
- **The path finder now runs on `graph-path.js`.** `searchPath` in `web/graph-explorer.js` used its own search. It now filters and orders the links (legend switches, "Avoid the root", links that are not to the root first) and hands them to `RushGraphPath.shortest`, which is the tested one. The result is the same as before on both demo policies.
- **Path steps name the recorded relationship.** Each step in the path bar shows the edge type from the policy files ("boundary with", "confused with") and an arrow for which of the two guidelines records it. The tip adds the kind of link and the source, where one is recorded.
- **Back in the guideline record.** After moving from one guideline to another the record has a Back button that walks the trail one step at a time.
- **Front matter as written.** The "Coverage and sources" fold ends with the guideline file's front matter, unparsed.
- **"View vX" in a run's cycle ledger selects that cycle too**, so the graph does not open beside the changes of another cycle (`selectPolicyCycle` in `web/experiment.js`).
- **A reply for the wrong policy is refused.** `loadGraph` in `web/policy-graph.js` checks the area and the version of the reply against what it asked for. A loaded version that the version list leaves out still gets an entry in the field.
- `web/policy-graph.js` now sends a `rush-policy-graph-changed` event on `window` each time a graph is drawn or fails to load. The sandbox listens to it to show only guidelines that the loaded version has.
- **A jump between lab parts can be undone with Back.** `rushLab.open()` in `web/lab.js` adds a history entry when it moves from one part to another inside the lab, so Back after "Related guidelines" returns to the sandbox. Choosing a part on the switch still replaces the address, as before.
- `tests/prompt-lab.cjs`, the prototype's browser test, rewritten for the merged page. It keeps the prototype's exact expectations for the sandbox (the outcome of each case, the counts in a node, the unknown answer, the depth limit, the one changed label and its replay) and its check that a late graph reply for another version is not drawn. Its steps for the prototype's own graph view are replaced by the same intent on this branch's graph: a related guideline opens, the front matter shows, Back walks the trail, a traced path names its steps, and "View vX" selects its cycle where the open run has one.

### What did not come across, and why

| Prototype piece | Why not |
| --- | --- |
| `web/policy-network.js`, `web/policy-network.css` (its own graph view) | This branch's map, Explore and Records views cover it. Two renderers for one graph would have to be kept in step. |
| Its own tab, page head and `#promptLab` section | The lab's switch takes their place. The tab would have been a second "Prompt lab" in the navigation. |
| A filter by recorded relationship type | The legend here filters by kind of link (to the root, within a family, between families, often confused). A second filter by edge type is a real addition and is listed below. |
| The browser's Fullscreen API for the graph | "Full window" here fills the page without it. Fullscreen is refused inside some embedded views and on iPhone Safari. |
| A notice when the graph shows another version than the selected cycle, and run health only for the cycle's own version | A behaviour choice. See "For Attila to decide". |
| Following the newest catalog version when no run is open | Same. |

### How it is built

- `web/prompt-lab.js` is the prototype's file with four changes: no page switching of its own (`web/lab.js` does that), headings two levels lower (h4 and h5 under the pane's h3), "Related guidelines" reads the loaded graph from `window.rushPolicyGraph` and refreshes on `rush-policy-graph-changed`, and a new header comment. The examples are written in that file. It makes no request and keeps nothing after a reload.
- `web/prompt-lab.css` is the prototype's tree and editor rules with every selector prefixed by `#lab-sandbox`. That prefix is what lets them win over the shared button, field and table rules of the tool views (`main :is(#experiment,…) button` and friends in `system.css`), because the lab is a view of the Run section. A short block at the end of the sheet puts the site's arrow back on the two kinds of list, keeps the training table at four equal columns on a phone, and lets its head wrap without splitting words.
- `web/lab.js` knows the fifth part (`MODES`, `MODE_HASH`, `HASH_MODE`, `panes`). `web/lab.css` gives the switch room for five buttons. On a phone they sit two to a row and the fifth takes a full row.
- With the API offline the lab shows its one notice and hides every part, the sandbox included, although the sandbox needs no API. Left as it was for now.

Files: new `web/prompt-lab.js`, `web/prompt-lab.css`, `web/decision-tree.js`, `web/graph-path.js`, `tests/decision-tree.test.cjs`, `tests/graph-path.test.cjs`, `tests/prompt-lab.cjs`, `docs/prompt-lab.md`, `docs/ai-handoff/HANDOFF-prompt-lab.md`. Changed `web/index.html`, `web/lab.js`, `web/lab.css`, `web/experiment.js`, `web/policy-graph.js`, `web/graph-explorer.js`, `web/explorer.css`, `tests/smoke.cjs`, `tests/layout.cjs`, `AGENTS.md`.

Screenshots: `screenshots/design-system/sandbox-desktop.jpg`, `sandbox-edited.jpg`, `sandbox-light.jpg` and `sandbox-phone.jpg`.

### For Attila to decide

1. Whether the learning sandbox ships on the public site. It is labelled "Synthetic" in its banner and under its title, and it says it is not a result. It is still a tree with counts on a page that otherwise shows real policies.
2. A filter by recorded relationship type in the graph, next to the legend's switches.
3. Whether the graph should say so when it shows a version other than the selected cycle's, and show run health only for the cycle's own version.
4. Whether browsing versions by hand should pause the automatic follow of a live run (it does today for the cycle strip), and whether the lab should follow the newest catalog version when no run is open.
5. The sandbox's wording, which is the prototype's except for the pane head and the banner.

### Checks for the fifth round

Run on the tree of this round's merge commit in a cloud clone, Chromium through Playwright.

| Check | Result |
| --- | --- |
| `RUSH_PORTABLE=1 python -m pytest -q tests` | 716 passed, 3 skipped, 1 failed (the same known failure as before). |
| `node --test tests/*.test.cjs` | 9 passed. These are the prototype's unit tests for the learner and the path search. |
| `validate_foundation.py`, `validate_web_sampler.js`, `node --check` on every `web/*.js`, `tests/*.cjs` and `scripts/*.js` | Passed. |
| The four ported files against the prototype (`web/decision-tree.js`, `web/graph-path.js` and their two tests) | Same SHA-256 as on the mini. |
| `tests/smoke.cjs` at 390 and 1440 wide with `RUSH_SMOKE_NO_RUN_DATA=1` | Passed. It now also opens the sandbox, checks its address and its synthetic notice, changes a label count with a real selection, waits for the tree to refit, replays the changed decision and restores the examples. The test fails on any request that is not a GET, so it also shows the sandbox sends nothing. |
| `tests/prompt-lab.cjs` (`RUSH_BASE_URL=http://127.0.0.1:8876 node tests/prompt-lab.cjs`) | Passed for both demos, and the late reply check passed. On MNIST it clicked "View v7.1" on a recorded run and found cycle 1 selected. It found that Back did not return from a related guideline to the sandbox, which is what the `rushLab.open()` change above fixes. |
| `tests/layout.cjs` | Widths 320 to 1366 pass with the sandbox added to the lab parts, then the expected stop at the Summary detail row. |
| Overflow, clipped boxes, split words and overlapping tree nodes in the sandbox: 10 widths from 320 to 1440, both demos, four states (start, a changed label, a node opened, depth 1) | None. No page errors. |
| The earlier sweeps again, because `lab.css` and `explorer.css` changed: the lab parts at 11 widths, and the explorer and tree states at 320, 402, 768 and 1280 | None. |
| Scripted walk of the graph at 1280 wide (the fourth round's walk) with the path finder on `graph-path.js` | All as expected. The path and "Avoid the root" steps find the same paths as before, now with type and direction on each step. No request other than GET. |
| Back trail, front matter and path steps at 1280 wide: three guidelines in a row with a real click on a connection, Back twice, the front matter of the file, a traced path | Back walks the trail and disappears at its start. The front matter shows. |
| Sandbox walk at 1440 and 402 wide: refit, comparison, replay, node details, "Related guidelines" opens the graph on that guideline, `#prompt-lab` opens the sandbox | All as expected. No request other than GET. |
| "View vX" on a recorded MNIST run's ledger, three cycles | Each opens the lab's graph on its own version with its own cycle selected in the strip ("After k=2: v7.2 in force"). GenAI has no recorded run in a clone. |
| Both themes, desktop and phone, by eye | Fine. |

### Left for the next round

1. The sandbox learns from examples written into `web/prompt-lab.js`. Learning from real labels and an independent validation are future work, as the prototype's own notes say. [docs/prompt-lab.md](../prompt-lab.md) lists the checks the prototype proposes before any production use.
2. The sandbox and the decision tree part are two different things with similar pictures: one fits a toy tree in the page, the other shows the tree a run grew. If the sandbox stays, it could start from a real run's fit answers once a tree run is on disk.
3. The sandbox is hidden with the rest of the lab when the API is offline.
4. Items 2 to 4 under "For Attila to decide".

## Sixth round: nothing machine-specific in public

Attila, 2026-12-19: "Scrub anything that's not needed in public. Internal local paths can remain in notes on our machine with a git ignore". Same branch, one commit after the merge commit `97feb7e`. Published git history was not rewritten, so earlier commits still contain what this round removed. Rewriting history is a separate decision for Attila: it would break the open pull requests and every clone, including the checkout the live site runs on, and nothing removed here is a secret.

The rule, now in `AGENTS.md`: tracked files and API responses carry no absolute path, home folder, user name, host name or service label, and no commands for operating a host. Machine notes go in `local-notes/` or a `*.local.md` file, both ignored by git.

What changed:

- **What the site returns.** `GET /api/health` no longer has `repo_root` (nothing read it). `GET /api/area-stats` gives `manifest` relative to the repository root; the Run page only tests how that value ends. Every JSON response now passes through `public_text` in `pipeline/web/handlers_runs.py`, which replaces the repository root with `<repo>` and the home folder with `~`. That covers the `log_tail` in run status, error messages built from exceptions, and anything a stored run file may hold. It skips a home folder such as `/root`, which is too short to replace safely.
- **Job files.** The static allow list served everything under `data/runs/`, including `data/runs/_jobs/`, where the job state files and job logs record command lines and absolute paths. A check on the mini with real data found this after the first scrub commit: the JSON filter never sees a static file. `pipeline/web/_safety.py` now answers 404 for any entry under `data/runs/` whose name starts with `_` (job files and archives), by the address asked and by the file it resolves to. No page loads those files, and run status still comes from `/api/jobs` and `/api/runs/<id>/status`, which pass through the filter. On the mini this file has to be added to the release overlay.
- **Files.** Absolute paths were replaced in `pipeline/providers/openai_client.py` (a docstring), `docs/web/api-contract.md`, `docs/EXECUTION-PLAN-bulk-labeling-v1.md`, `docs/openai-labeling-source-review.md`, `docs/ai-handoff/SESSION-2026-07-05-fable5.md`, `data/images/genai-classification/README.md` and the first line of `tests/smoke.cjs`. `.claude/launch.json` now starts its five preview servers with paths relative to the project folder, which is the folder Claude Code starts them in, and leaves out `--repo-root`, which defaults to the checkout.
- **Handoffs.** `HANDOFF-mac-mini-rush-ui.md`, `HANDOFF-mini-live-build.md`, `HANDOFF-prompt-lab.md` and `HANDOFF.md` no longer give the mini's folder layout, the launch agent's label or the commands for checking, switching and rolling back the service. They say what each step is and point to the machine notes. The full text is still in the mini's local RUSH-ui handoff, which was never pushed.
- **Two tests that always failed on the mini.** `tests/test_run_registry.py` named the mini's home folder to prove the runner path is not hardcoded, so both tests failed whenever pytest ran from that folder. They now check that the interpreter is the checkout's or the running one. Not yet run on the mini.
- **Guard.** `tests/test_public_hygiene.py` scans every tracked text file for a home folder with a user name, the GitHub folder under a home directory, the macOS private temporary folder and a launch agent label (the patterns are at the top of the test), checks that the notes folder is ignored, checks the `manifest` value, and checks the response filter. Placeholders such as `/Users/someone` pass.
- **The memory index.** Four chunks of `docs/ai-handoff/memory-embeddings/index.jsonl` had their text patched by hand. Their vectors are unchanged, because the embedding model is not available in a cloud clone. Rebuild with `scripts/build_memory_embeddings.py` on a machine that has it.

Live since 2026-12-19 13:07 Pacific (build `20261219-2107-a31e`, made on the mini from `9adf51a`). The mini swept 473 public GET addresses covering every run, job, experiment, policy version and proposal: none carries the folder path or the account name (72 did on the build before), and all 70 job files answer 404.

What that check found and what is still open:

- **The protected source download.** `/download/rush.zip` (basic auth, off unless two environment variables are set) zipped the checkout including `data/runs/_jobs/`, and would have included the new `local-notes/` folder. Fixed in the commit after `c874b16`: `pipeline/web/download.py` leaves out `data/runs/_*`, `local-notes/` and `*.local.md`. On the mini this file has to be added to the release overlay. Not live yet.
- **A correct guess can be confirmed.** An error answer that repeats the request is filtered too, so a request that contains the exact home folder comes back with `~` in its place. It does not reveal the name. Left open: the names are in the published git history anyway.
- **Log tails** in run status can still show where Python is installed (not a home folder). Left open.
- **Stored run files** under `data/runs/<run id>/` are served as files without the filter. None holds a path today. If a future run writes one, filter at write time or stop serving that file.

Left as it is, on purpose:

- `postgresql:///adobi`, the default label store address in `pipeline/labelstore/__init__.py` and `pipeline/label_cache.py`. It is a working default, and changing it could point a machine at another database. `RUSH_DB_URL` overrides it.
- `~/Downloads/mnist_png`, a default source folder in two scripts and the MNIST notes. It names no user.
- The loopback port 8766, which is the web server's default in code.
- The names "Mac mini" and "RUSH-ui", commit hashes and build ids in the handoffs.

Checks, cloud clone: `RUSH_PORTABLE=1 pytest -q tests` gave 721 passed, 3 skipped and the one known failure in `tests/test_panel_defaults.py`. A job file placed in `data/runs/_jobs/` answered 404 as a file while `/api/jobs` and the run status still listed it with `<repo>` in place of the folder. A sweep of every GET route found no absolute path in any response. `tests/smoke.cjs` passed for both datasets at 390 and 1440 pixels. Not checked: responses on the mini with real run data, and the launch configurations on Attila's MacBook.

## Seventh round: what the first test on real data found

The mini tested `97feb7e` with real run data before the release. All tests passed and every number matched the previous build. Its readers found four faults that a cloud clone could not show, because the clone has no GenAI anchors and no Summary rows. Fixed in the commit after `6966c9e`:

- **Version history, phone.** The "Anchors by class" chips broke words in the middle (a long GenAI class does not fit one line at 402 pixels). The chip now wraps between its parts and never inside a word (`web/history.css`).
- **Summary, judge card.** A long node id ran out of the card. The Node fact now takes the full row and may wrap (`fact(term, value, wide)` in `web/summary.js`, `.result-fact--wide` in `web/results.css`).
- **Summary, phone.** The Cycle and Evaluation pickers sat side by side and cut off their text. At 520 pixels and below each picker has its own row.
- **Font downloaded twice.** The server adds a build version to every quoted local address in `index.html`, the stylesheet asks for the font without one, so the preloaded copy was never used. The preload address is written without quotes on purpose, with a comment, so the server leaves it alone.
- Asset string `rush-ui-r92`.
- **Second pass, asset string `rush-ui-r93`.** The mini then tested `9adf51a` with real data: the four fixes hold, and it found one older fault of the same kind that the previous build had too. At 402 pixels a long cited-rule chip could not wrap and pushed six judge cards 9 pixels past their border. The chip may now wrap (`.summary-citation` in `web/results.css`), and rule and node ids get a break point after each dot and underscore (`idText` in `web/summary.js`), so they wrap there and not inside a word. Checked with a hand-built judge card from 320 to 1440 pixels. The mini confirmed it with real data at `e3902c1` (no judge card past its border from 320 to 1440 pixels; the live build had 35, 25 and 8 at 320, 360 and 402).
- **Third pass, still `rush-ui-r93` (nothing of r93 was released yet).** Two follow-ups to the mini's notes on `e3902c1`. (1) The chip is a flex box, and its break points sat directly inside it. Firefox was never tested and might treat the pieces between break points as separate flex items, with the chip's gap between them. The chip text now sits in one inner span (`<span class="summary-citation"><span>…</span></span>`, both in the judge card and in the row-level "Cites" line), so the break points are never flex items. (2) Because cards now keep their width, a rule id inside a judge's prose broke inside a word more often on a phone. `proseText` in `web/summary.js` handles id-like words (a letter first, at least two dots or underscores inside); ordinary words, numbers and "e.g." stay as they are. It is used for the justification text and the policy quotes. The first version (`95765ad`) only added break points, and the mini's re-check on real data found the price: an id then split at a dot wherever a line happened to end, on a wide screen too (122 splits at 1440 pixels, where the live build keeps every id whole), sometimes leaving a bare first segment at the line end. The second version (the commit after `95765ad`) puts each id in one inline block, `.summary-id-run`: an id that fits on a line stays whole and moves to the next line, as on the live build, and only an id wider than the line wraps, at its own break points, in a block of its own. Punctuation that touches the id is inside the block, because a line may always break next to an inline block. The helper now splits the raw text and escapes piece by piece, so it is linear on any input (the first pattern took seconds on one unbroken word of 100,000 letters). Checked in a cloud clone with a hand-built card at 320, 360, 402, 768 and 1440 pixels (no chip past the card, no word broken away from a dot or underscore) and with a row-level "Cites" line at 768, 1024 and 1440 (chip sizes and positions identical with and without the inner span). Still Chromium only.

- **Release candidates, read before cutting a release.** Attila approved releasing the two fixes of pull request 6 on 19 December at 22:20 UTC, on a card that did not mention the model refresh. So the fixes are released from `9c61b0d`: the last commit of this branch before `main` was merged in (`ab5085e`) plus one line that keeps a full stop after a quoted id ("`GA.x.y`." or "(GA.x.y).") inside the id's block, which the mini found standing alone at a line start. `9c61b0d` holds nothing of the model refresh. The branch head holds both and is the candidate for a later release that also changes the default judges; that one needs his word of its own.

- **Main merged in (22:20 UTC on 19 December).** Pull request 2 (the December model refresh, Gemini 3.5 Flash-Lite as the default Gemini judge) was merged into `main` at `695b00b` while pull request 6 was waiting, so this branch merged `main` in. No conflict: that work touches `pipeline/providers/registry.py`, `web/run-trigger.js`, `web/about.js`, `web/reference.js`, tests and docs, and this branch touches the Summary page, the download and the asset string. On the merged tree `pytest -q tests` gives 754 passed, 3 skipped and no failure (the long-standing failure in `tests/test_panel_defaults.py` is gone, because the default panel is decided). A browser check at 402 and 1440 pixels for both datasets shows the three default judges (Luna, Haiku 5.5, Gemini 3.5 Flash-Lite), "$4.95 per 1,000 items" on the Run page and $5.325 with twelve rows in Model costs. `tests/smoke.cjs` was not run again here; the mini runs it with real data. A release of this branch therefore also changes the default judges on the site, and the mini's overlay needs `pipeline/providers/registry.py` as well as `pipeline/web/download.py`.

Checked in a cloud clone with stand-in content (long class names put into the chips, a hand-built judge card, long picker texts): no split word and no overflow from 320 to 1440 pixels, one request per font. `tests/smoke.cjs` passed at 390 and 1440. Not checked: the same pages with real data, which only the mini has.

Still open from that test:

- `GET /api/tree-experiments/<id>` builds only part of its answer from an allow list: cycles, the splits inside a cycle, drafter rows and the tree files pass mostly whole. Nothing is exposed today, because the mini has no tree run, and absolute paths are now replaced by the response filter. Tighten it before the first tree run lands on the mini.
- Older than this branch: "Read the prompt template" and "Read the specification" lead to a 404 page. The MNIST Prompt lab opens on a run at v0.1 while the graph and the compiled policy show v9.2. The "majority ≠ SME" count means "every judge wrong". Refresh on Summary resets the cycle and the evaluation.
- A preview server started from another folder answers 404 on `/api/insights` and `/api/decision-quality`, because those two read `data/runs` relative to the working folder. Start a preview from the checkout.

## Eighth round: a new look and simpler pages

2026-12-19, branch `claude/project-thread-q6v8xe`, restarted from `main` at `2f9c677` after PR 6 merged. A new pull request into `main`. Front end only: no server file, no route, no data file changed. Not released. A release needs Attila's own word and a test with real data on the mini first.

### Why

Attila, after PR 4 and PR 6 went live: "\"map\" and \"Explore\" don't seem to be very different. I feel like we need to revamp the font and display. Maybe make dark mode optional - keep it light or something more catchy. The UX needs to be simplified. I love prompt lab, that is a core element".

He was first shown three colour and font variants of the same layout and rejected all three ("something between paper and electric", then "they are all bad"). The lesson: a new palette on the old layout reads as the same page. The layout and the type were then redone, and he gave the new home page a thumbs up. That page is the reference for the look.

### What changed

- **Theme.** Light is the default. The sun and moon switch in the header turns on the dark theme, and the choice is kept under the same `rush-theme` key. `web/theme.js` applies dark only when that key says so. The dark palette is unchanged (mint accent).
- **Light palette** (`html[data-theme="light"]` in `web/interface.css`): warm white page `#f7f5f0`, white panels, near-black text `#14141b`, one electric indigo accent `#4330e8` for links, the main button and the pressed state.
- **Type.** Headlines use Bricolage Grotesque (variable weight 200 to 800) through `--font-display`. The phrase a title stresses is an `<em>` and is set in Instrument Serif italic through `--font-accent`. Body text stays Geist and code stays Geist Mono, so no measured width in the tool views moved. Both new fonts are under the SIL Open Font License. The files and their licence texts are in `web/vendor/fonts/`. The tokens `--display-weight`, `--display-tracking`, `--display-scale` and `--display-leading` in `web/system.css` tune every page title at once.
- **Menu.** Four pills: Overview, Prompt lab, Run, Results. Summary, Review and Benchmarks are the three pages under Results. The Results button carries `data-view="summary"` and `data-views="summary adjudicate benchmarks"`, and a row `#resultsNav` with three `data-view-link` buttons shows on those three pages only. The addresses did not change (`#summary`, `#adjudicate`, `#benchmarks`). `applyView` and `initViewSwitcher` in `web/experiment.js` keep both sets of buttons in step.
- **Home page.** One centred column: a chip, the headline, one sentence, the actions, then the animated stage. The main button is "Open Prompt lab" (class `intro-main`). "Watch a Judge Learn" is the second button with the same link as before. "configure a run" is a text link.
- **Prompt lab.**
  - The hero is the title and one line.
  - The five parts have short names: Graph, Tree, Sandbox, History, Prompt. The full names are in each button's `aria-label` and `title`. On phones the five sit in one row.
  - With the graph, the run picker sits on the same row as the parts and is only the picker and the "Run results" link. The status and the two facts show with the History part. A dry run keeps its chip in both. With no run there is one quiet line in place of the picker.
  - The "Policy by cycle" strip (`#experimentKgCycles`) shows with the History part only, which compares against the cycle picked on it. With the graph only its last line shows, under the run picker: the run's final policy with its View, Download and Digest links. The graph card's own version stepper does the stepping there.
  - The graph card's header is one line: the title, the Graph and Records switch, "Version n of m", Play, two chevrons and the version picker. `web/graph-explorer.js` puts the switch (`.pgx-bar`) into the header, so its rules in `web/explorer.css` now start with `#policyEvolution`. The Previous and Next buttons are chevrons at every width, with their names in the tooltip and the accessible name. The note under the stepper is split in two spans. Only "Version n of m" is shown, and the rest is left to screen readers.
  - The sentence under the title is hidden from 901 px up, because the empty details panel says the same. Phones keep it, shortened, for the hint about node labels.
- **One graph view.** Map and Explore are merged. `MODES` in `web/graph-explorer.js` is `['map', 'records']`, the first button reads "Graph", the Explore button and "Explore from here" are gone, and the address `#lab-explore` opens the graph (`GRAPH_VIEW` in `web/lab.js`).

Pictures of this round are in `docs/ai-handoff/screenshots/design-system/`, with names that start with `r8-`: the home page, the Prompt lab in light, in dark and on a phone, and the Results pages.

### Left in the code on purpose

The Explore renderer is still in `web/graph-explorer.js` and its rules are still in `web/explorer.css`: `renderExplore`, the second canvas `#policyExploreSvg`, the size-by picker, "Open all", "Start over" and the delegated click for "Explore from here". None of it can be reached from the page. It was left so that this round stays easy to review and to undo. Deleting it is the first clean-up for the next round.

### Tests changed

- `tests/smoke.cjs`: light at the start and dark after one press of the switch, four menu items, the main button of the home page, the results row, two graph views with the switch in the card header, the old Explore address, the hidden cycle strip. The Explore walk-through is removed.
- `tests/layout.cjs`: the theme order, Review and Benchmarks reached through the results row, Records as the only extra graph view.
- `tests/prompt-lab.cjs`: the theme order.

### Checks for the eighth round

Cloud clone, Chromium through Playwright, MNIST and GenAI datasets, no run started and nothing posted to the API.

- `pytest tests -q`: 754 passed, 3 skipped.
- `tests/smoke.cjs` at 390 and 1440: passed.
- `tests/layout.cjs` with MNIST: every page and every lab part fits at 320, 360, 390, 430, 768, 850, 1024, 1252, 1280 and 1366. It then stops at the Summary detail row, which a clone has no data for, as in earlier rounds.
- `tests/prompt-lab.cjs`, `tests/decision-tree.test.cjs`, `tests/graph-path.test.cjs`: passed.
- A separate sweep of eleven addresses (home, the five lab parts, Records, Run, Summary, Review, Benchmarks) at 320, 360, 402, 768, 1024 and 1440 in light, and at 402 and 1440 in dark: no page wider than its screen and no script error. The sweep found one fault, fixed in this round: the glow behind the home headline made the page 9 to 23 px wider than the screen.

### Not checked

- Real run data. Summary rows, review cards, benchmark scores and long GenAI ids were not seen with the new type. Page titles changed font, body text did not, so the risk sits in the titles and the menu.
- Firefox, Safari and a real phone.
- The contrast of the indigo accent on the warm white was judged by eye, not measured against a target.

### Fixes after the mini's first test with real data

Attila approved the release on 2026-12-19 at 23:24 UTC. The mini's preview of `37de42c` with real data found four faults, all fixed in the next commit:

1. The History part said "Step the cycle timeline above" while the timeline was hidden, and nothing else picked the cycle it compares. The timeline shows with History again.
2. The run's "Final policy vX: View, Download, Digest" links lived in that timeline and had gone from the page. They show with History, and with the graph as one quiet line under the run picker.
3. The Results row had a faint focus ring (a shadow at 1.6:1 in light). It now has a 2 px outline in the accent colour. Pressing Enter on a menu item moved keyboard focus to the page, so Tab skipped the Results row. `initViewSwitcher` in `web/experiment.js` now gives focus back to the button that was pressed.
4. At 760 px and below the menu sits on its own row, so the part of the top bar that stays on screen is about 60 px, but `--topbar-h` still said 44 or 48. Sticky bars on the Run page sat under it and anchors landed with no room. `--topbar-h` is now 60 px up to 760 and 64 px up to 620.

The mini's second preview (`a55192a`) confirmed the four fixes and listed five cosmetic points. Fixed in the next commit: from 1081 px up the run picker was capped at 440 px and cut every real run name, and the grid column it sat in was sized by its longest option, which squeezed the part tabs. From 1081 px the lab grid is now `auto minmax(0,1fr)`: the parts keep their natural width and the picker takes the rest of the row. Below 1081 px it stays one column, because an auto column shrank the full-width phone tabs to their smallest size (the mini caught that in `fd7314c`; fixed in the commit after it). The released build is `a55192a`, so this fix waits for the next release. Left as known: the graph card header can flip between one and two lines as the version changes between about 1030 and 1088 px; at 402 px the Summary and Review titles take two lines; the "O" provider letter on the Run page is 4.45:1 in the light theme.

### For Attila to decide

1. Whether the look is right on every page. He has seen the home page and the Prompt lab in pictures.
2. Whether the Explore code should be deleted for good.

## Ninth round: growth and audit trails in the Prompt lab

2026-12-20, same branch `claude/project-thread-q6v8xe`, on top of `f767923` (PR 9 continues). Front end only: no server file, no route, no data file changed. Every request it adds is a GET to a route the site already serves. Not released. A release needs Attila's own word and a test with real data on the mini first.

### Why

Attila (2026-12-20): "So how are the metrics going? Any new runs, policy graph or policy tree growth? - this is the heart, really double down on the visuals and interactive of that prompt lab tab! Traces and auditability is critical".

### What changed

- **The History part is now "Audit"** (`data-policy-mode="history"`, label "Audit", `aria-label` "Audit trail"). `#lab-history` still opens it and `#lab-audit` is a new alias (`HASH_MODE` in `web/lab.js`). New files `web/audit.js` and `web/audit.css`, rendered into `#labAudit` above the net change list, which is unchanged apart from its title ("Net change since the first cycle").
  - **Growth lanes.** One column per closed cycle of the selected run, the baseline first. Rows: panel macro F1 on the test set (a line chart drawn over the columns, kept cycles filled, a dropped candidate as a hollow red point with a dashed leader), the policy version in force (a line with one stop per cycle), the number of guidelines with `+added ~edited -removed` marks (outlined when the edit was not kept), the prompt size in tokens of the full render with its change, the wrong answers in the training batch, the gate's decision and who made it, and the cycle's cost. Each column is a button: it calls `selectPolicyCycle`, so the graph, the net change list and the case file all move to that cycle. Arrow keys, Home and End move along the columns. The lanes replace the "Policy by cycle" stepper in this part; the final policy line (View, Download, Digest) stays.
  - **Case file** of the picked cycle, six numbered steps on a rail: training batch, evidence (the misaligned anchors with every judge's vote, through `renderAnchorCards`, and the agreed examples kept in view, folded), edit (drafter, files with "Open in graph" per guideline, the diff on demand: the proposal's diff if the server holds it, otherwise the diff between the two policy versions for a kept edit), gate (metric in words, before and after, the needed margin, coverage, the rationale as a quote, risk flags), effect on each judge (macro F1, false positive and false negative rates of the policy before, which is the previous cycle's `metrics.test`, against `metrics.test_candidate`, plus the classes whose panel F1 moved by half a point or more), and review and record (the SME verdict read only, the cost, and the record's ids: run, cycle seed, training run, candidate run, proposal, policy before and after).
  - **Downloads.** "Run record" saves the run as the site serves it, "Cycle record" saves one cycle with the run's settings, both as JSON built in the page. Nothing is sent.
- **Graph growth** (`web/policy-graph.js`, `web/policy.css`). `audit.js` tells the graph what each kept cycle of the selected run changed (`rushPolicyGraph.setGrowth`). On a version that cycle made, the graph rings the guidelines it added (solid indigo) or edited (dashed amber), "new since" counts from the version the cycle started from (the run's lineage, not the previous version in the list), and the legend opens with "Cycle k of run #n: 1 added, 1 edited, Trace this change". That button opens the Audit part at the cycle.
- **Guideline trail** (`web/graph-explorer.js`, `web/explorer.css`). A guideline's details gain an "In run #n" fold, open by default, that lists every cycle of the selected run that changed it (kept or not). Each cycle is a button that opens its case file.
- **Tree split trail** (`web/tree-audit.js`, rules at the end of `web/tree.css`). Under the tree, one row per split a cycle tried: the leaf, the chosen question, how many candidates passed the guards, the impurity drop and p-value, the gate's decision with its before and after, and the cost. A row opens to every candidate question (branches, yes and no counts, drop, p-value, router agreement, and the run's own reason when a guard rejected it), the gate's numbers including how many decisions changed, the calls, tokens, errors and cost per role, and "Show tN in the tree". `tree-view.js` now sends `rush-tree-rendered` after it draws and exposes `showVersion`. A simulated or dry run keeps its chip in the trail's title.
- `web/experiment.js` exposes `window.rushRunAudit` (the selected run, the picked cycle, `select`, `showVersion` and the drawing helpers it already had) and sends `rush-audit-refresh` when the run or the picked cycle changes.

Pictures for Attila: `/mnt/project-files/rush-ui-preview/audit/` (project storage). The tree picture is a simulated run and says so.

### Tests changed

- `tests/prompt-lab.cjs` (MNIST): "View vX" on the Run page, then the legend's "Trace this change" names that cycle and opens the Audit part with it picked, one column per cycle, all six steps, the evidence and the diff load, Home moves to the baseline, "Open in graph" opens the edited guideline, and its "In run" fold leads back to the same cycle.
- `tests/smoke.cjs`: the part is labelled Audit; where the run has cycles, the lanes replace the stepper, clicks and arrow keys pick cycles, the chart has points, and the legend's trace link opens the right cycle. In a clone the smoke test opens the lab on GenAI, which has no run, so these lines run on the mini.

### Checks for the ninth round

Cloud clone, Chromium through Playwright, MNIST runs #3, #6 and #7 and the two simulated tree runs, no run started and nothing posted.

- `pytest tests -q`: 754 passed, 3 skipped.
- `tests/smoke.cjs` at 390 and 1440 (`RUSH_SMOKE_NO_RUN_DATA=1`), `tests/prompt-lab.cjs`, `node --test tests/*.test.cjs`: passed.
- `tests/layout.cjs` with MNIST: passes every lab part and stops at the Summary detail row, as before.
- Sweep of the lab parts and the Run page at 320, 402, 768, 1081, 1280 and 1440 in light and 402 and 1440 in dark: no page wider than its screen, no script error. Two faults found and fixed on the way: the audit grid sized itself to its content (fixed with `minmax(0,1fr)`), and screen-reader text inside the table scrollers widened the page (the scrollers are now positioned).

### Second commit: the picked run's own versions, and the graph on the run's version

Same branch, after `57d9f42`. Asset string `rush-ui-r96`.

- The Audit part now also tells the graph the versions the picked run went through (base first, then each kept version). `setGrowth(map, lineage)` in `web/policy-graph.js` keeps it, and `lineageFor(version)` gives it back when the version on show is one of them and the run kept at least one edit.
- Play follows that lineage (its tooltip says "Play how run #n grew the policy: v0.1, v0.2, v0.3"). Previous and Next still step through every version of the area.
- A guideline's History fold and "Last edited" follow the same lineage, with a line "Along run #n: ..." (`historyPath()` in `web/graph-explorer.js`). Without a run, or on a version outside it, they read the newest versions of the area as before.
- Fixed: the graph could open on the area's newest version under a ledger that named an older one (seen live on MNIST: "Final policy v0.1" above a graph of v9.2). Two causes, both timing: the graph's start-up set the field to the newest version over the run's version picked while the list loaded, and the catalog event loaded the newest version over it. The start-up now keeps a version already in the field, and the catalog event moves to a new newest version only from the newest one or from nothing. New test: `tests/graph-follows-run.cjs` (holds the version list back by 1.5 s and drops the newest run; fails on `57d9f42`, passes now).
- `tests/prompt-lab.cjs` also checks that Play's tooltip names the run and that the History fold lists only the run's versions.
- Checks: `tests/prompt-lab.cjs`, `tests/smoke.cjs` at 390 and 1440, `tests/graph-follows-run.cjs` and `node --test tests/*.test.cjs` passed.

### Third commit: fixes from the mini's preview with real data

Same branch, after `861da81`. Asset string `rush-ui-r97`. The mini previewed `861da81` privately with tonight's paid test runs (no keys in the preview, GET only).

- At 320 px a long risk flag chip ("some individual judge regressions") was wider than its line, and on the live MNIST data it made the page 342 px wide (`tests/layout.cjs`). Chips in the Audit part and the tree's split trail may now wrap (`web/audit.css`).
- The split trail's head counted a cycle that tried no split as a try (the tree rerun read "2 splits tried" where the record has none). It now counts only tries ("No split tried in 2 cycles"), and a cycle with no split shows its call ledger, since it can still have spent money.
- `tests/graph-follows-run.cjs` has the same Playwright loader fallback as the other browser tests.

### Fourth commit: the recall and FPR gate on the site, a 2D plot, and the rest of the preview's findings

Same branch, after `68785ab`. Asset string `rush-ui-r98`.

Attila (20 December 2026, 04:40 UTC) moved the gate from macro F1 to recall and false positive rate, each with a small tolerance (about 5% relative, to be tested): F1 can rise while FPR slips, which he called catastrophic for trust and safety. Keep the 1D plots and add a 2D plot of recall against FPR with the rules learned at each step. The gate itself is PR 7 (branch `claude/project-thread-8i5h30`, `f6c3076`), which also owns the README and runbook text on the rule. This commit is the site's side.

- **2D plot** (`web/audit.js`: `tradeHtml`, `tradeData`, `slackFor`, `drawTrade`, `tradeTip`; `.audit-trade*` in `web/audit.css`). "Recall against false positives" sits under the Audit head. False positive rate on x, recall on y, better is up and to the left. One point per policy in force (the start, then each kept cycle), joined by arrows; each dropped candidate is a hollow point on a dashed leg from the policy it tried to replace. Buttons pick the panel or one judge. The band is the box the gate allowed for the picked step: the recorded slack when the run was gated on recall and FPR, otherwise a what-if box (none, 2%, 5% or 10% relative, panel only) that says it is a what-if. Hover, focus or tap shows a card with recall and FPR before and after, the image count, up to five guidelines learned in that step (`c.learned`, else the edit summary) and why it was kept or dropped. Click, Enter or Space opens the cycle's case file. Points with identical scores are drawn 15 px apart so each can be reached. Axes fit the data.
- **Rates, not F1, in the head.** On a two-class set the rates are those of the positive class (the class that is not named like `real`, `not_…`, `benign`); macro FPR equals macro FNR there and hid which error moved. MNIST uses macro averages. The head shows recall and false positive flows; the lanes keep F1.
- **The new gate record.** When `gate.objective` is `recall_fpr`, the case file's gate step shows recall and FPR before and after, each with its slack and whether it stayed inside, the check against the run's start, the images compared (`n_common`), macro F1 for information and `gate.rule.reason` as recorded. The tree's split trail does the same. Runs without an objective read as before (macro F1).
- **The mini's findings on `861da81` with real data:** the gate's image count against the panel's is explained (the gate compares only images both versions decided); "wrong answers" counts images with at least one wrong answer; under `agent_only` the head and case file say the agent decided alone and the metric was recorded, not required; a failed cycle (drafter error, no effective change, scoring failure) says why once and no longer shows the previous cycle's scores; the baseline's cost is the total minus the cycles; a skipped cycle's chip reads Skipped; tree trail rows fit a 402 px phone; a tree cycle with no split shows its note and call ledger; reject reasons and tiny gains read in words and enough digits; "incl. 1 unclear"; tree run picker labels with date, seed and split count; vote chips and the truth label wrap; 44 px targets on touch screens; the hollow stop marker is visible.
- **A run that kept no edit** plays and lists only its one version.
- **Fast run switch** (`loadDetail` in `web/experiment.js`): only the newest request paints, and the poll timer of the previous run is cleared. Picking run A then run B quickly could end on A when A answered last. `tests/run-switch-race.cjs` fails without the fix.
- **About** (`web/reference.js`): a new fold, "The gate: recall and false positives, not F1" (`#about-gate`), between Architecture and Scoring: each cycle as a step of descent, a made-up 20 and 20 example where F1 rises while FPR quadruples, the rule with its slack, the defaults, the small-set caveat, and that earlier runs were gated on F1. The diagram labels and "Who does what" name recall and FPR; Run settings has Gate objective and Tolerance rows (CLI only), and ε applies only under `macro_f1`. The example table has its own class, `.about-compare` in `web/review.css`, so it stays a table on phones. **This text describes PR 7's gate: release it together with PR 7 or after it.**
- **Follow-ups (`8f0267b`, asset string `rush-ui-r99`; then `rush-ui-r100`: rates under 1% get two decimals in the Audit part, because MNIST's false positives moved 0.23% to 0.45% and read "0.2% to 0.5%, +0.2").** Checked against a hand-built run in the PR 7 record format (`gate.objective`, `gate.rule`, `learned`, metric rule only) and the real MNIST runs #3 and #7: the rule's reason is worded in points ("False positives rose 5 points, more than its tolerance of 0.25 points"; `ruleWords`, also used by the tree trail and the plot card) and said once, since the run copies it into the rationale; no "Gate agent" line without a gate model; the check against the start shows recall and false positives on two lines. In the plot, a point's hit target is only as large as the space around it (run #7's cycles 2 and 3 sit 11 px apart and the larger target covered the other), labels keep off the lines and take a line above or below when both sides are taken (a step's name may cross a line as a last resort, with a halo), and "↖ better" takes the first free corner.
- **Follow-up for PR 7's `d1f5bd0` and `a534abf` (asset string `rush-ui-r101`).** A failed gate's reason now lists every failed check joined by "; " (`ruleWords` words each part; the anchor part reads "It also drifted…" when it is not alone). The slack is now the largest of `rel_tol` × the value before, `abs_tol` and `min_items` images' worth of the rate (`gate.min_items`, `gate.rule.recall_unit`, `gate.rule.fpr_unit`): `tolWords` names the image floor, and each "may fall / may rise" says on hover which term set it. The About fold and its Tolerance row describe `--gate-min-items` with default 1. **Attila had a card open on keeping that one-image default; if he chose "5% only" the default is 0 and the About paragraph on defaults and the Tolerance row must say so.**
- **Tree run fields from PR 7 (`f3cb790`), asset string `rush-ui-r102`.** `pipeline/web/handlers_tree.py` now passes the tree config's `carry_over`, `refine_rounds`, `gate_objective`, `gate_rel_tol`, `gate_abs_tol` and `gate_min_items` (its test checks them, and that `notes`, which held an absolute manifest path in runs before `f3cb790`, never reaches the browser). The split trail marks a question carried over from an earlier try at the leaf (`chosen.carried`, a candidate's `carried`) and shows "on N new" beside its p-value when the chance test ran only on the answers added since (`extra.n_test`, `extra.test_gain` on hover).
- **Gate basis from PR 7 (`54a525d`), asset string `rush-ui-r103`.** `gate.basis` (also `gate.comparison.basis`) is `all` by default under recall and FPR: every gate item counts, one the panel leaves undecided counts as not flagged; `common` is the older "both versions decided"; records without it read as `common` (`gateBasis` in `web/audit.js`). The case file shows "Counted: all N images" or "Compared on N of M", the effect note and the plot note say which, and `gate.system_exclude` (judges left out of the vote, fixed at the baseline) shows as "Left out of the vote". The tree trail does the same; the tree API passes `gate_basis`. About describes the basis and has a Gate basis row (`--gate-basis`).
- **Fixed tolerances and the mini's second round (asset string `rush-ui-r104`).** Attila (05:56 UTC) set the gate to fixed amounts: false positives may rise 0.03 while recall improves and recall may fall 0.03 while false positives improve, per step and against the start, with the one-image floor (PR 7 `e7f1e44`: `gate.recall_tol`, `gate.fpr_tol`, `--gate-recall-tol`, `--gate-fpr-tol`; `--gate-rel-tol` now 0). `tolTerms`/`tolWords`/`tolLabel` in `web/audit.js` read every term per rate, each slack's hover names its terms, the what-if band offers fixed points (default 3) with the one-image floor (`imageUnits`), About and its Tolerance row say the new defaults, and the tree API passes `gate_recall_tol` and `gate_fpr_tol`. From the mini's checks on the first real run with the new gate (`exp-20261220T053027-ae3254`): the panel's points and the head now use the gate's own before and after numbers (`gateTrade`, `gateMeasured`), because the stored panel scores changed judges mid-run (a judge marked non-compliant) and drew a kept point 10 points outside its band; where the gate measured the policy in force differently from the point before, a dotted line joins them and the card says so. Also: a tap shows the card and a second tap opens the cycle; a redraw keeps keyboard focus on its point; a small inset keeps points off the tick labels; July runs whose baseline is recorded "open" no longer say "1 cycle still running" or plot cycle 1 as the start; the baseline cost shows only on completed runs; the Run settings rows no longer overflow at 320 px.
- Checks in a cloud clone with the MNIST runs and a hand-built GenAI run that was not committed: `tests/prompt-lab.cjs`, `tests/smoke.cjs` at 390 and 1440, `tests/graph-follows-run.cjs`, `tests/run-switch-race.cjs`, `tests/test_public_hygiene.py` and `node --check` on every `web/*.js` passed; `tests/layout.cjs` (MNIST) passed 320 to 1366 and stopped at the Summary detail row as before.

### Names for the image sets (asset strings `rush-ui-r105` and `rush-ui-r106`)

Attila, 20 December 2026 (06:07 and 06:12 UTC, in the experiment thread): fix the terminology "everywhere", and "For the held out test don't use the word validation, call it benchmark. I think benchmark and development is a good high level split." Then (06:16 UTC): "Add (test) to benchmark for clarity". "Validation" only ever means the gate's set. The site now says, matching the README table on PR 7:

| Shown on the site | What it is | Older words and data names (kept in data keys, files and flags) |
| --- | --- | --- |
| Development | the pool runs sample from: training plus validation | `dev_golden`, "dev" |
| Training set, training batch | a new batch each cycle; its wrong answers drive the edit | "train", "fit" (tree arm) |
| Validation set | fixed at k=0; the gate scores every edit on it and keeps or rejects | "test", "selection set", "test partition", `metrics.test`, `test_n`, `--test-n`, "gate items" (tree arm) |
| Benchmark (test) | held out, scored only at the end of the whole job, never decides | "holdout", "locked validation", the data's `validation` split, `metrics.validation`, `benchmark` |

Graph runs have two benchmarks: the **cross-run benchmark** (the data's `validation` split, the same images every run; Benchmarks page "Benchmark F1", Results "Cross-run benchmark") and the **locked benchmark** (the `holdout` pool, `--holdout-final`; "Locked benchmark F1"). The tree arm's `benchmark` is shown as "Benchmark (test)". Labels, headings, legends and first mentions carry "(test)"; running text may say just "benchmark". The Run form's split fields stay short ("Locked benchmark", "Cross-run benchmark") under a fold that says "development and benchmark (test) pool sizes". Changed: Audit (metric names, plot, case file, lanes), tree trail phases, tree view (cards, table, key), About (diagram, a "Development and benchmark" section in the gate fold, Run settings rows), the Run form labels and hints, the Results run view, Benchmarks, Summary's run picker and the old Overview strings. Data keys, element ids and CLI flags are unchanged. If the names change again, grep `web/` for "validation set", "benchmark" and "training".

### The gate's flip check (asset string `rush-ui-r107`)

PR 7's `050ab2e` adds a paired flip check to the recall and FPR gate (after Attila asked whether the gate is "highly unstable per batch"): only the validation images whose right or wrong answer the edit changed are counted, and a one-sided sign test must say more went wrong to right than right to wrong, p at most `gate.flip_alpha` (0.10; 1 turns it off; four fixed and none broken pass, three and none do not). Record: `gate.flips` {`good`, `bad`, `sign_p`, `good_ids`, `bad_ids`, `by_truth` {class: {good, bad}}}, `gate.flip_alpha`, `gate.rule` {`flips_good`, `flips_bad`, `flip_p`, `flip_ok`, `flip_checked`}; the reason adds "N image(s) went wrong to right and M right to wrong (sign test p …)" on a pass and "could be chance: …" on a fail. On the site: `flipFacts`/`flipsKv` in `web/audit.js` (exported on `window.rushAudit`, used by the tree trail too) show an "Images it changed" box with wrong → right and right → wrong, split on two classes into misses caught, false alarms removed, new misses and new false alarms (positive class from `gate.comparison.rates_basis`), the p and whether it passed; `ruleWord` words both reason forms; the head's rule sentence adds the condition when the run checked it; About's rule list has a bullet and Run settings a "Flip check" row (`--gate-flip-alpha`); the tree API passes `gate_flip_alpha`. Older records have none of it and show nothing. Checked with a hand-built run (not committed) at 402 and 1280 px.

### Run and Results pages made plainer (asset string `rush-ui-r108`)

Attila (2026-12-20, 5:07 AM Pacific, iPhone pictures of the live site): "Are these the latest runs? Seems incomplete and incorrect in some cases. These are not the models I have loaded in my Gpu", "this is not user friendly or clear at all", and the drafter should see the images by default. The live site only reads runs stored in its own checkout's `data/experiments/` (July runs); the December runs live in the experiment checkout on the mini, so the site never sees them. Showing them needs a copy at a release, not a code change.

- Run picker (Run and Results): "Run #7 · Jul 7, 2026 · finished" (time only when two runs share a day), grouped "Last 30 days" and "Older runs" (`OLD_RUN_DAYS`). `window.rushRunPicker` exports `optionsHtml`, `label`, `isOld`, `judgeNames`, `modelName`.
- Run summary: an "An older run" note naming the judges for runs older than 30 days; one headline sentence (finished/stopped, edits kept of tried, policy versions, recall and false positives on the positive class or macro F1 on many classes, cost); four tiles (Judges, Drafter with "sees the images" or "text only", Gate, Images). The status chip says finished/running/stopped/failed and drops the phase line of a finished run. Numbers come from the last cycle that stored scores: a skipped or stopped last cycle used to blank the judge cards. Cycles cut short (open, stopped) do not count as tried edits.
- Model names: `modelName` in `experiment.js` gives the catalog display name plus effort and "local GPU" in brackets ("GPT-5.4 mini (low)", "Qwen2.5 VL 7B (local GPU)"); `modelHtml` and `seriesName` use it, so the chart, Audit and judge rows changed too. The full id is in the title.
- "How each judge did": one table (Recall, False positives, Macro F1, with change chips), judges with nothing stored dropped, the section hidden when nothing is stored; replaces the seven-number cards full of dashes. The confusion section also hides when empty. Below 1050 px `workspace.css` turns the old judge table into blocks; `table.hx-jt` is kept a real table (its head and rows had stopped lining up), and its headings wrap on phones.
- Cycle records: "Cycle N" instead of "k=N" (also chart tips, narrow readout, data table), "Wrong in training" with "N sent to the drafter" when the record has `anchor_ids`, kept / not kept / nothing to fix chips.
- Results: header "What each judge answered", run, cycle ("Start", "Cycle N · kept") and image set pickers (validation images first, then the training batch), one sentence about the picked cycle instead of the cycle card, display names on vote chips and cards, a short how-to line.
- Drafter (matches PR 7 `c6ff90e`): Input defaults to images and text, text only for Gemini drafters (the choice comes back when the drafter changes again); "Wrong examples" 10 (1 to 20) and "Right examples" 5 (0 to 20) with a hint; fallbacks in `experiment.js`. `tests/smoke.cjs` checks the defaults and the restored choice.
- Checked in a clone: prompt-lab, smoke at 390 and 1440 (`RUSH_SMOKE_NO_RUN_DATA=1`), run-switch-race, graph-follows-run, layout (MNIST), hygiene and tree API tests pass. Pictures at 402 and 1440 px on MNIST run #7 and a hand-built stopped run with skipped cycles (not committed). The Results picture used made-up answers for run #7 cycle 3 (a clone has no `data/runs`).

### Simplify across the site (asset string `rush-ui-r109`)

Attila (2026-12-20, 5:34 AM Pacific): "Keep polishing the website. There’s a lot to simplify for the UI. Review and refine". Each view was walked at 402 and 1440 px (MNIST, motion reduced so reveal-on-scroll content shows in full-page pictures).

- Benchmarks: when no run scored the benchmark (test), the two score columns are left out and one note says why; otherwise an unscored cell reads "not scored". Runs read "Run #7", dates "Jul 7, 2026, 11:25 PM", status finished/stopped and "kept 3 of 3 edits". The seed, judges (display names), drafter, examples per edit, cycles, batch and validation size sit in one "Settings" fold. The status line counts runs, not "live runs".
- Review: 25 images a page (was 100; a page was over 12,000 px tall on a phone), and on phones the pager shows Prev, the current range and Next. One sentence ("132 open, 0 resolved by experts. 89 … called borderline") replaces five count tiles; the tier bar stays. Column and card labels: Expert, Agree with expert ("0 of 4"), Panel ("4 of 4"), Gradient |g|; split names in words (`dev_golden` reads "development").
- Overview, Model costs: below 700 px each judge is one compact row (name and total, then "In $0.10 Out $0.50 per 1M tokens"), the raw id hidden; about a third of the old length.
- Prompt lab graph, below 600 px: one row of tools (search, zoom to selection, reset, full window). The guideline list picker and the zoom-in and zoom-out buttons are hidden there (search and pinch do the same). The "Loaded N nodes" line and the "Policy truth lives in Markdown nodes" note are gone; the foot shows only a loading error.
- Run form, below 560 px: a picked judge is a short row (mark, name, effort, price, cost badge); the launch line reads "3 judges: GPT-6 Luna (low), …".
- Checked: prompt-lab, smoke at 390 and 1440 (`RUSH_SMOKE_NO_RUN_DATA=1`), layout (MNIST), run-switch-race, graph-follows-run, hygiene and tree API tests pass; no page wider than the window at 320 px on any view.
- Follow-up `rush-ui-r110`: the mini's GenAI layout check found the Review table 1305 px wide at 1252 to 1300 px (long GenAI image names). In the table layout the image column now has a 196 px floor, the name wraps inside 136 px, and "4 of 4" stays on one line. Do not make the table's wrapper scroll: a scroll container would hold the sticky table head down inside it.
- Second follow-up `rush-ui-r111`: on the real GenAI rows the names were short and the column heads set the widths (no wrap, letter spacing). From 1251 px the Review heads may wrap and cells pad 4 px; the 196 px image floor is gone; split hints are shorter ("benchmark", "locked benchmark"). With realistic rows the table equals its container at 1252 to 1440 px.

### Honest numbers on the December runs (asset string `rush-ui-r112`, 2026-12-20, branch `claude/project-thread-q6v8xe`)

The Mac mini's preview of the release (PR 9 with PR 7 and this week's three December graph runs) passed every test, but its walk found texts that misread the records. Two record facts drive the fixes:

- A judge that answers nearly every training image the same way is flagged in that cycle's `judge_health` (`compliant: false`) and stays in the run's `noncompliant_judges`. Before PR 7's `54a525d` the gate and the stored panel scores left that judge out of the vote from the flagging cycle to the end of the run (exp-20261220T053027-ae3254: Luna from cycle 3, so the panel became Gemini alone and its stored scores moved from 72 decided images to 100). Those records have no `gate.system_exclude`; newer ones do (fixed at the start).
- Since `54a525d` the gate counts all validation images (`gate.basis` "all", an undecided one as not flagged), while `metrics.test.system` counts only decided images (exp-20261220T162612-9bb68d: 130 of 200, recall 80% there against 35% on all 200).

What changed:

- `web/experiment.js` has `runObjective`, `panelLeftOut` (who was out of the vote at each cycle: `gate.system_exclude` when recorded, else from the flagging cycle on), `leftOutWords` and `likeForLike` (the last kept cycle's `gate.rule.anchor`: the start and the kept edit scored side by side with the same judges and images). All are on `window.rushRunPicker` and `window.rushRunAudit`.
- Run headline: recall/FPR runs use `likeForLike` when an edit was kept, else the first gate's reading of the start, and name the base ("on all 200 validation images (an undecided image counts as not flagged)" or "on the same 100"). F1-gated runs headline in macro F1. A run with no kept edit shows the start only. A warm note "The panel changed" names a judge left out and from which cycle.
- Gate tile: "Metric rule · recall and false positives" or "· macro F1" (it read "Metric rule metric only").
- Judge table: no change chips on the Panel row when its vote changed, and none at all when no edit was kept; the flagged judge reads "left out of the vote" (or "ignores the policy" when the gate kept it); a note says the Panel row counts decided images while the gate counts all.
- Cycle table: recall/FPR runs show the gate's recall and false positives ("On validation"), not macro F1; the coverage line says "counted all 200 … an undecided one as not flagged" or "compared the N both versions decided".
- Cross-run benchmark note: "scored at the start and the end of the run" (it claimed the same images every run).
- Audit head: start to end from `likeForLike`; a held policy shows "at the start" values and "Same policy re-read: 34.0% to 42.0% recall in 5 cycles" (the gate labels the same policy again each cycle); the left-out note under the sentence.
- Audit effect step: when a judge left the vote between the two scores, the Panel row shows only the after score and a note gives the gate's like-for-like numbers.
- Audit plot: the start point carries the gate's basis ("all 200"); the re-measure note says why ("GPT-6 Luna (low) had left the panel's vote", or "the judges labeled the images again …"), not "other judges or other images" for every case.
- Gate step: a "First reading, before asking again" box from `cycle.gate_reask` (PR 7 `fbf2d58`): first-reading flips and sign test beside the after-re-ask counts. On 9bb68d four of five edits passed the sign test on the first reading and failed after the re-ask.
- Benchmarks: "not scored" no longer breaks inside the word on phones.
- Checked locally on stand-ins shaped like ae3254 and 9bb68d (made from the mini's record read, git-ignored, `data/experiments/exp-2099*`): prompt-lab, smoke at 390 and 1440, layout (MNIST; GenAI checks every width, then the usual local stop at the Summary detail row), run-switch-race, graph-follows-run, JS units, hygiene; no page wider than the window at 320 and 390.

Follow-up `rush-ui-r113` (the mini's check of r112): the phone judge table broke numbers and head words inside ("RECA / LL", "84.0 / %") once the change chips were gone; the cells now never break inside a word or number and the "left out of the vote" chip wraps instead (rule tested by the mini on 18 runs at 320 to 414 px). The plot's re-measure note now says why from the record: a judge left the vote, the gate asked again about the N images the edit changed (`gate_reask`), or it compared other images ("63, not 60", older "common" basis); it no longer says "labeled the images again" where nothing was re-asked. Exact zero rates read "0.0%" in the Run judge table as on the Audit.

### Released 2026-12-20 18:24:58 UTC

`d4fafb8` (asset `rush-ui-r113`) is live as build `20261220-1824-6959` under Attila's tap "Release after preview passes" (16:34:13 UTC): this branch's web folder and `pipeline/web/handlers_tree.py` only, no PR 7 file, plus this week's December graph and tree runs added as new data folders on the site checkout (66 folders, nothing overwritten; the list stays on the mini). `main` was fast-forwarded to `d4fafb8`. Rollback: build `20261220-0057-0a1e`. Runs started from the live site still use the July runner and its macro F1 gate; bringing it up to PR 7 needs its own approval. Not live yet on this branch: `scripts/publish_runs.py`, `rush-ui-r114` and `rush-ui-r115` below.

### Publishing runs to the site (`scripts/publish_runs.py`, 2026-12-20, branch `claude/project-thread-q6v8xe`)

Attila, 18:04 UTC, after looking at the live Prompt lab: the graph and trees "should evolve. Remember this prompt lab is the core of the demo. The policy is what we are building to drive decision quality". Runs are made in a separate checkout on the mini, so a run reached the site only when someone copied it by hand (as for the December runs at this release).

- `scripts/publish_runs.py --source <runs checkout> --target <site checkout>` reports, run by run, what it would copy: finished graph and tree runs (completed or stopped; not dry, not simulated, not a read-out with `k_max` 0, not `_`-prefixed), the scoring runs their records name (`data/runs/<id>`) and a graph run's kept policy versions (`policy-graph/<area>/<version>`).
- It never overwrites. An identical folder already on the site is skipped; one with other content stops that run. That matters: run numbers count per checkout and versions are named `v<run>.<cycle>`, so a run made in the experiment checkout can reuse a version name the site already has from July. A shared run number alone is only a note (the pickers show dates).
- It scans every text file for a home folder with a real user name (the hygiene test's rule) and for literals from a local, git-ignored `--patterns-file`; a hit stops the run and names file and line, never the match.
- `--apply` copies (each folder through a temporary name, a failed run is undone) and writes a manifest to `<target>/local-notes/publish/`; `--rollback <manifest> --apply` removes exactly those folders, leaving any changed since.
- Tests: `tests/test_publish_runs.py`. Not run on the mini yet. Turning it on after each finished run changes the live site, so it waits for Attila's word. The shared numbering is fixed in the runner on PR 7 (`ca10340`): `scripts/run_experiment.py --count-runs-in <site checkout>` numbers a new run past the site's runs and policy versions; the experiment thread has the mini pass it on every graph run. Runs started without it (the MNIST run of 2026-12-20 evening on `763c629`) can still collide, and the script's refusal is the safety net.
- Graph version label (`rush-ui-r114`): under the graph title, `#policyGraphOrigin` says where the shown version came from: "Learned: vX is the edit Run #N (date) kept in cycle K" (noting a gate that was off and an older run), "Starting policy: written by hand, N runs started from it", or "No run record". The versions API has no origin, so `experiment.js` reads the run records: the picked run, then the area's runs that kept an edit (one GET each, cached). Note that old runs named learned versions v0.2, v0.3 (MNIST run #3), so a v0.x name alone does not mean hand-written.
- Tree runs already say "Example" for the hand-written example tree; a grown tree names its run.
- Stacked drafts (PR 7 `2c9949c`, `--stack-size`): a cycle with status "stacked" gets a "stacked" chip and, in the cycle table, "waiting for the gate with the next drafts" or its `stack_outcome` and the cycle that gated it. The fuller display (stack members, `stack_gate`, the funnel's "stacked" stage, how "kept X of Y edits" counts a stack) waits for the first real stacked run.

Known, not fixed in r112 and r113 (from the mini's list): the learning curve draws the Panel across a judge leaving the vote with no word; its data fold shows decided-only scores beside the gate's all-images base; the Run cycle table does not say that an unchanged policy is read again each cycle; July runs headline in F1 while their Audit head gives recall and false positives; a dry run's headline reads "macro F1 was —"; the plot's start point on ae3254 (79.2% on 60 images) differs from the like-for-like head (80.0%).
Also known (from the mini's list): Benchmarks mix holdout and validation splits under one column and its Gate cell reads "Metric rule" for every December run; Summary still counts a left-out judge; Review chips have no date; judge views quote the panel's gate reason; tree tiles show the gate's F1 beside a chart that ends lower; the graph version stepper is global; plot labels can sit beside the wrong point when points crowd, and phone tap targets of points at one x are 8.6 px apart; flip ids only in the record download; minor wording ("1 points", p 0.1445 vs 0.145).

### Old runs, the 2D view by default, the write-up's charts, and many trees (asset string `rush-ui-r115`, 2026-12-20 evening, branch `claude/project-thread-q6v8xe`)

Attila, 20:32 UTC, with a picture of Results: "It says running but the consensus results below still show my old run from August… please make sure to keep this demo and results interactive. I loved the insights and charts in the Google Docs, those should be reflected in the web UI, especially that multi objective gradient descent (here it's 2D … fpr and recall… or only f1 if the user chooses. But by default 2d)". 20:34 UTC, with a picture of the MNIST example tree: "we def need to launch an MNIST run next and update this… You might need to add the visual of the multiple trees". Not live.

- **A run that stopped without finishing** (`ae413d3`). `pipeline/web/handlers_experiment.py` adds `last_activity_at` and `stalled` to a running or open record: stalled when the server's job for it is no longer running, or, with no job, when nothing changed for 2 hours (`STALL_AFTER_S`). `handlers_runs.py` passes the job list. The pages show such a run as "unfinished" (`rushRunPicker.settle`), its open cycle as "did not finish", and the Run headline "Run #N stopped without finishing on <date>, during cycle K of N". Results puts a note above an unfinished run or one older than 30 days: which run, when, its judges, and that the newest runs are at the top of the picker. Test: `test_a_run_that_stopped_without_finishing_reads_as_stalled`.
- **2D by default.** The Run page's learning curve opens on recall against false positives (`audit.js` `mountTrade`, the same plot as the Prompt lab's Audit part with its own state); "One metric" brings back the old line chart and its controls. A run with no recall and FPR scores falls back to the line chart and says so. A point opens that cycle's row in the cycle table. A data table under the plot gives the same numbers.
- **Why edits were kept or dropped** (`#experimentWhyBlock`): the write-up's two charts, drawn from the run record. Tiles per cycle with PR 7's funnel stage (`funnelStage` is a port of `pipeline/experiment.funnel_stage`; records before PR 7 have no `summary.drafter_funnel`), and the flip check per gated cycle (turned wrong left, turned right right, first reading dashed when the judges were asked again, sign test p). Stacked drafts (first real one `exp-20261220T203715-1b5796`): the lead names each stack ("Cycles 1, 3 and 4 went to the gate together in cycle 4: gain within chance"), a member tile reads "In a stack, judged in cycle 4: rejected", the gating tile and flip row name the members, and the cycle table, Results and the 2D tooltip say the same. A draft counts as kept when its stack was kept.
- **Many trees, merged** (Prompt lab, decision tree). New read endpoints `GET /api/tree-forests` and `/api/tree-forests/<fexp-id>` (`pipeline/web/handlers_tree.py`, allowlisted fields only; no tree args, no usage, no paths), for PR 10's `data/tree-forests/<fexp-id>/forest.json` (`rush.tree_forest.v1`). The tree picker lists sets of trees first; a live, finished set with two or more trees is the default. The view: a strip of every tree and both merges with mini diagrams and validation accuracy, the shown tree picked by the rule agreed with the growth thread (a merge that passed the gate against the best single tree, by validation accuracy, else the best single tree; never by benchmark), rules coloured by how many trees share them, the convergence measures (same rules, same decision, same path, same first question; single trees against the two half merges), a rule matrix, and a scores table. A simulated set carries a banner. Seen only on the growth thread's simulated example (copied into a git-ignored `data/tree-forests/fexp-SIMULATED-mnist5/`); check it against the real MNIST forest when it lands.
- **Publish step**: `scripts/publish_runs.py` also copies a finished, live set of trees (status completed or readout_incomplete, schema checked), never a simulated one. Test added.
- Tests updated for the new read endpoint and the 2D default: `tests/smoke.cjs` and `tests/prompt-lab.cjs` allow `GET /api/tree-forests…`; `tests/layout.cjs` waits for the 2D plot or the line chart.
- **A release of this round needs, besides `web/`:** `pipeline/web/handlers_experiment.py`, `pipeline/web/handlers_runs.py`, `pipeline/web/handlers_tree.py` and `scripts/publish_runs.py` (r113 took only the web folder and `handlers_tree.py`). None of them imports PR 7 code.
- Checked locally (stand-ins in git-ignored `data/experiments/exp-2099*`, among them a stalled MNIST run and a stacked run shaped like 1b5796): smoke at 390 and 1440, prompt-lab, layout (MNIST, to the end), run-switch-race, graph-follows-run, JS units, `node --check`, hygiene, tree API and publish tests; no page wider than the window at 320 px on the new views.
- Fixes from the mini's first preview notes (same asset): a gated cycle whose rule says nothing improved and that has no flip check (records before PR 7's flip check, such as ae3254) reads "No gain", not "Gain within chance" (PR 7's `funnel_stage` still calls it chance); a stacked run's headline and why lead count drafts and stacks ("It took 5 drafts to the gate in 2 stacks and kept none"); a stalled run's `cycles_done` in the list counts closed cycles only, so Benchmarks and the Run headline agree; `publish_runs.py` refuses tree read-outs (`k_max` 0) as it does graph ones, instead of relying on the path check.
- Not built: a cross-run benchmark map (each run's start and end on recall against false positives). The write-up's images-per-call and third-judge charts come from one-off tests with no record on the site; they need saving as runs first.

### Missed against false positives, the graph's growth, and the stove (asset string `rush-ui-r115`, 2026-12-20 late, branch `claude/project-thread-q6v8xe`, `1fe452b` to `70c34fe` and after)

Attila, 22:04 UTC, on the pictures of the round above: "What is this, 'did not finish thing?' just toss it. Also can we do Recall and FNR (1- recall) so that moving to the bottom left is better. Please make the annotations and arrows cleaner… it needs to be bigger, with an interactive summary of what led to the change. Tree looks good (third plot). We'll also have one for the KG growth. No need for multiple parallel KGs at the moment. But we will eventually need to show convergence of the rules." Then his stove example, for the core of the home page. Not live.

- **Unfinished runs left out** (`1fe452b`): `rushRunPicker.shown` drops records whose settled status is `unfinished`; the Run picker, Summary and Benchmarks use it. The server still marks them `stalled`; nothing is deleted.
- **The 2D plot is now missed (1 − recall) against false positive rate**, both from 0, lower left is better (`audit.js` `missOf`, `drawTrade`). Bigger (up to 620 px tall on wide screens), arrowheads that stop at the point's edge, numbered points (kept filled, dropped hollow), version labels, a "better" corner, a legend under the plot. The tooltip is gone: a side panel (`storyHtml`, `.audit-story`) tells the picked or hovered step: missed and false positive before and after with the change, what led to it (wrong training images, how many the drafter saw, the screen), what it changed (learned rows, stack members), why the gate kept or dropped it, previous and next buttons and a link to the cycle row (Run page) or the case (Prompt lab). The what-if band is capped at 1.5x the data so small MNIST rates stay readable. Data table columns: Cycle, Gate, Policy, Missed, False positives, Recall.
- **How the graph grew** (`70c34fe`, Prompt lab, graph): the cycle stepper became a strip of cards, one per closed cycle, each with a small drawing of the graph in force after it (new nodes filled green, changed nodes ringed), missed and false positive rate, and "kept · N changes" or the funnel stage of a dropped edit. Cards keep `data-kg-k` and the stepper classes, so picking one still steps the graph. `lab.css` now shows the stepper in graph mode (it was hidden there); `tests/smoke.cjs` expects the strip. A version whose files are not on the site says "graph not saved here". Drawings come from `GET /api/policy/graph`, cached per version. Rule convergence across graph runs is not built (Attila: later, no parallel graphs now).
- **About: "Learn the rule, not the example"** (`#about-rules`, new anchor, first in the jump list as "The core idea"): five situations (this stove, the neighbor's stove, hand turned, a red campfire, a blue ring with the gas off), each answered by the example rule and the fundamental rule, with tallies. The priors claim is worded as a bet being tested, in step with the priors design note (PR 12, `docs/DESIGN-priors-and-fundamental-rules.md`), not as a result. If `docs/web-app-guide.md` (PR 11) lists About sections, add `#about-rules`.
- **Fixes from the mini's preview of `a7c6135` on real runs** (next commit after `97289cb`): a gated cycle whose rule says nothing improved reads "No gain" even when the flip check failed (1b5796 cycles 4 and 6, 9bb68d cycle 3; PR 7's `funnel_stage` still says chance); "Gain within chance" is kept for a gain the flip check found too small. A cycle with no gate and status `stopped` reads "Stopped before the gate" (MNIST #8 cycle 4, #5 cycle 1, #4 cycle 3), one with a drafter error "Drafter answer unusable". The Audit head counts a stacked draft by its stack's verdict ("Kept 0 of 6 · Not kept 5 · Ended early 1" on a 1b5796-shaped run) and shows "In a stack" for drafts still waiting. Benchmarks says "kept no edit in 6 cycles" or "kept an edit in 1 of 5 cycles" (the list has no stack data). Summary says why a cycle sent nothing to the gate instead of "did not keep its edit". The 2D plot's axes take every cycle's band into account, so they no longer move when another point is picked. Tolerance reads "3 points or one image's worth (whichever is more), for each rate"; "1 point"; the gate model by its display name; flip bars use at most 72% of each side so counts do not touch the label or p column at 402 px; tile hint "Jumps to the cycle's row".
- **Key rule beside the plot** (Attila 22:47 UTC, with a conference slide of recall against FPR, a single-human baseline at the origin and the low-FPR, high-recall corner marked as the goal: "when I look at the gradient descent I want to see on the right a summary of the key rule that was learned for the improvement. What led to the improvement in recall and fpr. The primary driver. Another reason to only grow the policy as one or two rules at a time - per iteration of the 10 or 20 in the full cycle. btw we can have multiple cycles"). The story panel now opens with "Key rule learned" (kept), "Rule it tried" (not kept) or "Rule waiting in a stack": the change most likely to carry the step (a new guideline before an edited one), and for a kept step its own words from the policy (`audit.js` `policyNodes` reads `/api/policy/render?…&render=full`, split on its `<!-- id.md -->` markers; `ruleExcerpt` shows a new guideline's "Decisive test" section, else its first criteria, or the lines an edited guideline gained). With more than one change it says they were kept (or tried) together, so the change in the rates belongs to all of them; "All N changes" lists them. A dropped edit's text is not in any saved version, so only its title shows. The plot draws dashed lines through the start, the slide's baseline: below and left of both is better on both. Tree runs keep their own split trail; the accepted question per iteration is there.
- **Names** (PR 7 README, "Iterations, cycles and the size of each step"): iteration = one draft, screen and gate step (record cycle `k`); full cycle = one run of 10 or 20 iterations; multiple cycles = runs chained one after another. The site now says "Iteration N" for each step (all visible text in `web/*.js` and `web/index.html`: labels, headings, tooltips, aria labels, the run form's "Iterations" field); a full cycle stays a run. Data keys, ids, classes, `data-*` values, option values (`cycles`) and record fields (`cycles`, `cycle_seed`) are unchanged. Coordinator's call after Attila's 22:47 UTC wording, easy to undo.
- **Live and publishing** (2026-12-20): this round went live at 23:06:41 UTC (build `20261220-2306-c8d9`, `d787cdc`, on Attila's "GO LIVE!") with today's runs; main is at `d787cdc`. Automatic publishing runs every 15 minutes on the mini (his tap "Yes, every 15 minutes", 23:02 UTC). Its first run refused two tree runs whose records hold a home folder path, so `scripts/publish_runs.py` now writes a home folder as `~` in the copy (the source stays as it is) instead of refusing the run; the local patterns file still stops a run. Folder digests compare content as published, so a redacted copy counts as the same folder later.
- **After the live check** (mini, 23:26 UTC; on PR 13, not live): the last three "Cycles" labels (growth strip group label, Audit list label, "Ended early" hover) read "Iterations"; the key rule panel counts a guideline edited in several stacked iterations once ("iterations 5, 6"), heads an iteration with no gate "Draft that failed the training check" or "Draft that never reached the gate" instead of "Rule it tried", and keeps the change mark beside a two-line rule name; the growth strip has room at both ends on phones so the last card clears the fade. Open: stopped MNIST runs #8, #5, #4 count iterations differently in the Run headline (finished ones) and the why block and Results (started ones). v2.3 was kept by GenAI run #2 (ae3254, iteration 3); run #1 (bb5c9b) kept nothing.
- Not fixed from that list: at 402 the closed run picker cuts off the status word; phone plot points are small targets when points sit close (9bb68d).
- Checks after `70c34fe`: smoke at 390 and 1440, prompt-lab, run-switch-race, graph-follows-run, JS units, hygiene, publish and web server tests passed; layout on MNIST passed to the end. Layout on the GenAI demo stops at "#summaryTable .experiment-detail-toggle" locally, the same at `a7c6135` (before this round): local data, not this change; check on the mini.

### Findings page (asset string `rush-ui-r116`, 2026-12-21, branch `claude/project-thread-q6v8xe`)

- Attila (2026-12-21 01:29 UTC): "The web UX still sucks and has none of our experiments and findings." Then (01:37 UTC): "Every finding and experiment should be done through the web UI and traceable, auditable through the site."
- Built: `web/findings.js` and `web/findings.css`, a Findings page that is the first page under Results (`#findings`, view `findings`; the Results button now opens it) and a **What we found** button on Overview. Numbers copied from `docs/FINDINGS-round-one.md` on PR 14; it is a dated record of round one, not part of the explainer (AGENTS.md: no experimental result in the explainer).
- Each experiment links to its run (`?run=<id>#run-history` for graph runs, read once by `experiment.js` on its first list load; `?tree=<id>#policy-tree` for tree runs and sets of trees, read once by `tree-view.js`). The links are checked against `/api/experiments` and `/api/tree-experiments`: a run that is not on the site says so, and each finding carries a chip: traceable, partly traceable, or not yet traceable on the site. One-off tests (third judge, images per call, the gate replay, the router and cascade) are marked not yet traceable.
- The last experiment (five MNIST trees) turns into "Finished" with a link to the trees once a live finished set is on the site (`/api/tree-forests?area=MNIST_Digits`).
- Tests: `tests/smoke.cjs` and `tests/layout.cjs` now walk Findings as a Results page.
- Live 2026-12-21 01:47 UTC (build `20261221-0147-f17f`). Follow-ups on PR 15 (`f3a21cf`, `26f35c1`, then asset `rush-ui-r118`): a page opened at `#run-history` re-scrolls to the run once it is drawn (on phones the blocks above filled in later and pushed it off screen) and the heading clears the sticky bar; "Cheaper routes" no longer links the Decisions read-out `texp-20261220T051030-63c5f0` (k_max 0, which `publish_runs.py` never copies); the five MNIST trees card now gives the finished result (model merge 71.8% benchmark against 43.3% for the best single tree, $9.85) under "What held up" and links the forest (`kind 'forest'`, checked against `/api/tree-forests`); the foot gives about $39 in all; the Prompt lab's tree strip scrolls the tree shown first into view on phones.
- Tree vs graph vs one plain question (Attila 2026-12-21 03:36 UTC: "Add a plot ... of the quality, cost and time comparison. Describe the methodology"; 04:22 UTC: the tests told as one story). Findings now has "The story so far" (five chapters) and one figure: per area a small-multiples table (right of 200, $ per 1,000 images, time for the 200) for one plain question, the graph and the best tree per reader, plus cost and time of each learning run, with a methodology fold. Numbers copied from `docs/data/tree-vs-graph.comparison.json` (PR 16, made 04:11 UTC from the run records). Zero-shot runs (`data/zero-shot/`) and Decisions API tree walks (k_max 0 tree runs, `probability_cut.json`) are not shown by the site yet, so their rows say not yet traceable; showing them needs a record view and a copier rule (next round). The old single benchmark bar chart was removed (its numbers came from older readings). Asset `rush-ui-r119`.
- Asset `rush-ui-r122` (05:10 UTC), from the mini's check of r121: each bar column is on one scale (the value takes a fixed 5.4em width; on phones under 440 px the value sits beside a short label and the bar takes the full cell); MNIST tree rows renamed "Five trees merged, ..." so they no longer read as the best tree next to the 177 tree; "better than every tree" now says "every tree grown from labels" (OpenAI's 169 on digits is below 177); story titles ending in ? get no extra full stop; "What comes next" names the spare test set; "Cheaper routes" uses $0.164; story line 3 gives both areas' costs; the fold says the 21 December Decisions API times are whole 300-image runs scaled to 200 (all Decisions rows but OpenAI's GenAI tree walk); the 9.4 min run time matches the note.
- Asset `rush-ui-r121` (04:55 UTC): the deeper MNIST tree grown from the plain question (`texp-20261221T043529-a24860`, PR 16 59c2725: 0 splits in 15 iterations, 177 of 200, $3.07, 567 s) is a row, a learning run and a "What did not work yet" card; story chapter 5 gives its result. Its false start `texp-20261221T043133-5fd584` still says running, so the copier never publishes it (do not mark it "stopped": the copier copies stopped runs).
- Asset `rush-ui-r120` (04:45 UTC): the chat judges asked the plain question (runs `20261221T042653-41a64db9` GenAI, `20261221T042849-2a14a703` MNIST, from PR 16's comparison table) are two more rows per area; "same reader with and without graph v0.1" is in the plain-question card and story chapter 4; every row names its exact model id, and the methodology fold has a models table with provider pages (Attila 04:32 UTC: name the exact models with links to their model cards; table from `tree-vs-graph-story.md`). MNIST "Best tree, OpenAI Decisions API" now shows the fitted merge (48), the best for that reader, not the model merge (34). Fixed a label bug from r119: `(e.runs || []).map(runLink)` passed the index as runLink's new prefix argument ("0Open the run"). Chat-judge plain-question runs are labeling runs in `data/runs` with no experiment record, so `publish_runs.py` does not copy them; they are marked not yet traceable.
- Open tree view issues (seen on the real MNIST forest, not fixed): the node detail count disagrees with the drawn tree on single trees; the model merge outline at 320 px; the merge effort label (the record says high); tree 4's `stopped_budget` is not shown; "10 questions" where 9 are distinct; score and rule tables give no hint of more columns on phones; the tree picker label is cut.
- The MNIST forest `fexp-mnist5-20261220T234013` was published 2026-12-21 03:25 UTC after its `--analyse-only` pass; the stopped `fexp-mnist5-20261220T212354` stays unpublished (status "growing").
- Findings per area and larger type (asset `rush-ui-r125`, 2026-12-21 06:10 UTC, branch `claude/project-thread-q6v8xe` after PR 15 merged). Attila (05:48 UTC, with pictures of the live Findings page, the GenAI and MNIST graphs and the MNIST tree): "the captions are hard to read and the font size is tiny. Also some of the FPR metrics feel squeezed. On the 'what we learned page' the labels are unclear. I'm not sure what each variant means, we need to clarify it for a general audience. Also the two experiments should be split not displayed together (one for mnist and one for gen-ai-image). It's ok to summarize common findings". Then (05:49 UTC): "make sure yo document and push to main".
  - `web/findings.js` rewritten: the page follows the dataset menu (`window.rushActiveDemo().id`), with a link to the other area. Per area: tiles, the story, the experiments (`area` on each), the figure and the learning runs. Shared: "What both areas showed" and "What comes next". A key ("How to read this page") explains the three ways to label (ask directly; knowledge graph, our rulebook; decision tree, a flowchart), who answers (Gemini, Luna, Google and OpenAI Decisions APIs, each with its exact model id) and the words used (test images, validation images, iteration, the gate, judges, confidence cut).
  - The figure is one table per area, grouped under a heading per way of labeling with a one-line meaning; each row names the model that answers, its model id and a plain note (for example "the starting tree with a tuned confidence cut; 114 with the default" instead of "Seed tree, Decisions API, tuned cut"). GenAI has AI images caught (recall) and real photos wrongly flagged (FPR) as their own columns, on a fixed 0 to 100 scale. Each cell shows its value above a bar that spans the cell, so every column is on one scale.
  - Type: `web/findings.css` rewritten at 15 to 17px body text, nothing under 13px. A mechanical bump of every px font size under 14px in `tree.css`, `policy.css`, `explorer.css`, `lab.css`, `prompt-lab.css`, `audit.css`, `history.css` and `run.css` (9 to 10.5px to 12px, 11 to 12.5, 11.5 to 13, 12 to 13.5, 12.5 to 14, 13 to 14.5, 13.5 to 15) and of the sizes under 13px in `system.css`; the fonts the code measures with were raised to match (`LABEL_FONT` 14px, `CALLOUT_FONT` 14.5px, `CALLOUT_ID_FONT` 12.5px in `policy-graph.js`; `NODE_FONT` 14px, node height 32, `MIN_DX` 50, `ROW` 44 in `tree-view.js`). Tree branch labels are sans 13.5px and darker; faded graph nodes are less faded (dimmed .5, faded .42, hover-dim .42).
  - The graph growth cards (Prompt lab and Run) show Missed and False alarms on their own lines, label and value (`experiment.js`, `history.css`); the "FPR metrics feel squeezed" remark most likely meant these and the old Findings sublabels.
  - Audit facts may wrap on phones (`audit.css`), found by `tests/layout.cjs` at 320 px after the type bump.
  - Checks: node unit tests 9 pass; prompt-lab, run-switch-race, graph-follows-run pass; smoke fails only on the 2 known local data 404s; layout on MNIST passes 320 to 1366; layout on GenAI stops at the known local `#summaryTable` row. Not yet seen on real data: the mini checks it.
- Next round (gap list): the site's Run page starts graph, tree and forest runs on the current code with the recall/FPR gate, and one-off tests are saved as runs, so every finding is traceable on the site.

### Known, not fixed

- "Read the diff" of a dropped edit needs the proposal on the server. A clone has none, so it says so.
- Real GenAI runs, Firefox, Safari and a real phone were not seen.
- The 2D plot has only been seen on MNIST runs and a hand-built GenAI run; no recorded run carries the new gate record yet (`gate.objective`, `gate.rule`, `learned`), so the recorded band and learned rules were seen only in that hand-built run.
- The what-if band is drawn from the panel's own scores; it is not what the gate did unless the run recorded a recall and FPR rule.
- Gate objective and tolerances are CLI only; the run form uses the defaults. Until PR 7 is on the server, runs started from the site still gate on macro F1, which is why the About text must wait for PR 7.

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

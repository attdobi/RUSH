# Handoff: one design system across the whole site

Written 2026-12-19 by Claude (cloud thread "Revamp RUSH website UI") for Attila and for any agent that works on the web UI next. It follows [HANDOFF-ui-loop-hero.md](HANDOFF-ui-loop-hero.md) and builds on [HANDOFF-mini-live-build.md](HANDOFF-mini-live-build.md).

## Branch and base

- Branch: `claude/project-thread-q6v8xe`.
- Base: `claude/mini-live-build` at `07486c1`, the dark build that is live on the mini. The pull request targets that branch, not `main`.
- Nothing here has been deployed. The site runs from the mini, so the mini has to test this branch with real run data and then cut a release as [HANDOFF-mac-mini-rush-ui.md](HANDOFF-mac-mini-rush-ui.md) describes.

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
- The `?v=` string on every asset in `web/index.html` is now `rush-ui-r86`. Bump it with any asset change.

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

- A plain mouse wheel and a one-finger swipe now scroll the page. Zoom is by the buttons, Ctrl or Cmd plus wheel, or pinch. Double-click zoom is off.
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

## Checks

Run on the final tree in a cloud clone, Chromium through Playwright:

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

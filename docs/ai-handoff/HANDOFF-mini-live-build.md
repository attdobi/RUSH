# Handoff · the Mac mini's live build, on GitHub

**Written:** 18 December 2026, 17:30 Pacific.
**Branch:** `claude/mini-live-build`, cut from `main` at `760841f2`. Not merged to `main`, no pull request.
**Live:** since 16:48 Pacific on 18 December 2026, rush.attiladobi.com serves the web directory of this branch's merge commit `14a7bd99` as build `20261219-0048-97cc`.
**Where this was done:** on the Mac mini that serves the site, at Attila's request. The branch was built in scratch clones. Nothing in the mini's original checkout was changed. One `git fetch` there added remote-tracking refs.

## What this branch is

Until today the build on rush.attiladobi.com existed only on the mini. This branch is that build as one ordinary RUSH tree, so other branches can merge onto it.

The mini does not serve a checkout of this repository directly. Its LaunchAgent starts a launcher from a second, local-only repository, RUSH-ui. The launcher replaces the web directory and five backend modules with a release, and loads everything else from the original RUSH checkout at `760841f2` plus one uncommitted change. The branch folds those parts together, in the order they went live:

| Commit | Where it comes from on the mini | Served as |
| --- | --- | --- |
| `a53a3a02` Raise the web server's request queue for tunnel connection bursts | The uncommitted change to `pipeline/web/server.py` in the original RUSH checkout | Part of every build below |
| `1aa62889` Restore dark mode and redesign RUSH review, judge selection and result views | RUSH-ui `43cfff7` | Build `20261218-2246-0c50`, 14:46 to 15:15 |
| `c51b215d` Refresh RUSH judge presets, hosted model support and rate estimates | RUSH-ui `1dfe69d` | Build `20261218-2315-4b36`, 15:15 to 16:48. Kept on the mini as the rollback release |
| `14a7bd99` Merge the loop hero and demo showcase onto the Mac mini's live build | RUSH-ui `a612eb1`, web files only | Build `20261219-0048-97cc`, live since 16:48 |

The two replayed commits keep the original author, date and subject. Their files moved as follows:

| In RUSH-ui | On this branch |
| --- | --- |
| `web/**` | `web/**`, unchanged |
| `runtime/pipeline/policy_diff.py` | `pipeline/policy_diff.py` |
| `runtime/pipeline/providers/{_config,gemini_chat,pricing,registry}.py` | `pipeline/providers/` |
| `tests/{layout.cjs,smoke.cjs}` | `tests/`, unchanged |
| `tests/{test_catalog.py,test_pricing.py}` | `tests/`, with the two edits below |
| `serve.py`, `sync_prices.py`, `runtime/pipeline/__init__.py`, `runtime/pipeline/providers/__init__.py`, `.gitignore` | Not carried over. They only layer a release over a separate checkout. |

Two test edits were needed for the single tree. `tests/test_catalog.py::test_worker_catalog` starts the two worker scripts from this repository instead of importing the overlay launcher. Its assertions are unchanged, but with one tree it no longer proves that an overlay wins over the backend. It checks that both scripts import from their real directory, see this tree's root and find the new catalog. `tests/test_pricing.py` names `scripts.sync_model_prices` in its stale-price hint instead of the overlay's `sync_prices.py`.

**The RUSH-ui repository itself is not on GitHub.** This repository is public, and the mini's own handoff says where protected files are kept on that machine. [HANDOFF-mac-mini-rush-ui.md](HANDOFF-mac-mini-rush-ui.md) is a copy of it with the private passages and, since 19 December 2026, the host's folder layout and operating commands taken out. The launcher, the shims, the release folders and the full handoff exist only on the mini, in its RUSH-ui repository. That file is the one to trust for operating the service, including the rollback steps.

## The loop hero merge

`14a7bd99` merges `claude/project-thread-q6v8xe`. Its three new files and its note, [HANDOFF-ui-loop-hero.md](HANDOFF-ui-loop-hero.md), are unchanged. Its edits to existing files were written against the light page, so they were re-applied by hand on the dark build, as that note asks:

- `web/index.html` loads `loop-hero.css` and `demo-showcase.css` after `interface.css`, and `loop-hero.js` where `loop-art.js` was.
- `web/about.js` puts `<figure data-loop-hero>` where the `.loop-field` ribbon canvas was, adds the "See the loop in motion" cards between the hero and the jump links, and selects the matching walkthrough step when a stage in the hero is pressed.
- `web/review.css` gains two sizing rules for the hero.

Open points. `web/loop-art.js` and the `.loop-field` rules are still in the tree but unused. The second demo card links Attila's public Claude artifact, which the UI thread took to be the intended demo and Attila has not confirmed. The hero names its stages Review the label, Draft a rule and Check the gate, while the walkthrough tabs say Verify the label, Refine the rule and Check the impact.

## What was checked

- At `c51b215d`, 27 paths differ from `760841f2`: 17 under `web/`, the five modules, `pipeline/web/server.py` and four test files. The web directory and the five modules are byte-identical to release `1dfe69d` on the mini. `pipeline/web/server.py` is byte-identical to the mini's checkout, SHA-256 `f534453487b7b77871cd239b4e67cb9122ecd5361c7416607898e403f0a5e412`.
- At `14a7bd99` the web directory is byte-identical to the release that is live now.
- Loading the model registry, the price table and the allowed policy models the way the live service does, and loading them from this tree, gives the same 42 models and 42 prices.
- Before the 16:48 switch, a temporary preview of the `c51b215d` tree returned the same bytes as the live service for every file under `web/`, at both `/` and `/web/`. The homepage differed only in the build stamp, which is generated at each start.
- After the switch, the public and loopback build IDs and homepage bytes matched, and the three new files plus five existing ones fetched through the public address equalled the release files.
- `RUSH_PORTABLE=1 python -B -m pytest -q tests` with the original checkout's interpreter on the mini: 700 passed, 3 failed, 3 skipped, both before and after the merge. No provider keys were in the environment and no model was called.
- The price block in `web/run-trigger.js` is in sync with the registry. `scripts/validate_foundation.py`, `scripts/validate_web_sampler.js` and a syntax check of every script under `web/` and `tests/` passed.
- `tests/smoke.cjs` passed against a preview of the exact release folder and then against the public site, for both datasets at 390 and 1440 pixels. `tests/layout.cjs` passed from 320 to 1366 pixels. Screenshots at 1440, 900 and 390 pixels in both themes showed no page errors and no horizontal overflow.
- Every commit pushed was searched for the secret values that exist on the mini, by value, and for key-shaped strings. None were found. A separate read of every added line found no credential and led to the two shortened passages mentioned above.
- Not checked: Safari, Firefox and a physical phone.

## The three failing tests

- `tests/test_panel_defaults.py::test_run_trigger_default_panel_is_diverse_low_reasoning` fails because of the 15:15 release. It changed the default judges to GPT-6 Luna, Claude Haiku 5.5 and Gemini Helium, and this test still expects the earlier four. It was left failing on purpose. The model refresh pull request picks Gemini 3.5 Flash-Lite for the Google slot instead, and the choice between Flash-Lite and Helium is Attila's.
- Two tests in `tests/test_run_registry.py` failed only when pytest ran from an interpreter under the mini's home folder, which is where its virtual environment lives, because they named that folder. They failed the same way on untouched `main` there. Since 19 December 2026 they no longer name it and should pass on the mini too (not yet run there).

## How this tree differs from the way the mini runs it

- Under the mini's overlay, `scripts/run_cascade.py` puts the original checkout ahead of the release on its import path. That one process sees the original 34-model registry, while the server, `run_bulk_labeling.py`, `run_experiment.py` and `build_policy_pdf.py` see the release's 42. No effect on output was found, because the orchestrator only selects escalation IDs and its labeling children resolve to the release. In this tree every process sees the same 42.
- The protected source download zips the server's repository root. On the mini that is still the original checkout, so it serves the older web directory and modules under the name of `760841f2`. A server started from this tree would serve this tree.
- A server started from this tree needs its working directory at the repository root, and its own `.venv` and `.env`, as the mini's checkout has.
- `tests/layout.cjs` writes `detail-*.png` next to itself unless `SCREENSHOT_DIR` is set. RUSH-ui ignored those images. This branch adds the same ignore rule for `tests/`.

## What is left

- **Reconcile the model refresh pull request** (`claude/project-thread-g78v7o`) with this branch. Done on that branch on 19 December 2026: see the top section of [HANDOFF.md](HANDOFF.md) for what was kept from each side. The item as first written: a trial merge conflicts in nine files: `pipeline/providers/{_config,gemini_chat,pricing,registry}.py`, `tests/test_pricing.py` and `web/{about.js,index.html,reference.js,run-trigger.js}`. Both sides add the same eight model IDs with the same base rates. They differ in parameters, code layout and the default panel, so compare model by model instead of taking one side.
- **Settle the default panel**, then update `tests/test_panel_defaults.py` to match. Settled on 18 December 2026: Attila chose Gemini 3.5 Flash-Lite as the default with Helium as an option. The model refresh branch carries the change and the test.
- **Docs still describe the older site.** `README.md` says the light overview is the default landing page and that the four prior selections remain the default, and `docs/model-check.md` says to preserve the four existing panel defaults. The releases did not touch them. The model refresh pull request rewrites both.
- **The browser checks are tied to the mini.** `tests/smoke.cjs` and `tests/layout.cjs` load Playwright from a folder in the mini's npm cache.
- **Scheduled provider changes.** The 15:15 release notes a Gemini 3.6 and 3.8 Flash price change on 1 January 2027 UTC and a Gemini 4 cache-write change on 12 January 2027. See the copied handoff.
- **Still only on the mini**, among other local files: the RUSH-ui repository, eight experiment output folders under `data/experiments/` from July 2026, policy versions `policy-graph/Generative_AI/v1.1` to `v5.3` (thirteen folders) and `policy-graph/MNIST_Digits/v9.2` from the same runs, the run and proposal data, the ignored dataset images, `.env` files, and one local branch with an unpushed commit, `wt/x1-dq-multiclass-split`. They were left out as data, experiment output, secrets or other people's work in progress. Ask Attila before publishing any of them.
- **Deployment.** The mini keeps running RUSH-ui releases. After this branch and the model refresh are reconciled and merged, either cut another RUSH-ui release from the result or point the LaunchAgent back at `scripts/rush_web_server.py` in a plain checkout. Both need Attila's go-ahead, an empty job list and a restart.

## Commands used

```sh
RUSH_PORTABLE=1 python -B -m pytest -q tests
python -B scripts/validate_foundation.py
node scripts/validate_web_sampler.js
python -B scripts/rush_web_server.py --host 127.0.0.1 --port 8876
```

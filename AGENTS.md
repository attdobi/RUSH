# Working on RUSH

Use the current [README](README.md) as the entry point, and read [HANDOFF.md](HANDOFF.md) before you start: it is the shared working record for every agent on this repo (Claude and Codex), with the open branches, the project's standing decisions, what is in flight and what is next. [docs/TECHNICAL-REFERENCE.md](docs/TECHNICAL-REFERENCE.md) explains how the system works now. If you change a default it lists, update it in the same change (`tests/test_technical_reference.py` checks). Add a dated entry to its notes log before you stop. Keep code, experiments, labels and keys local unless the user authorizes a specific destination. Check the active checkout and branch with `git status --short --branch` and `git worktree list`. Preserve other worktrees and pending edits. Keep environment files and secrets outside version control.

This repository and the site are public. Tracked files and API responses carry no absolute path, home folder, user name, host name or service label, and no commands for operating a host. Write paths relative to the repository root, or use a placeholder such as `<path-to-RUSH>`. Machine notes go in `local-notes/` (or any `*.local.md` file), which git ignores, so they stay on the machine that needs them. `tests/test_public_hygiene.py` checks the tracked files and the two responses that used to carry a path.

## The core idea: learn the rule, not the example

A person who burns a hand on a stove does not learn "blue rings cause pain". They know that fire causes heat and heat damages cells, so they never test the neighbor's stove, a turned hand or a campfire. RUSH should learn rules the same way. Read [docs/DESIGN-priors-and-fundamental-rules.md](docs/DESIGN-priors-and-fundamental-rules.md) before you change how rules are drafted, checked or shown. Three habits follow from it:

- Compare every graph and tree with the simple question first, on the same images and with the same readers.
- Give each rule its cause, mechanism and exceptions. If all it has is that it separated the training images, call it a surface cue.
- The claims that priors prevent overfitting, that a graph will beat a tree and that readers prefer free traversal are hypotheses. When you have a result, add it to the table in that document, whichever way it points.

**Before you design, change, start or report an experiment, read the [rules for every experiment](docs/COORDINATION.md#experiment-rules).** They are the owner's. In short: the start and the baseline are the simple, generic question of the use case, the same for every model, with nothing written by hand. The [request around it](docs/COORDINATION.md#baseline-request) is the same too, with thinking off, or at the lowest level of a model that can't switch it off. One method for every model, fixed before any result. Growth follows the agreed loop with small batches, and every departure from it is written down and needs the owner's yes before the run. The whole graph is the prompt and the judge decides itself, a tree is walked question by question. No side test without the owner's word, not even a free one. Labels come from models on our own cards, no paid ones for now.

**How a graph and a tree grow, step by step:** the agreed loop is the [standard run](README.md#the-standard-method-every-run-starts-cold), with its [growth protocol](docs/standard-growth.md). [docs/GROWTH-ALGORITHM.md](docs/GROWTH-ALGORITHM.md) is the record of another way, which ran once on 28 December, with what was weak in it. If you change its code, change that page in the same change.

## Split work by responsibility

| Specialist | Files to own | Check before handoff |
| --- | --- | --- |
| Frontend | `web/about.js`, `web/graph-or-tree.js` with its style sheet and pictures (one digit read with the graph and with the tree), `web/baseline-runs.js` with its style sheet, data and two pictures (every model out of the box, in the Run history), `web/baseline-summary.js` with its style sheet (the two cards of that on the Overview), `web/zero-shot.html` with its script and style sheet (all models side by side, a page of its own), `web/reference.js`, `web/review.css`, `web/workspace.css`, `web/results-light.css`, `web/graph-light.css`, `web/review.svg`, `web/index.html`, `web/experiment.js`, `web/system.css` (shared design system), `web/shell.js`, `web/requests.js` (asks again for what got lost on its way), and the page sheets `web/overview.css`, `web/run.css`, `web/history.css`, `web/policy.css`, `web/results.css`, plus the Prompt lab `web/lab.js` and `web/lab.css`, `web/lab-experiments.js` (which experiment the lab shows), `web/demos.js` (datasets, the archive and the side test), `web/grow-bar.js` and `web/grow-bar.css` (the bar under the graph and the tree), its decision tree view `web/tree-view.js`, `web/tree-images.js` (validation images on their way through the tree) and `web/tree.css`, the lights and dark stage of both drawings `web/graph-glow.js` and `web/graph-glow.css`, a run while it grows `web/growth-map.js`, the drawings of a digit graph `web/digit-web.js` (examples) and `web/pair-web.js` (pairs of digits), each with a style sheet, the graph's Explore and Records views `web/graph-explorer.js` and `web/explorer.css`, and the learning sandbox `web/prompt-lab.js`, `web/prompt-lab.css`, `web/decision-tree.js` and `web/graph-path.js` (the last two have unit tests, `node --test tests/*.test.cjs`, and the sandbox has a browser test, `node tests/prompt-lab.cjs`, that needs the local server) | Both demos, direct links (including `#lab-explore`, `#lab-records` and `#lab-sandbox`), browser Back, narrow layouts, keyboard traversal and calculator reset. |
| Models and billing | `pipeline/providers/`, `pipeline/policy_diff.py`, `pipeline/scoring/cost*.py`, `web/run-trigger.js` | Check provider docs, wire model parameters and test usage, tiers and cached billing. Regenerate rates. |
| Experiment design | `pipeline/experiment/`, `scripts/run_experiment.py`, `sim/label-noise/` | Isolate feedback and selection. Log realized flips and seed. Keep the audit hidden. |
| Data and Policy | `pipeline/policy_render.py`, `pipeline/labelstore/`, `policy-graph/`, `schemas/` | Pin data and policy versions, preserve history and separate adjudication from rule approval. |
| Integration | `pipeline/web/`, `pipeline/runner.py`, `tests/` | Verify request validation, role eligibility, cached estimates, run ledgers and errors across surfaces. `pipeline/web/handlers_tree.py` only reads tree runs and sends an allow list of fields: add a field there before the browser needs it. |

Coordinate changes to selectors and IDs between frontend and models. The browser reads `window.RushCatalog`. Only edit the generated pricing block through `python -m scripts.sync_model_prices`. Check the next scheduled price transition before changing the review date. Bake no experimental result into the explainer. (The recorded digit in `web/graph-or-tree.js` shows how the graph and the tree work. It carries no score.) A checked judge still runs while hidden by a filter.

## Verify locally

Use the environment prepared in the README. The tests use temporary data and loopback sockets. A browser dry walkthrough needs no provider calls. Live execution requires configured models and authorized spend.

```sh
python -m scripts.sync_model_prices
python -m pytest -q tests
python scripts/validate_foundation.py
node scripts/validate_web_sampler.js
python scripts/rush_web_server.py --host 127.0.0.1 --port 8876
```

Check that `/` opens About and that Watch a Judge Learn targets the public ChatGPT demonstration. Start with `/web/?demo=genai#about` and switch to MNIST. Follow each stage. Try `#about-prices` with 10,000 input and 1,000 output tokens for 1,000 calls. GPT 6.2 Sol should show $30 at the December rates, and GPT 5.5 shows $80 under All models. Confirm `#about-knobs` opens the parameter list. On Run, check that Luna, Gemini 3.5 Flash-Lite and Haiku 5.5 start checked and that Gemini 3.1 Flash-Lite is available but unchecked, then check the judge filters and Gemini text restriction without launching. On Prompt lab, open each of the five parts (knowledge graph, decision tree, learning sandbox, audit trail, judge prompt) and use Back. In the learning sandbox, change one label count and check that the tree refits and that Restore brings it back. Changing prices requires a worker restart and page reload.

Report the base revision, files touched, commands run, sample scope, failed or skipped checks and remaining assumptions. Keep measured values separate from simulations, cost scenarios and future targets. The release decision belongs to Policy and the deployment owner.

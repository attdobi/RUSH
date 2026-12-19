# Prompt Lab exploration from the Mac mini

> **Merged on 2026-12-19.** This prototype was merged into `claude/project-thread-q6v8xe` (pull request 4). What was kept, what was not and why is in ["Fifth round" of HANDOFF-ui-design-system.md](HANDOFF-ui-design-system.md#fifth-round-the-prompt-lab-prototype-merged-in). In short: the learning sandbox, `web/decision-tree.js`, `web/graph-path.js` and their unit tests are in, as a fifth part of that pull request's Prompt lab. `web/policy-network.js` and `web/policy-network.css` are not in this tree, and `tests/prompt-lab.cjs` was rewritten for the merged page. Everything below is the prototype's own record. It describes the prototype's page, not the merged one, and its "What is left" was written before the merge.

> Public copy of the section "December 19, 2026 · Prompt Lab exploration" of the handoff in the Mac mini's local RUSH-ui repository, as of its local commit `8016b7e` on the local branch `explore/prompt-lab`. One passage was shortened before publishing because this repository is public: the path of the offline preview file on the mini. It is marked "shortened for the public copy". The link to the review guide points to where that file sits in this tree. Everything else in the section is unchanged, and the full text is on the mini. "Keep this work local and unmerged" and "No deployment, push, merge" describe the exploration as it was first asked for. Later on 19 December Attila asked in the project thread for this branch to be reviewed and merged with the Prompt lab work in pull request 4, so it went up as the branch that holds this file. The RUSH-ui repository itself was not pushed.

## How this branch maps to the mini's branch

The mini's `explore/prompt-lab` lives in its local RUSH-ui repository, which has no remote and shares no history with this one. This branch replays the two commits of that branch on `claude/mini-live-build` at `07486c11`. The `web/` directory and the two browser checks of that commit are byte-identical to the RUSH-ui commit the exploration started from, `5f4b6da`.

- `fe38d73`, the implementation, the tests and the review guide, is replayed unchanged. Its fifteen files keep their paths and their bytes: `web/` here is identical to `web/` on the mini's branch, and so are the five files under `tests/` and `docs/prompt-lab.md`.
- `8016b7e` changed only the mini's `HANDOFF.md`. Here it adds this file instead.
- The commit ids differ from the mini's because the parent differs. The commit messages name the originals.

## What is left

- **Merge with pull request 4.** `claude/project-thread-q6v8xe` starts from the same commit, `07486c11`, so the two branches can be merged three ways. Both change `web/index.html`, `web/experiment.js`, `web/policy-graph.js`, `tests/layout.cjs` and `tests/smoke.cjs`. Pull request 4 also has its own Prompt lab tab (`web/lab.js`), decision tree view (`web/tree-view.js`) and graph explorer (`web/graph-explorer.js`), so the merge is a choice between two designs for the same features and not only a textual one. It has not been attempted on this branch.
- **Commands.** The commands in the section below are written for the mini's overlay repository. `runtime/`, `serve.py` and `sync_prices.py` are not in this tree. Here the Node unit tests run as written, `node --test tests/*.test.cjs`, and the server starts with `python -B scripts/rush_web_server.py --host 127.0.0.1 --port 8876`, as in `HANDOFF-mini-live-build.md`. The browser checks were run on the mini against the overlay, not against this tree.
- **Nothing is live.** The site still serves RUSH-ui release `a612eb1`. This branch is not merged anywhere.

---

## December 19, 2026 · Prompt Lab exploration

**Keep this work local and unmerged.** The user's branch request overrides the usual main-branch convention for this exploration. Branch `explore/prompt-lab` in RUSH-ui starts at `5f4b6da`. Implementation and tests are at `fe38d73`. The next commit records this handoff only. The linked worktree is in a temporary folder on the mini. The branch survives independently of that temporary path.

### What is live

At verification the original UI checkout remained on `main` at `5f4b6da`. Its `current` symlink and `state/release.json` still identify `a612eb1`, with recorded build `20261219-0048-97cc`. Prompt Lab is only in the exploration branch. The public site was not probed. No deployment, push, merge, model invocation, experiment, policy edit, data migration or hosting change was made. The original RUSH Git status at `760841f2` matched before and after, including the existing server change and untracked files. The trader checkout was left alone.

### Changes

- `web/index.html` and `web/experiment.js` add Prompt Lab. The URL fragment `#prompt-lab` opens the decision tree. `#policyEvolution` opens the moved graph, run cycle picker, artifacts and diffs. Ledger links select the corresponding cycle. A manually browsed graph version can differ from the selected cycle, which is labeled separately.
- `web/policy-graph.js`, `web/policy-network.js`, `web/policy-network.css` and `web/graph-path.js` implement the searchable D3 explorer, one-hop inspection, full-screen view, typed paths, original guideline text and metadata. Each view uses the selected policy area and version. Older requests cannot replace the newer selection. A graph path has no decision semantics.
- `web/decision-tree.js`, `web/prompt-lab.js` and `web/prompt-lab.css` implement local fitting, branch and node inspection, label edits, replay and a four-pair comparison. The two examples use 12 synthetic training cases each. The questions are authored. The splits are learned. Missing required evidence and mixed leaves route to review. The sample sizes, depth and abstention rule are illustrative. The tree does not execute a real policy or use graph, review or evaluation records.
- [Review guide and research](../prompt-lab.md) includes the label correction walkthrough, the d-ai-trader review at `88ae1fb6`, ICIJ inspiration and proposed evaluation controls. Tests are in `tests/decision-tree.test.cjs`, `tests/graph-path.test.cjs`, `tests/prompt-lab.cjs`, `tests/layout.cjs` and `tests/smoke.cjs`.

### Verification and review

The preview on 127.0.0.1 port 8876 was stopped after verification. From this worktree run the following to reproduce the full app. Use a free port 8876 for the two scripts that expect it.

```sh
node --test tests/*.test.cjs
for js in web/*.js tests/*.cjs; do node --check "$js" || exit 1; done
# RUSH is the original RUSH checkout on the mini. Its folder is in the machine notes.
RUSH_PORTABLE=1 PYTHONPATH="$PWD/runtime:$RUSH" "$RUSH/.venv/bin/python" -B -m pytest -q tests/
"$RUSH/.venv/bin/python" -B sync_prices.py --check
"$RUSH/.venv/bin/python" -B serve.py --host 127.0.0.1 --port 8876 --repo-root "$RUSH"
```

In another terminal from the same worktree, run the read-only browser tests. The full app uses the existing backend, so leave job controls untouched.

```sh
export SCREENSHOT_DIR="$(mktemp -d)"
node tests/prompt-lab.cjs
node tests/layout.cjs
node tests/smoke.cjs http://127.0.0.1:8876 "$SCREENSHOT_DIR/review"
```

Nine Node tests, 47 Python tests, JS syntax, price sync and diff checks passed. Chromium passed the two datasets, both themes, case replay, local refitting, graph source and version navigation, stale responses, path tracing, fullscreen, zoom, keyboard and history checks. The six top-level views and graph fit at 14 widths from 320 to 1366 pixels. The main smoke suite passed at 390 and 1440. Some optional historical cascade and error files returned 404. The Google SDK emitted a deprecation warning. The preview logged a broken pipe on a client disconnect. No Safari, Firefox or physical device verification.

The separate local offline preview (one HTML file kept on the mini outside Git; its path is shortened for the public copy) embeds the tracked GenAI and MNIST demo policies v0.1 through v0.3 and the browser UI. It excludes experiment history, credentials and backend code. Chromium opened the file with networking blocked and exercised all six snapshots, both trees and source metadata. It is a standalone review artifact outside Git.

### Remaining work

Review the branch alongside the other agents' changes before any future integration. Check the shared router, CSS and graph API assumptions against the intended base. The compact layout was verified on the two demo graphs. Larger policies need density and performance checks. Production predicates, exceptions, evidence collection, independent evaluation, representative audits of all exits, separate challenge discovery and release approval are future work.

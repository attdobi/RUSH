# RUSH: shared working notes (start here)

This is the running record for everyone who works on RUSH: Claude Code threads, Codex sessions and the project owner. It is not a one-way handover. The work has been a continuous collaboration, with several agents on parallel branches, so read this file before you start and add a dated entry to the [notes log](#notes-log) before you stop: what you did, on which branch, and what is left.

The repository is public. Keep personal names, home folders, host names and machine commands out of tracked files ([AGENTS.md](AGENTS.md); `tests/test_public_hygiene.py` checks it). Machine notes go in `local-notes/` or a `*.local.md` file, which git ignores.

## Read in this order

1. [AGENTS.md](AGENTS.md): rules for this public repo, who owns which files, how to verify a change.
2. This file: where everything is, the standing decisions, what is in flight and what is next.
3. [docs/FINDINGS-round-one.md](docs/FINDINGS-round-one.md): what the tree versus knowledge graph study measured (18 to 20 December 2026).
4. [docs/ARCHITECTURE-apo.md](docs/ARCHITECTURE-apo.md): how the prompt optimization loop works (arms, drafter, gate, records).
5. `docs/DESIGN-priors-and-fundamental-rules.md` (PR 12, docs only): the working hypothesis that strong priors, rules stated as a cause and a mechanism rather than a surface cue, are why the graph beat the tree, with five hypotheses and six experiments (E0 to E5; the core is a 2x2 of rich or poor priors by tree or graph format). The project owner called this idea critical to the project.
6. The handoff for the area you will touch (table below). Most of the experiment code and its notes are on PR 7's and PR 10's branches, not on `main` yet.

## Where things stand (21 December 2026, about 03:20 UTC)

- **Live site:** build `20261221-0147-f17f` (PR 13 at `054f241`), live since 01:47 UTC on 21 December; the build before it, `20261220-2306-c8d9` (PR 9 at `d787cdc`), is the rollback. It has the new look and the Prompt lab (knowledge graph with a "How the graph grew" strip, decision tree, a view of many trees and their merged tree, learning sandbox, audit trail, judge prompt), a Findings page under Results and "What we found" on the Overview (each finding linked to its run with a traceability chip; the one-off checks are marked as not yet traceable), the 2D plot of missed (1 - recall) against false positives with a key-rule panel per step, "Iteration N" for each step (a full cycle is a run), the stove example on About (`#about-rules`), unfinished runs hidden, and the December runs including the stacked GenAI run (#6) and MNIST runs #11 to #13. The site is served from the RUSH machine and changes only with a release there, which needs the project owner's word. Finished runs publish to the site automatically every 15 minutes (approved); publishing was paused so the MNIST forest is copied once, complete; it is not on the site yet.
- **`main`** is at `054f241` (the site code from PR 9 and PR 13, plus the README's in-repo [web app guide](docs/web-app-guide.md) from PR 11). The experiment code is not on `main`.
- **Round one of the study is done:** the hand-written graph read by Gemini 3.1 Flash-Lite is the best arm; the gate is now a strict two-dimensional recall and FPR rule; the bottleneck has moved to the quality and size of proposed changes and to the two-judge vote. Details in the findings.
- **Nothing paid in flight.** The five-tree MNIST forest finished at 03:12 UTC on 21 December: merging five small trees works (0.72 on the benchmark against 0.43 for the best single tree), convergence is not shown yet because each tree took only 1 to 4 splits (below).

## Status at a glance

**Live on the site** (PR 9 and PR 13, on `main` at `054f241`, live since 21 December 01:47 UTC): the new look; the Prompt lab (knowledge graph with its growth strip, decision tree, a view of many trees and their merged tree, learning sandbox, audit trail, judge prompt); the Findings page, each finding linked to its run; the 2D plot of missed against false positives with a key-rule panel per step and "Iteration N" labels; the stove example on About; unfinished runs hidden; the December runs. Finished runs publish to the site every 15 minutes.

**First gap: everything through the site.** The owner's first rule is that every experiment and finding is started from the web UI and traceable and auditable there. Today a run started from the site's Run page uses the July runner with the older F1 gate, and the tree, boosted and forest arms and the one-off checks run only from the command line on the RUSH machine. To close the gap:
- The Run page starts graph, tree, boosted and forest runs on the current code (PR 7 and PR 10: recall/FPR gate, flip check and re-ask, drafter fixes, stacked drafts, call shape, per-judge pools), with the same budget and consent checks as today.
- Every test leaves a run record the site lists and opens with its audit trail, including one-off checks: the images-per-call grid, the third-judge test, the call-shape check, the Luna reasoning-off comparison, the Decisions API readouts and cascades, and the routed sub-graph. Today these exist only as command-line run folders and notes, so they count as gaps until they are on the site.
- The main graph and tree runs of 20 December are published on the site, and the Findings page marks the one-off checks as not yet traceable. The first forest attempt and its rerun are not on the site yet.

**Built, not live or not merged:**
- PR 7: speed note `docs/speed-tree-vs-graph.md`, tree arm, split plans, recall/FPR gate with flip check and re-ask, per-judge images per call, drafter fixes, stacked drafts, MNIST graph arm, Decisions API readout and cascade, routed sub-graph, Luna with reasoning off (`openai/gpt-6-luna-none`).
- PR 10: node purity, impurity-guided growth, boosted question trees, tree drafter fixes, cue bank, shortcut check, many trees merged, one call shape from screen to gate (`--gate-shape shared`), per-judge call lanes for speed.
- PR 12: the priors and fundamental rules design note (docs only).
- Runs started from the site itself still use the older F1 gate; only the scripts on PR 7 and PR 10 use the recall/FPR gate.

**Not built:**
- A third judge or a confidence-weighted tie-break for the two-judge vote.
- The cue bank for the graph arm (measure cues before they become nodes).
- The cadence's missing parts: the first cycle's start as the anchor across chained cycles, crediting each rule inside a stack, a bigger training pool.
- Validation sets of 500 to 1,000 images (needs newly labelled images).
- A proposal funnel for the tree and boosted arms; the three accounting fixes; per-judge call lanes in the graph arm; Luna on the Responses API with cache breakpoints.
- Isolation-forest mining of hard items; stronger protection for starting paid runs from the public site.

## Branches and pull requests

| PR | Branch | Base | State | What it holds | Notes to read |
| --- | --- | --- | --- | --- | --- |
| 7 | `claude/project-thread-8i5h30` | `main` | open, tip `cdcbc0e` | Tree arm on current code, split plans, runbook, recall/FPR gate with flip check and re-ask, images per call, drafter fixes (feedback, contrast, screen, funnel), stacked drafts, MNIST graph arm, Decisions API readout and cascade, routed sub-graph | `docs/runbook-tree-vs-graph.md`, `docs/ai-handoff/HANDOFF-decision-trees.md`, `docs/drafter-acceptance-review.md` |
| 10 | `claude/project-thread-e3gvoa` | PR 7's branch | open, tip `c6cb4f1` or later | Node purity for both arms, impurity-guided growth, boosted question trees (`--mode boost`), tree drafter fixes, cue bank, shortcut check, many trees merged (`scripts/run_tree_forest.py`). Contains PR 7 up to `9edb45b` and `main` up to `d787cdc` | `docs/ai-handoff/HANDOFF-impurity-growth.md`, `docs/DESIGN-impurity-guided-growth.md` |
| 9 | `claude/project-thread-q6v8xe` | `main` | merged at `d787cdc` | The site: new look, Prompt lab (growth strip, many-trees view, audit trail), the missed against false positives plot with a key-rule panel, the stove section, publishing of finished runs | `docs/ai-handoff/HANDOFF-ui-design-system.md` |
| 13 | `claude/project-thread-q6v8xe` | `main` | merged, live at `054f241` | Findings page under Results with a traceability chip per finding; publish step writes home folders as `~`; site follow-ups from the live check | `docs/ai-handoff/HANDOFF-ui-design-system.md` |
| 11 | `claude/project-thread-4p19t3` | `main` | merged | README links open the in-repo web app guide instead of a local server | `docs/web-app-guide.md` |
| 3 | `claude/project-thread-3uzc1s` | `main` | open | The first tree arm. Fully contained in PR 7; close it when PR 7 merges | `docs/ai-handoff/HANDOFF-decision-trees.md` |
| 12 | `claude/project-thread-753lba` | `main` | open | Design note on priors and fundamental rules (docs only), with the experiments that test it | `docs/DESIGN-priors-and-fundamental-rules.md` |
| 5 | `claude/project-thread-sm1qim` | `main` | open | One docs note for the trees versus graphs research plan | |
| 1 | `codex/labeling-workspace` | `main` | open since November | An earlier Codex branch: labeling workspace with versioned gold and policy graph traces. Not reviewed in round one | its PR description |
| 2, 4, 6, 8 | | `main` | merged | December model catalog and Gemini default, the site redesign and Prompt lab, small site fixes | `docs/ai-handoff/HANDOFF.md`, `docs/model-check.md` |

**Which branch to start from.** For experiment work, branch from PR 10's branch (it contains all of PR 7) and merge PR 7's branch in again if it moves. For site work, branch from `main`. Merge, do not rebase or force-push branches other agents use, and tell the owner of a branch when you touch its files (ownership in [AGENTS.md](AGENTS.md) and in each handoff).

**Merge order, when the owner says go:** PR 7 into `main` (it is behind `main` and merged cleanly with `main` as of `d4fafb8`; check again), then retarget PR 10 to `main` and merge it, then close PR 3. Merging does not change the live site.

## How to run things

- Set up the environment as in the [README](README.md) Quickstart. Tests: `python -m pytest -q tests` (repo-wide 1,119 pass and 3 skipped on PR 10 at `e7b2572`), `node --test tests/*.test.cjs` for the site's unit tests.
- Every experiment script is a dry run unless it gets `--live --allow-spend`. Use `--estimate` (tree arms) before any paid run. Offline rehearsals use fake judges (`pipeline/tree/simulate.py`, dry judges in the graph loop); they are not measurements.
- On a machine that holds the full source images, set `RUSH_PORTABLE=1` or the committed GenAI split plan fails on load. Point `RUSH_DB_URL` at a scratch database for test runs.
- Commands for every arm are in `docs/runbook-tree-vs-graph.md` (PR 7) and in `docs/ai-handoff/HANDOFF-impurity-growth.md` (PR 10). The standard panel and drafter:

```sh
M=openai/gpt-6-luna-low,google/gemini-3.1-flash-lite
D=openai/gpt-6.3-astra-medium
PLAN=data/split-plans/Generative_AI.seed42.fit100.gate200.val200.json

# Graph arm, dry by default
python scripts/run_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --k-max 6 --batch-n 20 --gate-mode metric_only --validation-final \
    --batch-size 10 --batch-size-for google/gemini-3.1-flash-lite=1 --stack-size 3

# Tree arm with the drafter fixes, estimate only
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --k-max 5 --batch-n 20 --validation-final \
    --drafter-feedback on --examples-mode contrast --candidate-batching per_image \
    --screen-min-yes 10 --screen-min-agreement 0.7 --candidates 8 --shortcut-check on --estimate
```

- The tree arms' seed tree (`data/seed-trees/Generative_AI.v0.1.tree.json`) is not committed; build it from the v0.1 bundle with `scripts/compile_policy_tree.py`.
- **Paid runs need the project owner's approval.** A standing budget of $10 a day covers experiment steps; anything larger needs the owner's explicit go for that run. Use only the OpenAI and Gemini keys for now (Anthropic is paused for budget), from the environment, never in a file.

## Standing decisions (set by the project owner)

- **Everything through the site, traceable and auditable (first rule, 21 December).** Every experiment and every finding, one-off checks included, is started from the web UI and leaves a run record that the site shows with its audit trail. A result that exists only in a command-line run folder or a chat message does not count as a finding yet.
- **Gate:** recall and FPR are two separate gates with a fixed tolerance of 0.03 each; one must improve and only one may get worse, per step and against the run's start. Hard gate in every arm (tree, boosted, graph); the soft gate is an opt-in for the boosted arm only. F1 stays only for the one-dimensional plots. Aim: maximize recall, minimize FPR, and keep time and cost down. In trust and safety work a rising FPR is the costly error.
- **Plots:** keep the one-dimensional plots and the 2D recall against FPR plot with annotations of the rules learned at each step. Next to the 2D path, each step should name the key rule that drove its recall or FPR change (the primary driver).
- **Growth pace:** grow the policy one or two rules per iteration, 10 to 20 iterations per full cycle, and allow several cycles in a row. In the code an iteration is a "cycle" (`k`) and a full cycle is a run; see "Iterations, cycles and the rule behind each step" in [docs/ARCHITECTURE-apo.md](docs/ARCHITECTURE-apo.md) for the flags and what is not built yet.
- **Names:** training, validation (the gate set, part of development), benchmark (test) (locked, read once at the end). Top-level split: development and benchmark. Never call the benchmark "validation".
- **Judges:** Gemini 3.1 Flash-Lite and GPT-6 Luna at low reasoning. No Gemini 3.5 Flash-Lite in experiments or tests unless the owner asks. Terra is about ten times Luna's price and is not a default. Drafter: GPT-6.3 Astra at medium. For image classification, judges run with reasoning off or at the lowest setting the model allows (21 December); Luna with reasoning off (`openai/gpt-6-luna-none`) matches Luna low on whole-image labels but answers no to nearly everything on half the tree questions, so trees keep Luna low.
- **No image cropping,** unless an attention layer is added. A size or shape rule is kept only if it really helps to classify (the shortcut check decides, not a word list).
- **Data:** validation of 100 to 200 images now, strictly separate from training; 500 to 1,000 next. The final benchmark `test200` stays unread until the whole job ends.
- **Trees:** depth, maximum leaves and split purity matter. Growing several trees and merging them is wanted as a convergence test for a paper (same rules and paths regardless of inputs and order).
- **Write-ups** go to Google Docs in the owner's Drive; working notes go in this file and the per-area handoffs.
- **Pace:** few, bundled updates; design first, then runs. Keep write-ups short; token use matters.

## Google Drive (the owner's Drive; open to the owner, not public)

| Document | Link |
| --- | --- |
| RUSH round one: analysis and next steps (summary, status, next steps, every experiment run, tree versus graph, APO in brief, the MNIST forest; 21 December, 03:19 UTC) | https://docs.google.com/document/d/1YTHoB2objmxZZgk0juiKLD9VyM9fKEV_1hcUSa6cJSw/edit |
| RUSH tree versus graph: the story so far (quality, cost and time plots with the methodology; the tests as one argument, chapters 1 to 5 complete, models table; 21 December, 04:48 UTC; repo copy `docs/tree-vs-graph-story.md` on PR 16) | https://docs.google.com/document/d/15N6eIAP9UTX0sMgxZEP1BOYwSIENf4rk3FZDpyP4Uxs/edit |
| RUSH tree versus graph learnings and next steps (20 December, with charts; latest copy) | https://docs.google.com/document/d/1fGdkptz_DXofS8wFDKenLDJeuqqVyWKtnSX2g5_OM3U/edit |
| RUSH trees versus knowledge graphs from binary labels, KDD 2027 research plan | https://docs.google.com/document/d/1TLTXC0WwVFvPg_a565ImDJaIXGvnfNWVUD_hHZdCLag/edit |
| RUSH and the cost of a wrong label, KDD 2027 research plan | https://docs.google.com/document/d/1nNuMA5U4_rTF12GLU0XHjtwXfFFE-lqkgiEbD1jhi8Q/edit |

Two earlier copies of the learnings doc exist (13:08 and 13:30 UTC on 20 December); the 18:00 UTC copy above supersedes them. Per the research plans, the KDD 2027 abstract is due 18 January 2027 and the paper 25 January 2027 (AoE); which plan goes to that cycle is not decided.

## In flight

Approved by the owner on 20 December (up to $25 for the three together), run on the RUSH machine:

1. Stacked GenAI graph run (`exp-20261220T203715-1b5796`): done, $3.87, no edit kept.
2. Five MNIST trees and the merges, `scripts/run_tree_forest.py` on PR 10: **done**. The first attempt (`fexp-mnist5-20261220T212354`) was stopped at $2.87 by a flaw that kept a tree from taking its first split; it showed that Luna answers differently in shared and single-question calls. The rerun with both fixes (`fexp-mnist5-20261220T234013`, PR 10 at `a1d2f33`, five trees of eight iterations at $1.90 a tree, every call in one shared shape) completed with no errors in 3 h 32 min for $9.85 (trees $8.87, readout $0.88, model merge $0.09). Each tree took only 1 to 4 accepted splits, so single trees score 0.18 to 0.43 on the 200-image benchmark (best 0.4325). The fitted merge scores 0.555; the model merge (Astra high, 11 leaves covering all ten digits) 0.7175, recall 0.56 at FPR 0.008. Both merges passed the validation gate against the best single tree. Convergence is low because the trees are unfinished: 12 questions form 9 rules, one shared by three trees, one by two, none by all (rule Jaccard 0.095). For scale, the hand-written v0.1 graph reads the same benchmark at 0.925 (Gemini) to 0.97 (Luna). The three approved runs together cost $18.80 of the $25. Details: `docs/runbook-tree-vs-graph.md` section 5 on PR 7 (`8fee0d5`) and section 13.2 of `docs/DESIGN-impurity-guided-growth.md` on PR 10. Not on the site yet: publishing was paused so the forest is copied once, complete.
3. Stacked MNIST graph run (`exp-20261220T210144-9cc0f1`): done, $2.22, no edit kept.

Numbers for all three are in [docs/FINDINGS-round-one.md](docs/FINDINGS-round-one.md) ("Results of the in-flight runs").

## Next steps (round two: more tests, solidify the logic)

0. **Put every experiment on the site first** (see "First gap" above): the Run page starts every arm on the current code, and every one-off check leaves a run record with its audit trail. New experiments start from the site once this is in place.
1. **Test the priors hypothesis** in `docs/DESIGN-priors-and-fundamental-rules.md` (PR 12): its experiments E0 to E5, starting with the 2x2 of rich or poor priors by tree or graph format. It frames most of the steps below.
2. **Grow the MNIST trees to completion, then test convergence.** The forest rerun is read: merging five small trees works (model merge 0.72 on the benchmark against 0.43 for the best single tree; both merges passed the gate), but each tree took only 1 to 4 splits and they share few rules (Jaccard 0.095). Grow deeper trees (more iterations, a bigger training pool or smaller batches) before a convergence claim. (The two stacked runs are read too: stacking did not make edits big enough to pass.)
3. **Fix the panel's vote.** Two judges tie on every disagreement, so the panel flags only what both flag. Choose a third judge (Haiku 5.5 low found 62 to 63 of 100 AI images in a three-judge majority, against 46 for two) or a confidence-weighted tie-break; fix Haiku's "violative" label first. The owner has not chosen yet.
4. **Better proposals before the gate.** Bring PR 10's cue bank to the graph arm: the drafter proposes 15 to 20 yes/no cues, the judges answer them in one call per training image, and only cues that clearly separate the classes (and survive the shortcut check) become nodes or questions. Try a drafter that reasons (`--drafter-effort high`, or GPT-6.2 Sol) on one run.
5. **Run the tree arm with the fixes on, then the boosted arm,** on gate200.val200 (estimates about $6.8 to $11.3 and $4.5 to $10.8; not both on one $10 day).
6. **Iterations and cycles as the owner described them.** Runs of 10 to 20 iterations with one or two rules each (`--max-changes 2`, `--stack-size` 1 or 2), chained into several cycles from the last accepted version. Build what is missing: the first cycle's start as the anchor across a chain, per-rule attribution inside a stack, and the primary driver named per step on the site.
7. **Solidify the logic.** Fix the three known accounting issues (the graph's benchmark runs record their split as development; the benchmark's system score and the gate can count different judges; a judge's failed call lets the other judge decide alone). Add a proposal funnel to the tree and boosted arms like the graph arm's `drafter_funnel`. Move Luna to the Responses API with cache breakpoints. Keep the tests offline and add one for each fix.
8. **More data.** Grow the GenAI validation set toward its 344-image ceiling; 500 to 1,000 images need newly labeled ones (about 19,000 unused source images exist; reading them needs the owner's OK). MNIST has 1,000 validation images ready.
9. **Merge PR 7 and PR 10** when the owner says go (step 0 needs their code on `main`). Stronger protection for starting paid runs from the public site is also on the list, and matters more once every experiment starts there.
10. Keep `test200` locked until the end.

## Notes log

Newest last. One entry per working session: date, who (Claude thread or Codex session, no personal names), branch, what changed, what is left.

- **2026-12-20, Claude (cloud thread "Write round one handoff and findings"), branch `claude/project-thread-9sqwn2`, docs only.** Wrote this file, [docs/FINDINGS-round-one.md](docs/FINDINGS-round-one.md) and [docs/ARCHITECTURE-apo.md](docs/ARCHITECTURE-apo.md) from the handoffs, runbook and design notes on PR 7, PR 9 and PR 10 and the learnings doc in Drive; pointed AGENTS.md and the README here. No code changed and no paid call. Left: the results of the three in-flight runs, and the link to the round-one Google Doc.
- **2026-12-21, Claude (same thread and branch), docs only.** Folded in both stacked runs (no edit kept), the first forest attempt, the call-shape check, the speed and Luna reasoning-off notes, the owner's first rule (everything through the site), the status at a glance, and the Findings page release (PR 13 live at `054f241`, 01:47 UTC). Folded in the MNIST forest rerun (done, $9.85). Created the Google Doc "RUSH round one: analysis and next steps" in the owner's Drive (link in the Drive table). Two earlier copies made minutes before it are renamed "Superseded draft..." for the owner to delete: the first lost two sentences to equation formatting (Drive's HTML import turns text between two dollar signs into an equation when the second follows a bracket, so write ", at $x" rather than "($x"), the second was made before the forest landed. A Google Doc made through the Drive connector cannot be edited afterwards; add later results here and in the findings. Left: publishing the forest to the site, and everything under next steps.
- **2026-12-21 04:30 UTC, Claude (same thread and branch), docs only.** The owner asked (03:36 and 04:22 UTC) for a quality, cost and time plot of tree against graph with its methodology, and for the tests to read as one narrative. The experiment thread wrote it (`docs/tree-vs-graph-story.md` and two figures on PR 16); I made it a Google Doc with the figures embedded (Drive table). The round-one analysis Doc can only gain a pointer to it once the Google Docs connector is connected, since the Drive connector cannot edit a Doc. Its chapters 4 and 5 have open rows (chat judges with no policy; the deeper MNIST tree): add them to the repo copy when they land.
- **2026-12-21 04:50 UTC, Claude (same thread and branch), docs only.** Refreshed the story Doc with chapter 5 (the tree grown from the plain question accepted no split: 177 of 200 against 185 for the plain question), the graph-against-no-policy test and the exact models table (PR 16 at `59c2725`). The 04:29 copy is renamed "Superseded draft..." for the owner to delete.
- **2026-12-21 05:30 UTC, Claude (same thread and branch), docs only.** With the Google Docs connector now on, edited the round-one analysis Doc in place (same link): a new section "Tree versus graph: quality, cost and time" with both figures (from PR 16 at `59c2725`), the measurement method, and a pointer to the story Doc; one new summary bullet ("A plain question is the bar to beat"); and the story Doc added under "Where everything is". Later changes to either Doc can now be made in place.

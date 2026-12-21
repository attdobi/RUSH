# Handoff: impurity-guided growth, boosted question trees and the tree drafter fixes

Written 2026-12-20 (evening, UTC) by the thread "Design impurity-based tree and graph growth", for the next session. Attila (16:11 UTC): "once we're done with the technical implementation create the handoff docs and I'll switch to opus 5.5". Read [AGENTS.md](../../AGENTS.md), the [README](../../README.md) and [HANDOFF-decision-trees.md](HANDOFF-decision-trees.md) first; the design and math are in [DESIGN-impurity-guided-growth.md](../DESIGN-impurity-guided-growth.md) (section 11 is the drafter); the graph side of the drafter work is in [drafter-acceptance-review.md](../drafter-acceptance-review.md).

## Where it stands

- PR 10 on `attdobi/RUSH`, branch `claude/project-thread-e3gvoa`, base `main` since 2026-12-21 03:3x UTC (PR 7 was merged into main as `0df7157`; main is merged into this branch). PR 10 is not merged or released; that needs Attila's go-ahead.
- `python -m pytest -q` from the repository root gives 1,179 passed, 3 skipped (`python -m pytest -q tests` alone: 1,137). `tests/test_public_hygiene.py` passes.
- **No paid call was made by this branch.** Every number below comes from run folders already paid for, read again without new calls, or from `--estimate`.
- Ownership: PR 7's thread ("Set up tree versus graph experiment") owns the graph loop (`scripts/run_experiment.py`, `pipeline/experiment/__init__.py`), the providers, the gate code and the runbook. This branch owns `pipeline/tree/boost*.py`, `pipeline/tree/drafter_quality.py`, `pipeline/experiment/purity.py`, `pipeline/experiment/soft_gate.py` and the tree drafter fixes. Merge main into this branch with `git merge` (never rebase or force-push), and tell that thread when its files change here.

## What Attila decided

1. **Grow at hard boundaries** (13:29 UTC): Gini or entropy splits where the policy is impure, purity stats (F1, recall, FPR, accuracy) on every knowledge-graph node, "think xgb gb decision trees". Isolation forest for hard items comes later and should also generate rules.
2. **Hard gate, both arms** (14:08 UTC, replacing his soft-gate card tap of 14:05): "Hard gate for sure. Only allow regression in one dimension (one of the two in this case)", then "Both tree and Kg". One of recall and FPR must improve, the other may worsen by at most 0.03, and since PR 7 `3d2a48a` a candidate worse than the run's start on both is refused. `--boost-gate soft` survives only as an opt-in for the boosted arm. Do not propose a soft default again without new evidence.
3. **The drafter is the bottleneck** (14:09 UTC): "If only 0.6 of 10 are passing then we're not learning good rules. Might have to revisit the drafter agent and the prompt ... Important". The gate stays hard; the work is on what gets proposed.
4. **Smarter rule creation** (16:31 UTC): "we need to get smarter about rule creation (nodes for the KG and questions for the tree)". Answered with the cue bank and the shortcut check (design note, section 12).
5. **No image cropping** (16:43 UTC, standing): "No image cropping. Unless we are adding some attention layer (not anytime soon)." A size or shape rule is rejected "unless it really does help to classify gen_ai_images": the shortcut check decides, not a word list. He cares about tree depth, maximum leaves and split purity. He also asked to slow down: bundle updates, cards only for real blockers.
6. **Many trees, merged** (16:43 UTC, "maybe"): grow 5 or 10 trees and have a high-reasoning model merge them, to show convergence (same rules and paths whatever the inputs and order) for a paper. Design and cost in section 13. Then (18:03 UTC): "Yea, that'll be an amazing learning. Run it, test it, document and let's take it from there". Built (section 13.1). The first MNIST forest (approved 20:23 UTC under "Up to $25 for all three") was stopped at $2.87 after tree 2 ended a stump: the gate's flip check refused every first split from the one-leaf start (13.1, 13.2). Fixed in `e5837c8` and `c4e853e`; he said yes to a rerun capped at $14 (22:58 UTC). `scripts/call_shape_check.py` then showed Luna answering yes more often alone (0.45) than in shared calls (0.34) on the same images, with no gain in separation, so the rerun asks in shared calls everywhere (`--gate-shape shared`, readout 8 a call; 13.2).

7. **One or two rules per iteration, full cycles, multiple cycles** (22:47 UTC): "I want to see on the right a summary of the key rule that was learned for the improvement ... Another reason to only grow the policy as one or two rules at a time - per iteration of the 10 or 20 in the full cycle. btw we can have multiple cycles. Be sure to add this to the technical and handoff docs". Trees already grow one split per iteration (boost: one small question tree per round), each with its `learned` row and recall/FPR before and after; a full cycle is `--k-max` 10 or 20; multiple cycles are chained runs with `--init-tree`. Gaps (training pool used up by iteration 5, anchor and tried questions not carried across runs): design note section 14.

## What is built (map)

| File | What it holds |
| --- | --- |
| `pipeline/experiment/purity.py` | one purity record for any node of either arm (Gini, entropy, error mass, split potential, recall, FPR, F1, accuracy, hint) |
| `pipeline/tree/boost.py`, `boost_crank.py` | boosted arm (`--mode boost`): XGBoost Newton gain, leaf weights, hard items by gradient, `contrast_items`, the candidate screen |
| `pipeline/experiment/soft_gate.py` | the opt-in soft gate (log-loss drop with a sign test, guardrails, at most one rate worse) |
| `pipeline/experiment/cue_bank.py` | cue bank: scores (separation, stratified separation within shape/source groups, agreement), the shortcut check, ranking, uncovered images, bank files; arm-agnostic (the KG side reuses it) |
| `pipeline/tree/drafter_quality.py` | candidate quality (separation, yes count, judge agreement), hit, screen, hit rate, `tried_table`, `gate_context`, the image-format guard, `DRAFTER_FEEDBACK_GUIDANCE` |
| `pipeline/tree/crank.py`, `drafter.py` | tree drafter fixes wired into `_attempt_split` and the tree drafter prompt |
| `scripts/run_tree_experiment.py` | the flags below; `--estimate` prices drafter images |
| `scripts/call_shape_check.py` | asks the same questions on the same images alone and in shared calls, per judge: yes rate, agreement, separation (13.2) |
| `pipeline/tree/forest.py`, `scripts/run_tree_forest.py` | many trees: N seeded tree runs under one cap, one shared readout, rules by answers, convergence, the fit, split-half and LLM merges, each gated against the best single tree (`forest.json`) |
| `scripts/drafter_quality_report.py` | free: scores every drafted candidate in finished tree or boost runs |
| `scripts/build_question_bank.py` | free: ranks every question of earlier tree runs on their training answers and writes a bank |
| `scripts/node_purity_report.py`, `scripts/simulate_growth_rules.py` | free purity tables; the weak-cue simulation (not a measurement) |
| graph arm (`scripts/run_experiment.py`) | `--strategy impurity_focus`, `node_purity` per cycle, `growth_target` in the drafter packet |

## Drafter fixes: flags and defaults

Tree defaults stay off so new tree runs remain comparable with the 20 December ones; the boosted arm is new, so its defaults are on.

| Setting | Tree default | Boost default | Effect |
| --- | --- | --- | --- |
| candidate `quality`, run `drafter_quality` | recorded | recorded | separation, yes count, agreement; hit rate per run |
| `--drafter-feedback` | off | on | gate rule and current recall/FPR, every tried question with its outcome, guidance; refuses image-file questions |
| `--examples-mode` | random | contrast | wrong and right images paired |
| `--candidate-batching` | per_question | per_image (always) | all candidates for an image in one router call |
| `--screen-min-yes`, `--screen-min-agreement` | 0, 0 (off) | 10, 0.7 | thin or disputed candidates cannot be chosen |
| `--candidates` | 3 | 8 | per drafter call, cap 10 |
| `--boost-gate` | n/a | hard | soft only on request |
| `--shortcut-check` | off | not built | refuse a candidate whose separation vanishes among images of the same shape and source; replaces the word list when on |
| `--question-bank FILE` | none | not built | up to 40 questions tested at every leaf from cached answers; needs per_image |
| `cue_bank.json` per run | written | n/a | every question of the run, ranked; the next run's bank |
| chance test permutations | raised with the candidate count | same | 200 permutations could not pass 11+ candidates (`growth.permutations_for`) |

## Evidence so far (free replays)

- Real tree run `texp-20261220T043111-6391ea` (old F1 gate, val200 plan): 18 candidates, 3 hits, median |separation| 0.16 (max 0.39), median agreement 0.75 (min 0.53). It kept two splits, the thin bright outline (cycle 4, agreement 0.53) and eyeglasses (cycle 5, six yes readings). The screen would have refused 9 of 18, both kept splits among them. `python scripts/drafter_quality_report.py data/tree-experiments/texp-20261220T043111-6391ea` prints this.
- Gate200 tree run `texp-20261220T063458-d47958` ($2.80, PR 7's thread): 0 of 5 kept; the only question at the gate was "Are the image's width and height equal?" (recall 0.07 to 0.87, FPR 0.00 to 0.41). The format guard refuses it now, in the tree and boost drafters with feedback on.
- Gate200 tree run, replayed with the shortcut check: the width-and-height question separates +0.36 over all images but +0.11 among images of the same shape and source, so it is refused; no other question of either December tree run is. `python scripts/build_question_bank.py <both run folders>` ranks 34 questions: 20 usable, 4 hits.
- Data: 249 of 250 AI images in the gate200 plan are square against 171 of 250 real ones (portable manifest).
- Simulation (8 seeds): boosted arm with the hard gate 0.710 benchmark accuracy, 0.6 rounds kept; soft 0.816, 4.6. That gap is why Attila's 14:09 message matters.

## Next, in order

1. **Paid tree run with the fixes on**, gate200.val200, after `--estimate` (worst case $6.9 assumed, $11.3 upper bound; the drafter's worst case is $3.7 of that at 15 calls, one call per cycle is about $1.2). Add `--shortcut-check on`, and optionally a hand-pruned `--question-bank` from `scripts/build_question_bank.py` (drop subject-matter questions). Set `--max-cost-usd` inside the day's budget, and agree the day with the experiment thread, which holds the RUSH machine's spending. Compare hit rate, screen refusals and splits kept with the two runs above using `scripts/drafter_quality_report.py`.
2. **Paid boosted run**, same plan (worst case $7.8 assumed, $10.8 upper bound; about $4.5 expected). Do not run both on one day under the standing $10.
3. Many trees, merged (section 13): built and run. The 5-tree MNIST forest `fexp-mnist5-20261220T234013` ($9.85) gave trees of 1 to 4 splits (best single tree 0.415 validation, 0.4325 benchmark); the model merge reached 0.635 validation and 0.7175 benchmark, both merges passed the gate against the best tree, but convergence was low (rule Jaccard 0.095, same root in 1 of 10 pairs; split halves agree more, 0.445 against 0.16). Results in 13.2. Next: deeper trees (more cycles, now cheaper in time), then 10 trees, then Generative_AI (about $2 to $3 per extra tree; ask Attila first).
4. Chained cycles for trees (design note section 14): a bigger training pool or a smaller `--batch-n` for 20-iteration cycles, `--anchor-tree` so the start check holds across chained runs, and carrying `cue_bank.json` forward with `--question-bank`.
5. A funnel for the tree and boosted arms like PR 7's `drafter_funnel` (not built), so all three arms report where candidates die.
6. Check that the tree drafter records reasoning tokens through PR 7's provider change (`reasoning_tokens` per call); if Astra barely reasons, try `--drafter-effort high` or a stronger drafter on one run.
7. Prompt lab views of `nodes`, `node_purity`, boost rounds and `quality`: add the fields to the allow list in `pipeline/web/handlers_tree.py` first (UI thread owns the site).
8. Bigger boosting steps; the shortcut check and bank in the boosted arm or rounds that accumulate several weak questions (design note, section 11, item 9).
9. Isolation-forest style mining of hard items into new rules; MNIST boosting (one score per class); refitting seed leaf weights; pruning.

Commands (dry until `--live --allow-spend --max-cost-usd` are added; on the RUSH machine set `RUSH_PORTABLE=1`):

```sh
M=openai/gpt-6-luna-low,google/gemini-3.1-flash-lite
D=openai/gpt-6.3-astra-medium
PLAN=data/split-plans/Generative_AI.seed42.fit100.gate200.val200.json

# 1. Tree arm with the drafter fixes
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --k-max 5 --batch-n 20 --validation-final \
    --drafter-feedback on --examples-mode contrast --candidate-batching per_image \
    --screen-min-yes 10 --screen-min-agreement 0.7 --candidates 8 --shortcut-check on --estimate

# 2. Boosted arm (fixes on by default, hard gate)
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --mode boost --k-max 5 --batch-n 20 --validation-final --estimate

# 3. Many trees, merged (5 MNIST trees; any run_tree_experiment flag passes through)
python scripts/run_tree_forest.py --trees 5 --forest-id <fexp-id> \
    --max-cost-usd 13 --per-tree-max-cost-usd 1.9 --reserve-usd 3.5 --area MNIST_Digits --models $M \
    --split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json \
    --drafter-model $D --k-max 8 --batch-n 20 --drafter-feedback on --examples-mode contrast \
    --candidate-batching per_image --screen-min-yes 6 --screen-min-agreement 0.7 \
    --candidates 8 --gate-shape shared --readout-seed none --estimate

# Free, before or after
python scripts/drafter_quality_report.py data/tree-experiments/<texp-id> [...]
python scripts/build_question_bank.py data/tree-experiments/<texp-id> [...] --out <bank>.json
```

## Pitfalls

- The file-cue word list runs only with `--drafter-feedback on` and `--shortcut-check off`; with the check on, the answers decide. The old tree default lets image-file questions through.
- The shortcut check needs image shape and source: the runner reads them from the manifest (portable manifests carry sizes) or the image file header. It cannot see subject-matter proxies.
- More candidates make the chance test stricter (Bonferroni over the candidates); screened candidates stay in that family on purpose.
- The screen counts image-by-judge samples, not images.
- `--estimate` prints worst cases (three parse attempts per drafter call, every path at its deepest); expected spend is lower.
- `benchmark (test)` images stay unread until the whole job ends; "validation" means the gate set (README, "Names for the image sets").
- `run_tree_forest.py` sets each tree's seed, id, output folder, cap and mode itself, so `--seed`, `--experiment-id`, `--out-root`, `--mode`, `--flip-repeats` and the final-readout flags are refused (its own `--max-cost-usd` is the forest total). Rerunning with the same `--forest-id` keeps finished trees, merges a killed tree from its last accepted version, and counts earlier readout and merge spend (`forest.spend.json`) against the cap. Set the machine's watchdog about $1 above `--max-cost-usd`: trees, the readout and the merge can each overrun by one call.
- After a forest finishes, re-score it for free with the same command plus `--analyse-only` (no call; reuses the stored model merge). Never rerun a live forest without `--live --allow-spend`: it is refused.
- Forest convergence is measured on benchmark decisions, but nothing is chosen on them: the best single tree and every merge verdict use validation.
- `--gate-shape shared` keeps each split's screen companions on its node (`asked_with`, in the screen call's order) and its own place there (`asked_place`), and asks them together, in that order, everywhere the tree runner asks it; a tree grown alone has none, so `--init-tree` with such a tree asks its questions alone, and a node saved before `asked_place` existed asks its question first. Luna's yes rate depends on a question's place in the call (design note 13.2), so do not reorder these calls. It refuses `--ask-scope tree`.
- `--concurrency` means calls in flight per hosted judge since 2026-12-21 (it was shared by all judges) and defaults to 16, so two judges have 32 calls in flight; a rolling pool, each image's path and the gate's re-ask readings move on independently. A judge that keeps hitting rate limits pauses (30, 60, 120 s), its failed calls are asked again (up to 5 times), and past that the tree ends `stopped_rate_limited`; a billing or credit refusal ends it `stopped_billing` at once. Provider outages (5xx, timeouts) are handled the same way and end `stopped_provider_unavailable`. Any of these, or `stopped_router_errors`, stops the forest (exit 4); the same command run again keeps finished trees and grows the stopped one again. A readout with failed calls left makes no model merge and exits 4; a rerun reuses a stored merge when nothing changed (design note 13.1a). A re-asked call writes a second row for the same key: read the last row per key.
- A stored answer's `probability` is often the judge's confidence in its answer, not P(yes).
- The tree, boost and forest runners' `--drafter-model` defaults to `openai/gpt-6.3-astra-medium` since 2026-12-21 (it was the graph loop's default, a different model, and one deeper MNIST tree started on it by mistake); the start line prints the drafter.
- A run's starting tree is always `t0` (the site reads `trees/t<n>.json`). A tree loaded with `--init-tree` (a forest merge `m-llm`, another run's `t4`) is renamed `t0` with its own name in `meta.init_version`; its fingerprint does not change. Runs before 2026-12-21 04:3x UTC kept the loaded name. The benchmark block's `split` is the data set's own split name (MNIST's locked images live in a split called `validation`, Generative_AI's in `holdout`); `set` says `benchmark (test)`. `decision_cost` counts a question that sits at two nodes once (it had counted it twice, so a tree with a repeated question showed a higher cost per 1,000 than its traces).
- The repository is public: no home paths, user names, host names or service labels in tracked files; machine notes go in `local-notes/`.

# Handoff: impurity-guided growth, boosted question trees and the tree drafter fixes

Written 2026-12-20 (evening, UTC) by the thread "Design impurity-based tree and graph growth", for the next session. Attila (16:11 UTC): "once we're done with the technical implementation create the handoff docs and I'll switch to opus 5.5". Read [AGENTS.md](../../AGENTS.md), the [README](../../README.md) and [HANDOFF-decision-trees.md](HANDOFF-decision-trees.md) first; the design and math are in [DESIGN-impurity-guided-growth.md](../DESIGN-impurity-guided-growth.md) (section 11 is the drafter); the graph side of the drafter work is in [drafter-acceptance-review.md](../drafter-acceptance-review.md).

## Where it stands

- PR 10 on `attdobi/RUSH`, branch `claude/project-thread-e3gvoa`. Its base is PR 7's branch `claude/project-thread-8i5h30` (the tree-vs-graph experiment), not `main`. PR 7's commits up to `f096c14` are merged in. Neither PR is merged or released; that needs Attila's go-ahead.
- `python -m pytest -q tests` gives 1,035 passed, 3 skipped. `tests/test_public_hygiene.py` passes.
- **No paid call was made by this branch.** Every number below comes from run folders already paid for, read again without new calls, or from `--estimate`.
- Ownership: PR 7's thread ("Set up tree versus graph experiment") owns the graph loop (`scripts/run_experiment.py`, `pipeline/experiment/__init__.py`), the providers, the gate code and the runbook. This branch owns `pipeline/tree/boost*.py`, `pipeline/tree/drafter_quality.py`, `pipeline/experiment/purity.py`, `pipeline/experiment/soft_gate.py` and the tree drafter fixes. Merge PR 7 into this branch with `git merge` (never rebase or force-push), and tell that thread when its files change here.

## What Attila decided

1. **Grow at hard boundaries** (13:29 UTC): Gini or entropy splits where the policy is impure, purity stats (F1, recall, FPR, accuracy) on every knowledge-graph node, "think xgb gb decision trees". Isolation forest for hard items comes later and should also generate rules.
2. **Hard gate, both arms** (14:08 UTC, replacing his soft-gate card tap of 14:05): "Hard gate for sure. Only allow regression in one dimension (one of the two in this case)", then "Both tree and Kg". One of recall and FPR must improve, the other may worsen by at most 0.03, and since PR 7 `3d2a48a` a candidate worse than the run's start on both is refused. `--boost-gate soft` survives only as an opt-in for the boosted arm. Do not propose a soft default again without new evidence.
3. **The drafter is the bottleneck** (14:09 UTC): "If only 0.6 of 10 are passing then we're not learning good rules. Might have to revisit the drafter agent and the prompt ... Important". The gate stays hard; the work is on what gets proposed.

## What is built (map)

| File | What it holds |
| --- | --- |
| `pipeline/experiment/purity.py` | one purity record for any node of either arm (Gini, entropy, error mass, split potential, recall, FPR, F1, accuracy, hint) |
| `pipeline/tree/boost.py`, `boost_crank.py` | boosted arm (`--mode boost`): XGBoost Newton gain, leaf weights, hard items by gradient, `contrast_items`, the candidate screen |
| `pipeline/experiment/soft_gate.py` | the opt-in soft gate (log-loss drop with a sign test, guardrails, at most one rate worse) |
| `pipeline/tree/drafter_quality.py` | candidate quality (separation, yes count, judge agreement), hit, screen, hit rate, `tried_table`, `gate_context`, the image-format guard, `DRAFTER_FEEDBACK_GUIDANCE` |
| `pipeline/tree/crank.py`, `drafter.py` | tree drafter fixes wired into `_attempt_split` and the tree drafter prompt |
| `scripts/run_tree_experiment.py` | the flags below; `--estimate` prices drafter images |
| `scripts/drafter_quality_report.py` | free: scores every drafted candidate in finished tree or boost runs |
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

## Evidence so far (free replays)

- Real tree run `texp-20261220T043111-6391ea` (old F1 gate, val200 plan): 18 candidates, 3 hits, median |separation| 0.16 (max 0.39), median agreement 0.75 (min 0.53). It kept two splits, the thin bright outline (cycle 4, agreement 0.53) and eyeglasses (cycle 5, six yes readings). The screen would have refused 9 of 18, both kept splits among them. `python scripts/drafter_quality_report.py data/tree-experiments/texp-20261220T043111-6391ea` prints this.
- Gate200 tree run `texp-20261220T063458-d47958` ($2.80, PR 7's thread): 0 of 5 kept; the only question at the gate was "Are the image's width and height equal?" (recall 0.07 to 0.87, FPR 0.00 to 0.41). The format guard refuses it now, in the tree and boost drafters with feedback on.
- Simulation (8 seeds): boosted arm with the hard gate 0.710 benchmark accuracy, 0.6 rounds kept; soft 0.816, 4.6. That gap is why Attila's 14:09 message matters.

## Next, in order

1. **Paid tree run with the fixes on**, gate200.val200, after `--estimate` (worst case $6.8 assumed, $11.3 upper bound; the drafter's worst case is $3.7 of that at 15 calls, one call per cycle is about $1.2). Set `--max-cost-usd` inside the day's budget. Compare hit rate, screen refusals and splits kept with the two runs above using `scripts/drafter_quality_report.py`.
2. **Paid boosted run**, same plan (worst case $7.8 assumed, $10.8 upper bound; about $4.5 expected). Do not run both on one day under the standing $10.
3. A funnel for the tree and boosted arms like PR 7's `drafter_funnel` (not built), so all three arms report where candidates die.
4. Check that the tree drafter records reasoning tokens through PR 7's provider change (`reasoning_tokens` per call); if Astra barely reasons, try `--drafter-effort high` or a stronger drafter on one run.
5. Prompt lab views of `nodes`, `node_purity`, boost rounds and `quality`: add the fields to the allow list in `pipeline/web/handlers_tree.py` first (UI thread owns the site).
6. Bigger boosting steps or rounds that accumulate several weak questions (design note, section 11, item 9).
7. Isolation-forest style mining of hard items into new rules; MNIST boosting (one score per class); refitting seed leaf weights; pruning.

Commands (dry until `--live --allow-spend --max-cost-usd` are added; on the RUSH machine set `RUSH_PORTABLE=1`):

```sh
M=openai/gpt-6-luna-low,google/gemini-3.1-flash-lite
D=openai/gpt-6.3-astra-medium
PLAN=data/split-plans/Generative_AI.seed42.fit100.gate200.val200.json

# 1. Tree arm with the drafter fixes
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --k-max 5 --batch-n 20 --validation-final \
    --drafter-feedback on --examples-mode contrast --candidate-batching per_image \
    --screen-min-yes 10 --screen-min-agreement 0.7 --candidates 8 --estimate

# 2. Boosted arm (fixes on by default, hard gate)
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --mode boost --k-max 5 --batch-n 20 --validation-final --estimate

# Afterwards, free
python scripts/drafter_quality_report.py data/tree-experiments/<texp-id> [...]
```

## Pitfalls

- The format guard runs only with `--drafter-feedback on`; the old tree default lets image-file questions through.
- More candidates make the chance test stricter (Bonferroni over the candidates); screened candidates stay in that family on purpose.
- The screen counts image-by-judge samples, not images.
- `--estimate` prints worst cases (three parse attempts per drafter call, every path at its deepest); expected spend is lower.
- `benchmark (test)` images stay unread until the whole job ends; "validation" means the gate set (README, "Names for the image sets").
- The repository is public: no home paths, user names, host names or service labels in tracked files; machine notes go in `local-notes/`.

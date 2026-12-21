# Impurity-guided growth for trees and knowledge graphs

Written 2026-12-20 for Attila's request (13:29 UTC): "At difficult boundaries, decisions, new splits should be created. Like a gini index or entropy in random forest. Like each node in the KG has purity (f1, recall, fpr, accuracy stats .. etc). Use a tree growth optimizer and document it. ... think xgb gb decision trees. We should have a similar method for growing our knowledge graph already." Isolation-forest style mining of hard items is left for later (section 9).

**Important (Attila, 2026-12-20): few rules pass the gate because the drafter proposes weak cues. Section 11 has the numbers and what to change in the drafter; the full review is [drafter-acceptance-review.md](drafter-acceptance-review.md).**

Set names as in the README: **training** (fit), **validation** (the gate set, part of development), **benchmark (test)** (locked, scored once at the end). Nothing here changes the gate's recall/FPR rule for the existing arms, and every new behavior is behind a flag whose default keeps today's runs as they were.

## 1. Why

On the 200 benchmark images of 2026-12-20 the single tree lost to the graph: 158 right against 173 at four questions, and 152 at six questions with false alarms up from 3% to 36%. Depth is not the main cause. Two things are:

1. **Leaves starve.** With 100 training images, a leaf three questions down sees a handful of them. The question chosen there is chosen on that handful.
2. **Hard routing.** One wrong yes or no from a router sends an image down the wrong subtree, and nothing downstream can correct it.

Both arms also share one blind spot, visible in the purity tables of section 7: AI images that show none of the listed artifacts fall into the policy's negative default (the graph's `GA.negative.authentic_photo`, the tree's last "no" leaf).

## 2. Node purity: one record for every node of either arm

A node is any place decisions pass through. Its **evidence** is the (image, judge or router) samples that reached it:

| Arm | Node | Evidence |
| --- | --- | --- |
| Tree | question node or leaf | samples whose decision path passes through it, with the label the whole tree gave them |
| Graph | policy node (`GA.*`, `MD.*`) | decisive judge votes that cite it (`l2_label` or `policy_citations`); a vote citing three nodes is evidence for each |

From the evidence, `pipeline/experiment/purity.py` (`node_purity`) computes the same record for both:

* **Truth mix:** class counts, Gini `1 - sum p_c^2`, entropy `-sum p_c log2 p_c`, minority share.
* **Decisions:** TP, FP, TN, FN for the positive class (gen_ai), recall, FPR, precision, F1, accuracy. MNIST gets one-vs-rest macro rates over the classes present at the node.
* **Errors and error mass:** wrong decisions, each weighted by its sample weight.
* **Split potential:** the weighted impurity mass `W * I_w`. It is the largest weighted impurity decrease any split of the node can reach (a split into pure children takes the impurity to zero), so it is an upper bound on what growing there can gain.
* **Gradient sums** when soft scores exist (judge confidence turned into P(gen_ai), or a boosted model's probability): `G = sum c(p - y)`, `H = sum c p(1 - p)`.
* **Hint** (advisory), read against what the node mostly decides: `split` (both error kinds at a mixed node, or a node that mostly says *negative* where positives hide: carve them out with a child rule or exception), `narrow` (a positive node whose errors are false alarms), `broaden` (a positive node that still misses, or a negative node whose errors are false alarms), `fix` (multiclass, not mixed), `keep` (no errors).

**Cost weights.** `fp_cost` weighs each negative sample (a possible false positive) against a positive one, in the error mass, the impurity and (section 5) the loss. 1 is neutral; 2 makes nodes whose errors are false alarms rank first. The gate still holds FPR on its own.

## 3. Where to grow: best-first by potential

CART grows depth-first by a fixed order; LightGBM (leaf-wise) and XGBoost's `lossguide` policy grow the leaf whose best split gains the most. We cannot know a leaf's best split before paying for candidate questions, so we rank by the bound:

* **Tree** (`--leaf-priority impurity`): the eligible leaf with the largest split potential `W * I_w`. The original rule (`errors`, still the default) picks the leaf with the most wrong samples. The two differ when a big leaf is only mildly mixed against a small one that is half and half: errors pick the second, impurity the first, because a split of the first can clean up more mass.
* **Graph** (`--strategy impurity_focus`): the node with the largest weighted **error mass** among nodes where at least two judges erred (one model's quirk never picks the target; a single-judge fallback is flagged). Error mass rather than impurity, because a graph node's decisions differ sample by sample: what a perfect fix of the node could remove is its errors.

## 4. How the graph grows at the target

With `--strategy impurity_focus` each cycle of `scripts/run_experiment.py`:

1. builds the purity table on the cycle's **training** batch (never validation or benchmark), and records it on the cycle (`node_purity`) whatever the strategy;
2. picks the growth target (`growth_target`: node, hint, purity record, runner-up nodes);
3. takes the misaligned anchors from the target's errors first (largest |g| first), then fills the budget from the other errors; the aligned anchors are the target's correct calls first (the other side of the boundary), whatever `--aligned-mode` says (PR 7's contrast anchors apply when no target is set);
4. sends the drafter the target in its packet and one extra paragraph of instructions (`exp.GROWTH_TARGET_GUIDANCE`, after PR 7's `DRAFTER_FEEDBACK_GUIDANCE` when `--drafter-feedback` is on): grow the policy at this node the way a tree splits its most impure leaf (split: add a child node or exception with a sharper observable condition; narrow; broaden);
5. gates the edit exactly as today.

This is the knowledge-graph reading of gradient boosting: each judge vote has a residual `g = p - y` (confidence-weighted, as `exp.vote_gradient` already defined in July), the node's evidence aggregates them, and the edit is drafted where the residual mass concentrates. Without the flag the packet and the system prompt are byte-for-byte what they were.

## 5. Boosted question trees (the XGBoost arm)

`pipeline/tree/boost.py` (model and math) and `pipeline/tree/boost_crank.py` (the run loop), started with `scripts/run_tree_experiment.py --mode boost`.

### The model

```
F(x) = base + sum over rules m of w_m(leaf_m(x))        margin (log-odds)
P(gen_ai | x) = sigmoid(F(x));  label = gen_ai  iff  F(x) > threshold (0)
```

Each rule is a small tree (a stump, or depth 2) of yes/no questions, and each of its leaves carries points. The seed tree (v0.1 compiled, `--init-tree`) becomes rule 0 with +1 or -1 per leaf, so the starting model decides exactly as the seed tree does. The model prints as a points scorecard (`policy/<area>.boost.md`) a person can apply by hand, and every (image, router) decision is traced rule by rule with its answers and points (`traces/boost-<role>-<version>.jsonl`).

### One round (one cycle)

With the logistic loss and weights `c_i = fp_cost` for negatives, 1 for positives:

```
p_i = sigmoid(F(x_i)),   g_i = c_i (p_i - y_i),   h_i = c_i p_i (1 - p_i)
```

1. The drafter sees the **hard** training images (largest mean |g| across routers: the difficult boundary, default 10) and a seeded sample of **easy** ones (right with confidence, default 5), as images when the drafter context includes them, plus the current scorecard. It proposes up to `--candidates` questions.
2. The routers answer every candidate on **every** training image seen so far, all candidates in one call per (image, router).
3. Split finding is XGBoost's exact greedy rule with the candidate questions as features:
   ```
   gain(q) = 1/2 [ G_yes^2/(H_yes+lambda) + G_no^2/(H_no+lambda) - G^2/(H+lambda) ] - gamma
   w_leaf  = - eta * G_leaf / (H_leaf + lambda)
   ```
   The best valid candidate is the root; at depth 2 each branch takes the best other candidate on its own samples, at no extra call.
4. Guards: each child keeps `min_child_weight` of hessian and `min_leaf` effective images; a permutation test (residuals shuffled across images, within images seen by the same routers) at `chance_alpha / n_candidates`.
5. The candidate model faces the validation (gate) images (section 6).

Why this answers section 1: every question is chosen on all training images, not on a leaf's handful; and a wrong answer moves an image's score by one rule's points instead of sending it down the wrong subtree. Unknown answers follow the node's default branch, as in the tree.

Defaults (`BoostConfig`): `learning_rate` 0.5, `reg_lambda` 1, `min_split_loss` 0, `min_child_weight` 1, `boost_depth` 2, `hard_n` 10, `easy_n` 5, `seed_weight` 1, `carry_over` 0 (a near miss re-scored on the same samples is biased, found for the tree arm on 2026-12-20). Binary tasks only for now: MNIST needs one score per class (softmax boosting), not built.

## 6. The gate for a boosted round: hard, decided by Attila

**Decision (2026-12-20):** the hard gate, for both the tree and the knowledge graph. Attila first tapped "soft" on a card (14:05 UTC), then, once the difference from the tolerances was explained, wrote (14:08 UTC) "Hard gate for sure. Only allow regression in one dimension (one of the two in this case)" and "Both tree and Kg". So `--boost-gate hard` is the default, the knowledge graph loop keeps its hard rule, and the graph has no soft option.

The hard rule (`pipeline.experiment.recall_fpr_rule`, unchanged): recall or FPR must strictly improve on the validation images; the other may get worse by at most its tolerance (0.03, or one image's worth); against the run's start neither may drift past that tolerance and the two may not both be worse (`anchor.both_worse`, PR 7 `3d2a48a`); and the images the change flipped must lean right (sign test, `gate_flip_alpha` 0.10). So at most one of the two rates is worse, both within a step and against the start.

The cost of that choice for boosting: a round moves every image's score a little, and from a seed at plus or minus 1 a single round rarely flips a decision, so many early rounds that help are refused. In the simulation below the hard gate accepted 0.6 rounds per run against 4.6 for the soft gate. Ways to keep the hard rule and still let rounds through, not built: a larger learning rate or a weaker seed weight (`--learning-rate`, `--seed-weight`), so a round can flip decisions; or accumulating two or three rounds before the gate reads them.

`--boost-gate soft` stays as an option for comparison (`pipeline/experiment/soft_gate.py`): the improvement may show in the validation log loss instead (one-sided sign test over the images whose loss moved, p at most `gate_flip_alpha`), with recall and FPR as guardrails within their tolerance now and against the start, at most one of them worse in the round (his one-dimension rule), and no more images right to wrong than wrong to right. This is how XGBoost's early stopping reads a validation set.

## 7. What the December runs already say (no new spend)

Computed with `scripts/node_purity_report.py` from answers paid for on 2026-12-20, development images only (training plus validation; the benchmark was not read).

**Graph, v0.1**, 200 development images, Gemini 3.1 Flash-Lite (one image per call) and Luna low (ten per call, mixed) merged as a two-judge panel; samples are votes:

| node | votes | AI / real | gini | recall | FPR | acc | errors | judges wrong | hint |
|---|---|---|---|---|---|---|---|---|---|
| GA.negative.authentic_photo | 244 | 62 / 182 | 0.38 | 0.11 | 0.01 | 0.77 | 56 | 2 | split |
| GA.root | 76 | 61 / 15 | 0.32 | 0.79 | 0.20 | 0.79 | 16 | 2 | broaden |
| GA.boundary.cgi_game_render | 29 | 25 / 4 | 0.24 | 0.48 | 0.00 | 0.55 | 13 | 2 | split |
| GA.surface_texture.plastic_skin | 119 | 72 / 47 | 0.48 | 0.89 | 0.11 | 0.89 | 13 | 2 | split |
| GA.visual_artifacts.repeated_details | 49 | 34 / 15 | 0.42 | 0.88 | 0.40 | 0.80 | 10 | 2 | split |
| GA.boundary.low_quality_uncertain | 20 | 11 / 9 | 0.49 | 0.36 | 0.00 | 0.65 | 7 | 2 | split |
| GA.boundary.photo_editing | 40 | 19 / 21 | 0.50 | 0.74 | 0.00 | 0.88 | 5 | 2 | split |
| GA.visual_artifacts.anatomy.hands | 47 | 31 / 16 | 0.45 | 0.97 | 0.12 | 0.94 | 3 | 2 | split |

(Seven more nodes have three errors or fewer.) The growth target is `GA.negative.authentic_photo`: a quarter of the votes that cite it are on AI images, and those are called real 89% of the time. The CGI/render boundary node is the July failure again (stylized AI art routed to not_gen_ai): 25 of its 29 votes are on AI images and half of them are missed.

**Tree**, run `texp-20261220T043111-6391ea` (the 100-image run that grew two splits under the old F1 gate), read on its 100 validation images by both routers:

* t0 (the v0.1 seed chain): the last "no" leaf holds 68 AI and 99 real samples, labeled not_gen_ai. It is the same blind spot as `authentic_photo`.
* t1 split that leaf on "a thin bright outline tracing the main subject's edge". Its yes child got 41 AI and 37 real samples (Gini 0.50, as mixed as a coin) and was labeled gen_ai, which is where FPR jumped from 0.01 to 0.38 on these validation images. The split was chosen by Gini gain on the few training images at that leaf; on validation it separates nothing.

Both arms point at the same boundary: AI images with no visible artifact from the current list.

## 8. Simulation (no model called; not a measurement)

`scripts/simulate_growth_rules.py`: every drafted question is a weak, noisy cue (`pipeline/tree/simulate.py` `weak_signal_strategy`: yes-rate 0.5 plus or minus s/2 by class, s below a cap, 5% router flips); the same plan (100 training, 100 validation, 200 benchmark), seed tree, drafter, two routers, 20 new training images per cycle, 10 cycles and recall/FPR gate for every arm; 8 seeds.

| arm | benchmark accuracy (min to max) | recall | FPR | rounds or splits accepted |
|---|---|---|---|---|
| tree, leaf by errors | 0.586 (0.418 to 0.774) | 0.599 | 0.427 | 0.0 |
| tree, leaf by impurity | 0.589 (0.418 to 0.774) | 0.630 | 0.456 | 0.1 |
| boosted, hard gate | 0.710 (0.549 to 0.774) | 0.733 | 0.313 | 0.6 |
| boosted, soft gate | 0.816 (0.580 to 0.935) | 0.865 | 0.234 | 4.6 |

Cues capped at s 0.6. With weaker cues (cap 0.35) every arm stays near its start (0.554) except boosted with the soft gate (0.594). What the simulation shows is mechanical, not a prediction: a single split moves a block of images at once, so its recall gain arrives with an FPR jump far beyond 0.03 and the gate refuses it; rounds of a sum move the score in small steps that the gate can accept. Whether real routers' cues behave like this is what the first paid run answers.

## 9. Not built yet

* **Isolation-forest style hard-item mining** (Attila: "for items that are difficult to classify ... these should generate new rules as well"). The ingredients are now recorded: per-item residuals (`hard` in each boosting round), per-node error mass, and per-item traces. A later step can score items by how isolated they are in answer space (few questions separate them from everything else) and by persistent |g| across rounds, and send those to the drafter as their own rule-generation batch.
* MNIST boosting (softmax, one score per class), a refit of the seed rule's points on training data, and pruning.
* Purity in the site's Prompt lab views: the records are in `experiment.json` (`cycles[].nodes` for trees, `cycles[].node_purity` and `growth_target` for graphs, `cycles[].round` for boosting). `pipeline/web/handlers_tree.py` sends an allow list of fields, so those must be added there first (UI thread).

## 10. How to run it

All commands are dry runs unless `--live --allow-spend --max-cost-usd` are given.

```sh
# Purity tables from runs already paid for (no call)
python scripts/node_purity_report.py graph data/runs/<run_a> data/runs/<run_b> \
    --split-plan data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json --role dev
python scripts/node_purity_report.py tree data/tree-experiments/<texp-id> --tree t2 \
    --split-plan data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json --role gate

# Graph arm, grow at the most impure node
python scripts/run_experiment.py ... --strategy impurity_focus [--fp-cost 2]

# Tree arm, best-first by impurity mass
python scripts/run_tree_experiment.py ... --leaf-priority impurity [--fp-cost 2]

# Boosted question trees
python scripts/run_tree_experiment.py ... --mode boost --init-tree data/seed-trees/<seed>.json \
    [--boost-gate hard|soft] [--learning-rate 0.5] [--boost-depth 2] [--hard-n 10] [--easy-n 5]

# The simulation of section 8
python scripts/simulate_growth_rules.py --seeds 8
```

New flags and defaults:

| Flag | Where | Default | Effect |
| --- | --- | --- | --- |
| `--strategy impurity_focus` | graph | `random_misalignment` (unchanged) | anchors and drafter target from the purity table |
| `--fp-cost` | graph, tree, boost | 1 | weight of a negative in error mass, impurity and loss |
| `--leaf-priority` | tree | `errors` (unchanged) | `impurity` = best-first by split potential |
| `--mode` | tree runner | `tree` (unchanged) | `boost` runs the boosted arm |
| `--boost-gate` | boost | `hard` | section 6 |
| `--learning-rate`, `--reg-lambda`, `--min-split-loss`, `--min-child-weight`, `--boost-depth`, `--hard-n`, `--easy-n`, `--seed-weight` | boost | 0.5, 1, 0, 1, 2, 10, 5, 1 | section 5 |

Recorded fields added (the old ones are unchanged): graph cycles `node_purity` (always) and `growth_target` (with the flag), config `fp_cost`; tree cycles `nodes` (purity of every node), config `leaf_priority` and `fp_cost`; boost runs `policy_kind: boosted_trees`, `cycles[].round` (hard and easy items, every candidate's G, H, gain, weights and guards, the gate, with a `soft` block only under `--boost-gate soft`), `boost/` model versions, `boost.final.json`, the scorecard and the traces.

**Cost of one boosted run** (from `--estimate`, priced at the per-call rates of 2026-12-20; no call was made): `--mode boost --k-max 5 --batch-n 20 --validation-final` on `Generative_AI.seed42.fit100.gate200.val200.json` with Luna and Gemini 3.1 Flash-Lite as routers asks at most 3,560 router calls (600 candidate, 160 new training, 2,000 validation, 800 benchmark for the start and final models): $2.9 assumed, $5.9 upper bound. The drafter (GPT-6.3 Astra medium, as in the runbook) sees 15 images per call (10 hard, 5 easy, about 1,500 tokens each), about $0.33 a call: $1.6 at one call per round, $4.9 if every reply had to be asked for three times (the worst case the estimate prints). In all about $4.5 expected, $7.8 assumed worst case, $10.8 upper bound, so a live run should carry `--max-cost-usd` inside the day's budget. Re-asks of flipped validation images are not priced. A seed tree (`--init-tree`) adds its questions on every image once.

## 11. Why few rules pass: revisit the drafter (important)

Attila, 2026-12-20 14:09 UTC, on the 0.6 rounds kept per run under the hard gate: "If only 0.6 of 10 are passing then we're not learning good rules. Might have to revisit the drafter agent and the prompt ... Important". The hard gate stays (section 6); the work is on what the drafter proposes.

**What the numbers say.** The 0.6 of 10 comes from the simulation of section 8, where every cue is weak by construction, so on its own it says nothing about the real drafter. The real runs say the same thing, though:

* Tree run `texp-20261220T043111-6391ea` (100 training, Astra medium drafter with images, 3 candidates per call; measured from its `experiment.json`, no new call): 18 candidates in 5 cycles. On each candidate's training samples at its leaf, the class separation (yes rate on AI images minus yes rate on real ones) has a median of 0.16 in absolute value and a maximum of 0.39; 6 of 18 reach 0.2. Gini gain is under 0.02 for 12 of 18. Router agreement (Luna and Gemini giving the same answer) has a median of 0.75 and a minimum of 0.53. Hit rate (separation at least 0.2 and agreement at least 0.8): 3 of 18.
* The two splits kept there under the old F1 gate are both weak in a telling way: "a thin bright outline tracing the main subject's edge" (cycle 4; separation 0.36 at its leaf, judge agreement 0.53) gets yes on 74 of 100 AI and 60 of 100 real validation images; "Is a person wearing eyeglasses or sunglasses ...?" (cycle 5; 6 yes samples, 1 AI and 5 real, agreement 1.0) is about what the picture shows, not how it was made, and rests on six readings. A third candidate, "Is a nonhuman animal the main subject of the image?" (separation 0.31, agreement 0.98, not chosen), is the same kind of subject shortcut. The recall/FPR rule rejects both kept splits on replay. (Corrected 2026-12-20: an earlier version of this note named the animal question as kept.)
* Repeats: hair and fur twice, eyes on one line twice, grain three times across the run.
* The tree arm on the gate200 plan (`texp-20261220T063458-d47958`, $2.80, run on the mini on 20 December, figures from the experiment thread) kept 0 of 5: every attempt was at the last "no" leaf (68 AI, 99 real by cycle 5); of the 15 candidates in cycles 1 to 4, 5 gave both children the same label, 6 gained under 0.01 and 4 failed the chance test (recounted from the run record). The one that reached the gate was "Are the image's width and height equal?", an image-format shortcut: recall 0.07 to 0.87 and FPR 0.00 to 0.41, rejected.
* The regrow `texp-20261220T041240-865e4a` kept nothing (best gain 0.124, chance test failed); the graph arm `exp-20261220T053027-ae3254` kept 1 of 5 edits with no change on validation.

So the drafter's questions separate the classes weakly, some are about subject matter, and the cheap routers often disagree on the subtle ones. A stricter or looser gate does not fix that.

**What to change, cheapest first.** Status 2026-12-20 evening: items 1 to 6 are built for the tree and boosted arms (below, "Built"); 7 and the graph side are the experiment thread's (PR 7, [drafter-acceptance-review.md](drafter-acceptance-review.md)); 8 and 9 are not built.

1. **Measure the drafter, not only the gate.** Per candidate record separation and router agreement (both are already computable from the stored counts), and report a hit rate per run: the share of candidates with separation at least 0.2 and agreement at least 0.8 on training images. Compare drafters and prompts on that number before paying for gate runs.
2. **Screen more candidates.** In the boosted arm one router call already asks every candidate about an image, so 8 to 10 candidates instead of 3 cost a few tokens more per image. The tree arm asks one question per call, so there it costs one call per candidate per training image at the leaf; asking all candidates in one call, as the boosted arm does, would make screening cheap there too. Gate only the best one or two after screening on training images.
3. **Contrastive packets.** Show the drafter pairs from the same leaf or node: an AI image the policy calls real next to a real image it also calls real, and ask what differs. Today the examples come as a set: 10 wrong and 5 right for the graph drafter, up to 4 per class for the tree drafter, 10 hard and 5 easy for the boosted one.
4. **Feed back what failed.** Give the drafter a table of the questions already tried with their measured separation and agreement, across cycles. `--refine-rounds` already passes this within one cycle (off by default); carrying it across cycles is not built.
5. **No subject-matter proxies.** The tree prompt allows "objects, composition"; add a rule that a question must be about how the image was made (rendering, physics, light, text, anatomy, sensor and compression traces), unless the purity table shows that a subject is where the errors are.
6. **Ask what the routers can see.** Prefer coarse, checkable cues; drop a candidate whose two routers agree on under about 70% of training images, or test answer stability on a repeat before gating.
7. **Drafter strength.** Astra medium reported 0 reasoning tokens on drafter calls although the request carried medium; confirm the effort is applied, then try a frontier drafter on one cycle (drafter calls are a few per run, so this is cheap).
8. **Point it at the blind spot.** Both arms miss AI images that show none of the listed artifacts (section 7). `--strategy impurity_focus` names that node for the graph drafter; the tree and boost drafters should get the same target.
9. **Boosting only:** a round can only pass the hard gate if it flips decisions, so use bigger steps (`--learning-rate` 1, `--seed-weight` 0.5) when a cue is real.

**Built (PR 10, `pipeline/tree/drafter_quality.py`, tree and boosted arms):**

| Setting | Tree default | Boost default | What it does |
| --- | --- | --- | --- |
| always | on | on | each candidate records `quality` (separation, yes count, judge agreement); the run records `drafter_quality` (hit rate, median separation and agreement) |
| `--drafter-feedback on` | off | on | packet gains `gate_context` (rule, current recall and FPR on the validation images, from logged answers) and `tried_questions` (every question of the run with separation, agreement, outcome); prompt gains `DRAFTER_FEEDBACK_GUIDANCE` (how the gate judges, no subject proxies, no image-file cues); questions about the image file (size, width and height, aspect ratio, resolution, compression, format, metadata) are refused at parse time |
| `--examples-mode contrast` | random | contrast | tree: a wrongly labelled image next to a rightly labelled one of another class at the leaf; boost: each of the hardest images next to an image of the other class the rules score about the same |
| `--candidate-batching per_image` | per_question | always | every candidate about an image in one router call, so 8 to 10 candidates cost about one call per image |
| `--screen-min-yes`, `--screen-min-agreement` | 0, 0 (off) | 10, 0.7 | a candidate with fewer yes answers or judges agreeing on fewer images cannot be chosen (it stays in the chance-test family) |
| `--candidates` | 3 | 8 | candidates per drafter call (cap 10) |

Replayed for free on the real runs: the screen (10 yes samples, agreement 0.7) would have refused 9 of the 18 candidates of `texp-20261220T043111-6391ea`, both kept splits among them (outline: agreement 0.53; eyeglasses: 6 yes samples); the format guard refuses the width-and-height question of the gate200 run. Tree defaults stay off so tree runs remain comparable with the December ones (the experiment thread's call); turn them on together for the next tree run.

`python scripts/drafter_quality_report.py data/tree-experiments/<run> [...]` gives these numbers for any finished tree or boosted run (hit rate, each candidate's separation and agreement, which ones the screen and the format guard would refuse, which were kept), with no model call. Next steps and commands for the next session: [HANDOFF-impurity-growth.md](ai-handoff/HANDOFF-impurity-growth.md).

The review of the drafter on the real runs, with the graph arm and the plan, is [drafter-acceptance-review.md](drafter-acceptance-review.md) (experiment thread, PR 7). Read it with this section.

## 12. Smarter question creation: a cue bank and the shortcut check (built)

Attila, 2026-12-20 16:31 UTC: "we need to get smarter about rule creation (nodes for the KG and questions for the tree)". Before this, one drafter call guessed a few questions for one leaf from a handful of images, and most were thrown away. Built on PR 10 (tree arm, both off by default so runs stay comparable):

* **The data set has a shape shortcut.** In the portable manifest, 249 of the 250 AI images in training, validation and benchmark of the gate200 plan are square, against 171 of the 250 real ones. The gate200 tree run drafted "Are the image's width and height equal?" (recall 0.07 to 0.87, FPR 0.00 to 0.41 at the gate). MNIST images all have one shape, so there is nothing to exploit there. Attila (16:43 UTC): no image cropping; a gate should reject a "pixel size" or "square" rule "unless it really does help to classify gen_ai_images".
* **Shortcut check** (`--shortcut-check on`, `pipeline/experiment/cue_bank.py`). For each candidate at its leaf, the separation (yes rate on AI minus yes rate on real) is measured twice: over all images, and inside groups of images that share shape and source (a Mantel-Haenszel style weighted mean). A cue that describes the image keeps its separation inside the groups; one that tracks the shape loses it. The candidate is refused when the within-group separation is under half the overall one, or when fewer than half its answers fall in groups holding both classes. With the check on, it decides about size and shape questions instead of the word list (the word list still runs when the check is off). Free replay on the gate200 run: the width-and-height question scores +0.36 overall and +0.11 within groups, so it is refused; none of the other 33 questions of the two December tree runs is.
* **Question bank** (`--question-bank FILE`, needs `--candidate-batching per_image`, at most 40 questions). The bank is asked at every leaf next to the drafter's new questions, in one call per image and judge; answers are cached, so a bank question costs one answer per image and judge for the whole run. The drafter is shown the bank's scores at the leaf (`question_bank_at_this_leaf`, with the guidance `QUESTION_BANK_GUIDANCE`) and, in contrast mode, examples that no usable bank question reads correctly, so it proposes what the bank misses. Bank and drafted questions share one chance test. A bank question tried at a leaf before is retested only on samples added since, like a carried one.
* **Every tree run now writes `cue_bank.json`**: every question it asked, scored on all its training answers and ranked (usable first). It is the next run's `--question-bank` and the cue list for the knowledge-graph side (the experiment thread reuses the module). `scripts/build_question_bank.py` builds the same from runs already paid for: on the two December tree runs it ranks 34 questions, 20 usable, 4 hits, 13 refused by the screen and 1 by the shortcut check. Several usable ones are subject matter (a smiling face, an animal); the shape and source check cannot see that, so prune the bank by hand before using it.
* **The chance test could not pass with many candidates.** With 200 permutations the smallest p-value is 1/201, above the Bonferroni level `0.05 / n` from 11 candidates on, so no question could ever pass, and from 6 on a single matching shuffle failed it. `growth.permutations_for` now raises the count until the floor is at most half the level (319 at 8 candidates, 1,199 at 30); up to 5 candidates nothing changes. Both the tree and boosted arms use it.
* The file-cue word list skipped two v0.1 seed questions by mistake ("beyond what ... compression ... explain"); a file term inside an exclusion no longer counts.

Not built: the shortcut check and bank in the boosted arm; a check for subject-matter proxies; reading a bank's cached answers from earlier runs (each run asks again).

## 13. Many trees, merged (built 2026-12-20; Attila 16:43 UTC idea, 18:03 UTC "Run it, test it, document")

Attila: "maybe we should grow multiple trees and combine them at the end like gradient boosting (num estimators). In this case, have a high reasoning AI merge 5 or 10 trees at the end of the run into an optimized version. This will be very useful for proving convergence of the algorithm in any publication. In theory we should settle of the same set of rules and decision paths, regardless of the inputs and ordering - for a general area like gen-ai-image, adult content, self harm, racy, even MNIST". He also named tree depth, maximum leaves and split purity as what matters.

**Plan.**

1. **Grow N trees** (5, then 10) with the same settings and different seeds: each seed changes the order of training batches, the drafter's examples and, optionally, a bootstrap sample of the training images. One shared answer store and question bank serve all N, so a question asked by two trees is paid once per image and judge (needs a small change: seed the store from earlier runs' `answers.jsonl`).
2. **Merge, two ways, both gated.** (a) Free and deterministic: fit one tree greedily (Gini, the same depth, leaf and purity limits) over the union of the N trees' questions on the full training set, from cached answers only. (b) One high-reasoning drafter call gets the N trees with every node's purity and sample counts, the ranked cue bank and the depth and leaf budget, and writes one merged tree. Each merged tree and the best single tree go through the hard gate on validation; the benchmark is read once at the end.
3. **Measure convergence** (the paper's claim). Two questions count as the same rule when their answers agree on at least 90% of training images and judges (behavioural equivalence from the shared answers, no wording match needed). Report: the share of rules that recur across the N trees; decision agreement between trees per image; path agreement up to equivalent questions; and, the key test, whether two merged trees built from disjoint seed sets agree more with each other than single trees do, as N grows from 1 to 5 to 10.

**Cost** (from `--estimate`, worst case; the measured gate200 tree run cost $2.80 against a $6.9 worst case). One tree with the fixes: MNIST about $4.6 assumed worst case, Generative_AI about $6.9. With the shared store, each extra tree mostly pays its drafter calls and its new questions: roughly $2 to $3 per extra tree, so 5 trees about $10 to $15 and 10 trees about $20 to $30 per area, plus under $1 for one high-reasoning merge call. Start with 5 trees on MNIST (the cheapest, one image shape, known stroke cues), then Generative_AI. Adult content, self harm and racy need golden sets first.

**Needs Attila's go-ahead** before any run: it is over the $10 a day standing budget for 5 trees on Generative_AI.

### 13.1 As built (`pipeline/tree/forest.py`, `scripts/run_tree_forest.py`)

- **Growing.** `run_tree_forest.py --trees N` calls the tree runner once per tree, into `data/tree-forests/<forest-id>/trees/<forest-id>-tN`, with seed `--seed-base + i` for tree i (102 to 106 with the default base 101). The seed changes the training batch order (`sample_train_batch`), the drafter's examples and the chance test's permutations. No bootstrap sample yet. Each tree has its own cap (`--per-tree-max-cost-usd`, default the total cap divided by N) and the forest has one total cap (`--max-cost-usd`, required for a live run). A tree that stops on its cap is still used (the tree runner exits 3 then; the forest goes by the saved status). `--reserve-usd` (default $2.50) is kept out of every tree's reach for the readout and the merge call, and absorbs the one drafter exchange a tree can overrun its own cap by. A tree already on disk is kept, so a stopped forest goes on with the same command; a tree killed mid-growth (status still `running`) is merged from its last accepted version (`interrupted_trees`). Readout and merge spend is kept in `forest.spend.json`, booked per block of 40 readout calls and per merge call, so the cap holds across calls and after an abnormal stop. `--readout-only` skips growing. `--analyse-only` is free: no call at all, it re-scores a finished forest from its stored answers, reuses the stored model merge (`reused: true`), keeps the first record as `forest.original.json` and adds `reanalysed_at`. A record still saying `growing` is refused unless `--run-ended` is added, which asserts (unchecked) that the run's process is gone; the record then says `ended_early` and its total is added up again from the trees and `forest.spend.json`. A call without `--live --allow-spend` on a forest grown live is refused, so simulated answers cannot mix into it. Scores and convergence count only images every judge has answered on every question (`coverage` per set): a readout cut short by the cap leaves benchmark images unread, and those are left out rather than sent down default branches. The model merge's replies are kept in `merge.llm.replies.json`, and no new attempt starts once the attempts so far have used its budget. `trees_without_splits` lists trees that never grew.
- **One shared readout.** The trees do not share a store while they grow (each pays its own answers). Afterwards one store, seeded with every tree's `answers.jsonl`, asks only the missing (question, image, judge) triples for the union of all trees' questions on training, validation and benchmark images, 10 questions per call.
- **Same rule, found by answers.** Two questions are one rule when their answers agree on at least 90% of the training (image, judge) pairs they share (at least 20 pairs), or one rule inverted when they agree on at most 10%. No wording match is used.
- **Convergence** (`forest.json`, `convergence`): rules and how many trees use each, the share of rules used by two or more trees, rules in every tree, root rules and the share of tree pairs with the same root rule, mean rule Jaccard over tree pairs, mean decision agreement on the benchmark, and mean path agreement (the same sequence of rules and answers to the leaf, up to equivalence and inversion).
- **Merges, each gated against the best single tree** (chosen by validation accuracy) with the same hard rule as growth (`recall_fpr_rule`, one rate may get worse by at most 0.03, never both worse): (a) `merge.fit.json`, a greedy Gini fit over the union of questions on the training images from cached answers, same depth, leaf and chance-test limits as the trees; (b) split halves, two such fits from disjoint sets of trees (1, 3, 5 against 2, 4), whose agreement is the convergence test; (c) `merge.llm.json`, one high-reasoning call (`--merge-model`, default Astra with `--merge-effort high`) that sees every tree, every question's training purity and rule group, and the trees' validation scores, and may only use existing question ids, so every node of its tree is already measured. Its reply is checked (known ids and labels, depth and leaf limits) and re-asked if it fails (at most three attempts, each paid).
- **Digits.** MNIST trees get their own drafter feedback text (strokes, loops, rates averaged over the classes) in place of the Generative_AI one, and the gate rule they are shown drops the trust-and-safety sentence (PR 7 `56d8777`). Two caveats from the RUSH machine's MNIST preflight: with two judges on ten classes every disagreement is a tie and counts as not decided, so system accuracy sits below each judge's (`accuracy_by_judge` is recorded too; the comparison is fair because every tree and merge is scored the same way); and one wrong digit moves macro FPR by about 0.001, so the 0.03 FPR tolerance never binds there. On MNIST a merge passes the gate in practice by gaining recall and passing the flip check (more validation digits wrong to right than right to wrong, sign test at 0.10).
- **First run (approved 20:23 UTC, MNIST).** 5 trees on `MNIST_Digits.seed42.fit100.gate100.val200`, Luna low and Gemini 3.1 Flash-Lite, Astra drafter, all drafter fixes on, $15 in total. Planned at k-max 5 and $2.50 per tree; changed before it started to k-max 10, $1.80 per tree, `--reserve-usd 3.5`, `--screen-min-yes 6` and `--max-cost-usd 14` (the RUSH machine's watchdog stays at $15 for the overruns), because a tree grows at most one split per cycle and five splits cannot separate ten digits (Attila 20:34 UTC wants a real MNIST tree in the Prompt lab). The training pool (100 images) is used up after cycle 5; later cycles split on the images already seen. `--estimate` at k-max 10: $7.81 per tree worst case assumed, readout $2.93 for up to 50 questions, merge $1, so the per-tree caps bind and the forest should spend close to $14. The RUSH machine's preflight caught, before any spend, that a tree stopping on its cap ended the forest (fixed in the commit after `6caaf57`). Its code review led to more changes before the run: the readout asks training, then validation, then benchmark images, so a readout cut short by the cap loses benchmark answers first (a router call costs about $0.0015, so 20 to 30 questions need $2.4 to $3.6, hence the $3.50 reserve); failed readout answers are asked again on a rerun; a torn last line in an answer file is skipped; on ten classes a candidate's separation is the largest one-digit-against-the-rest separation (`separation_class` names the digit), so the hit rate means something there; the image-file word filter is off for digits (all one size, and "wider than tall" is a stroke question); and `--screen-min-yes 6` (three images times two judges, the same as `--min-leaf 3`) lets a question that isolates one digit through at the first cycles. Results go in 13.2 when it has run.
- **The flip check starts after the stump** (`--flip-check-at-stump` restores the old behaviour). The first MNIST forest, `fexp-mnist5-20261220T212354`, was stopped during tree 3 because tree 2 ended a one-leaf stump after 10 cycles ($1.14): the starting stump labels every image "0", so the ten validation zeros are right by default, and any first split whose leaves take other labels counts them as ten bad flips. Its five root candidates had good/bad flips of 6/10, 10/10, 14/10, 9/10 and 10/6, and the sign test at 0.10 needs about 18 good against 10 bad. Tree 1 grew only because its first kept split happened to keep the zeros on one side ("centre empty, single oval outline": yes 0, no 8; 7 good, 0 bad), so convergence would have been forced by the gate, not found in the data. A stump has no rule to protect, so the first split from it is judged without the flip check, by the recall/FPR rule, the anchor and one more condition: it must get more validation images right than the stump (wrong to right outnumbers right to wrong). The RUSH machine's replay showed why that condition is needed: a stump labels every image, so almost any split lowers FPR, and without it 7 of the 8 stored root candidates would have passed, two of them with fewer images right than the stump; with it 4 of 8 pass (good/bad 7/0, 14/10, 10/6, 12/10). A recall rise is not used, because a binary stump labelled with the positive class already has recall 1. Every later split gets the flip check. The gate record says `flip_check: off: the incumbent is a one-leaf stump; more images right than the stump instead` and carries `rule.stump_first_split`.
- **forest.json for readers** (the site's Prompt lab): `schema` `rush.tree_forest.v1`; top level `area`, `classes`, `positive_class`, `models`, `drafter_model`, `merge_model`, `split_plan` (file name only), `k_max`, `max_depth`, `max_leaves`, `per_tree_max_cost_usd`; `status` is `growing` while trees grow (rewritten after each tree), then `completed`, `readout_incomplete` or `too few trees to merge`. `tree_args` holds the raw command line and is not for serving.



### 13.1a Speed (2026-12-21)

Attila (00:46 UTC): runs are far too slow. The Mac mini timed the running forest: 4 judge calls in flight shared by both judges, Luna 5.3 s a call (about 730 output tokens, mostly reasoning), Gemini 1.6 s, about 1,900 judge calls and 32 minutes per tree. Changes in `pipeline/tree/answers.py` (`ask_stream`) and `pipeline/tree/crank.py`, with identical answers and decisions (checked on a simulated run, old against new):

- Each judge has its own lane: `--concurrency` is now calls in flight per hosted judge, so Gemini never waits behind Luna (a local model still 1).
- A rolling pool: a lane sends its next call as soon as one returns; the old dispatch sent blocks of `concurrency x 8` calls, each waiting for its slowest. The cap is checked before every call is sent, so a run passes it only by the calls in flight.
- Each image's path moves on by itself: the next question on an (image, judge) path goes out when that path's answer is back, not when every image's answer at that depth is back.
- The gate's re-ask readings (2 and 3) are asked side by side, not one after the other.
- The forest readout and `scripts/call_shape_check.py` use the same rolling pool.

On a simulated 3-cycle MNIST tree with the mini's latencies scaled down 100 times, judge waiting fell from 9.4 s (old, 4 shared) to 6.5 s at 4 per judge, 2.4 s at 16 and 1.7 s at 32; scaled back, about 16 minutes of waiting becomes 4 at 16 per judge. What is left is throughput per judge (Luna's 5.3 s a call), so a higher `--concurrency` within the providers' rate limits, or several images per call (a different call shape, which would need a check like 13.2's first), are the next levers.

The Mac mini's dry run of the forest command at `5eefd1d` (simulated, `--concurrency 16`) gave trees, answers and `forest.json` identical to `a1d2f33`'s, no tree call alone, and scaled timing of 102 minutes with the old code, 73 at 4 per judge and 21 at 16 per judge; a live pool at 16 held 15.6 calls in flight, 891 Luna calls a minute, 0 errors. Luna's limits (30,000 requests and 180M tokens a minute) make 16 under 1%; Gemini's paid tiers cap spend per 10 minutes ($10 on Tier 1) and 16 in flight is about $6 per 10 minutes. Luna with reasoning off is not a tree judge: on the 13 forest questions x 40 training images in shared calls it was 3.6 times faster (1.47 s against 5.30 s a call) but said yes on 0.089 of answers against 0.342, median |separation| 0.47 against 0.69, 7 of 13 questions near all no, only 4 of 13 passing `--screen-min-yes 6`, agreement with Gemini (kappa) 0.34 against 0.46. On whole-image GenAI labels it matched Luna low (155 against 153 of 200). The tree keeps Luna low.

After the mini's review of the pool (no blocker; all writes on the main thread; identical trees, answers and call order against the old code with shuffled returns; cap passed by $0.006 to $0.017 in tests):

- Rate limits and outages (`ProviderGuard` in `pipeline/tree/answers.py`). A judge whose last 5 calls sent since the last pause all failed on a rate limit or a provider outage (5xx, overloaded, timeout, lost connection; not a model's unreadable reply) (each already retried by its provider for about 30 s) pauses every new call for 30, then 60, then 120 s; calls in flight when a pause began do not count after it, and 200 answered calls in a row give the pauses back. A call that failed on a rate limit is asked again at the end of its judge's queue, up to 5 times, and its answer replaces the stored unknown (readers take the last row per key); answers still unknown after that are counted in `rate_limited_unknown_answers`. Past the third pause the tree stops with status `stopped_rate_limited`, or `stopped_provider_unavailable` when the last failures were outages. The boosted arm ends with the same statuses. Before this a burst of 300 failed Gemini calls left 2,348 unknown answers and a tree that ended "completed" with 2 splits instead of 5; an outage that ends inside the first pause now leaves the tree exactly as without it.
- Billing. A billing, credit or permission refusal (OpenAI `insufficient_quota`, which comes as a 429; Gemini billing disabled or `PERMISSION_DENIED`; an invalid key; a low credit balance) stops at once with status `stopped_billing`, no pause, also when the drafter's call is refused. Attila wants these flagged at once.
- The forest after a provider stop. A tree that ends `stopped_rate_limited`, `stopped_billing` or `stopped_router_errors` stops the forest: no further tree, no readout, no merge, status set to the tree's, `stopped_by` naming the tree and its error, exit 4. Run the same command again once the cause is fixed: finished trees are kept, and the stopped tree is set aside (`trees/<id>.stopped-<time>`, its spend kept in the ledger as `stopped_trees_usd`) and grown again, so a tree cut short never enters the convergence numbers. Rate-limited and billing calls do not count toward the dead-router check, so an outage from a tree's first call ends `stopped_rate_limited` after the pauses, not `stopped_router_errors`.
- The readout has the same guard and ends with the same statuses. Within one run it asks a failed call again (after a rate limit or outage up to 5 times, another error once); calls still failing are counted in `failed_calls_left` and the status is then `readout_incomplete`. After a provider stop or with failed calls left there is no model merge and the exit code is 4; the same command run again asks only what is missing. A readout cut short by the cap exits 3.
- A rerun of a finished forest with the same trees and no new answer reuses the stored model merge instead of paying for it again (`merges.llm.reused`).
- The document readout of a single tree run (`--document-final`) keeps at most 4 calls per provider, as `run_bulk_labeling.py` advises, whatever `--concurrency` says. Ctrl-C during a pause still waits for the calls in flight (they may be billed).
- In step. The forest readout and the shape check keep the judges' lanes in step (`max_lead`), so a cap that binds leaves both judges with the same images read (the old pool read 213 of 400 images by both, the new one without this 111).
- `--concurrency` defaults to 16 per hosted judge (32 calls in flight with two judges). The Mac mini's live pool at 16 held 15.6 in flight with 0 errors; watch the first Gemini runs for rate limits.
- Call size follows the screen: a shared call holds the cycle's screened candidates, 4 to 9 questions (a 4-candidate screen gives gate calls of 3 or 4), not a fixed 8.
- A stored answer's `probability` is often the judge's confidence in the answer it gave, not P(yes).

### 13.1b Several images per call for the tree's judges (design only, not built)

The tree's judges see one image per call; the graph arm sends Luna 10 images a call. After 13.1a the remaining limit is calls per judge, so fewer, larger calls are the next lever, along with Luna with reasoning off (`openai/gpt-6-luna-none`, Attila 01:16 UTC 2026-12-21, being compared with Luna low on the mini).

- Where it fits. Images can share a call only when they get the same questions: the screen (every training image at the leaf gets the same candidates), the gate's first reading (every validation image at the leaf gets the candidate and its companions), the re-asks, and routing of images that sit at the same node. Path routing would group the images waiting at each node and send the group's next call together, so an image's path no longer moves on alone (13.1a) but waits for its group.
- Size. A call of N images and Q questions holds N x Q answers; Luna's 2,000-token reply has been shown to carry 8 or 9 questions with reasoning, so N x Q must be checked against it (reasoning off makes far more room).
- Shape. Images per call is another call shape. On 200 mixed GenAI images the graph arm's grid found Gemini best at 1 a call (168, 154, 140, 125 right at 1, 10, 25, 50) and Luna best at 10 (118, 153, 155, 144). So the setting would be per judge (`--images-per-call`, default 1), and before any run `scripts/call_shape_check.py` would gain an images-per-call axis: the same questions on the same images at 1, 5 and 10 a call per judge (about $0.5), read like 13.2's check (yes rate, same answer both ways, separation, judge agreement).
- Records. Every answer row already carries `n_questions_in_call`; it would also carry `n_images_in_call`, and the gate record the setting, so runs with different settings are never compared as if alike.

### 13.2 Results

**First attempt, `fexp-mnist5-20261220T212354` (stopped, $2.87).** Started 21:23:54 UTC at `2c95850`, stopped 22:16:54 UTC during tree 3 because of the stump flaw above. 4,755 router responses, 0 errors. Not merged and not read out; kept as evidence.

| tree (seed) | outcome | splits kept | spend | drafter hit rate | median abs separation | judge agreement |
| --- | --- | --- | --- | --- | --- | --- |
| t1 (102) | completed, 10 cycles | 3 (4 leaves, depth 3) | $1.48 | 25 of 74 (0.34) | 0.61 | 0.73 |
| t2 (103) | completed, stump | 0 | $1.14 | 20 of 44 (0.45) | 0.56 | 0.81 |
| t3 (104) | stopped in cycle 2 | 0 | $0.25 | | | |

- Tree 1's tree: "Is the centre empty with a single oval outline?" yes: 0; else "a single straight stroke from the top third to the bottom third?" yes: 1; else "at least one closed loop?" yes: 8, no: 3. Validation accuracy 0.10 to 0.41, macro F1 0.18 to 0.58. Its first root candidate ("horizontal bar on top, stroke down from its right end", 9 good against 10 bad flips, the bad ones exactly the zeros) was refused by the flip check.
- Tree 2 drafted good questions (max separation 0.97, judges agreeing on 0.81 of images), but every root candidate was refused by the flip check (good/bad 6/10, 10/10, 14/10, 9/10, 10/6).
- On digits the drafter does far better than on generated images: a hit rate of 0.34 to 0.45 and a median separation near 0.6, against 3 hits of 18 and 0.16 on the 20 December Generative_AI tree run. The bottleneck there was the gate's flip check at the stump, not the drafter.
- The 100 training images are used up after cycle 5. From then on a leaf already tried gets no new images, so it is not eligible again: tree 2 (still a stump) had "no leaf is eligible to split" in cycles 6 to 10, and in tree 1 no candidate passed the split guards on the small leaves in cycles 8 and 9, then no leaf was eligible in cycle 10. Those cycles cost little; with the stump fix the root splits early, so later cycles have fresh leaves. A bigger training pool would give more room.

- **Call shape changes Luna's answers (found in the stopped run's records, not yet tested directly).** Candidates are screened with 8 or 9 questions in one call; the gate and routing ask one question per call. On the 8 root candidates Luna said yes on 74 of 380 training answers (19%) in shared calls but 371 of 800 (46%) at the gate; matched by true digit, its gate behaviour predicts 145 yes on those training images, not 74. Gemini: 72 of 380 (19%) against 163 of 800 (20%), 74 predicted. At the gate the two judges then split one way (Luna yes, Gemini no on 27 to 57 of 100 images, the other way on 0 to 2), so 26 to 59 of 100 validation images got no label at six of eight root gates, and Luna's answers moved on re-asks (37 changes over three readings of 152 images, Gemini 1). A question that looks clean at screening can therefore split the judges at the gate. `scripts/call_shape_check.py` asks the same questions on the same images both ways (alone, and in shared calls of 8) and reports, per judge, the yes rate, the agreement between shapes and between judges, and how well each question separates the digits in each shape; Its first run (`data/shape-checks/2026-12-20T230513Z` on the RUSH machine; 13 gated questions of the stopped forest, 40 training images, 1,200 calls, $0.41, 0 errors) confirmed it on the same images: Luna yes 0.454 alone against 0.342 shared, the same answer both ways on only 0.70 of pairs (108 yes-alone/no-shared against 50 the other way); Gemini 0.258 and 0.246, the same answer on 0.92. Separation does not favour asking alone: Luna's median |separation| is 0.69 both ways, Gemini's 0.76 alone and 0.82 shared, and the judges agree more in shared calls (0.77 against 0.71). The extra yes answers alone are concentrated in a few questions (top bar 30 of 40 alone against 14 shared; upper arch 28 against 11; two right bulges 31 against 12). The calls were 8 and 5 questions with different questions, so call size is not isolated. Decision: ask in shared calls at every step. With `--gate-shape shared` (needs `--candidate-batching per_image` and the default path scope) a split's question node keeps the questions it was screened with (`provenance.asked_with`), and every later call that asks that question carries them, minus any the image and judge already answered: the gate's first reading, its re-asks (fresh answer stores, so every question on the path is asked again, each with its own companions), new training images routed down the tree, and the tree runner's own readout. The forest readout asks 8 questions a call. The first version gave the companions only to the first call per image and judge, so in a re-ask the root carried them and every question below it, the candidate included, went alone; the Mac mini's free dry run found this (two of three readings of the question under test in the alone shape), and new training images were routed one question per call. The estimate counts every tree call as a shared call (about $0.5 more per tree worst case); only a seed tree's hand-written questions, which were never screened, still go alone.
- **The forest's readout keeps one call shape.** By default (`--readout-seed training`) it reuses the trees' own answers only on training images; every validation and benchmark answer for every tree and merge comes from the readout's own calls, 8 questions a call (`--readout-chunk`, the screen's size, whose replies fit Luna's 2,000-token ceiling). So merges and single trees are gated and scored on like-for-like answers. `--readout-seed all` reuses everything (cheapest, mixed shapes). The questions an image still needs are split into equal calls of at most 8 (17 go as 6, 6, 5, not 8, 8, 1), so no question is read alone on every image. With the default, a training image asks only what the trees left unanswered, which can be a call of 1 or 2 (the Mac mini's dry run: 56 answers alone, 24 in pairs); `--readout-seed none` reads every image afresh in the same balanced calls, about $0.6 more on 300 images, and is what the 20 December rerun uses. Shared calls cost more than single ones (from the stopped forest's records: Gemini $0.00097 against $0.00042 a call, Luna $0.00045 against $0.00016), about $0.22 a cycle per MNIST tree, so the rerun grows 8 cycles per tree at $1.90 a tree. Question order was open here: the gate, its re-asks and routing put the tree's question first, while the screen used the drafter's order (in dry runs the chosen question was at place 2 to 8 of its screen call at 15 of 19 gates; in the first forest's 8-question screens Luna's yes rate fell about 0.033 per place, p about 0.002, Gemini 0.007, p about 0.31, confounded with the drafter's listing order). The second attempt measured it, and `asked_with` now keeps the screen call's whole order (see the second attempt below).
- **The first split is a bare majority, and the else-leaf's label matters.** More gate images right than the stump by one passes (11 against 10). Which root passes depends partly on the default label of the side the drafter did not name: tree 2's cycle 5 question passes at 10 good against 6 bad with every good flip from the default label, while two questions that found 8 of 10 of one digit fail at 9/10 and 10/10. A plain tree starts the same way; a later version could compare first splits with a no-label baseline.

**Second attempt, `fexp-mnist5-20261220T234013` (completed, $9.85 of the $14 cap).** With the stump fix (`e5837c8`, `c4e853e`) and Attila's yes on the rerun card (22:58 UTC), after the call-shape check, at `a1d2f33`: `--k-max 8 --per-tree-max-cost-usd 1.9 --max-cost-usd 13 --reserve-usd 3.5 --gate-shape shared --readout-seed none`, Luna low and Gemini 3.1 Flash-Lite, Astra drafter. Started 23:40:14 UTC, ran 3 h 32 min (before the speed work in 13.1a), 11,688 router calls, 0 errors. Trees reuse seeds 102 to 106, so their training batches match the first attempt's. The free `--analyse-only` pass ran at `eba68e1` (no new calls; it reused the stored model merge). Accuracy is over (image, judge) pairs: 100 training, 100 validation and 200 benchmark images, ten digits, so chance is about 0.10.

| tree or merge | splits / leaves | spend | training | validation | benchmark |
| --- | --- | --- | --- | --- | --- |
| t1 | 2 splits | $1.82 | 0.26 | 0.265 | 0.27 |
| t2 | 1 split | $1.65 | 0.165 | 0.15 | 0.1825 |
| t3 | 2 splits | $1.89 | 0.235 | 0.23 | 0.23 |
| t4 (best single by validation) | 4 splits, stopped on its cap | $1.92 | 0.43 | 0.415 | 0.4325 |
| t5 | 3 splits | $1.59 | 0.375 | 0.35 | 0.36 |
| fitted merge | 6 leaves | (free) | 0.56 | 0.52 | 0.555 |
| model merge (Astra, high effort) | 11 leaves, 10 questions, all ten digits | $0.09 | 0.695 | 0.635 | 0.7175 |

- Spend: trees $8.87, readout $0.88 (1,600 calls: 12 questions as two calls of 6, on 400 images, for both judges, nothing seeded), model merge $0.09; $9.85 in all.
- Both merges pass the gate against the best single tree (t4) on validation: fitted merge recall 0.40 to 0.49, FPR 0.048 to 0.022, flips 11 good against 2 bad (p 0.011); model merge recall 0.40 to 0.50, FPR 0.048 to 0.011, flips 24 good against 14 bad (p 0.072). On the benchmark the model merge reaches 0.7175 (Gemini 0.765, Luna 0.67), recall 0.56 at FPR 0.008, against t4's 0.4325 (recall 0.39, FPR 0.044). The display pick (passing merge with the higher validation accuracy) is the model merge; the benchmark was not used to pick it.
- Convergence is low. 12 questions fall into 9 rules (questions grouped by answers, agreement 0.9 or more on 20 or more shared images). One rule is in three trees: "a single closed oval or ring with nothing projecting from it" (R4, the root of t4 and a split in two others), and one in two: "the stroke encloses at least one region of background" (R1, the root of t1 and t3). Seven rules occur in one tree only, none in every tree. Recurring-question share 0.42, mean rule Jaccard 0.095, mean decision agreement 0.16, path agreement 0, same root rule in 1 of 10 tree pairs. Split halves (t1, t3, t5 against t2, t4): decision agreement 0.445, rule Jaccard 0.14. With 1 to 4 splits a tree and ten classes, each tree has learned a different corner of the digits, so the merge is where the rules come together (the model merge used the oval and enclosure rules shared across trees and t4's bottom-stem root), not the single trees. Five trees of four splits are too few to judge convergence; deeper trees (13.1a makes them cheaper in time) are the next test.
- Question place in shared calls, measured free from this forest's records by the experiment thread (26 gated questions with data on both sides; 20 were at screen place 2 to 8 and went first at the gate, 6 were first both times as a control; re-asks left out): Luna said yes 0.199 at its screen place against 0.264 first (13 questions up, 6 down, 1 equal), the control moved -0.068 the other way, so moved minus control +0.11 (permutation p 0.012); Gemini 0.241 against 0.259, moved minus control +0.02 (p 0.62). The two sides use different images (training against mostly validation), which alone moves the control by 4 to 7 points, so +0.04 is the cautious reading for Luna. It fits the shape check (Luna is shape-sensitive, Gemini is not): the screen picked on Luna answers that the gate did not reproduce. **Fixed without a test** (the cheaper of the two options): a kept question now records its place in the screen call (`provenance.asked_place`, beside `asked_with` in the screen call's own order), and every later call (gate, re-asks, new training images, the tree runner's readout) asks it at that place among the same companions, minus those already answered (which keeps the others' order). Nodes saved before this keep the old shape (question first). The forest readout is unchanged: one balanced call shape for every tree and merge.

## 14. Iterations, full cycles and chained cycles (Attila, 22:47 UTC)

Attila: "when I look at the gradient descent I want to see on the right a summary of the key rule that was learned for the improvement. What led to the improvement in recall and fpr. The primary driver. Another reason to only grow the policy as one or two rules at a time - per iteration of the 10 or 20 in the full cycle. btw we can have multiple cycles." The graph arm's side is in PR 7's README ("Iterations, cycles and the size of each step"). The tree side:

- **Iteration = one crank turn** (record `cycles[k]`). The tree arm already grows at most one rule per iteration: one split, one question, gated on its own. A boosted round adds one depth 1 or 2 question tree (one to three questions), gated as one step. So each recall/FPR step has one primary driver, recorded in the iteration's gate record: `learned` (the question, the leaf it splits, the labels on each side, accepted or not), `recall_before`/`recall_after`, `fpr_before`/`fpr_after`, `flips` and the rule's reason. That is what the Prompt lab can show next to the 2D plot (the UI thread owns the view).
- **Full cycle = one run** of `--k-max` iterations, 10 or 20.
- **Multiple cycles = chained runs**: the next run starts from the previous run's tree with `--init-tree <run>/tree.final.json` (for a forest, from each tree's own final tree, or from the merged tree for a single next run). Each run is gated and recorded on its own.
- **Gaps for trees, not built:**
  1. *Training pool.* With the fit100 plans and `--batch-n 20`, all 100 training images are seen by iteration 5. After that a leaf already tried gets no new images and is not eligible again, so iterations 6 to 20 mostly do nothing (13.2). A 20-iteration cycle needs a bigger training pool (a new split plan from the 19,077-image source tree for Generative_AI, or more MNIST images), or `--batch-n 5` to 10.
  2. *The start check does not carry across cycles.* The anchor ("never both rates worse than the run's start") uses the run's own starting tree, so small allowed regressions could add up over chained runs. Fix: an `--anchor-tree` option holding the first cycle's start (not built).
  3. *Tried questions do not carry across cycles.* The drafter's `tried_questions` and the cue bank start empty in each run; pass the previous run's `cue_bank.json` with `--question-bank` meanwhile.
  4. The stump rule (13.1) applies only to a run that starts from a one-leaf stump, which is right: a chained run starts from real rules.

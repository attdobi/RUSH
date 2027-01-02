# RUSH prompt optimization (APO): architecture

> **Historical: this describes round one, as of 21 December 2026.** Read the [technical reference](TECHNICAL-REFERENCE.md) for the current system. The reasoning behind the gate, the drafter's packet and the tree arms below still holds. These parts have changed:
>
> | Below | Now |
> | --- | --- |
> | Graph runs start at `v0.1` | Every live run starts at `v0.0`, one question and no rules. The worker refuses any other start. `v0.1` was an AI draft. |
> | A new run can start from the last kept policy | Not allowed for live runs, so runs are not chained |
> | Two judges: Luna and Gemini 3.1 Flash-Lite | Three judges: Luna, Gemini 3.5 Flash-Lite and Haiku 5.5, by majority |
> | Gemini reads one image per call | All three judges read up to ten |
> | The benchmark is read after each run | Live runs cannot read the benchmark |
> | PR 10 and PR 16 code is unmerged | The growth, boosting, forest and Decisions code is on `main`. The PRs stay open for the rest. |

How RUSH learns a labeling policy from labeled images, as of 21 December 2026. It is written for an agent who will change the loop, Claude or Codex. For where the code is and how to run it, see [HANDOFF.md](../HANDOFF.md); for what the runs measured, [FINDINGS-round-one.md](FINDINGS-round-one.md). The math of one graph step is in [DESIGN-minibatch-gradient-descent.md](DESIGN-minibatch-gradient-descent.md); growth by purity and the boosted and forest arms are in `docs/DESIGN-impurity-guided-growth.md` on PR 10's branch.

PR 7 merged into `main` on 21 December, so the graph arm, the tree arm and the gate below are on `main`. Code marked PR 10 is on PR 10's branch (`claude/project-thread-e3gvoa`) and the plain-question control on PR 16's (`claude/project-thread-8i5h30`); neither is merged yet.

## In one paragraph

RUSH optimizes text, not weights. A **policy** (a knowledge graph of Markdown nodes, or a decision tree of yes/no questions) tells a **panel** of cheap judge models how to label an image. Each cycle the panel labels a seeded **training** batch; its errors against the human (SME) labels are the gradient signal. A **drafter** model reads the errors, with the images, and proposes one small change to the policy: a node edit or a new tree question. The change is screened on the training batch, then read on a fixed **validation** (gate) set, and a deterministic **gate** keeps it only if recall and false positive rate move the right way beyond chance. Accepted changes become new policy versions. After all cycles, the frozen policy is read once on a locked **benchmark (test)** set. Every call, answer, decision and dollar is recorded, so any decision can be traced back to the rule and the evidence behind it.

## The loop

```mermaid
flowchart TD
    P0["Policy v0.1<br/>(graph nodes or seed tree)"] --> S
    subgraph cycle["One cycle k"]
        S["Sample a seeded training batch<br/>(split plan, mixed order)"] --> L["Panel labels it<br/>(Luna 10 per call, Gemini 1 per call)"]
        L --> E["Score errors<br/>(importance tiers, node purity, anchors)"]
        E --> D["Drafter proposes a change<br/>(packet: errors + contrast examples + images + gate rule + history)"]
        D --> SC{"Training screen<br/>fixes more than it breaks?"}
        SC -- "no" --> RD["Redraft once with the numbers"] --> SC2{"Screen again"}
        SC2 -- "no" --> SKIP["Skip the gate this cycle"]
        SC -- "yes" --> ST{"Stack size reached<br/>or last cycle?"}
        SC2 -- "yes" --> ST
        ST -- "no" --> WAIT["Wait in the working candidate"]
        ST -- "yes" --> G["Read the validation (gate) set<br/>under the candidate"]
        G --> RA["Re-read flipped images twice<br/>(majority of three readings)"]
        RA --> R{"Gate rule:<br/>recall / FPR tolerances,<br/>anchor to start, flip sign test"}
        R -- "pass" --> ACC["Accept: new policy version"]
        R -- "fail" --> REJ["Reject: incumbent stays"]
    end
    ACC --> NEXT["Next cycle"]
    REJ --> NEXT
    WAIT --> NEXT
    SKIP --> NEXT
    NEXT --> S
    NEXT -. "after k-max cycles" .-> B["Freeze the policy, read the benchmark (test) once"]
```

## Roles

| Role | Model now | What it does | What it never does |
| --- | --- | --- | --- |
| Judges (panel) | GPT-6 Luna low, Gemini 3.1 Flash-Lite | Label images under the policy (graph arm) or answer yes/no questions (tree arms), with a confidence and cited nodes | Decide whether a change is kept |
| Drafter | GPT-6.3 Astra medium | Proposes graph edits or tree questions from errors, examples and the gate's feedback | Score anything |
| Gate | Code (`exp.recall_fpr_rule`); an optional gate agent can only veto | Keeps or rejects a change from validation numbers | Read the benchmark |
| Router (tree arms) | The judges, or a Decisions API (OpenAI's, or Google's Gemini Decision 2 on PR 10) | Answers one or all questions on an item's path | Choose the label: code does, from the answers |
| SME | People | Golden labels and adjudication | |

The judges' identity is part of every record: the gate counts the baseline's judges for the whole run, and a model id includes its reasoning effort.

## Data: three sets, frozen in a split plan

| Pool | Set | Use |
| --- | --- | --- |
| Development | Training | The drafter learns from it, a seeded batch per cycle (`--batch-n`). |
| Development | Validation (the gate) | The same images every cycle; decides keep or reject; never shown to the drafter. |
| Benchmark (test) | Benchmark | Locked; read once per frozen policy at the end of the job. Never decides anything. |

Split plans live in `data/split-plans/` (`pipeline/experiment/split_plan.py`, written by `scripts/build_split_plan.py`) and pin the ids and a fingerprint, so both arms read exactly the same images. `--extend-gate-of` grows a gate from unused development images and keeps the rest of a plan. A near-duplicate check (`pipeline/experiment/near_duplicates.py`) guards the locked images. Older flags and keys keep the old names: `--validation-final` and `validation_ids` mean the benchmark; `val200` plans are a working benchmark that has been read many times, `test200` plans are the final one.

## Policy forms (the arms)

### 1. Knowledge graph (`scripts/run_experiment.py`)

- The policy is a versioned bundle of Markdown node files in `policy-graph/<area>/` (for example `GA.root`, `GA.negative.authentic_photo`), rendered into the judge prompt by `pipeline/policy_render.py`. The judge reads the whole graph and weighs every cue at once.
- One edit touches at most 3 node files by default and 5 at most (`clip_changes`): the trust region, which keeps every step reviewable.
- Variants: `--strategy impurity_focus` points the drafter at the node with the most split potential (PR 10); a routed sub-graph (`pipeline/policy_graph/subgraph.py`, `scripts/run_kg_subgraph.py`) sends each image only the nodes a router picks, to save input tokens.

### 2. Decision tree (`scripts/run_tree_experiment.py`, `pipeline/tree/`)

- Every internal node asks one yes/no question about what is visible; every leaf carries a label. A router answers the questions and code (`DecisionTree.decide`) turns the answers into the label, so the same answers always give the same decision and the path is recorded.
- Growth is CART with language questions: pick a leaf (most errors, or best-first by impurity mass with `--leaf-priority impurity`), the drafter proposes candidate questions, the routers answer them on the training items at the leaf, and the candidate with the largest impurity decrease (Gini by default) wins if it passes the guards: minimum images per child, minimum gain, different child labels, and a permutation chance test with a Bonferroni correction over the candidates. The permutations are stratified by which routers saw each image, and a carried-over question (`--carry-over 1`) is retested only on new samples. Then the split faces the same gate as a graph edit.
- Splitting keeps node ids path-shaped (`r`, `r.y`, `r.n.y`), so each accepted tree is a prefix of the next and earlier versions can be scored from the same answers for free.
- Call shape matters: Luna answers a question differently when it shares a call with 7 others than when it is asked alone (19% against 46% yes on the same MNIST candidates). `--gate-shape shared` (PR 10) makes the gate, its re-asks and routing ask each question with the companions it was screened with.
- Serving modes: router mode (one question per call along the path, or the whole tree in one call), document mode (the tree rendered to Markdown for the ordinary judges), and a Decisions API: OpenAI's (`decisions/gpt-6-luna`) or Google's Gemini Decision 2 (`decisions/gemini-decision-2`, PR 10), yes/no with probabilities and no reasons. Pick the reader by its answers to the tree's own questions: on MNIST, OpenAI's answers the shape questions worse than always saying no. `scripts/tree_cascade_report.py` prices "tree first, full prompt when unsure".

### 3. Boosted question trees (`--mode boost`, PR 10)

- XGBoost-style: each round adds one question whose leaves carry weights; Newton gain from gradient and hessian sums picks the question; hard items (by gradient) get the drafter's attention; `contrast_items` pairs wrong and right images. Binary areas only.
- Gate: the hard recall/FPR rule by default; `--boost-gate soft` (a log-loss drop with a sign test and guardrails) is an opt-in only.

### 4. Many trees, merged (`scripts/run_tree_forest.py`, PR 10)

- N seeded trees with different batch orders under one cap, one shared readout, rules matched by their answers, convergence measures (decision and path agreement), and three merges (deterministic fit, split-half, and a high-reasoning model) each gated against the best single tree on validation. The question it answers: do independent runs settle on the same rules and paths regardless of inputs and order? First run (five MNIST trees, finished 21 December): merging works, convergence is not shown yet; see the findings.

### 5. Control: one plain question (PR 16)

- Every arm is compared with the same reader asked one direct question per image, with no policy (`scripts/run_zero_shot_baseline.py`, `docs/zero-shot-baseline.md`). On 21 December this control beat every tree and tied the graph, so it is the bar a policy has to clear.

## The drafter packet and the proposal funnel

The drafter is where most candidates die, so the packet is built with care (graph arm; tree arms have the same ideas behind flags):

1. **Anchors:** up to 10 training images the panel got wrong, ranked by the importance score (`importance_scores`: misaligned and unanimous first), and 5 it got right, chosen as contrast (`--aligned-mode contrast`: images of the other class that cite the same nodes).
2. **Images:** the drafter sees the pixels by default (`--drafter-context text_and_images`).
3. **Feedback** (`--drafter-feedback on`): the gate rule in words, the current validation recall and FPR, this run's earlier edits with their outcomes, the error mix by class, and area-specific guidance (`drafter_feedback_guidance(area)`; MNIST gets stroke and shape advice, GenAI is warned off file-format cues).
4. **Screen** (`--draft-screen on`, `--draft-attempts 2`): the panel reads the training batch under the draft; a draft must fix more than it breaks, within the rate tolerances, or it goes back once with the numbers.
5. **Stack** (`--stack-size K`): screened drafts wait in a working candidate and the gate judges K of them together, so small gains can add up before the sign test.
6. **Funnel:** every run summary has `drafter_funnel`: no edit, failed screen, stacked, moved nothing, broke a rate limit, chance, kept.

On the tree side (PR 10): candidate quality (separation, yes count, judge agreement), a screen (`--screen-min-yes 10 --screen-min-agreement 0.7`), more candidates per call (`--candidates 8`), per-image batching of candidates, a **cue bank** (`pipeline/experiment/cue_bank.py`, arm-agnostic: score many cues on training answers before any becomes a rule) and a **shortcut check** (a candidate whose separation vanishes among images of the same shape and source is refused, so "is the image square?" fails on evidence, not on a word list).

## The gate

For a binary area the positive class is the violating one (gen_ai); for MNIST the rates are macro averages over the digits. Counted over every validation item, with an undecided item counted as not flagged:

```
before, after = rates of incumbent and candidate on the gate set (recall R, false positive rate F)
tol_R = max(0.03, 1 / positives)      # --gate-recall-tol, never under one image (--gate-min-items 1)
tol_F = max(0.03, 1 / negatives)      # --gate-fpr-tol
step_ok   = (R_after > R_before and F_after <= F_before + tol_F)
         or (F_after < F_before and R_after >= R_before - tol_R)
anchor_ok = same test against the run's starting policy,
            and not (worse than the start on both R and F)
flip_ok   = one-sided sign test on good flips (wrong->right) vs bad flips (right->wrong), p <= 0.10
            # computed after flipped items are re-read twice under both versions (--gate-reask 2)
accept    = step_ok and anchor_ok and flip_ok
```

F1 is still recorded for the existing one-dimensional plots, but it no longer decides (`--gate-objective macro_f1` restores the old rule for comparison). Every cycle records `gate.objective`, `gate.rule` (pass, reason, slacks, the anchor check, flips and p), `gate.flips` (ids each way), `gate_reask`, the rates before and after, and `learned` (the node or question tried and whether it was kept). The site's 2D recall against FPR plot reads these fields.

Why so strict: in trust and safety work a rising FPR is the costly error, and on 100 to 200 gate images a gain of two or three images is often reading noise. The cost is that small, real gains are refused; stacking and bigger gate sets are the answer, not a softer rule.

## Iterations, cycles and the rule behind each step

The project owner's working model (20 December 2026): the policy grows **one or two rules per iteration**, a full **cycle** is 10 to 20 iterations, and there can be **several cycles** in a row. Every step on the recall and FPR path should be explained by the key rule that drove it. The same cadence, with what each accepted step should record (the rule's text and mechanism, its recall and FPR change, the images it flipped), is in "How the policy grows" in `docs/DESIGN-priors-and-fundamental-rules.md` (PR 12).

Names, because the code uses "cycle" differently:

| In conversation and in this doc | In the code and run records |
| --- | --- |
| Iteration: one step that proposes one or two rules and gates them | A cycle, `k` in `experiment.json`, one turn of the crank |
| Cycle: 10 to 20 iterations | A run, `--k-max` iterations (2 to 6 so far) |
| Several cycles | Several runs. The round-one plan chained them, each starting from the last accepted policy. Live runs no longer allow that. |

How to run it today:

- **One or two rules per iteration.** Graph arm: `--max-changes 2` (each node file is one rule; the default is 3, the hard cap 5) and `--stack-size 1` or `2`. Tree arm: `--splits-per-cycle 1` (the default). A small step keeps the cause of a gain readable; it is also all the gate can confirm on 100 to 200 validation images.
- **10 to 20 iterations:** `--k-max 10` to `20`. The anchor check holds the whole run to the 0.03 tolerances against its start, so small allowed regressions cannot add up within a cycle.
- **Several cycles (round-one plan, now refused for live runs):** start the next run from the last accepted version, `--policy-version v<run>.<k>` in the graph arm (the default is the fixed baseline `v0.1`) or `--init-tree <run>/tree.final.json` in the tree arm. Not built: carrying the first cycle's starting point forward as the anchor, so the tolerances also hold across a chain of cycles; carrying the tried questions and the cue bank into the next cycle (meanwhile pass the previous run's `cue_bank.json` with `--question-bank`); and a validation set that is refreshed between cycles, since every cycle reads the same one and slowly fits it.
- **Training pool:** with 100 training images and `--batch-n 20`, every training image has been seen by iteration 5, and in the tree arm a leaf already tried gets no new images after that. A 10 to 20 iteration cycle needs a bigger training pool or `--batch-n` of 5 to 10. Section 14 of `docs/DESIGN-impurity-guided-growth.md` (PR 10) has the tree side of this.

The rule behind each step:

- Every iteration records `learned` (the node or question it tried and whether it was kept), the gate's rates before and after, and `gate.flips` (which validation images went wrong to right and right to wrong). With one or two rules per step, the step's gain belongs to those rules, and the flipped images show what the rule fixed.
- The site's 2D view (PR 9) shows a side panel per step: what led to it, what changed and why it was kept. The owner wants that panel to name the primary driver of each recall or FPR gain in one line.
- Not built: attribution inside a stack of several rules. A cheap way is to re-read only the flipped validation images with each rule left out in turn.
- A reference view the owner pointed to: changes plotted against a baseline at the origin, more recall up and more false positives right, so the better quadrant is upper left. The plot is drawn this way since 29 December 2026. Before, it showed missed images (1 - recall) against FPR, with the lower left better.

## Node purity: where to grow

`pipeline/experiment/purity.py` gives every node of either arm the same record: class mix (Gini, entropy), TP/FP/TN/FN, recall, FPR, F1, accuracy, error mass, split potential (the largest impurity decrease any split could reach), gradient sums when soft scores exist, and an advisory hint (`split`, `narrow`, `broaden`, `fix`, `keep`). `--fp-cost` weighs false alarms above misses. Graph runs record `node_purity` per cycle; tree runs record `nodes`. `scripts/node_purity_report.py` prints the tables for free from finished runs.

## Records and audit

- Graph runs: `data/experiments/<exp-id>/` (`experiment.json` with every cycle, candidate bundles under `candidates/`, the cost ledger `costs.jsonl`, the label votes). Accepted versions land in `policy-graph/<area>/v<run>.<k>/`. A live run also mirrors to Postgres when `RUSH_DB_URL` answers; point it at a scratch database for tests.
- Tree runs: `data/tree-experiments/<texp-id>/` (tree versions, `answers*.jsonl` as an append-only cache keyed by image hash, question hash and model, `traces/<role>-<version>.jsonl` with every item's path, answers, P(yes) and branch confidence, and the split records).
- Every paid call is booked with its tokens, cache reads and writes, reasoning tokens and dollars, including calls whose reply could not be parsed.
- The site's Prompt lab shows the graph, the tree, a learning sandbox, the audit trail and the judge prompt from these records (`pipeline/web/handlers_tree.py` sends an allow list of fields; add a field there before the browser needs it).

## Invariants

- Every experiment and every finding is started from the web UI and leaves a run record the site shows with its audit trail (the owner's first rule, 21 December). Command-line runs and one-off checks that the site cannot show yet are gaps to close, not findings.
- Decisions are deterministic given the answers; randomness is seeded from `(seed, role, k)`, so any piece of a run can be rebuilt from its record.
- The benchmark is never read until a policy is frozen, and nothing is chosen on it, including cut-offs and the best tree of a forest.
- Measured values, simulations and estimates are kept apart and labeled.
- No image cropping: images go to the judges as they are. A size or shape rule is kept only if the shortcut check says it really separates the classes.
- Nothing runs live or spends without `--live --allow-spend` and an approved budget.
- Tracked files carry no home path, user name, host name or service label (`tests/test_public_hygiene.py`).

## Open design questions

1. **The panel's vote.** With two judges a disagreement is a tie, and the panel flags only what both flag. Options: a third judge (Haiku 5.5 low tested best per dollar), or a confidence-weighted tie-break in code.
2. **Proposal quality.** A cue bank for the graph arm (measure 15 to 20 cues on training answers before any becomes a node), a drafter that actually reasons (higher effort or a stronger model), and pooling errors across cycles.
3. **Gate power.** Bigger validation sets (the GenAI development pool caps the gate at 344; 500 to 1,000 needs newly labeled images), and whether the anchor check should allow a separate, larger cap over a long run.
4. **Tree starvation.** Seed-leaf refit, pruning, bigger boosting steps, or trees only as a cheap first stage in front of the graph.
5. **Convergence.** Whether merged forests reach the same rules across seeds and orders, on MNIST first, then on GenAI and other areas.
6. **MNIST.** Native 28-pixel digits or enlarged, and a 1,000-image validation list.

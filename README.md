# RUSH

**Every new run starts from the simple question.** Step 0 measures that question on the run’s fixed development validation images. Run history compares it with the last retained policy. [Current experiments](EXPERIMENTS.md) · [Earlier results, 20 to 22 December](docs/RESULTS-2026-12-22.md) · [Technical reference](docs/TECHNICAL-REFERENCE.md) · [Growth protocol](docs/standard-growth.md) · [Handoff](HANDOFF.md)

**[MNIST tree growth](docs/standard-growth.md#mnist-tree-growth)** starts with one direct digit question. In **Prompt lab → Tree**, walk all ten answers or inspect a recorded tree. Learned yes/no splits refine individual branches. The preview carries no measured scores.

**[Tree growth and larger cold starts](docs/tree-growth.md)** · Compare direct questions with learned splits. In Prompt Lab, open Graph for first-draft effects by difficulty or Tree for random and low-confidence examples.

**What growing brought, 23 December 2026.** Can a policy that an AI drafter grows, as a graph or as a tree, improve labeling over one simple question? We fixed one model as the labeler, Claude Haiku 5.5, and tried to improve its decision quality. GPT-6 Luna and Gemini 3.5 Flash-Lite then labeled the final images with the same policies. Digits and AI photos are two separate studies, and each has its own answer.

- **Digits: yes.** Haiku went from 94% right with the simple question to 95% with rules in words. Graph and tree tie there, with 4,746 and 4,740 of 5,000 final digits right against 4,695. In the third test the graph could also show labeled digits, and the tree could not: 97% with the graph, 96% with the tree.
- **AI photos: no proven gain.** Haiku gets 96% to 98% right with the simple question alone.
- **The rules do not carry over reliably.** Luna got worse with them in eight of nine comparisons. Gemini got better in two of seven and worse in one.
- **Three labelers together know more than one.** With the simple question their majority vote got more digits right than any one of them. On photos Haiku alone was better. The images on which the three disagree hold 85% to 97% of each labeler's mistakes.
- **The Decisions APIs on the grown tree.** The digit tree did not help the Decisions APIs of OpenAI and Google. In the third test OpenAI's fell from 92.7% right with the simple question to 78.3%. Google's shows no clear change, 95.2% and 94.8%. The tree had grown from Haiku's mistakes.
- **Next.** We try to improve the decision quality of a group of labelers in place of one. It has not been started.

[What we tested, what we learned and what it cost](EXPERIMENTS.md#the-answer--22-and-23-december-2026) · [How the winner is decided](docs/graph-vs-tree-rule.md) · [Taking over the work](HANDOFF.md#taking-over--23-december-2026)

RUSH helps reviewers decide whether an AI judge made a mistake, a reference label needs correction, or a rule needs clarification. It compares judgments against a versioned policy graph and records the proposed edits and their effects. The name stands for Reinforcement learning Using SME feedback and High-reasoning models. The optimizer edits text. Model weights stay fixed.

**Start with the [hosted About page](https://rush.attiladobi.com/?demo=genai#about) or [run this checkout locally](#quickstart).** The running service serves files from its own checkout. After an authorized update, restart the service to pick up backend changes and compare the public build ID with the server’s `/api/build-id` response. To see this revision, start the server below and open `http://127.0.0.1:8876/web/?demo=genai#about`.

[Specialist handoff](AGENTS.md) · [Models and rate sources](docs/model-check.md) · [Experiment design](docs/RESEARCH.md) · [Technical reference](docs/TECHNICAL-REFERENCE.md) · [Priors and fundamental rules](docs/DESIGN-priors-and-fundamental-rules.md)

## The core idea: learn the rule, not the example

Burn your hand on a stove and you don't learn "blue rings cause pain". You already know that fire causes heat and heat damages cells, so you never need to test the neighbor's stove, turn your hand or try a campfire. RUSH tests whether an AI labeler can learn the same way: a few examples, strong prior knowledge, and a rule that holds on images it has never seen.

**[Priors and fundamental rules](docs/DESIGN-priors-and-fundamental-rules.md)** explains the idea. It lists the project's hypotheses, including why a knowledge graph may beat a decision tree, next to what the results show so far. On 23 December both beat the simple question on digits, and neither did on AI photos. With rules in words the two tie. Whether priors play a part is still open.

## Which prompt are the judges using?

**Run** starts both GenAI and MNIST knowledge graphs at `v0.0` with one task node and no rules. **Prompt lab → Graph** opens a saved map for inspection. Its version has no effect on a new run. **Results** shows [GenAI run 21](web/cold-expanded.json) and [MNIST run 15](web/digit-expanded.json). Neither kept a new rule. [Read the comparison](EXPERIMENTS.md).

**[GenAI cold start · Run 19](docs/cold-start.md)** · [Plot](docs/cold-start.svg) · [Run record](web/cold-start.json). This historical run began with the task alone. It asks the **simple base prompt** with zero rules. Each judge returns a binary label, confidence and a short visual reason capped at 25 stored tokens. The initial panel caught 94 of 100 AI images and flagged 1 of 100 real photos.

**Prompt Lab → Judge** shows the question, recall, false positive rate (FPR), cost and two matched readings of Gemini 3.1 and 3.5 Flash-Lite. **Prompt Lab → Drafter** shows the exact proposed rules, training evidence counts and gate results. The drafter sees up to 10 errors or disagreements and 5 correct examples with images and labels. Each step tests one rule at a time.

Two of nine drafts passed training and neither passed the gate. Using both in a separate diagnostic cut FPR from 2% to 0.5% and recall from 95% to 89%. The graph stayed empty. The [drafter–gate feedback loop](web/drafter-memory.json) pilot tied at 63/64 training decisions with both prompts. No model weights changed. These are development results. The protected benchmark stayed closed. [Earlier fixed-graph controls](docs/genai-judge-prompts.md) remain available.

## Can a clearer policy help every reader?

A better policy should define a boundary, remove ambiguity or fill a gap. Test that hypothesis for each human reviewer and each model. A panel can be unchanged even when one reader improves and another regresses. No new human outcomes were collected in this pilot.

Start with the [experiment plan](docs/experiment-plan.md) and [drafter and gate review](docs/drafter-and-gate.md). In **Results → Findings**, choose GenAI or MNIST. Compare the retained policy with its starting version to measure learning. The direct question tests whether a policy adds value. The standard APIs and Decisions have distinct controls.

The GenAI follow-up kept zero of five KG edits. Four passed training, all four failed numerical validation and the reviewer agreed. No final benchmark was scored for that run. Prior pilot scores are exploratory. During development, the gate uses recall and false positive rate separately. F1 alone can hide an unacceptable increase in false alarms.

## What do images add to the GenAI drafter?

**[Mixed and focused GenAI training](docs/focused-batches.md)** · [Plot](docs/focused-batches.svg) · [Audit](web/focused-batches.json). Three of five focused batches produced a draft that passed training, compared with one of five mixed batches. All four drafts lost recall after rechecks and none reduced false alarms. Both runs kept v0.1. These are development results. The benchmark stayed closed.

**[Five steps of GenAI prompt optimization](docs/kg-growth.md)** · [Plot](docs/kg-growth.svg) · [Audit](web/kg-growth.json). Only one of nine scored drafts improved training decisions. After rechecks, it caught 73 of 100 AI images, down from 75, with one false alarm in both cases. No edit passed. Combining five proposals grew the graph from 17 to 20 nodes. Across three paired readings, mean recall rose from 69.7% to 70.3%, but the false positive rate rose from 1% to 3%. False alarms increased every time. The benchmark remained closed.

**[One rule per batch](docs/rule-study.md)** · [Plot](docs/rule-study.svg) · [Results](web/rule-study.json). All six training batches now have comparable results. Using all selected images gave the strongest edited averages at 73% recall and 1.5% false positives. The unchanged policy averaged 74% and 1.33%. The improvements did not repeat reliably. No proposal was adopted and the benchmark remained closed.

New custom GenAI runs prioritize panel mistakes, send up to ten errors or split votes and five marked correct examples, and propose one rule per batch. Both limits can be lowered. **Results → GenAI → Findings → Explore six rule proposals** shows which rules changed, how many mistakes they fixed or introduced and how the results repeated. The [drafter guide](docs/drafter-and-gate.md) covers the alternative image samples and validation checks.

**Earlier [focused image study](docs/anchor-study.md).** The four-image selection cost $0.186 per draft versus $0.254 for all selected images. It had the strongest average results on three comparable steps, with one step driving the difference. The broader selection remains the default. RUSH now checks proposed changes before scoring and rechecks the graph before adoption. For an existing node, the writer can return the Markdown body and let RUSH preserve the header. A separate format check passed on all six new attempts. [Aggregate measurements](web/anchor-study.json).

[Six paired drafts and two rechecks](docs/repeatability.md) · [Aggregate results](web/repeatability.json). A new draft cost about $0.15 with text and $0.26 with images under matching cache assumptions. Excluding the pair with a model-specific comment, images raised average panel recall by 0.6 percentage points with the same false positive rate. This small development study supports testing a smaller sample of training images. No edit was adopted. See **Results → GenAI → Findings** for the rates by judge and the costs of repeating decisions in their original groups.

## Decisions API follow-up · 21 December 2026

[GenAI and MNIST results, run IDs and costs](docs/decisions-audit.md) · [Aggregate data](web/decisions-audit.json) · [Threshold replay](docs/zero-shot-baseline.md) · [How trees and graphs grow](docs/DESIGN-impurity-guided-growth.md)

Open **Results → Findings** and choose a dataset. **Inspect runs** shows model settings, split fingerprints, coverage, error rates and estimated costs. The browser reads an aggregate report. Individual answers, source images, local notes and keys stay outside the report.

Both Decisions APIs answered one direct question more accurately than they followed the fixed tree. On GenAI images, lowering Luna’s direct cutoff from 50% to 12% increased recall from 74% to 99% and false positives from 0% to 13%. A cutoff selected for accuracy can therefore fail a safety requirement. On MNIST, Gemini identified 185 digits directly and 120 through the tree. Both benchmarks have been reused. Treat these as exploratory results.

## Round one: tree versus graph (18 to 21 December 2026)

- **Result so far.** One plain question per image, with no policy, scores as well as the round-one policy graph (GenAI 172 to 174 of 200, MNIST 169 to 185) and better than every decision tree (best 156 to 157 and 153). On GenAI images the written policy helped Gemini and hurt Luna. Merging five small MNIST trees helped (0.43 to 0.72), but no learning loop improved on a good starting policy. [The story](docs/tree-vs-graph-story.md) tells these tests as one argument, with figures, paired tests and the exact models.
- **Read next.** [HANDOFF.md](HANDOFF.md) for status, branches and next steps; [EXPERIMENTS-AND-LEARNINGS.md](EXPERIMENTS-AND-LEARNINGS.md) for every run, its cost and the lessons; then [docs/FINDINGS-round-one.md](docs/FINDINGS-round-one.md) for round one. [docs/TECHNICAL-REFERENCE.md](docs/TECHNICAL-REFERENCE.md) explains how the system works now.
- **Run a knowledge graph experiment.** The Run page starts the graph worker. Under **Custom settings → Recall and false positive rate**, set the permitted drop in recall and rise in false positive rate (FPR) separately. The default is three percentage points each, with a one-image floor. Legacy macro F1 can improve even when more legitimate content is flagged. In trust and safety, that can mean more wrongful removals. Cost and elapsed time are measured for future optimization. Benchmark scoring stays closed.
- **Trace the evidence.** Prompt lab → Details → Traces explains each proposed change and its outcome. Results → Findings → December records distinguishes full trails, summaries and gaps. Tree and forest growth and one-off comparisons still have separate entry points.

## Website and demos

The overview is the default landing page. It opens in light mode, and the header toggle switches to dark mode and remembers the choice. The menu has four items: Overview, Prompt lab, Run and Results, with Summary, Review and Benchmarks under Results. Open [Watch a Judge Learn](https://judge-learning-loop.adobi.chatgpt.site/) for the interactive RUSH demo hosted on ChatGPT. On small screens the Run view starts with selected judges, and the advanced controls expand on demand. The About view walks through a disputed example in both the GenAI image and MNIST digit demos. Switch demos to change the example. The walkthrough is illustrative. It cannot change a label, approve a release or start a paid run.

Each link below opens a section of the [web app guide](docs/web-app-guide.md), which names the view's address and links it on the hosted site.

| Where to start | What to do |
| --- | --- |
| [About](docs/web-app-guide.md#about) | Follow a decision, check the human reference, compare the revised instruction and inspect the proposed production review. |
| [Model costs](docs/web-app-guide.md#model-costs) | Enter the same token budget for all judges. Change call volume and compare uncached list rates. |
| [Prompt lab](docs/web-app-guide.md#prompt-lab) | Read the policy the judges use as a knowledge graph or a decision tree, try the learning sandbox, and trace in the audit trail why each change was kept. |
| [Run the loop](docs/web-app-guide.md#run-the-loop) | Use Edit panel to see every judge. Filter by provider or selection. A hidden checked judge still runs. Check the panel estimate, drafter and validation settings before starting. |
| [Run summary](docs/web-app-guide.md#run-summary) and [Adjudicate](docs/web-app-guide.md#adjudicate) | Inspect votes, clause citations and disputed labels. A majority can repeat a common error. |
| [Benchmarks](docs/web-app-guide.md#benchmarks) | Compare versions on a shared split. Record selection history and reserve independent evidence for final claims. |
| [Technical reference](docs/web-app-guide.md#technical-reference) | Expand the architecture diagrams, scoring definitions, label experiments and parameter defaults. Old links to `#about-knobs` still work. |

## What the loop learns

1. Two to five judges label a seeded batch. Each records a decision and confidence. The system compares agreement with the reference and consensus among models separately.
2. The drafter uses the labeled examples and judges’ cues to propose a single rule. A training screen can send it back for one retry. Only retained rules carry forward to the next step in this run.
3. The metric gate checks recall and false positive rate independently against the incumbent and step 0. [The gate](#the-gate-recall-and-fpr-not-f1) describes the tolerance and paired checks. Selection on development data cannot establish performance on unseen data.
4. A reviewer can inspect the new version, examine residual disagreements and review the gate. Shared citations and near constant votes are diagnostic signals. Inspect prompt length and class balance before blaming a rule.

### Names for the image sets

RUSH splits labeled images into two pools, development and benchmark (test) (names since 2026-12-20; older docs, data keys and flags still use the old ones):

| Pool | Set | What it does | Older names you will still see |
| --- | --- | --- | --- |
| Development | Training set | The images the drafter learns from, a batch per cycle. | “fit”, “train pool”, `fit_ids`, `--batch-n` |
| Development | Validation set (the gate) | Scores every proposed edit and decides keep or reject. The same images every cycle; they never reach the drafter. | “gate”, “test”, “selection partition”, `gate_ids`, `--test-n` |
| Benchmark (test) | Benchmark (test) set | Locked away from development and never seen until the end of the whole job, after all iterations. Read once per frozen policy to report a result; it never decides anything. | “held-out test”, “holdout”, “locked validation”, “validation” (no longer used for this set), `validation_ids`, `--validation-final`, `--holdout-final` |

“Validation” always means the development pool’s gate set, never the benchmark. The validation set is read by every decision, so a policy slowly fits it; only the benchmark (test) set gives an unbiased number. A benchmark set that has been read many times becomes a second validation set, so keep a fresh one for the final claim. In the data files `dev_golden` is the development pool. A graph run without a split plan can read two benchmarks: the cross-run benchmark (the data’s `validation` split, the same images every run, `--validation-final`) and the locked benchmark (the `holdout` pool, `--holdout-final`). With a split plan, `--validation-final` reads the plan’s locked benchmark ids, drawn from `holdout`; the tree arm has one benchmark. The GenAI sampler’s separate `benchmark` split is a benchmark set too.

### What the drafter sees

The graph drafter receives up to ten misaligned training examples and five correct examples with images, reference labels, votes, confidence and visual cues. The current Gemini drafting adapter carries text only, so the hosted drafter picker offers image-capable adapters. Gemini remains a judge. The tree splitter receives examples from the selected leaf.

### Images per call

**Images per API request.** Hosted graph studies use ten images per judge request. A training batch may span several requests. Rechecks preserve the original groups. The [fixed-policy comparison](docs/image-batching.md) found that twenty cost 22% less but the majority caught fewer AI images in both rounds.

**Picture size.** An MNIST digit has 28 x 28 pixels, which is one single token for some models. Every model gets it at 280 x 280, a fixed rule for all our MNIST work. [Why, and what it does to each model](docs/image-size.md).

### The gate: recall and FPR, not F1

Since 2026-12-20 both the knowledge graph loop (`scripts/run_experiment.py`) and the decision tree loop (`scripts/run_tree_experiment.py`) accept an edit with a two-dimensional rule. The aim is to raise recall and lower FPR, while keeping time and cost down. A single F1 score can hide a trade: recall climbs while FPR slips, and the score still rises. In trust and safety work a rising FPR is the costly error, so macro F1 is a legacy option.

The rule counts every validation (gate) item, with gen_ai as the positive class for a binary task and macro averages for a multiclass task. An item the panel leaves undecided (the judges tie) counts as not flagged: a miss if it is positive, no false alarm if it is negative. The judges the gate counts are fixed at the run’s baseline, so a judge flagged as one-sided on a later training batch still counts at the gate.

- FPR may rise by at most a fixed amount (`--gate-fpr-tol`, 0.03) as long as recall improves, and recall may fall by at most a fixed amount (`--gate-recall-tol`, 0.03) as long as FPR improves.
- At least one of the two must strictly improve.
- The same tolerance holds against the run’s starting policy, so small allowed regressions cannot add up over many cycles. Against the start, too, only one of the two may be worse at a time: a candidate below the start on recall and above it on FPR is refused.
- The slack is never less than one image’s worth of the rate (`--gate-min-items 1`), and `--gate-rel-tol` can add a share of the value before (off by default).
- The images the edit changed must lean right (paired flip check, `--gate-flip-alpha 0.10`). Rates on 100 gate images move in steps of 2 to 3 points, so a “gain” can be two or three images flipping by chance. The check counts only the gate images whose answer changed from wrong to right (good flips) or right to wrong (bad flips), and passes when a one-sided sign test gives p ≤ 0.10. Four good flips and no bad one pass (p 0.0625); three and none do not (p 0.125); five good and one bad do not (p 0.109). `1` turns it off.
- Before that check, the flipped images are read twice more under both versions (`--gate-reask 2`), and each judge’s answer on them is its majority over the three readings. A flip that is the judge’s own noise rarely survives that. Only flipped images are re-read, so the extra cost is a few dozen calls per edit. `0` turns it off.

| Option | Default | Meaning |
| --- | --- | --- |
| `--gate-objective` | `recall_fpr` | In offline replay, `macro_f1` brings back the old rule (F1 must rise by more than `--epsilon`). |
| `--gate-fpr-tol` | `0.03` | How far FPR may rise per step, and over the run, while recall improves. |
| `--gate-recall-tol` | `0.03` | How far recall may fall per step, and over the run, while FPR improves. |
| `--gate-rel-tol` | `0.0` | Optional extra allowance as a share of the value before. The first setting was 0.05. |
| `--gate-abs-tol` | `0.0` | Optional floor for both rates at once. |
| `--gate-basis` | `all` | `common` counts only the items both versions decided, as the F1 rule does. That basis cannot see an edit that makes the judges agree on more positives. |
| `--gate-min-items` | `1` | The tolerance is at least this many images’ worth of each rate on the compared items: 1 / positives for recall, 1 / negatives for FPR. `0` turns it off. |
| `--gate-flip-alpha` | `0.10` | The paired flip check: good flips must outnumber bad flips with a one-sided sign test p at or below this. `1` turns it off. |
| `--gate-reask` | `2` | Extra readings of the flipped gate images under both versions; the rule then uses each judge’s majority. `0` turns it off. |
| `--sum-readings` | off | Add up the right answers of all readings of each changed image, instead of counting images by their majority. The gain must be more than `--gate-flip-alpha` allows for chance, counted by request of ten. Applies to the training screen and the gate, in graphs and single trees. The drafter then sees only mistakes that repeat. On in the MNIST and GenAI growth studies, with a limit of 0.05. |
| `--gate-reask-original-groups` | on for standard KG groups of ten | Keep each changed case with its original neighbors. Only cases where panel correctness changed are rescored. Requires fixed recall/FPR validation and hosted judges at ten images per request. [Cost and repeatability](docs/repeatability.md). |

Why fixed amounts: the first setting, 5% relative, was very strict on a small gate set. With 50 negatives one extra false positive moves FPR by 0.02, while 5% of an FPR of 0.10 is only 0.005, and a start at FPR 0 has no relative slack at all. A fixed 0.03 means the same thing on every set: on 50 negatives it allows one extra false alarm, on 100 it allows three. On the first two runs (50 positives and 50 negatives on the gate) it made exactly the decisions the one-image rule made. Each cycle records `gate.objective`, `gate.rule` (pass, reason, both slacks, the anchor check, and `flips_good`, `flips_bad`, `flip_p`, `flip_ok`), `gate.flips` (the image ids each way and the counts by true class), `gate_reask` (the re-read ids, the flips before and after, the extra runs and their cost), `gate.recall_before/after`, `gate.fpr_before/after` and `learned` (the question or nodes the cycle tried, and whether it was kept). F1 is still recorded for the existing plots.

### The graph drafter (since 20 December 2026)

The [December review](docs/drafter-acceptance-review.md) motivated these settings. Live graph growth requires feedback, a training screen and one proposal at a time. Options for reproducing older designs are included below.

| Option | Default | Meaning |
| --- | --- | --- |
| `--drafter-feedback` | `on` | The drafter's packet carries the gate rule, the current gate recall and FPR, this run's earlier edits with their outcomes, and the error mix by class. `off` sends the old packet. |
| `--aligned-mode` | `contrast` | The correct calls shown next to the errors are, first, images of the other class that cite the same nodes. `random` is the old sample. |
| `--draft-screen` | `on` | Before the gate, the judges read the cycle's training batch under the draft. A draft must fix more of those images than it breaks, within the rate tolerances. Otherwise it goes back to the drafter with the numbers, and a cycle whose last draft still fails skips the gate. `off` sends one draft straight to the gate. |
| `--draft-attempts` | `2` | Drafts per cycle with the screen on: the draft and one redraft. |
| `--drafter-effort` | the model id's | Reasoning effort for an OpenAI drafter. Each cycle records the drafter's reasoning tokens. |
| `--stack-size` | `1` | Screened drafts the gate judges together. With K above 1 (needs the screen on), a draft that passes its screen joins a working candidate instead of going to the gate alone. The next cycles read their training batch and draft against that candidate, and their drafter is told which edits are waiting. Once K edits wait, or at the last cycle, the gate judges the whole stack against the accepted version and keeps or rejects it as one. Waiting cycles have status `stacked`; the gating cycle has `stack_gate` (the cycles and the net file changes), and every member gets `stack_outcome` and `stack_gated_at`. If the last cycle's own draft fails, the waiting stack still goes to the gate, and a training batch the working candidate reads without a single mistake sends the stack to the gate at once. Added 20 December 2026 so small gains can add up before the sign test. |

Each run summary has `drafter_funnel`, which counts where each cycle stopped: no edit, failed the screen, stacked, moved no gate image, broke a rate limit, chance, or kept.

### Speed: calls per iteration, tree versus graph (21 December 2026)

Why a tree run is slower than a graph run, call by call, what changed (`--concurrency` is calls in flight per judge on the tree runner since PR 10 `5eefd1d`), and what turning Luna's reasoning off does: [docs/speed-tree-vs-graph.md](docs/speed-tree-vs-graph.md).

### Iterations, cycles and the size of each step

A run begins with a scored, rule-free question. Each graph iteration tests one rule. Each ordinary tree growth step tests one split. A retained change becomes the next iteration’s starting point. A new run resets to the question, including after a successful run. The launcher checks that its training schedule fits the frozen pool without repeats.

Read the chart as false positive rate against missed positives (1 − recall). Lower left means fewer errors of both kinds. Open an iteration to see the rule, paired corrections and losses, and gate decision. The [standard protocol](docs/standard-growth.md) describes which scores belong in the step-zero comparison.

The separate [cascade](scripts/run_cascade.py) escalates ambiguous votes to a stronger judge and sends unresolved cases to expert review. Sample agreements and early exits too when estimating quality in live traffic. Track recall among positives, false positive rate among negatives, coverage, abstention and cost per completed decision. Keep failure counts visible.

## What production would require

Reviewers first assess evidence against the current policy independently. A correction can favor either the model or a human.

| Finding | Next action | Evidence required |
| --- | --- | --- |
| Wrong reference | Publish a corrected Golden Set release. Rerun the same comparison. | Old and new labels, clause, review rationale, version and scope. |
| Wrong instruction | Change the prompt under unchanged policy. | Incumbent and candidate scored on the same references, including regressions. |
| Policy meaning changes | Ask Policy for a separate ruling and an effective date. | Signed rule, affected cases, updated references and rollback target. |

Before deployment, bind Policy approval to the evaluated bundle. Test independently, stage the rollout and verify the deployed version. A demo gate does not provide release authority. Audit model decisions on a representative sample and validate downstream effects separately.

## Stress tests

The Corrupt labels setting changes a seeded fraction of eligible references in memory for a single experiment. Pair seeds and freeze a clean audit. Random mode in this demo changes labels across the development pool. Targeted mode uses initial disagreements as its denominator. Record realized counts. Numerical simulations in [the label noise lab](sim/label-noise/README.md) do not establish the robustness of textual optimization.

## Historical evidence

The July MNIST cascade run `20260706T042415-1b258772` recorded 387 correct decisions among 396 decisive majorities on 400 images. It escalated 142 images. The panel completed 1,920 of 2,000 attempted calls and logged $4.28 at the old rates. Preserve those ledger entries. The historical estimate may differ from the provider invoice. This result describes a digit demo, with no implication for production safety.

The [September README](https://github.com/attdobi/RUSH/blob/51354e93ff3c15c3f27f5d10d51a3dc7bb9b2ba0/README.md) preserves the earlier research hypotheses, economics scenarios and rollout assumptions.

## Quickstart

From this checkout, install the dependencies in an isolated environment. The first two CLI checks use the committed fixtures with no live model requests.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_bulk_labeling.py --area MNIST_Digits --models openai/gpt-5.5 --split dev_golden --limit 5 --plan-only
RUSH_PORTABLE=1 .venv/bin/python scripts/run_bulk_labeling.py --area Generative_AI --models local/qwen3.8-27b,local/gemma-4-26b-a4b-qat --split dev_golden --limit 2 --batch-size 1 --plan-only
.venv/bin/python scripts/rush_web_server.py --host 127.0.0.1 --port 8876
```

Runs made in another checkout reach the site with `scripts/publish_runs.py --source <path-to-runs-checkout> --target <path-to-site-checkout>`: it reports what it would copy (finished runs, their scoring runs, kept policy versions and finished sets of trees from `data/tree-forests/`; a simulated set is never copied), checks each text file for a home folder or a pattern from a local file, never overwrites, and copies only with `--apply`, writing a manifest that `--rollback` undoes. The site reads the new folders on the next request.

The UI uses the RUSH HTTP server for run history, evaluation and labeling. The Allow paid calls control starts unchecked. Starting a live run can incur charges, even with local judges if a hosted drafter or critic is selected. Provider access, authorization and a verified local endpoint are separate from a successful dry run. No key is required to inspect About.

Every run and every saved change needs a launch password. Set `RUSH_LAUNCH_CODE` in the server's environment or its `.env` file, at least 12 characters, and restart the server. The site asks for the password once and forgets it when the page closes. With no password set, runs and changes are off and reading still works. Never write the password in a tracked file, an issue or a chat.

## Models and prices

The [model note](docs/model-check.md) records the official sources, the recommended defaults and the benchmark design. The catalog was checked against the provider pages on 18 December 2026. It holds the current OpenAI tiers (GPT 6 Luna, 6.1 Terra, 6.2 Sol and 6.3 Astra), the current Claude tiers (Haiku, Sonnet and Opus 5.5, and Fable 5.2) and the current Gemini tiers (3.5 Flash Lite, 3.8 Flash, Helium, 4 Neon and 4 Carbon) as hosted judges, drafters and critics. Gemini drafting accepts text only. Qwen3.8 27B and Qwen4 35B A3B are local judge candidates.

The website starts with `openai/gpt-6-luna-low`, `google/gemini-3.5-flash-lite` and `anthropic/claude-haiku-5-5-low`. All three judge every image. Gemini 3.5 Flash-Lite replaced 3.1 on 22 December because it [flagged about half as many real photos](docs/cold-start.md#gemini-flash-lite-on-the-simple-base-prompt). Records from earlier runs keep 3.1. The separate [third-vote experiment](scripts/score_graph_ties.py) calls Haiku only on disagreements between two valid full-graph votes. Selecting a third judge on the regular panel runs that judge on every image. Local models are optional.

For **two RTX 3090s**, test Qwen3.8 27B in place of Qwen2.5 VL 7B with Gemma 4 26B A4B QAT as the common second judge. Try Qwen4 separately across both cards. Confirm exact model IDs, vision projectors, device placement, JSON parsing and peak memory. Start at one request per model. Evaluate full and compressed prompts separately.

Use [the rate registry](pipeline/providers/pricing.py) as the source of truth. Standard input and output per million tokens are $0.10 and $0.50 for GPT 6 Luna and Claude Haiku 5.5, $0.25 and $1.50 for Gemini 3.1 Flash Lite, $0.30 and $2.50 for Gemini 3.5 Flash Lite, $2 and $10 for GPT 6.2 Sol, $5 and $30 for GPT 5.5. Google routes the older 3.5 Flash name to 3.6 Flash. Gemini 3.6 Flash and 3.8 Flash double on 1 January 2027, so restart workers and reload clients at the UTC boundary. Gemini 4 starts charging for cache writes on 12 January 2027. Helium, Neon and Carbon requests opt out of cache writes, so the ledger carries no Gemini write rate. Historical rows retain their recorded prices.

The calculator holds input and output fixed. The picker estimates 7,500 input tokens plus an effort dependent output allowance for each call. Reconcile estimates against actual invoices, particularly for incomplete responses. It uses cost tiers of $5 and $20 per thousand calls. Neither estimate covers the full experiment. Add repeated passes, drafting, critics, retries, infrastructure, local electricity and reviewer time. Actual usage can differ, especially for reasoning and cached prompts.

## Operations


### Data and fixtures

The portable fixture includes these assets.
- **MNIST** the full 2,500-image demo gold set as PNGs under `data/images/mnist-classification/source-datasets/mnist/<digit>/` (~1.6 MB), plus the entire 70k MNIST set packed compactly in `data/images/mnist-classification/mnist_full.npz` (~11.5 MB).
- **GenAI** a balanced 900-image sample under `data/images/genai-classification/sample/`, with `manifests/combined_labels.portable.jsonl`. The fixture is 450 `ai_generated` / 450 `not_ai_generated`, exactly 150 images for each dataset×class pair (`midjourney`, `sdv1_4`, `wfir` × AI/not-AI). Split counts are `dev_golden=446` (222 AI / 224 not-AI) and `holdout=454` (228 AI / 226 not-AI). Images are JPEG derivatives at longest edge ≤1024px / quality 82, generated from the local full source tree.
- **Source archives** `data_sources/genai-sample.zip` and `data_sources/mnist_png.zip` preserve portable source bundles for setup/rebuild workflows.

### Full datasets

Only needed to resample gold sets larger than the committed fixture.

Expand the full 70k MNIST set locally from the committed archive, then resample any size:
```bash
./.venv/bin/python scripts/unpack_mnist.py            # writes all 70k PNGs into source-datasets/mnist/<digit>/
./.venv/bin/python scripts/sample_mnist_gold_sets.py \
  --n-train 2000 --n-val 500 --seed 20260703 --source-root ~/Downloads/mnist_png --force
```

Use the same underlying source tree and seed to reproduce the full GenAI manifest. The default sizes are 2,000 development items (training and validation), 1,000 holdout items (benchmark) and 200 more benchmark items with seed 20260510.
```bash
rsync -avh /path/to/genai/source-datasets/ \
  data/images/genai-classification/source-datasets/
./.venv/bin/python scripts/sample_genai_gold_sets.py --force
```
Or, once the source tree is present, mint from the web UI: the GenAI demo's **Splits** row shows the
current state and re-mints with the same seed/sizes at the click of a button (no terminal).

### Where to find the full datasets

- **MNIST (70k):** shipped compact in-repo as `mnist_full.npz` unpack with `scripts/unpack_mnist.py`, or regenerate from `~/Downloads/mnist_png/` with `scripts/pack_mnist_full.py`. Publicly, MNIST as image files + labels is widely available on Kaggle and many GitHub repos (e.g. `mnist_png`-style exports).
- **GenAI (~12 GB, ~20k raw images):** the canonical local tree is `data/images/genai-classification/source-datasets/{midjourney,sdv1_4,wfir}/{ai_generated,not_ai_generated}/` `rsync` from there for full parity (command above). Dataset identities: `midjourney` = Midjourney-generated vs real, `sdv1_4` = Stable Diffusion v1.4 generated vs real, `wfir` = StyleGAN faces ("Which Face Is Real"-style) vs real. No single canonical public URL is recorded in-repo; retain the source archive hashes for replication.

Portable source bundles are also committed under `data_sources/`: `mnist_png.zip`
keeps an upstream-style MNIST PNG export, and `genai-sample.zip` keeps the GenAI
portable sample plus manifest. `data_sources/genai-sample.zip` is 93,464,198
bytes (GitHub reports 89.13 MiB), contains 900 `.jpg` image files plus
`data/images/genai-classification/manifests/combined_labels.portable.jsonl`,
and mirrors the same class/source/split counts listed above.

### Local image storage

The full source datasets are never committed to git: the ~12 GB GenAI source tree and the full 70k MNIST expansion stay local. `.png`, `.jpg`, and `.jpeg` files under the `data/images/**` source trees are excluded by `.gitignore`. The committed portable fixture (the MNIST demo gold set + `mnist_full.npz`, and the 900-image compressed GenAI sample) is the deliberate exception, so a fresh clone runs end to end. Beyond the fixture, the repo tracks manifests that reference local files.

Generate manifests with `python3 scripts/sample_genai_gold_sets.py` against ignored `data/images/genai-classification/source-datasets/` folders. The CLI reads local images and writes ignored manifests without adding bytes to git.

### API entry points

The run form sizes itself from `GET /api/area-stats`. Use `POST /api/experiments/start` for a policy experiment. The bulk and cascade endpoints are `POST /api/runs/start` and `POST /api/runs/start-cascade`. Replacing splits through `POST /api/genai/splits/mint` changes the basis for comparisons. Preserve existing manifests before reminting.

An experimental version lives in `policy-graph/<area>/v<run>.<k>/`. Inspect it through `GET /api/policy/render?area=…&version=…&render=full|compressed|judge`. Different versions can expose different evidence to judges. Keep the prompt, sampling seed, policy, model revision and rate epoch with the run.

### Local endpoints

Use an LM Studio OpenAI compatible server. Set `RUSH_LOCAL_BASE_URL` when it differs from `http://127.0.0.1:1234/v1`. Confirm loaded identifiers with `curl http://127.0.0.1:1234/v1/models`. The GPU bridge and embedding service can be offline independently of RUSH.

### Learning with 20 or 40 training images

The [GenAI schedule comparison](docs/kg-schedules.md) tests four steps of 20 training images against two of 40. Each of the three judges sees up to 10 images per call. The writer sees up to 10 challenging examples and 5 correct controls per step. Select GenAI → Results → Findings to inspect each proposal, its training check, the validation comparison and any repeated readings. The [aggregate download](web/kg-schedules.json) includes the component run IDs. The protected benchmark stayed sealed.

### Token costs and batching

OpenAI, Gemini and Anthropic standard KG judges each send one policy followed by image blocks with temporary IDs. The model returns one JSON item per image. A missing, duplicate or invalid answer is recorded as an error for the affected image. A failed batch never fans out into individual retries. A short final group may be smaller than the limit. A one-item recheck can still require one image. The ledger prices each request once at its full context tier and allocates usage across the images, including paid failures. Keep unanswered counts beside quality metrics. See [the image selection and gate logic](docs/drafter-and-gate.md).

Requests to hosted [OpenAI GPT-6 judges](https://developers.openai.com/api/docs/guides/prompt-caching) mark the end of the shared policy explicitly. [Gemini](https://ai.google.dev/gemini-api/docs/caching) can reuse matching prefixes automatically. The [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) judge requests a cache breakpoint on the shared instructions and policy by default. Set `--anthropic-prompt-cache off` to omit it. Cache hits depend on provider eligibility. No asynchronous provider batch job or discount is assumed. Inspect reported usage and actual request counts under **Run history → Judge requests, prompt caching and cost**. The [price notes](docs/model-check.md) explain context tiers.

### Label cache

Saved answers are off by default in the web launcher. Batched judges bypass the label cache for both reads and writes, including a one-image tail. For single-image judges, the label cache in Postgres is separate from token caching. It identifies a vote by image hash, prompt hash and model ID. The prompt hash includes the policy render, instructions, schema and runtime settings. Pin the exact model revision when collecting paper results. A provider alias can move between runs.

At temperature zero the cache can serve a single recorded vote. Other settings require three samples and use a majority vote. Inspect the cache marker and self disagreement rate in `label_votes.jsonl`. A cache hit creates no new billed call. If Postgres is unavailable a live run can still issue paid requests. Dry runs leave the database untouched. See [the cache implementation](pipeline/label_cache.py) and [schema](pipeline/labelstore/schema.sql).

## Ontology

Ontology is **per project**, so the same engine supports different decision shapes:

- **Generative_AI** binary L1 decision (`gen_ai` / `not_gen_ai`) with expandable L2 nodes such as hands and plastic-skin artifacts, plus boundary/hard-negative nodes.
- **MNIST_Digits** multiclass ontology, one node per digit.

Ambiguity is explicit: `is_boundary` marks gray-zone concepts, and `is_boundary_between` links the classes involved. The same structure can support rating and relevance scales with boundaries between adjacent grades.

## Labels and guardrails

Initial labels: `gen_ai` means likely fully/materially AI-generated or synthetic; `not_gen_ai` means likely authentic, conventionally edited, CGI/game/rendered, or insufficiently evidenced.

Expandable positives cover impossible hands/fingers/limbs, garbled text/logos/symbols, plastic skin, inconsistent perspective/reflections/shadows/geometry, and synthetic disclosure metadata/watermark/context. Boundary nodes cover photo editing, CGI/game/3D assets, and low-quality uncertain cases.

Subject matter experts can correct any reference through independent review. Consensus helps prioritize cases. Keep legacy labels, model votes, arbiter decisions, SME canonical labels, tiers, and exports separate. Use reviewable Markdown/JSON graph diffs. Metrics must be split-aware, denominator-explicit, confidence-interval-aware, and based on gold/platinum labels. Benchmark, boundary and sentinel examples must not leak into prompts, policy tuning, or adaptive discovery. Adaptive batches improve coverage; sentinel/random batches measure prevalence. Seed metrics report `not_enough_data` until real media, truth, and paired predictions exist.

## Validate

```bash
python3 scripts/validate_foundation.py
node scripts/validate_web_sampler.js
```

Foundation validation checks graph IDs, single `GA.root`, parent chains, edges, seeds, schemas, mock metric safety, and required web/docs assets. Web sampler validation checks deterministic sampling, split disjointness, balanced totals, assumptions, and SME overrides. The Python test suite covers the consensus layer, escalation trigger, gate/clip guards, and honest error handling.

## More detail

- [Current handoff: the Mac mini's live build](docs/ai-handoff/HANDOFF-mini-live-build.md)
- [Repository map and historical handoff](docs/ai-handoff/HANDOFF.md)
- [Decision-tree policies and the tree vs graph comparison](docs/ai-handoff/HANDOFF-decision-trees.md)
- [Bulk labeling runbook](docs/runbook-bulk-labeling.md)
- [Tree versus knowledge graph runbook](docs/runbook-tree-vs-graph.md)
- [Why drafted rules fail the gate (review and plan)](docs/drafter-acceptance-review.md)
- [Original demo walkthrough](docs/DEMO-FLOW.md)
- [Technical report, July 2026 (historical)](docs/TECHNICAL-REPORT.md)
- [Round-one architecture (historical)](docs/ARCHITECTURE-apo.md)
- [Specialist ownership and verification](AGENTS.md)

The July handoff and local memory index are historical. Check current code, supported models and pricing before following older operational instructions.

# RUSH round one: findings (18 to 21 December 2026)

> **Historical.** Two corrections apply throughout. The policy graph `v0.1` was an AI draft, not written by hand. The judges, starting policy and image grouping have changed since. See the [results for 20 to 22 December](RESULTS-2026-12-22.md) and the [technical reference](TECHNICAL-REFERENCE.md). The scores below keep their original setup.

A summary of what the first round of the tree versus knowledge graph study measured, for whoever works on RUSH next, Claude or Codex. Start at [HANDOFF.md](../HANDOFF.md) for where the code is and how to run it, and read [ARCHITECTURE-apo.md](ARCHITECTURE-apo.md) for how the prompt optimization loop works.

Every number is on the Generative_AI golden set (real photos against AI-generated images) unless it says MNIST. Paid numbers come from run folders on the RUSH machine, priced from API-reported usage at list rates. The full records, with every run id and commit, are in `docs/runbook-tree-vs-graph.md` (section 5) and `docs/ai-handoff/HANDOFF-decision-trees.md` (on `main` since PR 7 merged on 21 December), and in `docs/DESIGN-impurity-guided-growth.md` (sections 7, 8 and 13) on PR 10's branch.

**Traceability.** The owner's rule is that every experiment and finding goes through the web UI and is traceable and auditable on the site. The main graph and tree runs of 20 December and the MNIST forest are published there. The one-off checks (images per call, third judge, call shape, Luna reasoning off, routed sub-graph, cascade) and 21 December's read-outs (plain question, chat judges with no policy, Decisions API walks) exist only as run folders on the RUSH machine and in these notes, so treat them as provisional until they are on the site. [EXPERIMENTS-AND-LEARNINGS.md](../EXPERIMENTS-AND-LEARNINGS.md) lists every run and whether the site shows it.

## The short version

1. **Among the policies, the AI-drafted graph `v0.1` read whole by Gemini 3.1 Flash-Lite is best, but one plain question with no policy does as well** (see "21 December: the plain-question bar" below). 173 of 200 benchmark images right (83% of AI images found, 9% of real photos flagged) at $1.31 per 1,000 images. No tree beat it: the 4-question seed tree got 158 and the grown tree 152. The graph's lead over both trees is beyond chance (paired tests, p 0.013 and 0.009).
2. **The gate is now strict and statistically aware, and it changed what we learn.** Recall and false positive rate (FPR) are two separate gates with a fixed 0.03 tolerance, only one may regress per step, every gate image counts, flipped images are re-read twice, and a sign test must show that more images flipped right than wrong beyond chance. Under the old F1 gate a tree was accepted that tripled its false alarms; under the new gate it is refused.
3. **Since the gate was fixed, no edit to a good policy has been kept, and the bottleneck moved to the proposals.** The last tree run kept 0 of 5 splits and the last graph run 0 of 5 edits. The graph edits were no longer bad (each held or raised recall with FPR flat), but they were too small: a net 0 to 5 images of 200, inside the reading noise.
4. **Reading noise is as large as the edits.** Re-reading the flipped gate images removed 69 of 115 first-reading flips. Four of five edits would have passed on first readings alone.
5. **A two-judge panel holds recall down.** A disagreement is a tie and a tie counts as not flagged, so the panel flags an AI image only when both judges do: 46 of 100 AI images found on development images. A third judge lifts that to 60 to 63 with no real photo flagged.
6. **Batching is a per-judge setting.** Gemini is best at one image per call, Luna at ten (at a quarter of the cost).
7. **Trees starve.** With 100 training images, a leaf three or four questions down sees a handful of images, and one wrong yes or no from a judge sends an image down the wrong branch for good. The graph lets the judge weigh every cue at once.
8. **Data shortcuts are real.** 249 of 250 AI images in the gate200 plan are square against 171 of 250 real ones. A tree question "are width and height equal?" passed every training check and was refused only by the gate. Images are never cropped; a shortcut check now decides instead.
9. **MNIST is near the ceiling for these judges.** On the v0.1 graph, Luna gets 194 of 200 benchmark digits and Gemini 185. It is useful for convergence studies, not for showing gains.
10. **Merging small trees works; convergence is not shown yet.** Five MNIST trees of 1 to 4 splits each score at best 0.43 on the benchmark; a model merge of them scores 0.72 and passed the gate against the best single tree. They share few rules (Jaccard 0.095) because they are unfinished.
11. **Spend for the round: about $43.50 in paid calls**, about $20 of it from the first smoke test (19 December, 23:11 UTC) to 20:00 UTC on 20 December, $18.80 for the three evening runs approved together (stacked GenAI $3.87, stacked MNIST $2.22, the five-tree forest $2.87 stopped and $9.85 rerun), small checks under the daily budget, and $4.40 on 21 December.
12. **A written policy helps one reader and hurts another** (21 December). With the policy replaced by the plain question, Gemini gets 162 and Luna 167 on GenAI; the v0.1 graph lifts Gemini to 173 to 174 and drops Luna to 131 to 150. On MNIST it changes nothing.

## Setup

| Item | Value |
| --- | --- |
| Judges (the panel) | GPT-6 Luna at low reasoning (`openai/gpt-6-luna-low`) and Gemini 3.1 Flash-Lite (`google/gemini-3.1-flash-lite`). No Gemini 3.5 Flash-Lite in round one (it became the standard on 22 December). Anthropic judges paused for budget, except one third-judge test. |
| Drafter | GPT-6.3 Astra at medium reasoning (`openai/gpt-6.3-astra-medium`). It proposes graph edits and tree questions. |
| Images per call | Luna 10, Gemini 1 (`--batch-size 10 --batch-size-for google/gemini-3.1-flash-lite=1`), batches mixed across classes. |
| Graph arm | The AI-drafted policy graph v0.1 (17 nodes), sent whole to the judge. |
| Tree arm | Yes/no questions the judges answer per image, from a 4-question seed tree compiled from v0.1 or from one leaf. |
| Split plans | Frozen and committed in `data/split-plans/`: 100 training, 100 or 200 validation (gate), 200 benchmark per plan. |

Set names, used everywhere since 20 December: **training** (the drafter learns from it, a batch per cycle), **validation** (the gate set, part of development, decides keep or reject), **benchmark (test)** (locked, scored once at the end). `val200` in a plan's file name is a working benchmark that every arm has now read many times; `test200` is the final benchmark and has never been read.

## Results on the 200 benchmark images (val200)

100 AI images and 100 real photos. One image is half a point of accuracy; differences under about 10 images are within noise unless a paired test says otherwise.

| Arm | Run | Right of 200 | AI found | Real flagged | Cost per 1,000 images |
| --- | --- | --- | --- | --- | --- |
| Graph v0.1, Gemini, 1 per call | several | 173 to 174 | 83 to 84% | 9% | $1.31 |
| Graph v0.1, routed sub-graph, Gemini | `kgs-20261220T051836` | 177 | | | more than the whole graph, router included |
| Graph v0.1, Luna, 10 per call | several | 144 to 150 | 45% | 1% | about $0.29 |
| Graph v0.1, both judges must flag | `exp-20261220T162612-9bb68d` | 143 | 43% | 0% | |
| Seed tree (4 questions), Gemini routing | `texp-20261220T043111-6391ea` | 158 | 61% | 3% | |
| Grown tree (old F1 gate), Gemini routing | same run | 152 | 88% | 36% | |
| Seed tree, Luna routing | same run | 108 | | 2% | |
| Seed tree, Decisions API, cut 0.5 | `texp-20261220T051030-63c5f0` | 105 | | | $0.15 to $0.16 |
| Seed tree, Decisions API, cut 0.03 picked on gate | same run | 152 | 81% | 29% | $0.15 to $0.16 |

- **Building or walking a tree takes more calls than reading a graph.** Every tree call carries one image and one question (or a few), so walking the tree over the 200 benchmark images took 1,561 calls, 8.8 minutes and $0.48, against the graph's 221 calls, 1.9 minutes and $0.32. A Decisions API walk also takes several calls per image. Per iteration of growth, though, a tree cycle is 2 to 4 times cheaper than a graph cycle ($0.18 to $0.40 against $0.80 to $1.00), because it reads only the images at one leaf and has no large drafter packet; it is slower in wall time.
- **Routing a sub-graph** (step 4 of the plan): a router kept about 13 of 17 nodes per image and cut judge input by 17%. Accuracy was the same within noise, but the router cost more than it saved, and a prompt that changes per image loses Gemini's prompt cache.
- **Cascade** (tree first through the Decisions API, unsure images escalated to Gemini reading the full graph), on the small 80-image plan: 64% escalated, 0.850 accuracy at $1.00 per 1,000 against Gemini alone at 0.863 and $1.30. A cost lever, not yet a quality lever.
- **Decisions API probabilities** sit near 0 for real photos and about 0.05 for AI images, so the plain 0.5 rule calls almost everything real. Any cut must be picked on validation under an FPR limit.

## What we learned about the gate

1. **F1 hides FPR slipping.** The grown tree's two questions raised gate F1 from 0.7609 to 0.7617 while Gemini's false alarms on benchmark real photos went from 3% to 36%. Replayed for free under the recall and FPR gate, both splits are refused.
2. **A fixed tolerance per rate, not a relative one.** 5% relative allowed no extra false alarm on 50 real images and none at all from a start at FPR 0. The rule is now: FPR may rise by at most 0.03 while recall improves, recall may fall by at most 0.03 while FPR improves, never less than one image's worth, and the same against the run's start.
3. **Only one dimension may regress.** A candidate worse than the run's start on both recall and FPR is refused, in every arm.
4. **Count every gate image.** Counting only images both versions decided hid two edits that made the judges agree on 7 and 9 more AI images with no new false alarm. An undecided image now counts as not flagged.
5. **Keep the gate's judges fixed at the baseline.** A 20-image training batch marked Luna as one-sided, and the gate then compared Gemini alone for three cycles.
6. **On 100 gate images, a small gain is often chance.** Hence the paired flip check (sign test, p at most 0.10: 4 good and 0 bad flips pass, 3 and 0 do not), the re-ask of flipped images (each judge's majority over three readings), and a 200-image gate. The development pool caps the GenAI gate at 344 images.

## What we learned about batching, cost and noise

| Images per call (mixed batches, 200 development images) | 1 | 10 | 25 | 50 |
| --- | --- | --- | --- | --- |
| Gemini 3.1 Flash-Lite, right of 200 | 168 | 154 | 140 | 125 |
| Luna low, right of 200 | 118 | 153 | 155 | 144 |
| Gemini, $ per 1,000 | 1.31 | 0.55 | 0.46 | 0.57 |
| Luna, $ per 1,000 | 1.14 | 0.29 | 0.22 | 0.19 |

- Gemini at 10 per call is worse than at 1 beyond chance (26 images right only single, 12 only batched, p 0.034).
- **Batch order matters.** Image ids sort by source and class, so the first batched test put mostly one class in each call and flattered almost every batched result. RUSH now mixes images across calls by default (`--batch-order mixed`).
- **Noise floor:** Gemini at one image per call read 100 gate images twice with identical labels. Luna at 10 per call, with different batch-mates, kept 90 of 100.
- **Measured noise floor (free recount of four runs' records, 20 December evening):** two v0.1 reads of the same 200 GenAI images in identical calls differ on 23 Luna labels and 0 Gemini labels (MNIST: 2 of 100 for Luna). So a first-reading flip count near 23 of 200 is what no change at all looks like. Under one policy text, Luna's three readings of a re-asked image differed on 50 of 98 image and text sets, Gemini's on 1. The re-asks do not lean one way; keep them.
- **Why tree runs were slow, and the fix** (full note: `docs/speed-tree-vs-graph.md` on PR 7 at `0423e33`, and section 10 of `docs/TECHNICAL-REPORT.md` there). The tree runner kept 4 calls in flight shared by both judges, and Luna low takes 5.3 s a call (725 output tokens, 72% of them reasoning): about 1,900 judge calls and 32 minutes per MNIST tree. PR 10 (`5eefd1d`) gives each judge its own pool, removes the wait for the slowest call in a batch and counts `--concurrency` per judge: 4.8 times faster at 16 in flight in a timed dry run.
- **Luna with reasoning off** (`openai/gpt-6-luna-none`, PR 7 `9edb45b`; the owner's direction is reasoning off or minimal for image classification): 3.6 times faster on tree questions, but it says no to nearly everything on half of them, so it is not used for trees. On whole-image GenAI labels it matches Luna low (155 against 153 of 200) and is only 17% faster.
- **Luna pays to write its whole prompt to the cache and never reads it back** (GPT-6 on Chat Completions). Explicit cache breakpoints exist only on the Responses API. Not fixed.

## What we learned about the drafter (the proposals)

- Early acceptance was about 0.6 edits in 10. The review in `docs/drafter-acceptance-review.md` (PR 7) found the causes mostly around the drafter: it did not know the gate rule, had no memory of rejected edits, saw lopsided evidence (about 85% of GenAI errors are AI images called real, which pushes edits toward false alarms), sent one unscreened draft to the gate, and saw only 20 training images per cycle.
- Built since (graph arm, each on by default with an off switch): feedback with the gate rule and earlier outcomes, contrast examples, a training screen with one redraft, reasoning-token records, a funnel of where each cycle stopped, and stacked drafts that the gate judges together (`--stack-size`).
- With the fixes the drafts are no longer harmful, just small: at 200 gate images an edit needs about 8 good flips against 2 bad to pass, and these were worth 2 to 5.
- **The drafter barely reasons:** 70 reasoning tokens over 8 calls at medium effort. A drafter that reasons (`--drafter-effort high`, or GPT-6.2 Sol) has not been tried.
- **Tree arm:** in the gate200 tree run no question passed the training checks in cycles 1 to 4 (5 gave both children the same label, 6 gained under 0.01, 4 failed the chance test). One question's gain fell from 0.091 to 0.004 as samples grew. The tree drafter fixes, a question quality screen, a cue bank and the shortcut check are built on PR 10 and not yet run live.

## What we learned about trees versus the graph

- **The seed tree is a weaker prompt than the graph** at the same depth: 158 against 173 with Gemini (p 0.013).
- **Growing the tree under the old gate made it worse where it matters:** "thin bright outline" and "eyeglasses" raised AI found from 61% to 88% and real flagged from 3% to 36%. The eyeglasses question rested on 6 yes answers.
- **Depth was not the limit; images per leaf were.** A regrow at depth 6 found no question that passed the chance test (best p 0.030 against 0.017 needed).
- **The chance test was too lenient** because the two judges send different mixes of images to a leaf (3.2% false passes at a 1% target). It now shuffles within images seen by the same judges, and a carried question is retested only on new images.
- **Purity tables** (PR 10) show one blind spot shared by both arms: AI images that show none of the listed artifacts fall into the policy's negative default (the graph's `GA.negative.authentic_photo`, the tree's last "no" leaf).
- **Simulation, not a measurement:** a boosted question-tree arm under the hard gate reached 0.710 benchmark accuracy with 0.6 rounds kept, against 0.816 and 4.6 under a soft gate (8 seeds, `scripts/simulate_growth_rules.py`). The project keeps the hard gate; the work is on better proposals.

## The panel's vote

| 200 development images, v0.1 | Right of 200 | AI found | Real flagged | $ per 1,000 |
| --- | --- | --- | --- | --- |
| Gemini alone, 1 per call | 168 | 78 | 10 | 1.31 |
| Luna alone, 10 per call | 153 | 53 | 0 | 0.29 |
| Haiku 5.5 low alone, 1 per call | 142 to 146 | 43 to 47 | 1 | 0.66 |
| Terra low alone, 10 per call | 140 | 44 | 4 | 2.65 |
| Gemini + Luna, both must flag | 146 | 46 | 0 | |
| Gemini + Luna + Haiku, majority | 162 to 163 | 62 to 63 | 0 | |
| Gemini + Luna + Terra, majority | 160 | 60 | 0 | |

Haiku wrote the label "violative" on 4 images, which RUSH refuses (the ranges count them both ways). The panel was picked on development images and has not been read on validation. A third judge or a confidence-weighted tie-break is an open choice for the project owner.

## MNIST

- v0.1 graph on the 200 benchmark digits: Luna 194, Gemini 185, both agreeing 180 (20 ties, all of which one judge had right). The two-judge tie rule loses to Luna alone.
- Two graph runs (`exp-20261220T182042-03c0a1`, $0.79; `exp-20261220T184803-5751ee`, $1.55): the first made no edit (training batches of 20 held 0 or 1 error, and the drafter got the GenAI advice), the second drafted two real edits that passed the screen, and the gate kept neither (1 good and 0 bad flips after re-asks, then 0 and 1).
- With two judges every disagreement on ten classes is a tie, and one wrong digit moves macro FPR by about 0.001, so the 0.03 FPR tolerance cannot bind: on MNIST the gate is in effect accuracy plus the flip check.
- The judges read the digits at their native 28 pixels. Since 23 December Haiku gets them at 224, because 28 was [too small for it](../EXPERIMENTS.md#digit-size-test--22-december-2026). Luna reads the native size better.

## Local models

Qwen3.8 27B (reasoning off) and Inkling 2 Mini (low) on two RTX 3090 cards through LM Studio: both 10 of 10 on an MNIST sample, but both call nearly every AI image real, so they do not separate Generative_AI yet. Inkling's "none" setting reasons more than "low". Parked for now.

## Caveats

- One main dataset, two cheap judges, and a working benchmark (val200) that every arm has read. Final claims need the unread `test200`.
- 200 images is small. The findings above quote paired tests where they exist.
- Luna's 150 on the graph came from class-sorted batches; mixed batches gave 153 on development images, but it was not re-measured on the benchmark.
- Runs before commit `f6c3076` (PR 7) used the F1 gate; their records have no `gate.objective`.
- Three accounting issues are known and not fixed: the graph's benchmark runs record their split as development; the benchmark's system score and the gate can count different judges; and a judge's failed call lets the other judge decide alone.

## The evening runs of 20 December (all three done)

Approved by the project owner, up to $25 together, run one at a time on the RUSH machine:

1. Stacked GenAI graph run, `--k-max 6 --stack-size 3` on gate200.val200, cap $6 (PR 7).
2. Five MNIST trees and the merges (`scripts/run_tree_forest.py`, PR 10 at `d6a6487` or later), cap $15. Results go to section 13.2 of `docs/DESIGN-impurity-guided-growth.md`.
3. Stacked MNIST graph run, `--batch-n 100 --k-max 4 --stack-size 2`, cap $4.

### Results of the in-flight runs

"Both" means both judges give the right answer; a disagreement counts as not flagged (GenAI) or wrong (MNIST).

**1. Stacked GenAI graph run** (`exp-20261220T203715-1b5796`, PR 7 at `cdcbc0e`, gate200.val200, `--k-max 6 --stack-size 3`): $3.87, against $5.01 for the unstacked run on the same plan. The policy stayed at v0.1.

- The stack of cycles 1, 3 and 4 (4 file changes) had, after the re-asks, 4 good and 7 bad flips: recall 0.40 to 0.37, FPR 0 to 0. Rejected as chance.
- The stack of cycles 5 and 6 had 5 good and 5 bad flips: recall 0.41 to 0.41. Rejected as chance.
- Funnel: stacked 3, failed screen 1, chance 2.
- Validation under v0.1, both must flag: recall 0.41, FPR 0. The unstacked run's read of the same images gave 0.36, so the panel's read-to-read noise is as large as the edits.
- Benchmark under v0.1: Gemini 173 right (83 AI found, 9 real flagged), Luna 137 (40, 3), both must flag 40 found and 1 flagged.

**3. Stacked MNIST graph run** (`exp-20261220T210144-9cc0f1`, `97083a9`, fit100.gate100.val200, `--batch-n 100 --k-max 3 --stack-size 3`): $2.22. The policy stayed at v0.1.

- The stack of cycles 1 and 2 (a new "8 versus 6" node and edits to the 0, 6 and 8 nodes) cut training mistakes from 5 to 2. At the gate it had 1 good and 0 bad flips (macro recall 0.89 to 0.90) and was rejected as chance: the flip check needs at least 4 good and 0 bad.
- Validation under v0.1: Gemini 94, Luna 92, both right 89 of 100.
- Benchmark under v0.1: Gemini 185, Luna 192, both right 179 of 200, with 21 disagreements and no image both judges got wrong.

**Reading:** stacking made the graph arm cheaper and the gate's reasons clearer, but it did not make the edits big enough to pass. With 100 to 200 validation images the gate cannot confirm edits this small, and on MNIST the two-judge tie rule costs more than any edit gains (both right 179 against Luna alone 192).

**2. Five MNIST trees and the merges: done, $9.85.**

- The first attempt (`fexp-mnist5-20261220T212354`, PR 10 at `2c95850`) was stopped at $2.87 during tree 3, because a rule kept a tree with no split from ever taking its first split. It was not merged or read out and is kept as evidence. Tree 1 grew three questions (closed oval: 0; single straight stroke: 1; closed loop: 8; else 3), validation accuracy 0.10 to 0.41. Tree 2 drafted good questions but stayed a single leaf, because the flip check refused every first split.
- **On digits the drafter does far better than on generated images:** a hit rate of 0.34 to 0.45 and a median separation near 0.6, against 3 hits in 18 and 0.16 on the Generative_AI tree run. On MNIST the bottleneck was the gate at the first split, not the drafter.
- **The call shape changes Luna's answers.** Candidate questions are screened 8 or 9 to a call; the gate used to ask one per call. On the same root candidates Luna said yes 19% of the time in shared calls and 46% alone; Gemini barely moved (19% and 20%). A question that looks clean at screening could therefore split the judges at the gate. The gate now asks in the screen's shape (`--gate-shape shared`, PR 10 at `075411d`).
- **100 training images are used up by iteration 5** with `--batch-n 20`, so later iterations of a 10-iteration run mostly do nothing. A 10 to 20 iteration cycle needs a bigger training pool or smaller batches.
- The rerun with both fixes (`fexp-mnist5-20261220T234013`, PR 10 at `a1d2f33`, five trees of eight iterations at $1.90 a tree, every call in one shared shape) completed with no errors in 3 h 32 min for $9.85 (trees $8.87, readout $0.88, model merge $0.09). Each tree took only 1 to 4 accepted splits, so single trees score 0.18 to 0.43 on the 200-image benchmark (best 0.4325). The fitted merge scores 0.555; the model merge (Astra high, 11 leaves covering all ten digits) 0.7175, recall 0.56 at FPR 0.008. Both merges passed the validation gate against the best single tree. Convergence is low because the trees are unfinished: 12 questions form 9 rules, one shared by three trees, one by two, none by all (rule Jaccard 0.095). For scale, the hand-written v0.1 graph reads the same benchmark at 0.925 (Gemini) to 0.97 (Luna). The three approved runs together cost $18.80 of the $25. Details: `docs/runbook-tree-vs-graph.md` section 5 on PR 7 (`8fee0d5`) and section 13.2 of `docs/DESIGN-impurity-guided-growth.md` on PR 10.
- Accuracy on ten digits (chance about 0.10), validation then benchmark: best single tree t4 (4 splits) 0.415 and 0.4325; fitted merge (6 leaves) 0.52 and 0.555; model merge (11 leaves) 0.635 and 0.7175. Gate against t4 on validation: fitted merge passes (recall 0.40 to 0.49, FPR 0.048 to 0.022, flips 11 good and 2 bad, p 0.011); model merge passes (recall 0.40 to 0.50, FPR 0.048 to 0.011, flips 24 good and 14 bad, p 0.072). Spend per tree $1.59 to $1.92 (t4 stopped on its cap); 11,688 calls. Convergence: recurring-question share 0.42, decision agreement 0.16, path agreement 0, 1 of 10 tree pairs share a root; split halves agree more (decision agreement 0.445, Jaccard 0.14). Full record: design note 13.2 on PR 10 (`4fe826b`).
- **Reading.** Merging several small trees is the strongest tree result so far, but the trees were too shallow to test convergence. Before a convergence claim, grow each tree to completion: more iterations, a bigger training pool or smaller batches.

## 21 December: the plain-question bar

The owner asked whether the tree or the graph actually helps. These checks answer it on the same 200 benchmark images. Run ids are in [EXPERIMENTS-AND-LEARNINGS.md](../EXPERIMENTS-AND-LEARNINGS.md); the full argument, the paired tests and the figures are in [tree-vs-graph-story.md](tree-vs-graph-story.md) and [zero-shot-baseline.md](zero-shot-baseline.md).

| Right of 200 | GenAI | MNIST |
| --- | --- | --- |
| Plain question, Gemini Decision 2 | 172 | 185 |
| Plain question, OpenAI Decisions (`gpt-6-luna`) | 174 (186 at a cut picked on validation) | 169 |
| Plain question in the chat judge's prompt: Gemini 3.1 Flash-Lite / Luna low | 162 / 167 | 187 / 194 |
| Graph v0.1: Gemini / Luna | 173 to 174 / 131 to 150 | 185 / 192 to 194 |
| Best tree, chat judge | 156 to 157 | 153 (model merge) |
| Best tree, Decisions API | 152 (seed tree, both APIs) | 120 (model merge, Gemini Decision 2; OpenAI 34) |
| Plain question as nine yes/no steps, then 15 growth iterations (Gemini Decision 2) | | 177, no split accepted |

- **The plain question beats every tree and ties the graph** (paired tests in the story). Through a Decisions API it is also the cheapest: $0.02 to $0.13 per 1,000 images.
- **The graph's effect depends on the reader.** On GenAI it helps Gemini (20 images gained, 8 or 9 lost, p 0.036 to 0.061; false positives 25% to 9%) and hurts Luna (p 0.008 or less). On MNIST no difference. Caveat: with the policy removed, the chat prompt still carries about 4,600 (GenAI) and 3,800 (MNIST) characters of labeling instructions.
- **Readers differ on trees.** Gemini Decision 2 walks the MNIST trees far better than OpenAI's Decisions API, which answers their compound shape questions worse than always saying "no" (326 against 340 right of 500) while naming the digit from one direct question (80 of 100).
- **Labeling cost is a tie.** A Decisions API walks a tree for $0.07 to $0.16 per 1,000 images; Luna reads the whole MNIST graph, ten images a call, for $0.14 (194 right). Chat judges walking a GenAI tree cost $0.73 to $2.11 per 1,000.
- **Growing from the plain question found nothing to add** (`texp-20261221T043529-a24860`, $3.07, 9.5 minutes, 500 training and 1,000 validation images). Leaves held only 2 to 12 wrong images; 9 candidates reached the gate and none passed. The best fixed 5 images and broke 1 (p 0.109 against the 0.10 bar).

## Where else to read

- [EXPERIMENTS-AND-LEARNINGS.md](../EXPERIMENTS-AND-LEARNINGS.md): every run in one table, with cost, result and whether the site shows it.
- Google Drive (owner access): "RUSH round one: analysis and next steps" (this round as a Google Doc, with the quality, cost and time figures) and "RUSH tree versus graph: the story so far", plus the earlier learnings doc and the two KDD 2027 research plans. Links in [HANDOFF.md](../HANDOFF.md).
- On `main` (PR 7): `docs/runbook-tree-vs-graph.md`, `docs/ai-handoff/HANDOFF-decision-trees.md`, `docs/drafter-acceptance-review.md`, `docs/speed-tree-vs-graph.md`.
- PR 10 (`claude/project-thread-e3gvoa`): `docs/DESIGN-impurity-guided-growth.md`, `docs/ai-handoff/HANDOFF-impurity-growth.md`.
- The tests as one argument: [tree-vs-graph-story.md](tree-vs-graph-story.md), with [the paired tests](data/paired-tests.md) and [the plain-question baseline](zero-shot-baseline.md).

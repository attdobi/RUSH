# Did five rounds of GenAI prompt optimization help?

**Run 14 kept zero edits.** The run ended with the starting policy, v0.1. That leaves 17 nodes, 30 links, 75% recall and a 1% false positive rate (FPR). The score carries forward because the policy did not change. This run provides no evidence of cumulative improvement.

[Aggregate data](../web/kg-growth.json) · [Run IDs and costs](../EXPERIMENTS-AND-LEARNINGS.md#genai-graph-growth-on-21-december-2026) · [Experiment plan](experiment-plan.md)

## What the writer saw

We used all 80 training images once in five batches of 16. For each batch, GPT-6.3 Astra (medium) received labeled images and text, the current rules and feedback on earlier attempts. Each step targeted one rule. A failed structural or training check allowed one more attempt. The writer could add a node or revise an existing rule.

Up to ten difficult examples appeared first, prioritizing majority errors. Up to five examples that all three judges got right served as controls. Across the five batches, just **10 of the 32 difficult examples** were wrong by majority. A single judge disagreed on the other 22. The writer also received 25 controls. These are counts of distinct training images, excluding resends on retries.

| Step | Majority wrong | One judge wrong | All correct controls | First draft, fixed / new errors | Second draft, fixed / new errors |
|---|---:|---:|---:|---|---|
| 1 | 1 | 5 | 5 | Failed metadata check | Hair and skin texture, 0 / 1 |
| 2 | 4 | 4 | 5 | Repeated animal details, 0 / 0 | Limb attachments, 1 / 0 |
| 3 | 3 | 5 | 5 | Edges that fuse, 1 / 1 | Grids or outlines that branch, 1 / 1 |
| 4 | 1 | 3 | 5 | Digital art and repeated detail, 0 / 0 | Repeated shapes replacing different parts, 0 / 0 |
| 5 | 1 | 5 | 5 | Hair merging into nearby surfaces, 0 / 1 | Sharp markings over smooth skin, 0 / 0 |

Nine drafts passed structural checks. One fixed more decisions than it broke on its own training batch. The others had no net gain to send to validation. Relaxing the validation tolerance would leave this bottleneck in place.

## How the gate decided

The panel used GPT-6 Luna (low), Gemini 3.1 Flash-Lite and Claude Haiku 5.5 (low) through their standard APIs. Every judge saw the full policy and up to ten images per request. The panel used majority vote. The validation set contained 100 AI images and 100 real photos, disjoint from training by ID and image hash. The 200 development images are reused for selection. **The protected benchmark remained sealed.**

The numerical gate required an improvement in at least one rate, with separate three-percentage-point tolerances or one image, whichever was larger. It also checked drift from the start and required a one-sided paired sign test at p ≤ 0.10. An F1 gain can hide extra false alarms, a critical failure in trust and safety.

Only the limb rule reached validation. On the first reading it fixed two decisions and broke five, with 73% recall and 2% FPR. Judges revisited the seven changed images twice per policy in their original groups of ten. This required resending 60 images per pass. Only the seven affected decisions received new votes. Each judge voted across readings before the panel voted. The rule then fixed two and broke three, with **73% recall and 1% FPR** against 75% and 1% (p = 0.8125). Neither rate improved.

## What if the proposed edits accumulated?

We planned an exploratory replay after seeing the first two training batches and before the first validation decision. If fewer than two edits survived and budget allowed, we would apply the first structurally valid draft scored in each batch, regardless of outcome. We froze all five combinations before scoring them. No lines conflicted. Step 2 in the replay therefore uses the animal detail rule, while the actual gate reviewed a later limb rule. The writer never saw the combined drafts. This measures the effect of stacking those edits. It cannot tell us how the writer would adapt to earlier accepted rules.

![Two dashed paths show recall and false positives through five additions against the unchanged starting policy](kg-growth.svg)

| First full reading | Nodes / links | Recall | FPR | Correct / 200 |
|---|---:|---:|---:|---:|
| Starting policy | 17 / 30 | 75% | 1% | 174 |
| 1 · Hair and skin | 17 / 30 | 72% | 2% | 170 |
| 2 · Repeated animal details | 18 / 31 | 75% | 1% | 174 |
| 3 · Edge continuity | 19 / 32 | 71% | 1% | 170 |
| 4 · Structure in digital art | 19 / 32 | 71% | 2% | 169 |
| 5 · Portrait edges | 20 / 33 | 70% | 3% | 167 |

Step 4 had one incomplete pass. Eight Luna responses had mismatched image IDs. We excluded that whole pass and repeated it with the same settings. Both costs appear in the ledger. Each intermediate score comes from a single complete pass, so a jump between steps cannot be attributed entirely to that edit.

## Did the result repeat?

Combining five proposals grew the graph from 17 to 20 nodes. Across three paired readings, mean recall rose from 69.7% to 70.3%, but the false positive rate rose from 1% to 3%. False alarms increased every time. The first comparison reused the original starting score. We then repeated both policies twice. The same 200 images appear in all three comparisons.

| Reading | Recall, start → combined | FPR, start → combined | Fixed | Newly wrong |
|---|---:|---:|---:|---:|
| 1 | 75% → 70% | 1% → 3% | 5 | 12 |
| 2 | 66% → 69% | 1% → 4% | 10 | 10 |
| 3 | 68% → 72% | 1% → 2% | 8 | 5 |
| Majority over repeats | 71% → 70% | 1% → 3% | 6 | 9 |

The last row combines the three readings per judge per image, then takes a panel majority. The means below give equal weight to each full reading. Neither calculation adds new images.

| Reader | Mean recall, start → combined | Mean FPR, start → combined |
|---|---:|---:|
| Panel | 69.7% → 70.3% | 1.0% → 3.0% |
| GPT-6 Luna (low) | 34.7% → 36.7% | 1.0% → 1.0% |
| Gemini 3.1 Flash-Lite | 76.7% → 77.7% | 20.3% → 25.3% |
| Claude Haiku 5.5 (low) | 78.7% → 79.3% | 1.7% → 3.7% |

A useful next test would group training examples by recurring majority mistakes alongside matched correct examples. Require the writer to name a general relationship and a counterexample before proposing one rule. Keep the same validation gates and check whether the improvement transfers across judges.

## Audit

The [offline builder](../scripts/build_kg_growth.py) verifies the split, image and policy identities, training decisions, validation rechecks, repeated measurements, costs and run IDs. The [replay logic](../scripts/replay_kg_edits.py) reproduces the five copies using original drafts and exact changed lines. Both require the private run archive. The site provides aggregates, reviewed rule summaries and pass IDs. No images, per-image votes or candidate files are in this report.

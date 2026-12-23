# Do focused training batches improve the GenAI policy?

Three of five focused batches produced a draft that passed training, compared with one of five mixed batches. All four drafts lost recall after rechecks and none reduced false alarms. Both runs kept v0.1.

[Aggregate audit](../web/focused-batches.json) · [Run IDs and estimated costs](../EXPERIMENTS-AND-LEARNINGS.md#genai-mixed-and-focused-training-on-21-december-2026) · [Previous growth experiment](kg-growth.md)

![Mixed and focused training with draft checks and development validation results](focused-batches.svg)

## How we formed the groups

We reviewed only the training votes and explanations from [run 14](kg-growth.md) and [runs 12 and 13](kg-schedules.md). Run 14 missed ten AI images by panel majority. Nine of those ten images had also been missed by a majority in run 12 or 13. We manually paired the ten images by visual challenge, then chose four examples per pair that all three judges had classified correctly in run 14. The controls were chosen for related subject matter or visual structure. This was an exploratory choice made before either new run started.

| Step | AI images missed in run 14 | Possible contrasts | AI / real in both batches |
|---|---|---|---:|
| 1 | Everyday objects, cup and pan | Teapot, reflective flask and product or food images | 10 / 6 |
| 2 | Animals in moving water | Waterbirds, sailboat and animal anatomy | 9 / 7 |
| 3 | Rigid edges and grids | Aircraft struts, street geometry, blinds and architecture | 9 / 7 |
| 4 | Illustrated animals | Printed art, animal shapes and painterly texture | 6 / 10 |
| 5 | Fine animal detail | Insect anatomy, fur and paws | 6 / 10 |

The moving-water pair includes one image missed only in run 14. The illustration match is weak because the pool lacks a comparable hand-drawn control. The topic headings are human descriptions. The writer never received them.

**Mixed, run 15.** A fresh repeat of the original shuffled order. The five batches contained 1, 4, 3, 1 and 1 of the earlier misses. **Focused, run 16.** Two of the earlier misses per batch. Each batch included its four preferred controls and ten other examples from the same pool. We filled the remaining slots with a seeded shuffle by class. Both runs used each of the same 80 training images once.

Each run judged the images again. Historical misses received priority within the current majority-error and disagreement groups in the focused run. A historical control could only be used as a correct example if the judges used to select examples still agreed with its label. The selector filled spare places with other correct contrasts and kept both classes when possible.

## What was held fixed

- Both runs started from v0.1. GPT-6.3 Astra (medium) saw labeled images and text for up to ten errors or disagreements and five correct controls, plus prior feedback. Both arms used the same writer prompt, one rule per step and at most two attempts per step.
- GPT-6 Luna (low), Gemini 3.1 Flash-Lite and Claude Haiku 5.5 (low) judged with the standard APIs. A training step used calls of ten and six images per judge. Each screen repeated those groups with the proposed edit. All three judges contributed to the training decision and validation checks.
- A structurally valid change had to fix more training decisions than it broke and stay within the rate tolerances. The gate compared policies on the same 100 AI images and 100 real photos in fixed groups of ten. It required improvement on at least one rate, with separate tolerances of three percentage points or one image, whichever was larger, checks against the original policy and a one-sided paired sign test at p ≤ 0.10. An F1 increase can conceal extra false alarms.
- Each changed validation decision was checked twice more under both policies in the original image group. The judge's majority across its three readings came first, then the panel vote. Neighboring images preserved request context. They were excluded from the repeat vote unless their own decision changed.
- The validation images are development data used for selection. Training and validation are disjoint by image ID and content hash. The protected benchmark stayed closed. There was no local inference, change to the dataset or image cropping.

## What changed in practice

Before the first edit, the panel gave different answers on **9 of 200 images** under the identical policy. Every comparison below uses that run's own start. Within each step the gate uses paired rechecks, which can revise the current score for that comparison.

| Run | Training | Correct before / after | Recall before / after | FPR before / after | Valid drafts | Reached validation | Kept | Estimated USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | Mixed | 173 / 173 | 73% / 73% | 0% / 0% | 7 | 1 | 0 | 2.1003 |
| 16 | Focused | 176 / 176 | 77% / 77% | 1% / 1% | 7 | 3 | 0 | 3.4419 |

A rejected edit carries forward the previous policy and its score. At each step the table below reports fixes and new errors on 16 training images for the **last scored draft**. The paired misses are the two historical misses assigned to the focused batch. The last column counts only errors that were present on the fresh reading and corrected after the edit.

| Step | Focused pair | Mixed, fixed / new | Focused, fixed / new | Preferred controls shown | Paired misses fixed / still wrong before edit |
|---|---|---:|---:|---:|---:|
| 1 | Everyday objects | 1 / 1 | 2 / 0 | 3 of 4 | 1 / 2 |
| 2 | Animals in moving water | 1 / 1 | 2 / 0 | 2 of 4 | 0 / 1 |
| 3 | Rigid edges and grids | 0 / 1 | 0 / 2 | 3 of 4 | 0 / 1 |
| 4 | Illustrated animals | 0 / 1 | 1 / 0 | 3 of 4 | 1 / 2 |
| 5 | Fine animal detail | 1 / 0 | 0 / 1 | 4 of 4 | 0 / 1 |

**The improvement stopped at training.** Focused training sent three proposals to validation. Mixed training sent one. Each arm made nine attempts and produced seven structurally valid drafts. Only two of the four proposals that reached validation fixed a historical miss on their training batch. Neither improved validation.

**What actually reached the writer.** In the focused arm all ten historical misses appeared as errors or disagreements, and 15 of 20 preferred controls were shown as correct examples. Seven of the ten historical misses were still wrong by majority before drafting, compared with eight in the mixed arm. The last scored draft in each focused batch collectively fixed two prior misses and broke one previously correct decision among those ten. Mixed drafts fixed two and broke two. These changes are on the training images that informed the edits.

**Why the comparison is exploratory.** A screening change can come from model variation. In focused step 1 a facial texture rule coincided with a correction on a kitchen object. In step 4 a relevant illustration rule gained one point of recall initially and lost two points after rechecks. The new batches changed which images shared a judge request as well as which errors and controls the writer saw first. Run 14 identified the misses under the same grouping used by run 15. We cannot attribute differences between arms to grouping alone.

**The writer panels diverged.** In mixed step 3 Luna labeled 15 of 16 training images as real. The existing low-variation safeguard stopped using its votes to select examples for the rest of that run. All 25 controls were correct for the judges active in selection, but only 20 were unanimous across all three. The focused run had 25 unanimous controls. All three judges continued scoring both arms. This limits any comparison of the two writer inputs.

**One recheck had missing replies.** In focused step 4, eight Luna replies could not be matched to image IDs on the third candidate reading. Seven were context images. For the one that counted, both earlier Luna votes agreed. The audit checked both possible binary labels for the missing vote. Neither could change the decision. We left the recorded votes and cost intact.

### What the gate measured

| Training | Step | Recall after rechecks | FPR after rechecks | Fixed / new | Paired p | Decision |
|---|---:|---:|---:|---:|---:|---|
| Mixed | 5 | 74% → 73% | 0% → 0% | 2 / 3 | 0.8125 | Declined |
| Focused | 1 | 76% → 74% | 1% → 1% | 4 / 6 | 0.8281 | Declined |
| Focused | 2 | 76% → 72% | 1% → 1% | 0 / 4 | 1.0000 | Declined |
| Focused | 4 | 77% → 75% | 1% → 1% | 3 / 5 | 0.8555 | Declined |

### Which rules addressed their training pair?

- **Everyday objects.** No. The draft discussed facial texture. A change on an object image cannot establish that this rule caused the fix.
- **Animals in moving water.** Partly. It addressed fused legs and paws, without a test for limbs obscured by moving water.
- **Rigid edges and grids.** Yes. It checked the geometry of repeated structures across neighboring intersections.
- **Illustrated animals.** Yes. It distinguished deliberate illustration from inconsistent patterns in scales or feathers.
- **Fine animal detail.** Yes. It examined whether scales, fins or other repeated structures follow real anatomy.

### Next development test

Test whether explicitly identifying the paired errors helps the writer find a shared rule. Hold the training groups, writer evidence, judge eligibility and request order fixed. Compare the existing prompt with one that asks for a shared explanation and a matched counterexample. Include a repeat of the unchanged policy on the same training groups to measure how often a draft could pass by chance. Keep both rate gates fixed.

## Audit and scope

`scripts/run_experiment.py --focused-training` accepts a private JSON schedule alongside the frozen development split plan. The schedule contains a schema identifier (`rush.focused-training/1`), the split fingerprint in `split` and an ordered `batches` list. Each entry contains only `train_ids`, `targets` and `controls`. The reader rejects duplicates across batches, overlapping targets and controls, non-training IDs, unmatched split fingerprints, labels, extra fields, benchmark scoring and incomplete training coverage. No other run schedule changes by default.

The [offline builder](../scripts/build_focused_batches.py) verifies the archive against the frozen schedule and regenerates the aggregate report from training, validation, recheck and cost records. Only the private archive includes raw images, individual votes, draft files and example identifiers. Rule summaries and assessments of how closely a rule addressed its assigned pair are human interpretations. A training flip alone cannot establish that a particular change caused it.

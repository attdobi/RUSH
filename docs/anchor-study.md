# How many training images should a GenAI drafter see?

**The four-image sample cost 27% less than the full selection at recorded rates.** It had the strongest average panel results in three comparable steps. The difference came largely from one step. The starting policy caught 72 and 73 of 100 generated images with zero and one false alarm. A reliable improvement over that policy remains unproven.

**Follow-up completed.** The [one-rule comparison](rule-study.md) includes both larger batches and all six complete comparisons. This page describes the earlier format.

![Mean drafter cost and decision rates in the focused image study](anchor-study.svg)

[Run ledger](../EXPERIMENTS-AND-LEARNINGS.md) · [Aggregate data and tokens](../web/anchor-study.json) · [Earlier paired study](repeatability.md). Open **Results → GenAI → Findings → Can the drafter use fewer images?** to expand the measurements.

## Design

On 21 December 2026, GPT-6.3 Astra (medium) wrote 18 fresh edits from the six training packets in runs 12 and 13. Every condition used identical written evidence, feedback, starting rules and a one-file budget. We rotated through all six possible request orders. The writer saw only training images. The 80 training images, 200 development validation images and separate benchmark stayed disjoint. No benchmark was opened, no crop was made and no edit was promoted.

- **Text only** included the rule bundle, reference labels, votes, explanations and earlier feedback.
- **Focused images** added two challenging cases, prioritizing full-panel majority errors and then the original order. It also added the first correct real photo and first correct generated image in the existing contrast order. Each was explicitly marked. Across six drafts this used 24 attachments and retained nine of 13 available majority errors.
- **All selected images** added every selected anchor and correct contrast, totaling 69 attachments including 13 majority errors and 30 explicitly correct cases. The other 26 were split votes with a correct majority.

Each structurally valid draft was judged once on the same 100 AI images and 100 real photos, in the original groups of ten. The standard judges always saw the validation images. A timed-out request succeeded on retry. Each of 13 completed passes had all 600 votes. We skipped the training screen to compare drafts, without changing the production gate. A single fresh draft per condition and prior visual feedback limit what this can establish.

## Results

| Writer evidence | Valid drafts | Recorded cost per attempt | Without caching | Recall | False positive rate |
|---|---:|---:|---:|---:|---:|
| Text only | 4 of 6 | $0.1481 | $0.1342 | 73.0% | 2.3% |
| Four images | 3 of 6 | $0.1860 | $0.1668 | 74.7% | 1.0% |
| All selected, mean 11.5 | 4 of 6 | $0.2543 | $0.2215 | 73.3% | 1.3% |

Costs cover all attempts using repository rates. Cache reads and writes affect the recorded estimate. Scores cover only run 12 steps 2–4, where all three edits passed structural checks. The other three steps, including both steps from the larger training batches, are excluded from the averages. These are repeated readings of the same images. Selection and writer variability prevent a general claim.

| Run 12 step | Text only | Four images | All selected |
|---|---:|---:|---:|
| 2 | 67 / 3 | 73 / 1 | 74 / 1 |
| 3 | 76 / 2 | 74 / 1 | 76 / 1 |
| 4 | 76 / 2 | 77 / 1 | 70 / 2 |

Each cell shows AI images caught per 100 and false alarms per 100 real photos. Four images trailed the full selection on recall in the first two comparisons. The seven extra catches in step 4 reversed the average. Per-reader results also differed.

| Reader | Text recall / FPR | Four images | All selected |
|---|---:|---:|---:|
| GPT-6 Luna (low) | 39.7% / 1.0% | 44.3% / 1.0% | 43.3% / 2.0% |
| Gemini 3.1 Flash-Lite | 78.0% / 21.7% | 75.7% / 20.3% | 77.0% / 21.0% |
| Claude Haiku 5.5 (low) | 80.0% / 4.3% | 80.3% / 2.7% | 79.0% / 2.7% |

## What the automatic checks caught

Seven drafts changed coverage values on the same authentic-photo rule. One changed targets for negative cases into positive targets. All seven were rejected before scoring. The runtime validates edits after clipping, validates combined edits and rechecks staged files at adoption. Known structural failures produce safe repair feedback within the existing attempt limit. The checks also caught six previously identified problems from the earlier study, plus three other header changes.

**Existing nodes.** The new editing format asks for the Markdown body. RUSH attaches the existing header. A full-file reply cannot alter it. Checks cover duplicate metadata, decision sections, hidden comments, recognizable judge diagnostics, IDs and graph relationships. This is a restricted parser for the project's node format. It cannot establish whether a rule generalizes or identify every possible form of model-specific wording.

**New nodes.** Additions require complete metadata and explicit links. The worker materializes the declared parent connection for a GenAI node or both digit links for an MNIST confusion boundary. It verifies the declared edges again at adoption. The scored graph must match the proposed graph. The rules apply to existing structured graphs. Initial imports and legacy plain Markdown keep their prior flow.

**Separate format check.** After observing header drift we repeated all six focused writer requests with the revised body format. All six used it and passed structural validation. No judges scored those drafts. They do not enter the quality figures above.

The total estimated cost was $7.4455. That includes $3.5304 for the initial drafts, $2.8166 for 11 scored drafts and two unchanged controls, and $1.0985 for the separate format check. The [packet builder](../scripts/anchor_packets.py) and [offline audit](../scripts/build_anchor_study.py) verify input identities and aggregate charges against private ledgers. The public results omit individual images, votes and provider replies.

**Next test.** Repeat the three conditions with the body format fixed for every draft, including the larger training batches. Use several independent drafts per packet, hold both rate limits steady and retain the original sample default until the evidence is stronger.

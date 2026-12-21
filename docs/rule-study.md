# Does one focused edit help the GenAI knowledge graph?

**We found no repeatable gain over the starting policy.** The full image selection led the three drafting methods on both averages. Three readings of the unchanged policy varied more than the differences between those averages.

![GenAI starting policy and three drafting methods compared on recall, false positives and cost](rule-study.svg)

Open **GenAI → Results → Findings → Explore six rule proposals** to inspect the rule behind each point and the decisions it fixed or broke. [Aggregate report](../web/rule-study.json) · [Run ledger](../EXPERIMENTS-AND-LEARNINGS.md) · [Earlier image study](anchor-study.md) · [Drafter and gate](drafter-and-gate.md)

## What we changed

On 21 December 2026, GPT-6.3 Astra (medium) wrote a single replacement passage in the starting KG v0.1 for each trial. RUSH kept the header, headings and connections intact. Each trial started from the same policy. A short summary identifies the relationship the rule proposed. A local edit can still contain several ideas, and variation in judging limits what we can attribute to the edit.

We reused the six frozen training batches from runs 12 and 13. The first four contained 20 images each and the last two contained 40 each, covering the same 80 training images in two schedules. Each batch provided the same written evidence across its three conditions. The six possible input orders were each used once. Each condition needed one format retry across its six drafts. All 18 drafts passed structural checks. The earlier format had excluded seven drafts, including both larger batches from the matched comparisons.

The judges were GPT-6 Luna (low), Gemini 3.1 Flash-Lite and Claude Haiku 5.5 (low). Each read the same 200 development validation images in their original groups of ten. The panel used majority vote. One percentage point corresponds to one additional catch or false alarm in a pass. We reused validation images across proposals. The six comparisons are dependent and one writer draw per condition leaves sampling variability. No proposal was promoted and the protected benchmark stayed closed.

## First readings

| Input to the drafter | Images attached per draft | Mean writing cost | Panel recall | Panel FPR |
|---|---:|---:|---:|---:|
| Unchanged v0.1, three readings | — | — | 74.00% | 1.33% |
| Text only | 0 | $0.1365 | 72.50% | 2.17% |
| Four images | 4 | $0.1749 | 71.67% | 2.00% |
| All selected | 8–15 | $0.2433 | 73.00% | 1.50% |

The full condition attached 69 images across the six batches. Four-image drafts retained all 69 written records and attached nine majority mistakes, three split votes with a correct majority and twelve correct examples. The smaller selection saved 28% of writing cost. Costs include retries and recorded cache usage at repository rates. The comparison did not isolate the effect of the new majority-first selection strategy, which applies to future custom runs.

| Judge | Text recall / FPR | Four images | All selected |
|---|---:|---:|---:|
| GPT-6 Luna (low) | 42.7% / 1.3% | 43.2% / 1.8% | 42.3% / 1.2% |
| Gemini 3.1 Flash-Lite | 77.5% / 21.5% | 75.8% / 20.2% | 77.0% / 18.7% |
| Claude Haiku 5.5 (low) | 76.2% / 3.3% | 76.2% / 3.7% | 78.0% / 3.2% |

The panel hides large differences between judges. A clearer policy should help across readers. That remains a hypothesis.

## Which rule held up?

The unchanged policy caught 77, 72 and 73 AI images and raised 1, 1 and 2 false alarms. Its three pairs differed on 9, 11 and 12 decisions out of 200. We paired the first score with control 1 and the repeated score with control 2. The repeat used exactly the same written rule. We repeated every four-image proposal, including those that lost ground.

| Source | Relationship examined | First catches / false alarms | Repeat | Fixed / newly wrong, first → repeat |
|---|---|---:|---:|---:|
| 12 · 1 | Fused edges versus blur | 74 / 2 | 69 / 2 | 4 / 8 → 5 / 9 |
| 12 · 2 | Broken edges versus glare or overlap | 73 / 1 | 75 / 2 | 6 / 10 → 9 / 7 |
| 12 · 3 | Detached details in stylized art | 70 / 2 | 69 / 2 | 5 / 13 → 4 / 8 |
| 12 · 4 | Markings following a surface | 69 / 2 | 75 / 1 | 3 / 12 → 8 / 5 |
| 13 · 1 | Broken connections under realistic textures | 72 / 3 | 71 / 2 | 3 / 10 → 4 / 6 |
| 13 · 2 | Skin and hair detail at equal depth | 72 / 2 | 73 / 3 | 4 / 10 → 6 / 7 |

Run 12 step 4 is a caution about ranking changes. The same rule went from nine net new mistakes to three net corrections. No four-image edit gained on one axis while holding or improving the other across both readings.

## Separate follow-up for larger batches

We asked for a new draft on each 40-image batch, using the same text and adding four difficult anchors to the existing four images. Of the eight additions, one was a majority error. Seven were split votes where the majority was correct. The writer kept two marked correct examples in each batch.

| Source | Added emphasis | Four images, first → repeat | Eight images, first → repeat | Writer cost, four → eight |
|---|---|---:|---:|---:|
| 13 · 1 | Trace an animal’s limbs from joint to tip | 72 / 3 → 71 / 2 | 76 / 0 → 74 / 2 | $0.2023 → $0.2189 |
| 13 · 2 | Compare facial details at the same focal depth | 72 / 2 → 73 / 3 | 69 / 1 → 73 / 1 | $0.1970 → $0.2466 |

The first eight-image draft beat its four-image counterpart on both readings with no extra false alarms. The second traded recall for fewer false alarms on the first reading. These are two new writer draws. This follow-up cannot establish an optimal sample size.

The first experiment cost an estimated $8.9934 and the follow-up $1.2523. The total of $10.2457 includes 23 writer calls and 31 complete validation passes. Each pass has 600 votes. The [offline builder](../scripts/build_rule_study.py) checks the private inputs, attachments, drafts, billing records, labels, original request groups and policy contents. The public report has aggregate measurements and reviewed paraphrases only.

**Next test.** Freeze the example limits and compare the starting policy against a short sequence of individually gated edits. Track changes per judge and repeat unchanged controls. Keep benchmark scoring until selection is complete.

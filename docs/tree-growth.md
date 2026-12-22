# Can uncertain examples help grow the first branch?

**GenAI, 21 December 2026.** Decisions APIs, 80 training images and 200 development validation images, balanced by class. Each router answered the same direct question and used a fixed 50% yes threshold. This comparison has its own image set and instruction header. Keep it separate from earlier direct results and standard API graph runs.

| Router and method | Correct / 200 | Recall ↑ | False positives ↓ | Est. for final 200 |
| --- | ---: | ---: | ---: | ---: |
| Luna · direct | 164 | 64% | 0% | $0.0221 |
| Luna · four rounds of tree growth | 127 | 45% | 18% | $0.0065 |
| Luna · first split from random examples | 135 | 40% | 5% | $0.0064 |
| Luna · first split from low confidence | 129 | 74% | 45% | $0.0064 |
| Gemini Decision 2 · direct | 177 | 82% | 5% | $0.0237 |
| Gemini · no split kept | 100 | 100% | 100% | $0 |

## Growing a tree

The initial leaf predicted AI for everyone. Its true labels were mixed, so it could split. A leaf with only one true class already has zero Gini impurity. We tried one split per round on 20, 40, 60 and 80 accumulated examples. Astra saw full images, contrasting mistakes with correct examples, and received feedback. It proposed up to five new questions per round. The router answered candidates together per image. Ranking used the parent Gini impurity minus the child impurities weighted by sample size. Minimum gain was 0.01 with at least three images per child, depth at most four and at most five leaves. We checked for shortcuts and applied a permutation screen with the 0.05 allowance divided across candidates. See [classification tree criteria](https://scikit-learn.org/stable/modules/tree.html#classification-criteria).

A three-point recall tolerance applied to the initial all-AI leaf would require at least 97% recall. The optional binary first-split gate instead requires full coverage, both classes represented in predictions and truth, more fixes than losses and a one-sided paired sign test at p ≤ 0.10 after rechecking changes twice. Later splits protect recall and false positive rate against both the current tree and the first accepted split. This allows exploratory growth. A useful tree must still beat the direct control.

Luna kept one texture question in round three. It fixed 82 and lost 55 against the constant prediction. Against the direct question it fixed 11 and lost 48. Gemini's only validation candidate fixed 66 and lost 69 against the constant. No other question made it through training. The constant result has no inference charge. Growth, direct controls, sampling and final checks together cost an estimated $1.6030.

## Selecting the examples

In a separate one-step trial each router scored the 80 training images with the direct question. We showed the splitter six of each class closest to 50%, or six of each class sampled at random. We hid scores and selection method and kept class order fixed. For binary probabilities the confidence ranking matches predictive entropy. This is [uncertainty sampling](https://burrsettles.com/pub/settles.activelearning.pdf#page=15). Both groups still used Gini on all 80 to evaluate questions.

Low confidence surfaced 2 vs 1 direct mistakes for Luna and 6 vs 0 for Gemini. Neither Gemini proposal set passed training. Luna's low-confidence rule caught 34 more AI images than its random rule and flagged 40 more real photos. Fresh readings of both selected questions alone reproduced the scores. Five refusals concerned discarded questions in shared calls, which could affect screening. Every selected question was answered. One draw per condition cannot separate sampling effects from writer variability.

## Larger graph checks

Each graph began with just the task. Luna, Gemini 3.5 Flash-Lite and Haiku judged groups of ten. The drafter received labels, confidence, short reasons and uncropped images for up to ten mistakes or disagreements and five correct controls per batch. One rule per draft, five batches of 40. The totals below compare the first draft of each batch with its own starting scores, counting each training image once. The gate also evaluated eligible retries.

| Study | Training correct before → after | Fixed / lost | Images shown | Drafts → validated → kept | Starting validation recall / FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| GenAI 21 | 193 → 190 | 3 / 6 | 68 | 9 → 1 → 0 | 98% / 3% |
| MNIST 15 | 195 → 197 | 2 / 0 | 57 | 8 → 2 → 0 | 97% / 0.222% |

The GenAI rule reduced all three judges' recall. Panel recall fell five points while FPR fell three points, with 4 fixes and 6 losses on validation. The digit proposals lost two and one correct decisions on their respective paired rechecks. In the second comparison ties rose from one to three while macro FPR fell. A tie counts as a miss and casts no positive vote. The final graphs retained the starting question. F1 alone can conceal costly increases in false alarms at low prevalence.

## Audit scope

An image hash check across the recorded historical manifests found prior training exposure for 3 of the previous GenAI and 52 of the previous MNIST validation images. The earlier runs had separate roles within each run. We replaced opposite-role images on both sides, including aliases. The revised splits keep 197 GenAI and 148 MNIST validation images. Within each dataset the 80 training examples are a subset of the 200 training examples. The two training sizes share the same 200 validation images. We found no exact source match across training and validation. Hash checks cannot rule out every near duplicate or unrecorded exposure. Repeated development validation is exploratory. The protected benchmark stayed closed.

Prompt Lab shows the tree and proposals, first-draft counts by difficulty and each validation decision. The local training viewer ranks examples by initial signed confidence, agreement or paired fixes and losses. Difficulty is 50 times one minus the mean signed confidence, with negative signs on errors. It uses the golden label. It cannot establish predictive value on unseen cases. No weights or labels changed. Tree branch confidence describes the yes/no answer.

[Tree trials](../web/tree-study.json) · [GenAI graph](../web/cold-expanded.json) · [MNIST graph](../web/digit-expanded.json) · [Training counts](../web/training-impact.json) · [Run inventory](../EXPERIMENTS-AND-LEARNINGS.md#trace-inventory)

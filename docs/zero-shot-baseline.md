# One question per image against a decision tree

**On the same 200 GenAI images, the direct question got 171 right for Google and 186 for OpenAI after validation tuning.** The seed trees got 156 and 154 under the same threshold procedure. The direct question had higher recall for both readers. For Google it also raised false positives from 8 to 14 real photos out of 100.

This 21 December 2026 offline replay used four direct runs and four GenAI tree runs. It made no new calls. The working benchmarks have been read repeatedly during development, so these comparisons are exploratory. The separate `test200` reserve remained unopened. See the [round-one study](FINDINGS-round-one.md) for the graph and forest comparisons. Those historical tables use the older tree thresholds.

## What changed in the comparison

The original comparison used different rules to select a threshold. Direct runs searched the observed validation scores using `>=`. Tree reports searched a fixed grid of 20 values with strict `>` and used macro F1 to break accuracy ties. The old grid can be replayed with `--legacy-grid` in [the tree report](../scripts/tree_cascade_report.py).

The [shared rule](../pipeline/scoring/thresholds.py) now maximizes accuracy over distinct scores on 100 validation images. It takes the upper middle of the first longest sequence of tied best cuts, then applies that exact cut unchanged on the benchmark. An item is positive when its score is at least the cut. The direct score is P(yes). The tree score sums the products of branch probabilities along paths ending in an AI label. This soft score differs from walking one branch at a time using 0.5 at every question.

## GenAI results

All six runs used the same validation images (50 AI and 50 real) and the same disjoint benchmark (100 AI and 100 real). Recall measures AI images found. False-positive rate (FPR) measures real photos flagged. The table gives benchmark results, with thresholds selected solely on validation.

| Reader and method | Shared cut | Correct / 200 | Accuracy | Recall | FPR | Old grid correct / 200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google direct | 0.2612403555730811 | 171 | 85.5% | 85% | 14% | 167 |
| Google seed tree | 0.134121 | 156 | 78% | 64% | 8% | 152 |
| Google grown tree | 0.342714 | 137 | 68.5% | 51% | 14% | 139 |
| OpenAI direct | 0.12 | 186 | 93% | 99% | 13% | 186 |
| OpenAI seed tree | 0.0397 | 154 | 77% | 81% | 27% | 152 |
| OpenAI grown tree | 0.828525 | 120 | 60% | 54% | 34% | 119 |

The old grid column reproduces all four historical tree reports. For the two direct rows it is a sensitivity check on the stored probabilities. Their original scores already used the shared rule. The prompt context and questions differ across methods even when the reader is fixed.

**The threshold changes the error mix.** At 0.5 the direct Google question got 172 right (79% recall, 7% FPR). OpenAI got 174 right (74% recall, 0% FPR). Lowering the OpenAI cut to 0.12 found 25 more AI images and flagged 13 more real photos. The best accuracy need not meet a production FPR limit. At a hard 0.5 per question, the Google seed and grown trees got 114 and 117 right, and the OpenAI trees got 105 and 124.

## MNIST results

The direct question asked for one of ten digits. Each API saw the same 100 validation digits and a separate working benchmark of 200 digits, 20 per class. The replay used the highest stored probability, as in the original scorer. Recall and FPR are one-vs-rest averages across all ten digits. No binary threshold applies.

| Reader | Validation correct / 100 | Benchmark correct / 200 | Accuracy | Macro recall | Macro FPR | Mean logged confidence | Mean maximum probability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google | 91 | 185 | 92.5% | 92.5% | 0.83% | 0.914 | 0.914 |
| OpenAI | 80 | 169 | 84.5% | 84.5% | 1.72% | 0.537 | 0.583 |

The OpenAI confidence field differed from the largest digit probability on 196 of 200 benchmark items and 91 of 100 validation items. The largest gap was 0.10. The historical logs kept a computed prediction without a separate provider choice. Four validation items and one benchmark item tied for the highest probability. Neither tied digit on the benchmark was correct. The [updated parser](../pipeline/providers/decisions.py) preserves the provider choice and confidence separately. A tie without an explicit choice is unanswered.

## Evidence and coverage

The replay matched IDs and reference labels within each task. All 1,200 direct records had usable stored distributions. All 6,000 recorded GenAI tree answers had probabilities and agreed with the 0.5 branch rule. No tree path defaulted, and no refusal or error was recorded. Normalized logs cannot establish every raw response detail or exclude SDK retries.

Missing or refused answers count as wrong on scored items. A default branch remains visible in the trace and earns no credit. Missing soft scores contribute no candidate cut. A partial run must show how many answers are available against the planned sample before comparing it with a full run.

The original [direct runner](../scripts/run_zero_shot_baseline.py) at `94f373c` asked “Is this image AI-generated (made by a generative image model) rather than a real photograph?” or “Which handwritten digit, 0 to 9, does the image show?” It sent one image per call with no policy or examples. Estimated cost for the four direct runs was $0.113 from logged token usage and assumed cache rates.

| Model | GenAI direct | MNIST direct | GenAI seed | GenAI grown |
| --- | --- | --- | --- | --- |
| `gemini-decision-2` | `zs-20261221T040654-7acf94` | `zs-20261221T040719-308bcf` | `texp-20261221T034921-18ecd8` | `texp-20261221T034942-4aba0c` |
| `gpt-6-luna` | `zs-20261221T040705-f5a1b6` | `zs-20261221T040725-519bbf` | `texp-20261220T051030-63c5f0` | `texp-20261220T051113-6eec67` |

The direct records are in `data/zero-shot/<id>/calls.jsonl`. Tree records under `data/tree-experiments/<id>/traces/` use `gate-*` for validation and `validation-*` for the working benchmark. The replay called `build_cut_report` in memory with both settings, preserving the historical files.

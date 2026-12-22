# Can a knowledge graph improve the simple base prompt?

**What a cold start is here.** One simple question that a person with a reasonable understanding of the area would ask, such as "what number is this, 0 to 9?" or "is this image AI-generated?". There are no rules yet, and nobody pretends to know nothing about the area. The same question is the baseline (project owner, 22 December 2026).

**Historical development runs.** The [follow-up](tree-growth.md) replaces images that crossed roles in earlier experiments and increases training to 200. Compare scores within each split.

**No repeatable gain yet.** The three-judge panel caught 94 of 100 AI images and flagged 1 of 100 real photos on its first reading. Two rules passed training. Neither survived development validation. The final policy has the original question and zero rules.

![Recall and false positive rate on two fresh readings of the simple base prompt and both draft rules](cold-start.svg)

## What the judges saw

> Is this image AI-generated (made by a generative image model) rather than a real photograph?

Each judge returned a binary label, confidence in that label and one short visual reason per image. An opaque, request-local ID matched the answer to the image. The instruction requests 8 to 12 words and at most 25 tokens for the reason alone. The worker caps stored reasons at 25 tokens using the shared o200k_base tokenizer, records shortening and preserves complete words. Generated tokens, the ID, label, confidence and JSON formatting are billed separately. Confidence is uncalibrated. A reported cue is a claim to check against the image. It does not establish what caused the model to choose.

The new GenAI preset starts at v0.0. This root names the task and carries no decision rules. The user message contains only the question until a draft adds a rule. The renderer appends just the rule text in order. Judges never see training labels, IDs from the dataset, rule metadata or gate feedback. The former v0.1 graph remains available for historical comparisons. All three models used their standard APIs and ten images per full request. No Decisions call, threshold tuning, image cropping or saved-answer reuse was involved. Provider prefix caching remained enabled.

### First reading in run 19

| Judge | Recall | FPR | Correct / 200 | Estimated USD |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 (low) | 99% | 1% | 198 | 0.0275 |
| GPT-6 Luna (low) | 73% | 3% | 170 | 0.0254 |
| Gemini 3.5 Flash-Lite | 82% | 7% | 175 | 0.0843 |
| Majority vote | 94% | 1% | 193 | 0.1372 |

### Gemini Flash-Lite on the simple base prompt

Two extra passes using the same development images and output contract. Each entry is one pass of 200 images. Gemini 3.1 did not participate in drafting or gating.

| Version | Pass 1 recall / FPR | Pass 2 recall / FPR | Mean recall | Mean FPR | USD per pass | Mean USD |
| --- | --- | --- | ---: | ---: | --- | ---: |
| 3.1 | 84% / 19% | 85% / 20% | 84.5% | 19.5% | 0.0745 / 0.0387 | 0.0566 |
| 3.5 | 82% / 9% | 82% / 10% | 82% | 9.5% | 0.0628 / 0.0536 | 0.0582 |

Keep 3.5 on this panel for the lower observed false alarm rate, with a 2.5 point recall tradeoff. The price per call depends on cache use. The first 3.1 pass had zero cached input tokens while the first 3.5 pass had 131,935. [Gemini evidence](../web/cold-gemini.json) · [Rate registry](../pipeline/providers/pricing.py).

## One rule at a time

Run 19 used five batches of 16 distinct training images, seed 42. The 200 development validation images were separate from all 80 training examples. The plan checks identities and content hashes. The protected benchmark stayed closed. All 200 validation images have been reused across trials, so the results are exploratory.

The drafter, GPT-6.3 Astra at medium reasoning, received the current policy and up to 10 misclassified or disputed images and 5 correct controls per batch. A majority error takes priority over a split vote. Confidence contributes to ranking within a tier. The drafter checks reported visual cues against reference labels and correct examples. Across the five packets we verified 17 disputed or missed examples, 25 controls, 42 image attachments and 126 votes with confidence and short reasons. Two attempts were allowed. The worker supplies the graph ID, metadata and root edge. The writer supplies one relationship and a counterexample. Size, square-image and file-format shortcuts fail structural checks.

| Step | Starting panel right / 16 | Disputed or missed + controls | Training result | Validation recall | Validation FPR | Fixed / lost |
| --- | ---: | --- | --- | --- | --- | --- |
| 1 | 15 | 5 + 5 | Second draft passed | 93% → 90% | 1% → 1% | 1 / 4 |
| 2 | 16 | 5 + 5 | Neither passed | — | — | — |
| 3 | 15 | 3 + 5 | First draft passed | 94% → 93% | 1% → 1% | 0 / 1 |
| 4 | 16 | 1 + 5 | Neither passed | — | — | — |
| 5 | 16 | 3 + 5 | Neither passed | — | — | — |

The first candidate used consistent eye reflections and facial lighting as evidence of photography. The third used broken structural lines on rigid objects as evidence of generation. Both repaired one majority mistake in training. Both lost recall with no FPR improvement on validation. The different before scores reflect two rereads of the original groups on both sides of a changed panel decision. Only the changed items get updated votes. Per-judge results therefore include extra readings only on those panel changes.

A training win requires more fixes than regressions. Three batches had no panel errors to fix, despite individual mistakes. At validation at least one rate must improve. The other can regress by up to three percentage points or one image, whichever is larger. The gate checks drift from the starting policy and applies a paired one-sided sign test at p ≤ 0.10. No reviewer model vetoed a rule. A gain in F1 alone could conceal an unacceptable increase in false alarms.

### What happens if we combine the two drafts?

We separately tested all training winners in chronological order with no selection by validation scores. The combination remained outside the active graph. This diagnostic used four fresh readings in question, rules, rules, question order. The same 200 images appear throughout.

| Majority vote | First pass recall / FPR | Second pass recall / FPR | Mean recall | Mean FPR |
| --- | --- | --- | ---: | ---: |
| Simple base prompt | 96% / 2% | 94% / 2% | 95% | 2% |
| Both draft rules | 89% / 0% | 89% / 1% | 89% | 0.5% |

With 1% AI prevalence in 10,000 images, these rates would imply about 198 versus 50 false alarms, 95 versus 89 catches and 32% versus 64% precision. This is an illustration. There were only 100 distinct real photos. Repeated readings do not increase that number. [Run 19, exact drafts, rechecks and combined trial](../web/cold-start.json).

## Drafter–gate feedback loop

The original drafter already received the prior decision, rule title, aggregate changes in recall and FPR, and fixes and losses. We checked the saved step 2 input for the first rejection. It records one fix and four losses. The new prompt adds earlier training outcomes, the wording of earlier training winners and an instruction to check for unsupported implications. No model weights changed. Memory records are restricted to prior steps and contain no validation images or individual validation labels.

The replay used the first training requests from steps 2–5. Step 1 had no earlier feedback. Each pair shared the same images, labels, confidence scores, cues, history and untouched policy. Only the system prompt changed. Both arms made a fresh draft and a fresh training evaluation. Order alternated. No rule was promoted from this pilot.

| Training reader | Before / 64 | Original feedback / 64 | Expanded feedback / 64 |
| --- | ---: | ---: | ---: |
| Majority vote | 63 | 63 | 63 |
| GPT-6 Luna | 60 | 60 | 61 |
| Gemini 3.5 Flash-Lite | 58 | 59 | 55 |
| Claude Haiku | 60 | 60 | 59 |

Both prompt variants caught 29 of 30 AI images and flagged zero of 34 real photos in pooled panel decisions. Expanded feedback fixed one decision and broke another relative to the original. The pilot cost $0.6002. The original writer prompt reused 43,631 input tokens and the expanded one reused zero. Treat the cost gap as cache-dependent. Keep the original prompt until a larger comparison shows a gain. [Feedback instructions and paired results](../web/drafter-memory.json).

## Larger training batches

### GenAI run 20

We regrouped the same 80 training images into two batches of 40. Requests still contained ten images each. The first rule asked whether lines continued through realistic textures. It gained one training answer (37 to 38) but fixed zero validation decisions and broke five. After rechecks recall fell from 96% to 93% and FPR rose from 1% to 3%. The next batch started at 40/40. Neither new proposal could improve the vote count. No rule was kept. [Three drafts and 11 worker records](../web/cold-wide.json).

| First reading | Recall | FPR | Correct / 200 | Estimated USD |
| --- | ---: | ---: | ---: | ---: |
| GPT-6 Luna (low) | 76% | 4% | 172 | 0.0256 |
| Gemini 3.5 Flash-Lite | 83% | 8% | 175 | 0.0792 |
| Claude Haiku 5.5 (low) | 98% | 4% | 194 | 0.0276 |
| Majority vote | 94% | 2% | 192 | 0.1324 |

Haiku caught 22 more AI images than Luna at the same false positive rate. The panel caught fewer AI images than Haiku alone and flagged two fewer photographs. The first reading and the paired rechecks are different measurements. Rechecking only changed decisions in their original request groups can change the control score.

### MNIST run 14

> Review the image and return the digit in the image (0–9).

This separate study used 80 training images and 200 disjoint validation images with 20 per digit. Ten class names supplied the allowed outputs. There were no handwriting rules. Each judge had to choose one digit. Four three-way ties left the panel without a majority. They count as misses for the reference digit and create no false positive for any digit. We averaged one-vs-rest recall and FPR over the ten labels. A digit has 180 negatives, so these FPRs should only be compared within MNIST.

| First reading | Macro recall | Macro FPR | Correct / 200 | Estimated USD |
| --- | ---: | ---: | ---: | ---: |
| GPT-6 Luna (low) | 96.5% | 0.389% | 193 | 0.0082 |
| Gemini 3.5 Flash-Lite | 95% | 0.556% | 190 | 0.0961 |
| Claude Haiku 5.5 (low) | 84% | 1.778% | 168 | 0.0062 |
| Majority vote | 95.5% | 0.278% | 191 | 0.1105 |

The drafter saw five disagreements and five correct controls in step one, then four disagreements and five controls. Each packet included the images, reference labels, all three confidence scores and their visible cues. In both batches the only panel miss was a tie. Both proposed rules raised training accuracy from 39/40 to 40/40.

| Proposed boundary | Rechecked correct | Fixed / lost | Recall | FPR | Paired p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 vs 9, returning loop or free tail | 192 → 194 | 3 / 1 | 96% → 97% | 0.222% → 0.278% | 0.3125 |
| 6 vs 8, outside hook or crossing | 191 → 189 | 1 / 3 | 95.5% → 94.5% | 0.333% → 0.389% | 0.9375 |

The first gain was too small to pass the paired test at 0.10. The second rule worsened both rates. No rule survived. The strongest individual judge changed between datasets. The development results do not demonstrate a general benefit from the panel or prompt optimization. [Prompts, confusion matrices and 15 worker records](../web/digit-start.json) · [Offline verification](../scripts/build_digit_start.py).

## Next evaluation

Keep the existing 200 for development. For a future low-FPR check, freeze the baseline, candidate and decision criteria before using 500 distinct real photos plus a separate AI sample. Even 500 real photos yields only five expected false alarms at 1% FPR. Report class counts, paired changes and uncertainty. Use an independent larger sample for a production claim. Keep targeted challenge discovery separate from representative evaluation. Before more drafting, distinguish fixing a majority error from fixing individual dissent and track regressions on initially correct votes. Test a tree from zero and Decisions routing separately.

## Reproduction and spend

On an installation with the frozen development split and trained-model access, choose **Run → Start empty**. The study launcher fixes five 16-image batches, ten images per full API call, the evidence format and the metric gate. [Worker settings](../pipeline/web/study.py) · [Rule contract](../pipeline/experiment/start_empty.py). The public repository excludes raw data and credentials. Offline builders validate private records. They can reproduce the [legacy comparison](../scripts/build_brief_study.py), [cold start](../scripts/build_cold_start.py), [Gemini checks](../scripts/cold_replay.py) and [feedback replay](../scripts/build_drafter_memory.py).

| Activity | Estimated USD |
| --- | ---: |
| Legacy comparisons and stopped runs 17 and 18 | 4.2839 |
| Run 19 including $0.6427 of drafting | 1.5236 |
| Gemini paired baseline | 0.2297 |
| Two-rule diagnostic and fresh controls | 0.4771 |
| Drafter–gate feedback loop pilot | 0.6002 |
| GenAI run 20 including $0.3772 of drafting | 0.9844 |
| MNIST run 14 including $0.1078 of drafting | 0.7405 |

Charges come from token ledgers and price estimates. Archived controls and stopped work are included once. See [the run inventory](../EXPERIMENTS-AND-LEARNINGS.md) for every identifier.

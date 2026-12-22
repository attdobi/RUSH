# How much did the GenAI judge instructions cost us?

**Compare the prompts in Prompt Lab** · **Inspect the drafter** · [Measurements](../web/luna-audit.json) · [Request text](../web/judge-prompts.json)

On December 21, 2026, we held the starting knowledge graph (KG) at v0.1 and changed how the judges read it. On 100 AI images and 100 real photos, the short KG prompt caught 24 more AI images by majority vote than the detailed prompt. Each flagged one real photo. A repeat through the updated worker caught 21 more than the detailed prompt and flagged two more real photos. The graph did not grow in this test.

## The same images, five comparisons

Each entry gives **recall / false positive rate** in percent. A point is one image of that class. Higher recall finds more AI images. Lower FPR avoids flagging real photos. Each judge made 20 calls in the same mixed order with 10 images per call. All three voted on all 200 images. Agreement by any two determined the panel label.

| Standard API judge | No KG | Detailed KG | Short KG | Short KG repeat | Short with evidence |
|---|---:|---:|---:|---:|---:|
| GPT-6 Luna, low | 77 / 4 | 39 / 1 | 78 / 4 | 74 / 3 | 72 / 0 |
| Gemini 3.1 Flash-Lite | 89 / 20 | 75 / 16 | 84 / 21 | 84 / 21 | 76 / 18 |
| Claude Haiku 5.5, low | 99 / 3 | 80 / 3 | 95 / 2 | 90 / 3 | 97 / 5 |
| Majority vote | **95 / 4** | **70 / 1** | **94 / 1** | **91 / 3** | **90 / 3** |
| Panel correct out of 200 | 191 | 169 | 193 | 188 | 187 |

The short prompt beat the detailed prompt on recall for all three judges. Luna and Gemini gained false alarms as well, which matters for trust and safety. Compare every judge and both rates before adopting a policy. The short KG panel went from two more correct than the direct question to three fewer on repeat. These data do not establish an advantage for the KG over the direct question, or a gain from automatic prompt optimization (APO).

### What the prompts ask

- **No KG** asks if each image was AI-generated or a real photograph. The model returns the request-local image ID and binary label. It sees no examples.
- **Detailed KG** restricts evidence to the graph, bars outside priors and asks for a primary node, explanation, citations, verbatim quotes, confidence, difficulty and a boundary flag. Two v0.1 clauses direct uncertain cases toward a negative label. The instructions already required a choice.
- **Short KG** asks “Analyze this image and the knowledge graph. Assign a label, gen_ai or not_gen_ai.” The same graph follows. The system handles grouping and the two-field JSON reply. Each ID is local to its request. There is no class quota. The new worker rejects malformed replies, duplicate keys, missing IDs and invalid labels. A transport error stays a missing response and cannot become a vote for real.
- **Short with evidence** asks for the more likely origin, a brief explanation and supporting evidence. On Luna, 198 of 200 replies quoted text found in the cited primary node. Quoting text does not establish why the model decided.
- **Question + KG** attaches the graph to the direct question without telling the judge to apply it. This separate comparison produced 78 / 3 for Luna, 77 / 18 for Gemini, 96 / 3 for Haiku and 91 / 3 for the panel. A model could ignore the attached text.

## Why investigate Luna?

The [historical direct Decisions result](zero-shot-baseline.md) of 74 / 0 used a different working benchmark. The 81 / 27 result used a tuned soft tree score. Neither is a direct comparison to the standard API. On the current development images, Luna Decisions returned 72 / 0 with one image per request and the original 0.50 cutoff, with no routing. All other comparisons here used the standard APIs.

In the original batch-size study, Luna returned 36 / 1 and assigned the authentic photo node to 53 of 64 misses. In the fresh detailed run, the same node accounted for 50 of 61 misses. The source directory, binary field and manifest agreed for all 200 labels. Every prepared image hash matched across judges. This checks mapping and identity. The dataset labels have not been independently re-adjudicated.

| Luna diagnostic | Recall | FPR |
|---|---:|---:|
| Detailed prompt, policy prefix caching enabled | 39% | 1% |
| Identical wording, no cache reads or writes | 42% | 1% |
| Allow learned visual knowledge | 47% | 3% |
| Also remove two defaults toward real | 56% | 0% |
| Append a direct reminder after the detailed prompt and KG | 54% | 1% |
| Short question before the graph, repeated | 75% | 3% |
| Same short question after the graph | 78% | 3% |

The explicit cache comparison read 136,760 tokens across 20 calls with caching enabled and zero with it disabled. Both detailed configurations peaked at 19,201 input tokens per request and used under 2,200 output tokens against a 20,000 output limit. All 460 standard API requests in the diagnostic finished normally. No API error or unanswered label explains the drop. The [OpenAI caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) describes explicit mode with no breakpoints. The service reuses input computation and generates a fresh answer.

A short question plus the same long graph recovered much of the recall. Wording, the evidence burden and the conservative rules are plausible factors. This comparison does not isolate any single mechanism or prove an attention failure. Reordering the question made a small difference in one repeat. The richer prompt experiment preserved citations at a cost in recall relative to the short KG, and remains a candidate for a controlled replication.

## How to reproduce and interpret the audit

The fixed development schedule has 80 training images and 200 disjoint validation images. Only those 200 validation images were judged here. We checked the split fingerprint, source polarity, prepared bytes and per-request order, used whole images, kept the reserve closed and selected no new threshold. The individual experiments share images, so 5,400 answers are still only 200 cases. The comparisons are exploratory. Record runs by UTC ID even when the local date differs.

The [offline builder](../scripts/build_luna_audit.py) verifies the private evidence, aggregates by model and reconstructs majority votes. The 24 diagnostic passes used the existing provider adapters with prompt and response format changes. Their 660 requests cost an estimated $1.0617. A final independent invocation of the integrated bulk worker returned 600 labels in 60 requests at $0.1253. The JSON separates this repeat under `release`. Costs are estimates from recorded usage. Individual images, votes and local evidence stay private.

## What changed in the learning loop

New hosted GenAI studies use `kg-label-v1` throughout training, draft screening, validation and rechecks. The Run page selects it for the three supported judges. Choose the detailed prompt in custom settings to compare against the historical workflow. The command line accepts `--judge-prompt kg-label-v1` for experiments and `--prompt-version kg-label-v1` for bulk work. Standalone historical defaults and MNIST are unchanged. The study uses majority errors first because the compact judge has no confidence or node attribution. It disables saved verdict reuse. Each proposal and gate still records its outcomes. There is no fabricated explanation for a label-only vote.

Runs 14–16 already used numerical gates. The old writer asked for at least three mistakes with a shared cue while the focused schedule paired two unmarked historical misses. A separate opt-in `--contrastive-drafter` mode for focused one-rule experiments marks targets and correct controls, checks current votes and distinguishes training feedback from validation summaries. The revised writer has been checked offline only. The recall and FPR gate stays fixed. Next compare repeated unchanged-policy readings against one targeted rule at a time, with the same reader prompt, batches and controls on both sides. Freeze the policy and reader before opening a fresh benchmark.

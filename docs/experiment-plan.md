# Do learned rules improve decisions?

**22 December update.** The planned comparison of four batches of 20 against two batches of 40 has run, as [GenAI runs 12 and 13](kg-schedules.md). Neither kept a rule. Every new study now starts from the plain question at `v0.0`, and the standard Gemini judge is 3.5 Flash-Lite. Mentions of `v0.1` and 3.1 Flash-Lite below describe the studies as they ran. [Results for 20 to 22 December](RESULTS-2026-12-22.md) · [Technical reference](TECHNICAL-REFERENCE.md)

**21 December update.** [The matched tree and graph checks](tree-growth.md) found no retained improvement over the simple controls. Keep the benchmark locked. The next comparison should preserve the direct question as a fallback and test narrow exceptions on development data.

**The pilot has not established a repeatable gain.** The next experiment asks whether a policy edited from labeled examples helps the same reader catch more errors on unseen cases while keeping false alarms under control. The protected test stays closed until the comparison is frozen.

## Why a clearer policy might transfer

A policy can define a missing boundary, resolve two conflicting instructions or cover a case reviewers were left to guess. State which problem an edit addresses, the visual relationship that matters, a counterexample and the expected decision change. A rule that merely fits one reader’s habits may not transfer.

Pair the starting and edited policies on the same examples for each AI reader. Test transfer to a model excluded from drafting and selection. In a separate human evaluation, randomize policy versions across blinded reviewers and balance example difficulty. Use independent reference labels. Report agreement, errors, time and uncertainty separately for each group. Agreement alone can rise while accuracy falls. A claim that every reader benefits requires reader-level evidence, including uncertainty about any regression. Human transfer is untested here.

## Keep the comparisons separate

| Question | What changes | What stays fixed |
| --- | --- | --- |
| **Did we learn?** | Starting policy → retained policy | Reader, API, image set, call grouping, thresholds and scoring |
| Does a policy help at all? | Direct question → starting or retained policy | Reader, API, examples, output format and call grouping |
| Do stronger priors help? | A local cue → a rule explaining the visual relationship and when it breaks | Training evidence, model, evaluation and budget |
| Does the representation matter? | The same rules in a KG or a tree | Rule content and reader. Report different API implementations separately. |
| Can routing save money? | Full KG → selected nodes | Reader and policy. Count the router in cost, latency and error rates. |
| Does changing a cutoff help? | Decision threshold alone | All prompts, rules and stored scores |

A direct question through Decisions and one through a standard model API are separate controls. The standard model generates a label and explanation. The Decisions reader returns choices or scores. A stronger KG result with different readers cannot establish a structural advantage.

## Cold-start milestone and next evaluation

[GenAI run 20 and MNIST run 14](cold-start.md#larger-training-batches) both completed two steps of 40 from zero rules. Neither graph grew. Keep judge-level results alongside the vote. The next tree comparison should begin with no learned splits, use only development examples for growth and compare each model against its own simple question on matched inputs. A tree that changes the API, request grouping or output contract needs a separate direct-question control.

[GenAI run 19](cold-start.md) tested the simple base prompt, two training winners, and an expanded drafter–gate feedback loop. No rule was retained. Three batches had 16/16 majority decisions correct at the outset. Measure each judge’s errors in addition to majority accuracy before running more prompt optimization. Keep the 200-image development gate and existing tolerances fixed.

For a separate FPR pilot, lock the rules first, then use 500 previously unseen real photos plus a separate AI sample for recall. Record repeated readings separately and estimate uncertainty on distinct images. Targeted difficult examples belong in development. This expansion has not been run. Keep the protected benchmark closed during iteration.

## Previous development comparisons

[Runs 12 and 13](kg-schedules.md) produced six edits. Two passed training and neither passed validation. The [controlled rechecks and paired drafter study](repeatability.md) found substantial variation with unchanged rules. Keeping the same groups of ten did not give enough evidence to keep either edit. Preserve the existing gates.

**[Focused image comparison completed](anchor-study.md).** The three conditions used matched text and changed only the attached evidence. Seven of 18 drafts changed a header and were excluded before scoring. Three comparable steps remained. Four images per draft looked promising. The separate body-only format check succeeded six times.

**[All six comparisons completed](rule-study.md).** A one-passage edit kept the graph fixed. All 18 drafts could be scored, including both larger batches. The unchanged policy led on both averages. Four images cost less than all selected images, but the earlier advantage on quality did not repeat. A separate eight-image check covered only two training batches.

**[Five-step GenAI run 14 completed](kg-growth.md).** Only one of nine scored drafts improved training decisions. After rechecks, it caught 73 of 100 AI images, down from 75, with one false alarm in both cases. No edit passed. Combining five proposals grew the graph from 17 to 20 nodes. Across three paired readings, mean recall rose from 69.7% to 70.3%, but the false positive rate rose from 1% to 3%. False alarms increased every time. The panel used the original image groups for rechecks. The generator saw at most ten difficult examples and five correct ones per batch. The separate replay combined existing drafts without selecting on validation.

**[Mixed versus focused training completed](focused-batches.md).** Three of five focused batches produced a draft that passed training, compared with one of five mixed batches. All four drafts lost recall after rechecks and none reduced false alarms. Both runs kept v0.1. We kept the same image pool, per-step class balance, judge settings, writer prompt and rate gates. Actual cost depends on how many drafts reach validation. Each run received a fresh baseline. Do not infer a training effect from differences that preceded the first edit.

**Next development question.** Test whether explicitly identifying the paired errors helps the writer find a shared rule. Hold the training groups, writer evidence, judge eligibility and request order fixed. Compare the existing prompt with one that asks for a shared explanation and a matched counterexample. Include a repeat of the unchanged policy on the same training groups to measure how often a draft could pass by chance. Keep both rate gates fixed. Keep the benchmark for the frozen final comparison.

### Protocol for the completed schedules and the final evaluation

1. **Freeze roles.** The replacement GenAI plan uses 80 training images and 200 validation images, balanced by class. It excludes earlier training from validation and earlier validation from training. The recorded roles in 23 local experiments show zero reversals against this plan by ID. The builder also checks recorded content hashes. Audit source families, perceptual duplicates and any unlogged exposure before a final study.
2. **Hold inputs constant.** Start from KG v0.1 with Astra medium. Compare four training batches of 20 with two of 40 in the same seeded order. Cap the writer at ten examples needing attention and five correct examples. Keep one changed file and one proposal per iteration. The larger schedule has fewer update opportunities, so compare total calls and dollars alongside quality. Verify actual API grouping from call logs.
3. **Separate the units.** In both schedules GPT-6 Luna low, Gemini 3.1 Flash-Lite and Claude Haiku 5.5 low each read up to ten images per request. The batch of 20 or 40 supplies the examples for a learning iteration. The drafter sees a selection. A Decisions tree can ask several questions about one image together.
4. **Measure change.** Use the same numerical gate for both schedules and log any reviewer veto. Keep the three-percentage-point tolerances with a one-item floor, the starting-policy check and paired rechecks. Re-read an unchanged policy to estimate noise. Report every attempt, including edits that failed on training. No retained change means no new policy to credit.
5. **Probe transfer separately.** For example, a shared shadow direction can be evidence of a consistent light source. A square frame can merely identify how a dataset was assembled. Ask where the proposed relationship could fail on a correctly labeled counterexample. Compare across sources and compositions using full frames. Keep the writer and gate fixed while testing this hypothesis.
6. **Freeze before the final test.** Pre-register the final readers, policies, prompts, cutoffs, image grouping, treatment of missing responses, allowed false-alarm margin and analysis. Score the direct, starting and final policies together once. Report paired corrections and regressions with uncertainty. After a test result informs new development, reserve a different fresh set for any new confirmatory claim.

## Compare 10 and 20 images per request

Run this comparison separately, before crediting any gain to a policy edit. Use the same starting KG, three judges, reasoning settings and 200 development validation images. Freeze their mixed order. Compare adjacent groups of 10 against the same images grouped in 20s. Repeat the unchanged setting to estimate variation, and reverse the order of conditions on a repeat to check for warm caches. Keep the drafter off. Disable answer reuse. Leave the benchmark sealed.

| Images in one pass | Calls per judge at 10 | Calls per judge at 20 | Calls across three judges at 10 / 20 |
| ---: | ---: | ---: | ---: |
| 200 | 20 | 10 | 60 / 30 |
| 500 | 50 | 25 | 150 / 75 |
| 1,000 | 100 | 50 | 300 / 150 |

The larger rows are capacity examples. They require a larger development pool. These counts exclude retries, rechecks, drafting and review. Fewer requests need not halve the bill. Image and response tokens still cost money.

Compare **recall, false positive rate and unanswered count per judge** and for the panel, including which images flipped and paired uncertainty. Report measured dollars, cache reads and writes, wall time and actual request sizes. Treat missing decisions explicitly. A lower bill alone cannot justify changing the default. Decide the acceptable error margins in advance. Freeze one setting per judge for all subsequent direct, starting and optimized policy comparisons.

[Earlier GenAI measurements](FINDINGS-round-one.md#what-we-learned-about-batching-cost-and-noise) used a different prompt. At 10 versus 50 images per request Gemini scored 154 versus 125 right, and Luna 153 versus 144. Gemini cost $0.55 versus $0.57 per thousand images. Neither the old singles nor the interrupted three-judge run establish the quality of the new grouped prompt. The [fixed-policy study](image-batching.md) completed both rounds. Before starting, we required 20 to stay within three percentage points on recall and false positive rate separately for each judge and the majority, with no increase in missing answers and consistent savings in time or cost. Recall fell outside that margin. Keep 10 for all three for the next comparison. The [Haiku follow-up](kg-schedules.md#why-haiku-had-missing-answers) returned all 200 votes after the schema change.

## Preflight for the two schedules

This is the check made before runs 12 and 13.

The GenAI study menu in Run appears only with the frozen development plan and matching portable manifest. Both presets use the numerical gate alone. The API rejects conflicting settings and any request to score a benchmark. The experiment records the split fingerprint, training order, number of drafting attempts and the images per call for each reader. The two dry rehearsals used the same ordered training IDs and no provider calls. Their scores have no evidentiary value.

The [overlap check](../scripts/check_development_overlap.py) verified 280 development image hashes. Among 16,000 training–validation pairs there were zero exact matches and zero pairs within five bits of a 64-bit horizontal difference hash. One pair differed by eight bits. This screen can miss near duplicates. The three source families appear in both groups, so an unseen-source claim still requires a separate split.

| Source | Training, generated / real | Validation, generated / real |
| --- | ---: | ---: |
| Midjourney | 13 / 14 | 36 / 36 |
| sdv1_4 | 13 / 13 | 33 / 33 |
| wfir | 14 / 13 | 31 / 31 |

Before interpreting any gain, verify call grouping in the saved provider logs and measure repeatability with an unchanged prompt. The two schedules change both examples per update and the number of opportunities to edit. Report results as a schedule comparison.

## Read the evidence by dataset

**GenAI images.** Report AI images caught out of all generated images and false alarms out of all real images. Inspect the paired changes behind both. In KG run 8, four of five edits passed training and zero passed numerical validation. The reviewer agreed each time. One candidate went from 22 to 23 catches out of 50 with zero false alarms on 50 photos. It did not clear the paired check. No benchmark call was made for that run.

**MNIST digits.** Report per-digit confusions, macro recall and macro false positive rate. The pilot’s run 13 retained its starting policy. Its reused starting score provides no independent estimate of improvement.

**Evidence status.** The repeatedly viewed 200-image sets are exploratory. The historical runs are evidence about failure modes and implementation, not estimates of final test gains. The 20-versus-40 schedule ran on 21 December as [runs 12 and 13](kg-schedules.md) and kept no rule. No expansion of the image pool or larger paid study is implied.

[Iteration evidence and gate logic](drafter-and-gate.md) · [Aggregate counts](../web/apo-comparison.json) · [Experiment history](../EXPERIMENTS-AND-LEARNINGS.md)

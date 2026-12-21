# Are training images worth sending to the GenAI drafter?

**Keep a small, labeled sample for the next experiment.** Images added about 11 cents per new draft under matching cache assumptions. Across six pairs they improved average panel recall by 2.3 percentage points and reduced the false positive rate by 0.3 points. One pair accounted for 11 of the 14 additional catches. Both policies in that pair included a model-specific comment visible to the judges. Without it, the difference was just three catches across five readings of the same 100 AI images, with nine false alarms in each condition. That is weak evidence for paying to send the whole batch.

[Aggregate data](../web/repeatability.json) · [Run ledger](../EXPERIMENTS-AND-LEARNINGS.md) · [Original schedules](kg-schedules.md). The interactive plots are in **Results → GenAI → Findings**.

![Fresh drafts cost about 15 cents with text and 26 cents with images. One of six pairs accounts for most additional catches.](drafter-pairs.svg)

## What changed in each pair

We reconstructed the original pre-edit instructions, policy, reference labels, votes, explanations and prior feedback for runs 12 and 13. For each of six steps, GPT-6.3 Astra (medium) wrote two new drafts with the same one-file budget. One used the complete text packet. The other used the same information plus image headers and the corresponding full frames. We alternated which version was written first. The original history, including any downweighting of unreliable votes, was held fixed within pairs. Later prompts inherit feedback from the earlier visual runs. This is a comparison of individual draft opportunities, not two independent learning trajectories.

The original 80 training images supplied **69 attachments from 56 distinct images** across six drafts, averaging 11.5 per draft. Each packet labeled the correct class and separated the hard cases from five explicitly correct examples. The 39 hard cases included 35 split votes and four unanimous errors. The full panel had a wrong majority on 13 of those 39. The other 26 had an individual judge error and a correct majority. The writer saw 13 of the 15 training majority errors. Validation and protected images were excluded. Aggregate feedback from earlier development checks could appear in the packet.

The standard API judges always saw the validation images. They used the same mixed groups of ten and the generated policy. Each candidate received one complete pass across the same 100 generated images and 100 real photos. We bypassed training selection to score all drafts. We neither accepted any draft nor opened the separate benchmark. A failed Luna response left one attempt with 590 of 600 votes. We excluded the entire attempt, paid for it and repeated the same policy in full.

| Source | Hard + correct | Majority errors shown / available | AI caught per 100, text → images | False alarms per 100, text → images |
|---|---:|---:|---:|---:|
| Run 12 step 1 | 4 + 5 | 1 / 1 | 68 → 69 | 2 → 0 |
| Run 12 step 2 | 8 + 5 | 5 / 5 | 67 → 78 | 3 → 1 |
| Run 12 step 3 | 3 + 5 | 2 / 2 | 74 → 74 | 2 → 2 |
| Run 12 step 4 | 4 + 5 | 1 / 1 | 74 → 73 | 2 → 2 |
| Run 13 step 1 | 10 + 5 | 3 / 4 | 73 → 73 | 1 → 4 |
| Run 13 step 2 | 10 + 5 | 1 / 2 | 74 → 77 | 2 → 1 |

| Reader, mean across pairs | Recall, text → images | False positive rate, text → images |
|---|---:|---:|
| Majority | 71.7% → 74.0% | 2.0% → 1.7% |
| GPT-6 Luna (low) | 40.3% → 43.7% | 1.5% → 1.3% |
| Gemini 3.1 Flash-Lite | 76.5% → 74.8% | 19.8% → 19.3% |
| Claude Haiku 5.5 (low) | 77.8% → 77.7% | 2.8% → 3.3% |

Only Luna improved on both rates. Majority results can hide a regression for an individual reader. The five-pair sensitivity check gives 72.6% → 73.2% recall and 1.8% → 1.8% false positives. It was chosen after inspecting the drafts. Sampling variability, writer variation and overlapping examples limit these findings. Repeated readings of 200 images do not create 1,200 independent observations.

## Cost per draft

| Pricing scenario | Text | Text + images | Difference |
|---|---:|---:|---:|
| New draft, shared instructions cached | $0.1472 | $0.2566 | +$0.1094 |
| All tokens at ordinary rates | $0.1368 | $0.2244 | +$0.0875 |
| Recorded replay with unequal cache reuse | $0.1472 | $0.0330 | −$0.1142 |

The six original visual drafts cost an estimated **$1.5568**, averaging **$0.2595**. For a fresh draft, the matched estimate uses the text arm's 1,887 cached instruction tokens, three ordinary tokens and cache writes for the remaining input. Cache writes can cost more than ordinary input. The replay reused 151,075 of 151,093 visual input tokens. Its apparent discount would disappear with new images. The extra 65,506 input tokens include headers. Differences in output length are included. The added cost averaged about $0.0095 per attachment under the matched assumption, not a fixed image tariff.

All prices use recorded tokens and repository rates. The new work cost an estimated **$5.1250** including **$1.0813** for all 12 new drafts, **$1.2032** for six policy rechecks and **$2.8405** to grade drafts including the incomplete attempt. Original charges are separate.

## Does keeping the original groups stabilize validation?

The unchanged starting policy caught 70, 76 and 73 AI images with three, one and zero false alarms respectively. Pairwise disagreements were 12, 16 and 14 out of 200. In run 12 both edits initially changed 15 panel decisions. The historical gate reassembled them in groups of ten and five. We took the original reading plus two new full readings per policy in the original groups. We combined readings within each judge and then took the majority across judges.

| Run 12 edit | First reading | Regroup the 15 | Keep original groups, update only the 15 | Update all 200 |
|---|---:|---:|---:|---:|
| Step 2 · Physical continuity | 11 fixes / 4 new errors | 0 / 1 | 4 / 2 | 6 / 2 |
| Step 3 · Stylized images | 9 / 6 | 3 / 1 | 2 / 2 | 3 / 3 |

With the original groups, step 2 moved from 72 to 74 catches at one false alarm. Repeating the full set gave 73 to 77 at one false alarm. One-sided paired sign tests gave p = 0.344 and p = 0.145 respectively, both above 0.10. Step 3 had no net gain. The two recheck designs were run at different times. We cannot isolate grouping from judge variability. Keep the existing recall, false positive and evidence thresholds.

The custom launcher can retain the original groups of ten. The CLI flag is `--gate-reask-original-groups`. Only cases where panel correctness changed are rescored. At two extra readings per policy with three judges, regrouping requires 24 requests per edit. Preserving ten affected groups for step 2 would take 120 requests and eight groups for step 3 would take 96. Allocating the recorded full-pass charges to those groups gives about $0.405 and $0.318 versus $0.062 each for the historical rechecks. These are subset estimates included in the full readings. Never add them to the bill a second time.

## Quality checks and next test

The original step 2 and both new versions mentioned a specific judge in HTML comments, which the policy loader passes to readers. Both new versions also proposed a node without a matching parent edge or recognized decision section. Four other drafts duplicated a coverage key. Altogether two text drafts and four image drafts had structural issues. The scores measure what judges read. None qualifies as an approved graph update. The revised writer instructions keep diagnostics out of policy content and require consistent metadata. A prompt alone cannot enforce those constraints.

Before another growth study, validate graph links and duplicate keys automatically. Test a smaller set of majority mistakes with closely matched correct examples against the current selection and text alone. Repeat drafts and unchanged policies, report each reader's recall and false positive rate, and keep the benchmark sealed until selection ends.

For a local audit, `scripts/replay_drafter_inputs.py` reconstructs the two inputs from redacted messages. `scripts/build_repeatability.py` verifies the split, training paths, labels, image identities, original group membership, policy digests, charges and completeness against local run ledgers. It generates the aggregate JSON offline. The public records omit prompts, examples, per-image votes and credentials.

# Did a larger training batch improve the knowledge graph?

**Neither schedule produced a verified policy improvement.** The writer proposed six edits. Two passed training, neither passed validation, and both runs ended with the original KG v0.1. We did not rerun an unchanged final policy or score the benchmark. The final scores therefore reuse the corresponding starting passes.

| Run | Training schedule | Proposals reaching validation | Kept | Start and final catches / 100 | False alarms / 100 | Estimated USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12 | Four groups of 20 | 2 of 4 | 0 | 70 | 3 | 1.91348 |
| 13 | Two groups of 40 | 0 of 2 | 0 | 73 | 1 | 0.99765 |

The difference between 70 and 73 catches was present **before training**. It cannot be attributed to the batch size. The 40-image schedule also had fewer drafting opportunities and paid for no candidate validation passes.

## Which edits advanced

The first two numbers in each row count training decisions corrected and newly wrong. The input columns count images actually attached to the writer request, confirmed from the redacted request records. The writer saw votes, text, labels and examples from the current training group. Later steps also received prior edit outcomes and aggregate gate feedback. Validation images stayed out of the writer requests.

| Run · step | Proposed rule | Fixed | New errors | Challenging images | Correct controls | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 12 · 1 | Trace edges at attachment points despite realistic lighting | 0 | 1 | 4 | 5 | Stopped in training |
| 12 · 2 | Add a child node for physical continuity at junctions | 1 | 0 | 8 | 5 | Initial gain disappeared on recheck |
| 12 · 3 | Check repeated forms in stylized and rendered scenes | 1 | 0 | 3 | 5 | Small gain did not pass the sign test |
| 12 · 4 | Compare repeated details against the structure of the whole object | 0 | 2 | 4 | 5 | Stopped in training |
| 13 · 1 | Check whether texture hides a broken physical connection | 2 | 4 | 10 | 5 | Stopped in training |
| 13 · 2 | Compare repeated textures at the same focus, accounting for retouching | 0 | 0 | 10 | 5 | No majority changes in training |

The two first drafts found a similar physical relationship. Their training groups overlap by design. This recurrence is worth examining and does not establish independent convergence.

## What was held fixed

After the Haiku reliability check, we ran two independent GenAI development schedules with the same KG v0.1 and the same 80 training images in the same order. The 200 validation images comprised 100 generated images and 100 real photos. All 280 images were distinct by content. The protected benchmark stayed closed. See the [study plan](experiment-plan.md) and [aggregate run records](../web/kg-schedules.json).

| Setting | Both schedules |
| --- | --- |
| Standard API judges | GPT-6 Luna (low), Gemini 3.1 Flash-Lite and Claude Haiku 5.5 (low) |
| Grouping | Up to 10 images per judge request. All three judge every image. No saved answers. |
| Writer | GPT-6.3 Astra (medium), one draft and one proposed node change per step |
| Writer inputs | Current policy, prior edit feedback, a proposed focus based on node impurity, up to 10 challenging examples and five correct examples with votes, labels and images |
| Training check | Require more corrected decisions than new mistakes, within separate recall and false positive limits. |
| Validation | Require an improvement on at least one rate and protect both rates against the current and starting policies. Allow a drop in recall or a rise in false positive rate of at most three percentage points, with a one-image floor. Check the balance of fixes and new errors with a one-sided sign test at 0.10. No reviewer veto. |

**What differs.** Four groups of 20 give the writer four opportunities to propose an edit. Two groups of 40 give it two opportunities and more examples to choose from at each step. The comparison changes both the training group size and the number of edits. Each schedule ran once. It cannot isolate a causal effect of group size.

The runs overlapped in time. They used independent candidate directories and separate starting measurements. Simultaneous requests and warm caches can affect cost and timing. We invoked the same study presets and worker as the site's launcher from the isolated research checkout. See **GenAI → Results → Findings** for the public summaries. The detailed image and agent records remain private.

## Why Haiku had missing answers

Earlier single-image calls could retry a malformed response. A grouped call has to return an entire array with unique local image IDs. The first grouping experiment lost three groups in one pass. Each of those responses used fewer than 4,000 of the available 20,000 output tokens. The log shows that the parser did not receive the expected array. It did not retain the failed text, so we cannot identify the exact syntax error.

The [Claude structured output format](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) lets RUSH specify a JSON schema while keeping low reasoning effort. Haiku 5.5 must use the current dataset's labels. For grouped requests, RUSH requires an array of decisions with local image IDs. It still checks each ID and label before a vote counts. Interrupted or malformed batches retain their bill and a fixed failure category. No fallback turns them into individual API calls.

We repeated all 20 groups of ten with the same KG and image order. Haiku returned **200 usable votes out of 200** at an estimated **$0.06344**. Three of these groups had lost all 30 votes in the earlier pass. This checks delivery and parsing. One clean pass cannot establish a permanent fix or better classification accuracy.

## What repeated readings changed

The two unchanged starting passes disagreed on 13 of the same 200 validation images with identical groups. Nine decisions were correct only on the second pass and four only on the first. This is a direct observation of variability in the panel. Two readings are insufficient to estimate a reliable noise threshold.

![First pass fixed eleven decisions and introduced four errors. On recheck fourteen decisions agreed and one new error remained.](kg-recheck.svg)

**Step 2 in run 12.** The writer proposed a new node for physical continuity at visible junctions. The first full pass looked promising for every judge. The gate checked the 15 images where the majority changed twice more under each policy, then took each judge's majority across its three readings before combining judges. The other 185 images kept their first readings.

| Judge | AI caught, first | False alarms, first | AI caught, rechecked | False alarms, rechecked |
| --- | ---: | ---: | ---: | ---: |
| GPT-6 Luna (low) | 38 → 46 | 3 → 1 | 37 → 44 | 2 → 1 |
| Gemini 3.1 Flash-Lite | 76 → 77 | 21 → 16 | 78 → 76 | 20 → 16 |
| Claude Haiku 5.5 (low) | 76 → 80 | 7 → 4 | 77 → 78 | 6 → 3 |
| **Majority** | **70 → 76** | **3 → 2** | **74 → 73** | **1 → 1** |

Each arrow compares the current policy with the proposed edit. The selection of images for rereading came from the majority decision. Individual judges can disagree outside that subset. Even a judge that improved on both measures need not change the panel's verdict on the same images.

**Step 3 in run 12.** The writer proposed checking repeated shapes and attachments in game renders or stylized art. The rechecked majority caught 69 → 71 with one false alarm on both sides. Three predictions improved and one became wrong. The one-sided sign test gave p = 0.3125, above the preselected 0.10 cutoff. A two-image net gain with just four changes was too small to rely on.

**Interpretation.** The two checks above do not suggest widening the false positive tolerance. In step 2 both rates were flat or worse after rechecking. In step 3 the direction was favorable but the change was uncertain. A complication is that the 15 cases were reassembled into requests of ten and five, changing the neighboring images. The [follow-up on the same validation images](repeatability.md) preserved the original groups, measured variation with an unchanged policy and compared text-only drafts with drafts grounded in images.

# What the drafter sees and who keeps an edit

A proposal can stop at three different points. The training screen tests whether it fixes examples used to write it. A numerical gate tests the change on separate validation images. An optional reviewer checks the quality of the rule. The reviewer cannot rescue a failed numerical check in the standard mode.

```mermaid
flowchart TD
  A[Label a training batch] --> B[Select errors, split votes and successes]
  B --> C[Check text, labels and image attachments]
  C --> D[Draft one KG edit or propose tree questions]
  D --> E{Pass training checks?}
  E -- No --> F[Record why and revise or skip]
  E -- Yes --> G[Compare both versions on the validation set]
  G --> H[Recheck changed decisions and count gains and losses]
  H --> I{Recall and false alarms pass?}
  I -- No --> F
  I -- Yes --> J{Reviewer veto in agent mode?}
  J -- Yes --> F
  J -- No --> K[Keep the new policy]
  K --> L[Freeze the final policy before benchmark scoring]
```

## Who sees which images in the fixed GenAI KG study?

Both schedules start at v0.1 and use the same 80 training images in a fixed order. Each judge reads **every image in the current batch**. GPT-6 Luna (low), Gemini 3.1 Flash-Lite and Claude Haiku 5.5 (low) each receive 10 images per full request.

| Training schedule | Requests per judge for one training pass | Maximum examples sent to the drafter per iteration |
| --- | ---: | ---: |
| 4 iterations of 20 images | 2 | 10 with errors + 5 correct |
| 2 iterations of 40 images | 4 | 10 with errors + 5 correct |

The larger batch gives the selector more examples to choose from. It also halves the number of opportunities to edit the policy. The comparison measures both effects together.

**Which examples reach the drafter?** The selector looks for the KG node with the most weighted errors among nodes at least two judges cited in wrong answers. It can fall back to one judge. It prioritizes mistakes and correct examples citing the target, then fills remaining slots from the batch. One wrong vote qualifies an image even if the majority was right. A correct example requires at least one decisive vote and no wrong votes. Abstentions and excluded judges do not count. Some batches supply fewer examples. With no eligible error, the iteration skips drafting.

**What reaches GPT-6.3 Astra (medium)?** Each selected example includes its full prepared image, reference label and judge votes with confidence and short explanations. The drafter also receives the policy, the training error mix and aggregate feedback on prior edits. Each live cycle’s `drafter_evidence` records attachment counts and how often judges split, all missed or all agreed with the reference. These checks establish what the client assembled. They cannot show which cues the model used.

**How does feedback affect the next edit?** Each iteration allows one draft changing at most one file. All three judges screen the candidate on the full training batch. A passing draft advances to a numerical gate on 200 separate validation images. There is no reviewer agent in this study. The drafter gets the gate rule and current recall and false positive rate, starting with the baseline. Later drafts can see earlier decisions, reasons, corrections and regressions, including failed training screens. Validation images and individual validation answers stay out of the draft. Repeated feedback makes validation part of development. Reserve the protected benchmark for a frozen comparison.

[Study settings](../pipeline/web/study.py) · [Training order](../pipeline/experiment/split_plan.py) · [Node selection](../pipeline/experiment/purity.py) · [Attachment checks](../pipeline/drafter_evidence.py)

## What happened in GenAI KG run 6

The archived requests for `exp-20261220T203715-1b5796` contain 69 image attachments across the six selected batches. Each decoded image matched the prepared training file next to its label. This counts the selected examples once per iteration. A retry can send an example again.

| Iteration | Both judges wrong | One wrong, one right | Both right | Images |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0 | 7 | 5 | 12 |
| 2 | 1 | 5 | 5 | 11 |
| 3 | 2 | 5 | 5 | 12 |
| 4 | 3 | 5 | 5 | 13 |
| 5 | 1 | 3 | 5 | 9 |
| 6 | 0 | 7 | 5 | 12 |
| **Total** | **7** | **32** | **30** | **69** |

Thirty-two of 39 examples marked for correction already had a correct judge. The old prompt told the writer the panel got them wrong. All 30 examples to preserve were real photos. An image appearing in the request establishes delivery to the client. It cannot establish what influenced the model.

The first group of edits (iterations 1, 3 and 4) corrected four cases and broke seven after rechecks. Recall fell from 40% to 37% with zero false alarms. The next group (5 and 6) corrected five and broke five. Recall stayed at 41% with zero false alarms. The comparison re-reads both versions on the cases that changed, so an unchanged policy can have different measured starting rates. Neither group had a net gain. Looser tolerances alone would not fix that. The run used the numerical rule alone. Grouping edits also means no single node deserves all the credit or blame.

## How the two writers work

| Step | Knowledge graph (KG) | Decision tree |
| --- | --- | --- |
| Choose where to work | In impurity mode, rank training nodes by weighted errors from judge citations. Treat citations as clues to investigate. | Choose an eligible mixed leaf by weighted impurity. Depth, leaf count and sample support constrain eligibility. |
| Give the writer context | Current policy, vote labels, confidence, up to 400 characters per justification, reference answers and training examples. Feedback adds aggregate gate rates, the error mix and up to eight past edits. | Path, class counts, contrasting examples, previously tested questions and measured separation and agreement. Feedback now includes branch support, required gain and chance threshold. |
| Propose a change | Modify, narrow, add or remove policy text. The new pilot limits an iteration to one changed file and evaluates it separately. | Ask observable yes/no questions. A Decisions reader can answer several questions per image. Code follows the answers to a label. |
| Test on training data | The screen requires more fixes than regressions and enforces rate limits. A failed draft can be revised if another attempt is enabled. | Require sufficient support on both branches, impurity reduction and distinct predicted labels. Check chance, agreement and shortcuts as configured. |
| Decide on validation | The numerical gate can be paired with a text reviewer. | This pilot uses the numerical gate alone. |

The graph writer now selects only training examples with decisive votes after exclusions. A split is marked explicitly. In contrast mode, when two or more correct examples are selected and the batch offers a second class, one slot protects that class. A batch without an eligible correct example cannot supply one. Explicit text-only runs remain possible. Visual drafting uses the full prepared frame with no crop. The graph driver checks every required attachment, label and training ID before submission and records counts. The local text log omits the image bytes. The tree driver stops a live visual draft on a missing image.

Feedback now starts with the baseline rates. Later drafts receive the actual paired counts from the gate comparison and the reviewer’s reason when it vetoes a proposal. The optional reviewer gets the proposed diff, training summaries, coverage, aggregate validation results, policy size and the computed rule. It receives no validation images or lists of changed image IDs. The reviewer is asked to flag size, square-frame and file metadata shortcuts. The numerical check remains independent of its explanation.

## What can block an edit

The current research default measures recall and false positive rate (FPR). For GenAI these mean generated images caught and real photos falsely flagged. For MNIST they are macro averages across digits. In a binary panel with the all-item gate, a tie counts as unflagged. Reporting judge coverage separately matters because a tie can conceal a miss.

1. At least one rate must strictly improve. Each rate has an absolute tolerance of 0.03 by default, with a floor of one item’s effect. With 50 real photos, one new false alarm costs two percentage points and two cost four.
2. Apply the limits against both the previous and starting policy. Both rates cannot deteriorate together against the start.
3. Re-read changed cases twice under each policy. Use each judge’s majority across three readings. Require a one-sided paired sign test at p ≤ 0.10. Four gains and zero losses pass this check (p = 0.0625). Three gains and zero losses do not (p = 0.125). Repeated proposals make this a development screen, not a final significance claim.

| Graph mode | Final authority |
| --- | --- |
| `metric_only` | Numerical rule alone |
| `agent` | Numerical rule, plus an optional veto. A missing review falls back to the rule. |
| `agent_only` | Experimental reviewer-only mode. The metric is advisory unless the reviewer fails. |
| `off` | Experimental accept-all mode, subject to basic validity checks |

The Run page starts the graph worker with fixed validation for recall and FPR. The default interface uses the numerical rule alone. Training screens run before validation, including when legacy macro F1 is selected. Rechecks bypass the label cache. The optional reviewer can veto a numerical pass in agent mode. Each experiment and audit download records the selected objective. A requested image attachment is weaker evidence than a verified packet.

Macro F1 can rise when recall improves enough to hide a larger false positive rate. That can increase wrongful enforcement in trust and safety. Always show the two rates alongside cost, latency and coverage. Time and cost are future optimization objectives.

## Why the panel can hide a change

Run 8, iteration 5, had 50 generated images and 50 real photos on validation. The recorded comparison includes two additional readings on cases where the panel changed. Both original and proposed prompts were scored on the same items. The two judges sometimes disagreed, which left the image unflagged by the panel.

| Reader | AI images caught out of 50 | Real photos flagged out of 50 |
| --- | ---: | ---: |
| GPT-6 Luna low | 26 → 28 | 1 → 1 |
| Gemini 3.1 Flash-Lite | 40 → 38 | 7 → 9 |
| Combined decision | 22 → 22 | 0 → 0 |

The candidate helped Luna on these examples while Gemini lost ground. The panel result concealed both changes. The optional reviewer agreed with the numerical rejection. The four validations tell us nothing about how often the reviewer would veto a **passing** proposal. Per-reader results describe development behavior. The rule still gates on the combined decision, and no human judgments were collected in this run.

## How to measure prompt optimization

Compare the same reader on the same prepared images with a direct question, the starting policy and the retained policy. Only the difference between retained and starting policies measures the observed effect of edits. Changing a confidence cutoff is a separate intervention. Reusing the exact starting predictions when no edit survived is one measurement. It supplies no independent evidence about noise.

Report paired corrections and regressions, class-specific catches and false alarms, coverage, elapsed time and cost. A repeat of an unchanged prompt estimates reader variability. Freeze the reader version, batch composition, response format, thresholds, training order and budget in the next controlled comparison. Compare proposed edits from two writers on identical training packets under the same gate. To test the reviewer, replay identical proposals and count vetoes of numerical passes, with an independent check of each rationale.

The pilot uses a repeatedly viewed 200-image benchmark per dataset. Validation is part of development because selection adapts to it. Keep a fresh protected evaluation separate until the comparison is frozen. A tree using Decisions and a KG using standard model calls differ in reader as well as structure.

[Aggregate comparisons](../web/apo-comparison.json) · [Experiment log](../EXPERIMENTS-AND-LEARNINGS.md) · [Graph driver](../scripts/run_experiment.py) · [Graph rules](../pipeline/experiment/__init__.py) · [Tree growth](../pipeline/tree/crank.py)

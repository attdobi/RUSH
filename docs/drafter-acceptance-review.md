# Why drafted rules fail the gate (review, 20 December 2026)

Attila, 20 December 2026: "If only 0.6 of 10 are passing then we're not learning good rules. Might have to revisit the drafter agent and the prompt." This note reviews the drafter of both arms against the evidence so far and sets out what to change and how to measure it. Branch `claude/project-thread-8i5h30` (PR 7).

## Short answer

Most drafted edits fail for reasons in the loop around the drafter, not in its writing:

1. **The drafter does not know the rule it is judged by.** Its prompt says "fix the misaligned samples without regressing the aligned ones". It never hears that an edit is kept only if, on 100 to 200 unseen validation images, one of recall or FPR improves, the other moves by at most 0.03, and more images flip right than wrong beyond chance.
2. **It has no memory.** Each cycle starts fresh. It is not told which of its earlier edits were rejected, or why, so it can retry a direction that already failed.
3. **Its evidence is lopsided.** On Generative_AI the panel's errors are mostly AI images called real, so most anchors push it to call more images AI. That raises false alarms on real photos at the gate, and the gate rejects the edit.
4. **The graph arm sends a single unscreened draft to the gate.** The tree arm drafts three candidates and tests them on training images first. The graph arm drafts one edit and reads it on the whole gate, so a weak draft costs a full gate read.
5. **Each edit rests on a handful of images.** A cycle sees 20 training images and about 6 to 10 errors, and the errors from earlier cycles are dropped.

Two more need checking before they are believed: the graph drafter in the 20 December runs saw no images, and we have not confirmed that the drafter really reasons.

## The gate (unchanged, and already "hard")

Attila, 20 December 2026: "Hard gate for sure. Only allow regression in one dimension (one of the two in this case)." `exp.recall_fpr_rule` does this in both arms (default `--gate-objective recall_fpr`):

- at least one of recall and FPR must strictly improve;
- the other may get worse by at most 0.03 (and never less than one image's worth);
- the same limits hold against the run's start, so small losses cannot add up;
- the wrong-to-right and right-to-wrong flips must pass a one-sided sign test at p 0.10;
- flipped images are read twice more before the decision.

Per step, both rates cannot get worse together, because one must improve. Over several steps they could: each could end up slightly worse than at the start, within 0.03. Since this review the check against the start also refuses a candidate that is worse than the start on both rates, with the reason "both recall and FPR are worse than at the run's start" (`tests/test_experiment.py`). The soft gate on PR 10 (log loss, for the boosted arm only) is opt-in; that arm's default is the hard rule.

## Evidence so far

| Run | Edits tried | Kept | What happened |
| --- | --- | --- | --- |
| Graph arm, 100/100/200 plan, `exp-20261220T053027-ae3254` | 5 | 1 | Old gate. Edits 1 and 2 changed nothing on the images it compared. Edits 4 and 5 raised FPR (0.12 to 0.16 and to 0.22). Edit 3 was kept. |
| Same five edits replayed under today's gate (free, cached answers) | 5 | 1 clean pass | Each edit moved about 10 of 100 gate images, in both directions. The flip check passes edits 1, 4 and 5 and calls 2 and 3 chance. Only edit 1 is a clean replay, because the later edits started from the version that kept edit 3. |
| Tree arm, same plan, `texp-20261220T043111-6391ea` | 2 splits | 2 under the old F1 gate | Both rejected when replayed under today's gate. On the benchmark, false alarms went from 3% to 36%. |
| Tree regrow, depth 6, `texp-20261220T041240-865e4a` | 1 leaf, 3 candidates plus refinements | 0 | Best question (eye reflections) p 0.030 against the 0.017 needed. |

How the graph arm's errors split, measured on 200 development images (Generative_AI, mixed batches): Luna at 10 per call finds 53 of 100 AI images and flags no real photo. Gemini at one per call finds 78 and flags 10. In a 20-image batch (10 AI, 10 real) that is about 5 misses from Luna, 2 from Gemini and 1 false alarm. So roughly 85% of the misaligned anchors the drafter sees are AI images the panel called real.

## Causes, one by one

**1. The drafter is blind to the rule.** It optimizes "fix these anchors" on 20 images. The gate rewards something else: no FPR rise beyond 0.03 on 100 to 200 other images, and a net flip count beyond chance. The packet does not carry the run's current recall and FPR, the tolerance, or the flip test. `exp.gate_rule_text` already states the rule in one paragraph for the gate agent and can go to the drafter too. *Measured: no. Confidence: high (read in the code).*

**2. The drafter has no memory of rejected edits.** The packet holds the policy, this cycle's anchors, `policy_blame` and `judge_health`. It does not hold earlier edits or their gate results (recall and FPR before and after, good and bad flips, nodes touched). The tree drafter does get measured results of earlier candidates at the same leaf (`previous_attempts`); the graph drafter gets nothing like it. *Confidence: high (code).*

**3. The anchors push toward false alarms.** With about 85% misses among the anchors, the easiest fix is "treat cue X as a sign of AI". Real photos with cue X then flip to AI on the gate. Edits 4 and 5 did exactly this (FPR 0.12 to 0.16 and 0.22). The aligned anchors are a random 5 of the batch's correct calls, not the real photos that share the cue the edit will change. *Measured on one run; consistent with the error split above.*

**4. No screening before the gate.** One draft per cycle goes straight to the full gate (about 400 judge reads on gate200). Nothing checks first whether the edit fixes the anchors it was written for and leaves the aligned ones alone. Re-reading the 20 training images under a candidate costs about 40 judge calls. *Confidence: high (code); cost from the measured per-call prices.*

**5. Thin evidence.** 20 training images per cycle and 6 to 10 errors. A rule built from two or three images rarely carries over to 200 others. Errors from earlier cycles are not pooled. *Confidence: medium.*

**6. The graph drafter saw no images on 20 December.** Until `c6ff90e` the graph drafter got only the judges' justifications, cut to 400 characters each, which is the reasoning that was already wrong. It now sees 10 misaligned and 5 aligned images by default. The first run with images is the queued 23 December graph arm. *Confidence: high that it was text only; unknown how much it matters.*

**7. Does the drafter reason?** The drafter is `gpt-6.3-astra-medium`, with 8,000 completion tokens for reasoning plus the full-file reply. An earlier look reported 0 reasoning tokens on drafter calls. The usage record (`pipeline/providers/openai_chat.py`) does not store reasoning tokens, so this is unchecked. *Confidence: low; cheap to check.*

**Tree drafter, the same pattern.** It is told to maximize separation at one leaf, but not that a question routing real photos to an AI leaf breaks the FPR limit. It sees 4 examples per class, so it proposes cues it saw in a few images. Measured for free on the 18 candidates of `texp-20261220T043111-6391ea`, each read on its leaf's training images (details in `docs/DESIGN-impurity-guided-growth.md`, section 11, on PR 10):

- **Separation** (yes rate on AI minus yes rate on real): median 0.16. Only 6 of 18 reached 0.2, and 12 of 18 gained less than 0.02 Gini.
- **Router agreement**: median 0.79, and as low as 0.53 on the outline question that was kept.
- **What was kept**: one subject proxy ("a nonhuman animal is the main subject"). The other kept question, the outline cue, answered yes for 74 of 100 AI images and 60 of 100 real photos on the benchmark.
- **Repeats**: hair or fur was proposed 2 times, eyes on a line 2 times and grain 3 times.

So most tree questions are weak cues that the cheap judges answer inconsistently. The few that pass the training screen do not hold on new images.

## Plan, in order

| Step | Change | Cost | Arms |
| --- | --- | --- | --- |
| A | Put the gate rule (`gate_rule_text`) and the run's current recall and FPR on the gate in the drafter packet. Tell it plainly that any rise in false alarms on real photos above 0.03 is rejected. | none | both |
| B | Give the drafter the run's earlier edits with their outcomes: nodes touched, accepted or rejected and why, recall and FPR before and after, good and bad flips. | none | graph (the tree has part of it) |
| C | Draft 3 candidate edits per cycle, re-read the training batch under each, and send only the best to the gate: the most anchors fixed, no aligned image broken, no new false alarm. | about $0.1 per cycle, saves gate reads on weak drafts | graph |
| D | Pair each misaligned anchor with aligned anchors of the other class that cite the same node, so the drafter sees the real photos its rule would also catch. PR 10's `impurity_focus` does part of this. | none | graph |
| E | Pool misalignments across cycles and require a new rule to rest on at least 3 anchors. Try `--batch-n 50`. | small | both |
| F | Record the drafter's reasoning tokens. Try Astra at high reasoning, or Sol, on one run. | about $1 per run | both |
| G | Tree: give the drafter the FPR limit, per-branch counts of real photos, and the measured separation and judge agreement of questions it already tried. Show it contrastive pairs (a missed AI image beside a real photo from the same leaf). Require 10 or more yes answers and agreement from both judges. Screen 8 to 10 candidates and gate only the best; batch the candidates into one router call per image, as the boosted arm on PR 10 does, or the screen costs one call per candidate per image. | small | tree |

**How to tell the causes apart.** Every cycle already records the gate's rates, flips and reason. Add a per-run funnel to the report:

1. the edit moved no gate image;
2. it moved images but the net is within chance;
3. the net is real but FPR or recall broke its limit;
4. it was kept.

Read on the 23 December runs, the funnel says which step matters most. Step 1 points at weak edits (cause 6 or 7). Step 2 points at thin evidence (cause 5). Step 3 points at the rule and the anchor mix (causes 1 and 3).

## Status

Built on PR 7 (graph arm, default on): A and B as `--drafter-feedback on` (the packet gains `gate_context`, `edit_history` and `error_mix`, and the system prompt gains `DRAFTER_FEEDBACK_GUIDANCE`; `off` keeps the old packet byte for byte), and D as `--aligned-mode contrast` (`random` is the old sample). Each cycle records `drafter_feedback` and `aligned_mode`. An offline rehearsal on the gate200 plan ran three cycles with the history growing 0, 1, 2 rows. Not built yet: C (screening drafts on the training batch), E, F, G. The 23 December graph arm runs PR 7's tip as queued unless Attila decides otherwise. Older acceptance numbers in `data/experiments/` (July 2026, MNIST) came from an earlier loop and a different gate, so they are not compared here.

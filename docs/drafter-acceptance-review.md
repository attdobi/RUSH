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
| Tree arm, gate200.val200 plan, `texp-20261220T063458-d47958` ($2.80, today's gate, drafter with images) | 5 cycles, 15 questions on one leaf | 0 | Cycles 1 to 4: no question passed the split checks on training images (5 gave both children the same label, 6 gained under 0.01, 4 failed the chance check). Cycle 5: "Are the image's width and height equal?" passed them (62 of 68 training AI images square, 55 of 99 real) and the gate rejected it: recall 0.07 to 0.87, FPR 0.00 to 0.41. Aspect ratio is a dataset shortcut, not a content cue. |

How the graph arm's errors split, measured on 200 development images (Generative_AI, mixed batches): Luna at 10 per call finds 53 of 100 AI images and flags no real photo. Gemini at one per call finds 78 and flags 10. In a 20-image batch (10 AI, 10 real) that is about 5 misses from Luna, 2 from Gemini and 1 false alarm. So roughly 85% of the misaligned anchors the drafter sees are AI images the panel called real.

## Causes, one by one

**1. The drafter is blind to the rule.** It optimizes "fix these anchors" on 20 images. The gate rewards something else: no FPR rise beyond 0.03 on 100 to 200 other images, and a net flip count beyond chance. The packet does not carry the run's current recall and FPR, the tolerance, or the flip test. `exp.gate_rule_text` already states the rule in one paragraph for the gate agent and can go to the drafter too. *Measured: no. Confidence: high (read in the code).*

**2. The drafter has no memory of rejected edits.** The packet holds the policy, this cycle's anchors, `policy_blame` and `judge_health`. It does not hold earlier edits or their gate results (recall and FPR before and after, good and bad flips, nodes touched). The tree drafter does get measured results of earlier candidates at the same leaf (`previous_attempts`); the graph drafter gets nothing like it. *Confidence: high (code).*

**3. The anchors push toward false alarms.** With about 85% misses among the anchors, the easiest fix is "treat cue X as a sign of AI". Real photos with cue X then flip to AI on the gate. Edits 4 and 5 did exactly this (FPR 0.12 to 0.16 and 0.22). The aligned anchors are a random 5 of the batch's correct calls, not the real photos that share the cue the edit will change. *Measured on one run; consistent with the error split above.*

**4. No screening before the gate.** One draft per cycle goes straight to the full gate (about 400 judge reads on gate200). Nothing checks first whether the edit fixes the anchors it was written for and leaves the aligned ones alone. Re-reading the 20 training images under a candidate costs about 40 judge calls. *Confidence: high (code); cost from the measured per-call prices.*

**5. Thin evidence.** 20 training images per cycle and 6 to 10 errors. A rule built from two or three images rarely carries over to 200 others. Errors from earlier cycles are not pooled. *Confidence: medium.*

**6. The graph drafter saw no images on 20 December.** Until `c6ff90e` the graph drafter got only the judges' justifications, cut to 400 characters each, which is the reasoning that was already wrong. It now sees 10 misaligned and 5 aligned images by default. The first run with images is the queued 23 December graph arm. *Confidence: high that it was text only; unknown how much it matters.*

**7. Does the drafter reason?** The drafter is `gpt-6.3-astra-medium`, with 8,000 completion tokens for reasoning plus the full-file reply. The small graph run's two drafter calls reported 0 reasoning tokens in 1,611 output tokens, and the tree arm's five drafter calls on `texp-20261220T063458-d47958` wrote 1,007 output tokens in all, about 200 a call. That is too little for a model reasoning at medium effort. Since `ce956c2` the usage record stores reasoning tokens, the effort sent and the finish reason, and each graph cycle's `drafter` record sums them, so the next graph run settles it. *Confidence: medium that it does not reason on this path.*

**Tree drafter, the same pattern.** It is told to maximize separation at one leaf, but not that a question routing real photos to an AI leaf breaks the FPR limit. It sees 4 examples per class, so it proposes cues it saw in a few images. Measured for free on the 18 candidates of `texp-20261220T043111-6391ea`, each read on its leaf's training images (details in `docs/DESIGN-impurity-guided-growth.md`, section 11, on PR 10):

- **Separation** (yes rate on AI minus yes rate on real): median 0.16. Only 6 of 18 reached 0.2, and 12 of 18 gained less than 0.02 Gini.
- **Router agreement**: median 0.75, and as low as 0.53 on the outline question that was kept. Only 3 of the 18 would pass the growth thread's quality screen (10 or more yes answers and 0.7 agreement).
- **What was kept**: the outline cue (cycle 4), which answered yes for 74 of 100 AI images and 60 of 100 real photos on the benchmark, and a subject proxy, "Is a person wearing eyeglasses or sunglasses...?" (cycle 5, on 6 yes samples: 1 AI, 5 real). A screen at 10 yes answers and 0.7 agreement would have refused both: the outline on agreement, the eyeglasses question on its yes count.
- **Repeats**: hair or fur was proposed 2 times, eyes on a line 2 times and grain 3 times.

So most tree questions are weak cues that the cheap judges answer inconsistently. The few that pass the training screen do not hold on new images.

## Plan, in order

| Step | Change | Cost | Arms |
| --- | --- | --- | --- |
| A | Put the gate rule (`gate_rule_text`) and the run's current recall and FPR on the gate in the drafter packet. Tell it plainly that any rise in false alarms on real photos above 0.03 is rejected. | none | both |
| B | Give the drafter the run's earlier edits with their outcomes: nodes touched, accepted or rejected and why, recall and FPR before and after, good and bad flips. | none | graph (the tree has part of it) |
| C | Screen each draft on the cycle's training batch before the gate, and redraft with the measured result when it fails. (Built as a screen plus one redraft; drafting 3 candidates at once is the alternative.) | about $0.03 per screen and $0.35 per redraft; saves a gate read on a failed draft | graph |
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

Built on PR 7 (graph arm, all default on):

- **A and B** as `--drafter-feedback on`: the packet gains `gate_context`, `edit_history` and `error_mix`, and the system prompt gains `DRAFTER_FEEDBACK_GUIDANCE`. `off` keeps the old packet byte for byte.
- **D** as `--aligned-mode contrast` (`random` is the old sample).
- **C** as `--draft-screen on` with `--draft-attempts 2` (`ce956c2`). The judges read the cycle's 20 training images under the draft. It passes when more images went wrong to right than right to wrong and recall and FPR stay within the gate's per-step tolerances (`exp.screen_draft_rule`; no sign test and no start check on 20 images). A failed draft goes back to the drafter as a JSON turn with the numbers and the image ids that moved each way (`exp.drafter_screen_message`). If the last draft still fails, the cycle skips the gate with "no draft passed the training screen". Each cycle records `draft_screen` (every screen, its run id, cost and flips), and the edit history lists failed screens with their training numbers. The batch is the drafter's own evidence, so a pass is necessary, not sufficient.
- **F** (`ce956c2`): OpenAI chat usage stores `reasoning_tokens`, `reasoning_effort` and `finish_reason`, and each cycle's `drafter` record sums them. `--drafter-effort` overrides the effort an id pins. Sol or Astra at high effort is one flag away; neither has been tried.
- **Format cues**: after the tree arm's square-image question, the graph guidance warns against rules about the image file (size, width or height, aspect ratio, resolution, compression, format, metadata) and says the gate rejects them unless they hold on validation. Attila, 16:43 UTC: the gate should reject a pixel-size or square rule "unless it really does help to classify gen_ai_images", so these are discouraged, not banned, and the recall/FPR gate decides. PR 10's tree arms refuse them when they parse them (`drafter_quality.format_cue_reason`); see that thread for whether that becomes a flag. No image cropping (Attila, same message).
- **E, part**: the guidance asks for cues that at least three misaligned samples share. Pooling errors across cycles is not built. With a 100-image training pool and 20 per cycle, every image is seen by cycle 5 anyway, so pooling mostly matters for a larger screen set.
- **Funnel**: every run summary has `drafter_funnel` with the stages `no_edit`, `failed_screen`, `stacked`, `moved_nothing`, `rate_limit`, `chance`, `other` and `kept`, and each cycle's stage (`exp.funnel_stage`).
- **Stacked drafts** (`--stack-size`, default 1; next step 1 below, chosen by Attila at 18:02 UTC, "Do #2"): screened drafts wait in a working candidate, later cycles draft against it, and the gate judges K of them together, so small gains can add up before the sign test. Details in the README ("The graph drafter") and the handoff. Not yet run live.

An offline rehearsal on the gate200 plan ran both paths. With the screen on, the dry-run drafter's no-op edit failed every screen, as it should. With `--draft-screen off`, the gate path ran as before.

Not built: G (the tree drafter; the growth thread owns it on PR 10), pooling (E) and drafting several candidates at once (C's alternative).

Runs:

- The tree arm on gate200.val200 already ran on 20 December (row above), so it was not rerun.
- The graph arm with A to F (`exp-20261220T162612-9bb68d`, `8bf2505`, $5.01) kept 0 of 5. The funnel says chance 5.
  - The screen stopped 3 of 8 drafts, and every gated edit held or raised recall with FPR flat.
  - After the re-asks, though, the net gain was 0 to 5 of 200 images.
  - The drafter wrote 70 reasoning tokens in 8 calls, which confirms cause 7.
  - So the bottleneck moved from bad drafts to small ones.
  - Next, in order:
    1. gate several screened drafts together;
    2. a reasoning drafter (`--drafter-effort high`, or Sol);
    3. a third judge to cut reading noise (Haiku 5.5 low did best per dollar);
    4. measured cues before rules (the cue bank on PR 10).
  - Numbers are in the runbook, section 5.

Older acceptance numbers in `data/experiments/` (July 2026, MNIST) came from an earlier loop and a different gate, so they are not compared here.

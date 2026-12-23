# RUSH experiments

**Does a rule learned from labeled examples improve decisions over the simple question?** Compare the last retained policy with step 0 of the same run. Repeat the comparison for each judge and for the panel. A better panel score alone cannot establish that every reader benefited.

**[Results report for 20 to 22 December](docs/RESULTS-2026-12-22.md)** · [Technical reference](docs/TECHNICAL-REFERENCE.md) · [Standard growth protocol and diagram](docs/standard-growth.md) · [Round-one run log](EXPERIMENTS-AND-LEARNINGS.md) · [Handoff](HANDOFF.md)

## Baseline on 1,000 images · 22 December 2026

**The simple question alone, on 1,000 fresh validation images per dataset.** The three judges answered it twice, the two Decisions models once. This is the score a graph or a tree has to beat, for the same reader. Study `study-20261222T184124-daeee0`, on the site under Run, "Agreed studies". Cost $3.29.

| Reader | Photos right, of 1,000 | AI images caught | Real photos flagged | Digits right, of 1,000 |
|---|---:|---:|---:|---:|
| Haiku 5.5 | 950, then 952 | 97.6% | 7.6% | 863, then 866 |
| Majority of the three judges | 947, then 948 | 93.8% | 4.4% | 955, then 959 |
| GPT-6 Luna | 886, then 867 | 81.4%, then 77.6% | 4.2% | 965, then 970 |
| Gemini Decision 2 | 879 | 80.6% | 4.8% | 945 |
| Gemini 3.5 Flash-Lite | 853, then 863 | 83.8% | 12.8% | 949, then 952 |
| Luna through the Decisions API | 854 | 71.2% | 0.4% | 866 |

Single rates are from the first reading.

- **Answers move by chance.** Luna changed 73 of its 1,000 photo answers when it was asked again, 27 for the better and 46 for the worse. All of the imbalance was on AI images. The changes came in clusters: some requests of ten images had several, most had none or one. The final test of the growth studies is built around this ([how the winner is decided](docs/graph-vs-tree-rule.md)).
- **There is something to learn for Luna.** It got 87 photos wrong both times, 72 of them AI images it missed. The three-judge majority got 40 wrong both times.
- **Two photos have no Gemini answer.** Google refuses them. They count as wrong for Gemini.
- **The Decisions models read the digits with other words,** "Which handwritten digit, 0 to 9, does the image show?". The digits study asks them again with the judges' question, on the same 1,000 digits.
- **Haiku read the digits at 28 pixels here,** alone and in the panel. It now gets them at 224 ([why](#digit-size-test--22-december-2026)), so compare later digit runs with the new baseline that the digits study measures first.

These are validation images, so later runs will choose rules on them. They are not a final test.

## The two growth studies · started on 22 December 2026

**AI photos and digits are separate studies,** each with its own result and next step. Each grows one graph and one tree from the simple question, with the same loop, and ends with 1,000 images that no step has used. [How the winner is decided](docs/graph-vs-tree-rule.md) was written before either ran.

| | AI photos, `genai-growth` | Digits, `mnist-growth` |
| --- | --- | --- |
| Who learns | GPT-6 Luna | Claude Haiku 5.5 |
| Right with the simple question, of 1,000 validation images | 886 | 863 with small pictures. Measured again first |
| Best model with the simple question | Haiku, 950 | Luna, 965 |
| State | Running since 01:04 UTC on 23 December, `study-20261223T010407-cec4bb` | First try stopped, `study-20261223T010408-e5fcc9`, $1.48. Starts again with larger digits for Haiku |

## Digit size test · 22 December 2026

**Haiku could not see the digits properly, and that broke the first digits study.** Each digit went out at its native 28 x 28 pixels. Claude cuts an image into blocks of that size, so a digit was one single visual token, and [its guide](https://platform.claude.com/docs/en/build-with-claude/vision) warns of mistakes below 200 pixels. With a rule in the prompt, Haiku also gave some digits the answer of the picture before them: in 19 to 56 of 174 requests, and never with the simple question alone. All seven drafts were refused, partly for that reason. The study was stopped at growth step 3 of 20.

Haiku read the 1,920 training digits again, with the simple question and with two rules that the study had refused:

| Picture | Simple question | With the rule about eights (first draft) | With the worst rule (third draft) |
|---|---:|---:|---:|
| 28 pixels, as in the study | 1,623 to 1,646 right | not read on all 1,920 | not read on all 1,920 |
| 28 pixels, with an end mark after each picture | 1,634 | 1,649 (+54 / -39) | 1,620 (+33 / -47) |
| **224 pixels, now the standard for Haiku** | **1,792** | **1,819 (+39 / -12)** | 1,796 (+24 / -20) |
| 224 pixels, with an end mark | 1,801, then 1,802 | 1,816 (+32 / -17) | 1,800 (+21 / -22) |

- **Size is the fix.** Haiku goes from 85% to 93% right. An end mark also stops the mix-up, but adds nothing at 224 pixels, so the request stays as it was.
- **There is still something to learn.** 108 digits are wrong in both readings at 224 pixels, and 52 of them are eights. The refused rule about eights now helps. One reading is no proof, so the study has to find that out by itself.
- **Luna keeps the original size.** With the simple question it got 1,867 right at 28 pixels and 1,820 at 224. So only Claude gets enlarged pictures. Gemini and the Decisions models were not tested, and nothing changes for them.
- **The tree's way of asking works too.** Haiku answered two yes or no questions about 600 training digits at 224 pixels, twice, ten digits per request. On "Is the handwritten digit one of 3, 5, or 8?" it got 574 of 600 right both times. Its wrong answers match the digit before about as often as chance (12 of 23, chance 10.5).
- **Luna does not mix up neighboring photos.** Of its 66 newly wrong photo answers under a first draft, 55% matched the photo before. Chance gives 48%, and two readings of the simple question gave 50% and 51%.
- **Cost.** $1.03 for the tests and $1.48 for the stopped study. The tests used training digits only.

## Question format check · 22 December 2026

**A judge needs the same request for a tree's question as for a policy.** With one digit per request and a bare question, Luna said yes to 8 of 100 digits where the answer was no. With ten digits per request and the judges' instructions it said yes to none of them. On photos, two made-up questions about visible faults were answered yes on 8% and 10% of real photos, so a photo question needs care. Trees read by a judge now send ten images per request (`--question-shape judge`, [`question_shape_check.py`](scripts/question_shape_check.py)). Cost $0.43. These were training images.

## Hidden-rule test · stopped on 22 December 2026

**Dropped by the project owner, and nothing from it is used.** Digits were labeled by a rule the judges were not told, and the starting question was "Should this handwritten digit be flagged?". That is not one of our tasks. Study `study-20261222T212455-a7f6e9`, $4.03. Its two trees kept nothing because of the request format above and a training check that was too strict on few images. That says nothing about trees. [Details](docs/graph-vs-tree-rule.md#the-hidden-rule-test).

## MNIST tree status · 22 December 2026

[Tree growth now supports a direct ten-way root](docs/standard-growth.md#mnist-tree-growth). Each of the ten answers can acquire a yes/no refinement. A five-step offline rehearsal used the strict 200 training and 200 validation roles and zero benchmark items. A separate planted-error test learned a split below one digit and exercised the gate and rechecks. These checks establish that routing and learning work on synthetic answers. Neither measures model quality.

The first paid measurement of a digit tree is the digits study above, with Haiku as the reader. Trees read by the two Decisions models come later, one run per model. Do not pool the results with the KG table below.

## What the last five-step graph studies found

Both used 200 training images and a separate 200-image development validation set. Each step used 40 training examples. Both panels used Luna, Gemini 3.5 Flash-Lite and Haiku. These are **previously recorded** results. The protocol update on 22 December produced no new paid observations.

| Dataset and record | Step 0 → retained, correct | Recall | False positive rate | Drafts → validated → kept | Estimated run cost |
|---|---:|---:|---:|---:|---:|
| [GenAI run 21](web/cold-expanded.json) | 195 → 195 | 98% → 98% | 3% → 3% | 9 → 1 → 0 | $1.89 |
| [MNIST run 15](web/digit-expanded.json) | 194 → 194 | 97% → 97% | 0.222% → 0.222% | 8 → 2 → 0 | $1.11 |

**GenAI.** The one rule that reached validation fixed four decisions and broke six. It reduced false alarms by three percentage points while recall fell five points. That recall loss exceeded the gate tolerance. The starting panel missed two AI images and flagged three photos.

**MNIST.** The two digit boundaries fixed one decision each and broke three and two respectively. The starting panel made four wrong calls and tied twice. The two ties count as misses. Rates are averages over the ten one-vs-rest classes. Judges saw the plain question. The historical drafter received a list of ten empty label nodes as well. The new graph stores only the question.

Neither study retained a rule. The final values carry forward the original measurement. The rechecks above explain individual gate decisions. They do not measure the final policy a second time. [Rule comparisons and tree results](docs/tree-growth.md) · [Training evidence](web/training-impact.json)

## Protocol from 22 December 2026

1. **Reset each run.** Start with the dataset question and zero learned rules. The first graph is one node at `v0.0`. The direct GenAI Decisions question is the first tree with two possible answers. The project owner identifies `v0.1` as an AI draft from round one. Keep it for audit and explicit offline replay.
2. **Measure before learning.** Save the panel, prompt, seed, group order, plan fingerprint and step-zero scores. The hosted GenAI schedule uses **80** training examples. Run 21 used **200**, so its result cannot substitute for a new baseline. Each hosted dataset has 200 fixed validation images. The benchmark stays closed.
3. **Test one change at a time.** Retain only passing changes. Compare recall and false positive rate separately against the prior policy and the original baseline. In trust and safety, higher F1 can conceal more legitimate content being flagged.
4. **Report within-run effects.** In Run history, compare correct counts and both rates in percentage points. Inspect rechecks, proposed rules, fixed and lost decisions, calls, cost and time separately. Compare a grown tree with its own direct router at the same cutoff. Keep judge and router results separate.
5. **Freeze before final evaluation.** Reusing earlier rules would import earlier decisions. Resetting the prompt prevents that carryover. Repeated validation still influences selection. Reserve previously unseen data for a separate frozen test.

**Open question.** Does feeding earlier outcomes to the drafter improve how often a rule generalizes? A matched comparison would keep the root, panel, examples, ordering, request sizes and gate fixed while changing only the feedback. This is a proposed experiment. Current live growth requires feedback.

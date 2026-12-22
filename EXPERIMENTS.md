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

These are validation images, so later runs will choose rules on them. They are not a final test.

## MNIST tree status · 22 December 2026

[Tree growth now supports a direct ten-way root](docs/standard-growth.md#mnist-tree-growth). Each of the ten answers can acquire a yes/no refinement. A five-step offline rehearsal used the strict 200 training and 200 validation roles and zero benchmark items. A separate planted-error test learned a split below one digit and exercised the gate and rechecks. These checks establish that routing and learning work on synthetic answers. Neither measures model quality.

The next measurement is a separate run per Decisions router, recording direct and retained correct counts, macro recall, macro FPR, undecided cases, accepted splits, calls, elapsed time and estimated spend. Keep the data roles and seed fixed across the two runs. Do not pool the results with the KG table below.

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

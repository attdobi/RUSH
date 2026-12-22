# How we decide whether the graph or the tree wins

Written on 22 December 2026, before any growth run of the [four agreed experiments](../HANDOFF.md#four-agreed-experiments--22-december-2026). Change this page only before the final images are read, and say so in the notes log. [What changed so far](#changes-to-this-page).

The questions come from the project owner. Does growing a graph beat the simple question? Does a decision tree? Which of the two is better? Quality means recall and false alarms (false positive rate, FPR), with a tolerance of 0.03 on each.

## The main comparison

One graph and one tree are named in advance. Both use the GenAI images, both are read by one model, and both start from the same answers.

| | Graph | Tree |
| --- | --- | --- |
| Reader, while learning and at the end | GPT-6 Luna, low reasoning | The same |
| Start | The simple question, no rules | The simple question, no learned splits |
| Images | 400 training in 5 steps of 80, 1,000 validation | The same images in the same steps |
| Drafter | GPT-6.3 Astra, high reasoning effort | The same |
| What the drafter sees | Images, correct labels, and Luna's label, confidence and short reason. Only mistakes that Luna makes in all three of its readings count as mistakes | The same |
| Drafts per step | Up to 3, one idea each. The step ends with the first draft that passes the check on the training images | The same |
| After a failed draft | The result of the check, and pictures of up to four training images the draft broke | The same |
| Wording | No file details, sizes, image names or watermarks. A refused reply names the word and is asked again, up to three replies per draft | The same |
| How a change is counted | When an answer changes, that image is read twice more with the edit and without it. It scores its right answers with the edit minus those without, over all three readings. Both checks below add up these scores | The same |
| Check before validation | On all training images seen so far, a draft must gain right answers and keep recall and FPR within the gate's 0.03 | The same check, after the tree's own test: the question must split the images better than shuffled labels would |
| Gate | Recall and FPR, averaged over the three readings, 0.03 each, only one may slip. The gain in right answers must be more than chance explains, p ≤ 0.05, counted by request of ten images | The same |
| Spending | No cap of its own. All paid calls share a limit of $60 a day | The same |

**Why Luna.** A gain needs mistakes to fix. In the baseline, Luna got 11% and 13% of the 1,000 GenAI validation images wrong with the simple question, and the three-judge panel 5% both times. The graph would otherwise learn from the panel and the tree from a Decisions model, and a difference between them could come from the reader.

**Differences that stay.** They belong to the methods.

- **Reading.** A tree keeps the reader's first answer and asks follow-up questions on some images, one image per request. A graph sends the question and its rules again for every image, ten per request, so its answers also move by chance. For the final reading, both get fresh readings of their own.
- **One question at a time.** A graph rule can hold its own exception. A tree has to put both parts in one question, or pass the gate with the first part alone.
- **Where a change applies.** A graph rule speaks to every image. A tree question changes one branch. If the simple question is close to guessing, as in the hidden-rule test, a tree needs two kept questions where a graph needs one rule.
- **Which examples the drafter gets.** For the graph, up to 10 mistakes and 5 correct images from the step's new images. For the tree, up to 8 of each from the branch it works on, out of all training images so far.

**Why the answers are added up.** Luna changes about 7% of its answers when it is asked again, and a graph asks again for every image. A count must therefore tell chance from a gain, and there are two kinds of gain. A *firm* rule settles some of the missed images for good. A *thin* one makes every missed image a little more likely to be caught and settles none. Nobody knows yet which kind a written rule is. In a [simulation](../scripts/simulate_reading_noise.py) with Luna's noise, a run kept a rule this often:

| Rule in the simulation | Majority of three readings | Only changes that repeat in all three | Right answers added up |
| --- | ---: | ---: | ---: |
| Does nothing | 22 of 100 runs | 3 | 12 |
| Firm, repairs 5% of the missed AI images | 57 | 73 | 51 |
| Firm, repairs 10% | 88 | 99 | 88 |
| Firm, repairs 10% and breaks 1% of the real photos | 48 | 30 | 39 |
| Thin, repairs 5% | 45 | 4 | 36 |
| Thin, repairs 10% | 73 | 12 | 73 |
| Thin, repairs 20% | 100 | 53 | 100 |
| Thin, repairs 10% and breaks 1% | 68 | 11 | 48 |

The growth runs add up the right answers. That halves the chance keeps of a majority and sees both kinds of gain. The count in the middle was built first and never used in a run. It lets almost no useless rule through, but it misses nearly nine of ten thin gains of 10%, so "the graph kept nothing" would have said little. The price of the sum is in the first row: about one run in eight keeps a rule that does nothing. The final reading on fresh images is there to catch that.

**The number of kept rules is still not a result.** A tree question that does nothing is almost never kept, because a tree leaves the other branches alone. Only the final reading compares the two.

## The verdict

Luna reads the 1,000 final GenAI images **five times** under each of three policies: the simple question, the final graph and the final tree. No step has used these images. Each round also has a second reading of the simple question, which supplies the tree's first answers in that round.

**Why five.** In the baseline, Luna changed 73 of 1,000 answers when it was asked the same question again. A useful rule moves about as many. Reading each policy five times shows how often an image is right, and the 1,000 images stay the sample.

Three comparisons form one family: graph against simple question, tree against simple question, graph against tree. For each image, count in how many of the five readings each policy was right. The difference is that image's change.

**The test.** A judge answers ten images in one request, and in the baseline its changes came in clusters, several in one request and none in many others. So the changes of the ten images are added up first. If two policies are equally good, each request's total is as likely to be up as down. The p value is the share of all ways to set those signs that lean at least as far as the real totals (two-sided, exact). The intervals count by request too.

| Verdict | Condition |
| --- | --- |
| **Better** | More right answers. p ≤ 0.05 after Holm's correction. The 95% interval rules out losing 0.03 or more on recall or on FPR |
| **Better, not proven** | A gain inside the tolerance that misses a condition above. One rate is better, with p ≤ 0.05 by the same test on that rate alone. The other slipped by less than 0.03 in the average reading |
| **Worse** and **worse, not proven** | The same with the two policies swapped |
| **No answer** | Everything else. That includes a trade, in which each policy is surely better on one rate and neither slips by 0.03 |

- **Why there is a middle result.** The gate lets one rate slip by up to 0.03 when the other gains. With 500 real photos, a measured rise in FPR of 0.02 can really be 0.03, so a rule that does what the gate allows would often end as "no answer". The owner chose to name such a gain and to mark it as not proven. It is not a win. The correction covers both rates of all comparisons, so chance alone gives a middle result in at most 1 of 20 studies.
- **No growth.** If a run keeps no rule, its verdict is "did not grow" and it is not read again. If either run keeps no rule, there is no graph against tree verdict. The correction counts only the comparisons that are made.
- **Missing answers** count as wrong for the policy that lost them. Failed calls are asked again first. A photo that a provider refuses to read stays in the set, for every model. A growth run does not use a reading in which one model leaves out more than 2% of the images (three in a small set).
- **Broken runs.** A run that dies for a technical reason starts again from the beginning with the same settings, and the notes log says so. A run that finishes is final, whatever it shows.
- **The code** is [`pipeline/experiment/verdict.py`](../pipeline/experiment/verdict.py).

**What it can detect.** The same simulation puts made-up answers through this rule. A policy that repairs part of Luna's missed AI images gets these verdicts:

| What the policy does | Better, one reading | Better, five readings | Better, not proven, five readings |
| --- | ---: | ---: | ---: |
| Nothing | 1% | 1% | 0% |
| Repairs 10% of the missed AI images, about 10 | 7% | 33% | 2% |
| Repairs 15% | 18% | 72% | 3% |
| Repairs 20% | 35% | 91% | 3% |
| Repairs 30% | 71% | 100% | 0% |
| Repairs 20% and breaks 1% of the real photos | 16% | 61% | 31% |
| Repairs 30% and breaks 2% | 14% | 36% | 56% |

These are firm repairs. Thin ones of the same size are seen a little more often: "better" in 42% of the cases for a repair of 10%, and in 99% for 20%.

The three-judge panel misses only 6% of the AI images and is read once, so its result cannot settle the question.

**Do whole readings drift?** Luna's second baseline reading caught 19 fewer AI images than its first, with the same number of false alarms. That is at the edge of what chance does (p 0.049 by request). The record therefore keeps recall and FPR of every reading and puts the simple question against itself with the same test. If that comparison gives a small p value, whole readings drift and no verdict is safe.

## The controls

A policy can beat the simple question without having learned anything. Luna reads three controls in the same five rounds, and each grown policy is tested against its own with the test above.

| Control | What else could explain a gain | Who has to beat it |
| --- | --- | --- |
| The simple question with a tuned cutoff | Flagging more images | Graph and tree |
| The simple question with a neutral rule: "Consider the whole image before you choose the label, from the main subject to the background and the edges." | Any added rule changes some answers | Graph |
| The simple question, asked once more on every branch where the tree asks something | Any second look changes some answers | Tree |

- **The cutoff** is the one with the largest recall minus FPR on the 400 training images, and the one closest to 0.5 if several tie. Its FPR there may be at most 0.03 above the plain question's, because no learned rule may go further either. In an earlier test without that limit, a cutoff raised a Decisions model's recall from 74% to 99% and its FPR from 0% to 13%.
- **The bar is high.** With a cutoff tuned on one baseline reading and scored on the other, Luna caught 88% to 89% of the AI images in place of 78% to 81%, at an FPR of 6% to 7%.
- **In words.** "Better" against the simple question but not against a control is reported as a gain that the control may explain. The correction counts the graph and the tree for each kind of control.
- **What a control reaches alone.** Each control is also put against the simple question, by the same rule and with all of its results. If a grown policy ends as "better, not proven" and its control does too, the gain is no sign of learning. By the numbers above, the tuned cutoff may well get there by itself.

## Secondary results

These are reported with the same counts and intervals, and they do not change the verdict.

- The other four models (Haiku 5.5, Gemini 3.5 Flash-Lite and the two Decisions models) read the same graph and tree once.
- The three-judge graph and the two trees grown with Decisions models, each against its own start.
- **MNIST.** Its trees need a Decisions model for the ten-way first question, so graph and tree have different readers. FPR is near 0.2%, so the 0.03 tolerance can't bind there. The MNIST comparison is descriptive.

## The hidden-rule test

Labels follow a rule the judges are not told. The simple question, "Should this handwritten digit be flagged?", can only guess, so this shows whether each loop can learn at all. It runs before the growth runs.

| Rule | Flagged | Not flagged |
| --- | --- | --- |
| Simple | 3, 5 and 8 | The other seven digits |
| Exception | 3, 5 and 8 in thin strokes | 3, 5 and 8 in thick strokes (40%), other digits, thin or thick (60%) |

- **Same instructions.** Both drafters read the same description of the task. Neither has to name a digit pair, and neither is barred from asking which digit it is.
- **Images.** Each rule gets 200 training, 200 validation and 200 final digits that nothing has used. Half of each set is flagged. For the second rule, only the thinnest and thickest 15% of each digit are used, so anyone can see the difference.
- **Runs.** One graph and one tree per rule, both read by Luna, in 5 steps of 40 with up to 3 drafts each. The final reading is done five times, as in the main comparison.
- **Learned** means more of the 200 final images right than with the simple question, with p ≤ 0.05 after the same correction. The recall and FPR intervals are reported but not required, because 100 unflagged images are too few to rule out a slip of 0.03. **Solved** means at least 180 of 200 right on average. Each rule is judged by itself.
- **The true rule.** Luna also reads the rule behind the labels, written by hand, five times. If Luna gets few images right even then, a graph or tree that falls short has met the reader's limit and not its own.
- **Expected difficulty of the second rule.** "Flag 3, 5 and 8" alone gets 80% right and flags 40% of the other images. "Flag thin strokes" alone gets 85% right and flags 30% of them. Both are far beyond the 0.03 tolerance, so the gate can only keep a rule that has the digits and the strokes. A failure here may come from this gate and not from the graph or the tree.
- **Counting changes.** This test was finished before the count above and keeps the earlier one. At the gate, a changed image's answer is the majority of its three readings. The check on training images uses one reading, and the drafter sees every mistake of that reading. The expected effect is far larger than the noise.
- **What a pass shows.** The loop works when the reader lacks knowledge that a written rule can supply. The effect is about 50 points, so any check would see it. It says little about the growth runs. There a useful rule moves 1% to 3% of the images, while reading the same policy twice changes 7% of Luna's answers.
- **Also reported.** The share of images Luna flags under the simple question, and how many of its answers change between the two readings.

[`build_hidden_rule.py`](../scripts/build_hidden_rule.py) draws the images. [`start_flag.py`](../pipeline/experiment/start_flag.py) holds the question and the instructions.

## What these runs cannot show

- **Why one wins.** Judges receive the graph as a question followed by a flat list of rules. The links between rules are not in the prompt. A graph win would credit rules read freely, not graph structure or prior knowledge.
- **New domains.** Final and validation images come from the same three sources. A transfer test needs a source that no step has seen.
- **How sure the method is.** One graph and one tree are single draws. Another seed could end differently.

## Changes to this page

All before any growth run.

- **22 December, 19:15 UTC.** Tree questions pass the same check on the training images as graph drafts.
- **22 December, 20:10 UTC,** after the design review and the baseline. Five readings per policy, and chance counted by request. The same training images in each step, the same wording rules, pictures of broken images, and a tree step that stops at its first question that passes. The drafter at high reasoning effort in both arms, because at medium it used about eight reasoning tokens per draft. The hidden-rule test reads the true rule. The remaining differences between the methods are listed.
- **22 December, 20:40 UTC.** For the MNIST and GenAI growth runs: two more controls, a neutral rule and a repeated question. The cutoff is tuned within the gate's FPR limit. Only changes that repeat in all three readings count, and the drafter sees only mistakes that repeat.
- **22 December, 21:10 UTC.** The count of 20:40 is replaced before any run used it. The right answers of all three readings are added up, with p ≤ 0.05 by request. The reviewer's second pass and our own simulation showed that the stricter count misses most gains that are spread over many images. The drafter still sees only mistakes that repeat.
- **22 December, 20:32 UTC, the owner's decision.** A gain inside the tolerance gets a result of its own, "better, not proven". The strict test stays. The same results apply to the controls.

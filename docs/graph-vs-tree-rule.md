# How we decide whether the graph or the tree wins

Written on 22 December 2026, before any growth run of the [four agreed experiments](../HANDOFF.md#four-agreed-experiments--22-december-2026). Change this page only before the final images are read, and say so in the notes log.

The questions come from the project owner. Does growing a graph beat the simple question? Does a decision tree? Which of the two is better? Quality means recall and false alarms (false positive rate, FPR), with a tolerance of 0.03 on each.

## The main comparison

One graph and one tree are named in advance. Both use the GenAI images, both are read by one model, and both start from the same answers.

| | Graph | Tree |
| --- | --- | --- |
| Reader, while learning and at the end | GPT-6 Luna, low reasoning | The same |
| Start | The simple question, no rules | The simple question, no learned splits |
| Images | 400 training in 5 steps of 80, 1,000 validation | The same images in the same order |
| What the drafter sees | Images, correct labels, and Luna's label, confidence and short reason | The same |
| Drafts per step | Up to 3, one idea each, with feedback after each failure | The same |
| Check before validation | On all training images seen so far, a draft must fix more images than it breaks and keep recall and FPR within the gate's 0.03 | The same check, after the tree's own test: the question must split the images better than shuffled labels would |
| Gate | Recall and FPR, 0.03 each, only one may slip, sign test p ≤ 0.10 | The same |
| Spending | No cap of its own. All paid calls share a limit of $60 a day | The same |

**Why Luna.** A gain needs mistakes to fix. Luna gets about 14% of the GenAI validation images wrong with the simple question. The three-judge panel gets 3% to 4% wrong. The graph would otherwise learn from the panel and the tree from a Decisions model, and a difference between them could come from the reader.

**Two differences stay.** They belong to the methods.

- **Reading.** A tree keeps the reader's first answer and asks follow-up questions on some images. A graph sends the question and its rules again for every image, so its answers also move by chance. For the final reading, both get a fresh reading of their own.
- **One question at a time.** A graph rule can hold its own exception. A tree has to put both parts in one question, or pass the gate with the first part alone.

## The verdict

Luna reads the 1,000 final GenAI images under the simple question, the final graph and the final tree. No step has used these images. A second reading of the simple question supplies the tree's first answers and shows how much answers move by chance.

Three comparisons form one family: graph against simple question, tree against simple question, graph against tree. Each uses the images that one policy got right and the other got wrong.

| Verdict | Condition |
| --- | --- |
| **Better** | More images fixed than broken. The two-sided exact sign test gives p ≤ 0.05 after Holm's correction. The 95% interval rules out losing 0.03 or more on recall or on FPR |
| **Worse** | The same with the two policies swapped |
| **No answer** | Everything else, including a gain on one rate paid for by the other |

- **No growth.** If a run keeps no rule, its verdict is "did not grow" and it is not read again. If either run keeps no rule, there is no graph against tree verdict. The correction counts only the comparisons that are made.
- **Missing answers** count as wrong for the policy that lost them. Failed calls are asked again first. A photo that a provider refuses to read stays in the set, for every model. A growth run does not use a reading in which one model leaves out more than 2% of the images (three in a small set).
- **Broken runs.** A run that dies for a technical reason starts again from the beginning with the same settings, and the notes log says so. A run that finishes is final, whatever it shows.
- **The code** is [`pipeline/experiment/verdict.py`](../pipeline/experiment/verdict.py).

**What it can detect.** In a simulation with Luna's error rate and some reading noise, a graph or tree that repairs 30% of Luna's missed AI images is called better 95% of the time, one that repairs 20% in 70%, and one that repairs 10% in 20%. For a reader with only 5% misses, even a 30% repair is found 15% of the time. The panel's result therefore cannot settle the question.

## The cutoff control

A policy can look better by flagging more images. An earlier test raised Luna's recall from 74% to 99% by lowering the cutoff on a Decisions model, and FPR rose from 0% to 13%.

So the simple question is also scored with a tuned cutoff. The cutoff is the one with the largest recall minus FPR on the 400 training images, and the one closest to 0.5 if several tie. A graph or tree that wins without beating the tuned question has found nothing that a cutoff could not.

## Secondary results

These are reported with the same counts and intervals, and they do not change the verdict.

- The other four models (Haiku 5.5, Gemini 3.5 Flash-Lite and the two Decisions models) read the same graph and tree.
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
- **Runs.** One graph and one tree per rule, both read by Luna, in 5 steps of 40 with up to 3 drafts each.
- **Learned** means more of the 200 final images right than with the simple question, with p ≤ 0.05 after the same correction. The recall and FPR intervals are reported but not required, because 100 unflagged images are too few to rule out a slip of 0.03. **Solved** means at least 180 of 200 right. Each rule is judged by itself.
- **Expected difficulty of the second rule.** "Flag 3, 5 and 8" alone gets 80% right and flags 40% of the other images. "Flag thin strokes" alone gets 85% right and flags 30% of them. Both are far beyond the 0.03 tolerance, so the gate can only keep a rule that has the digits and the strokes. A failure here may come from this gate and not from the graph or the tree.
- **What a pass shows.** The loop works when the reader lacks knowledge that a written rule can supply. The effect is about 50 points, so any check would see it. It says little about the growth runs. There a useful rule moves 1% to 3% of the images, while reading the same policy twice changes 5% to 8% of Luna's answers.
- **Also reported.** The share of images Luna flags under the simple question, and how many of its answers change between the two readings.

[`build_hidden_rule.py`](../scripts/build_hidden_rule.py) draws the images. [`start_flag.py`](../pipeline/experiment/start_flag.py) holds the question and the instructions.

## What these runs cannot show

- **Why one wins.** Judges receive the graph as a question followed by a flat list of rules. The links between rules are not in the prompt. A graph win would credit rules read freely, not graph structure or prior knowledge.
- **New domains.** Final and validation images come from the same three sources. A transfer test needs a source that no step has seen.
- **How sure the method is.** One graph and one tree are single draws. Another seed could end differently.

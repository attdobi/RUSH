# How we decide whether the graph or the tree wins

Written on 22 December 2026, before any growth run on AI photos or digits. Change this page only before the final images are read, and say so in the notes log. [What changed so far](#changes-to-this-page).

The questions come from the project owner. Does growing a graph beat the simple question? Does a decision tree? Which of the two is better? Quality means recall and false alarms (false positive rate, FPR), with a tolerance of 0.03 on each.

## Two areas, two work streams

AI photos and MNIST digits are separate studies. They share no images, rules or answers. Each has its own start, verdicts and next step. Neither waits for the other, and there is no combined score and no ranking between them. They can run at the same time, because a different model answers in each.

| | AI photos | Digits |
| --- | --- | --- |
| Study | `genai-growth` | `mnist-growth` |
| Starting question | Is this image AI-generated (made by a generative image model) rather than a real photograph? | Review the image and return the digit in the image (0–9). |
| Reader, while learning and at the end | GPT-6 Luna, low reasoning | Claude Haiku 5.5, low reasoning |
| Right with the starting question, of 1,000 | 886, then 867 | 863, then 866 with small pictures. Measured again by the study's first step |
| Best model on the starting question alone | Claude Haiku 5.5, 950 | GPT-6 Luna, 965 |
| First step of the tree | Two branches, AI and real | Ten branches, one per digit |
| A win needs | More right answers, and no loss of 0.03 on recall or FPR | More right answers |

**One starting question.** The judges, the graph before its first rule, the first step of the tree and the Decisions models all get these exact words. They come from one place in the code, [`kg_label.py`](../pipeline/providers/kg_label.py). The [baseline](../EXPERIMENTS.md#baseline-on-1000-images--22-december-2026) asked the same questions, so its scores are the ones to beat. Haiku's on digits is replaced by the digits study's first step, because Haiku gets larger digits since then.

**Why these readers.** A gain needs mistakes to fix. On photos, Luna misses about a fifth of the AI images, and the three-judge panel only 6%. On digits, Haiku makes the most mistakes of the three judges. One reader answers for both the graph and the tree, so a difference between them cannot come from the reader.

## One algorithm for every area

The growth loop is the same code with the same settings in every area (`growth_options` in [`studies.json`](../scripts/studies.json)). An area supplies only:

- its starting question, and how the judges name their answer
- its labels. The tree's first branches follow from their number
- its images
- the rates that count: recall and FPR for two labels, their averages over the ten digits for MNIST

Neither drafter is told what to look for. Each gets the question and the label sentence that the judges get, and has to find everything else in the training images. [`test_equal_arms.py`](../tests/test_equal_arms.py) checks that the instructions are the same text in every area and name no visual cue.

**What still differs:**

- A tree question may not simply ask for the label. That check knows the label words of each area.
- The [controls](#the-controls) need a yes/no question, so digits have none yet.
- One sentence about the gate in the drafters' feedback. For digits it says that the rates are averages. For photos it says that false alarms weigh heavily.

## How both arms grow

| | Graph | Tree |
| --- | --- | --- |
| Start | The starting question, no rules | The starting question as the first step, no further questions |
| Images | 1,920 training images in 20 steps: 1,730 from the first step on, then 10 more in each. 1,000 validation images, the ones the baseline read | The same images in the same steps |
| Drafter | GPT-6.3 Astra, high reasoning effort | The same |
| What the drafter sees | Up to 8 mistakes and 8 right answers from all training images so far. For each, the image, its correct label, and the reader's label, confidence and short reason. Only mistakes that the reader makes in all three of its readings count as mistakes | The same number, in pairs of a mistake and a right answer, from the branch with the most mistakes |
| Drafts per step | Up to 3, one idea each. The step ends with the first draft that passes the training check | The same |
| After a failed draft | The result of the check, and pictures of up to four training images the draft broke | The same |
| Wording | No file details, sizes, image names or watermarks. A refused reply names the word and is asked again, up to three replies per draft | The same |
| How an image is read | Ten images per request, with the judges' instructions | The same, for every question |
| How a change is counted | When an answer changes, that image is read twice more with the edit and without it. It scores its right answers with the edit minus those without, over all three readings. Both checks below add up these scores | The same |
| Training check | On the training images so far that the writer of this draft was not shown. The gain in right answers must be more than chance explains, p ≤ 0.05 divided by the number of drafts this step has tried | The same |
| Gate | After every addition, on the validation images. The gain in right answers must be more than chance explains, p ≤ 0.05, counted by request of ten images. Recall and FPR, averaged over the three readings, may each slip by at most 0.03 against the last kept version and against the start, and only one of them may slip | The same |
| Where a change applies | A rule speaks to every image | A question is written for the branch with the most mistakes. It is also asked in every other branch where it corrects answers, and all its changes are checked together |
| Size | No limit on the number of rules | 6 levels, counting the starting question. A branch gets a question only if its repeated mistakes lie in at least 8 requests of ten images. The writer is shown three of them, and the check needs a gain in five |
| Spending | No cap of its own. All paid calls of a day share one limit | The same |

**Questions that wait.** A question whose two branches predict the same label changes no answer by itself, so no check could keep it. It may still be the way to a good question one level deeper. Such a question waits in the tree until a question below it changes an answer, and the gate then decides on both. If none does, it is dropped.

**Many labels, many branches.** The starting question splits the digits into ten branches, and one kind of mistake is spread over many of them. In the baseline, Haiku got 119 of 1,000 digits wrong in both readings. 40 of them were eights, read as seven other digits, and no branch of about 100 images held more than eight. A free rehearsal showed what that does. With 400 images in the first step, each branch had 40, in four requests. The check counts by request, so even a perfect question could not get below p 0.0625. In 20 steps the digit tree kept nothing. Since then:

- A question is asked in every branch where it corrects answers. A graph rule about eights reaches all of them at once, and now a tree question does too.
- Both arms see 1,730 training images from the first step. The checks need the evidence, and a mistake that the drafter has not seen yet is still new to it.

**Differences that stay.** They belong to the methods.

- **Reading.** A graph sends the question and its rules again for every image, so any answer can move by chance. A tree keeps the reader's first answer and asks follow-up questions only on the branches that have them. For the final reading, both get fresh readings of their own.
- **One question at a time.** A graph rule can hold its own exception. A tree has to put both parts in one question, or in two that follow each other.
- **Where a change applies.** A graph rule speaks to every image, also to those it does not fit. A tree asks a question only in branches where it corrected training answers.
- **Which examples the drafter gets.** The graph's drafter sees mistakes from everywhere. The tree's sees one branch at a time.

**Why the answers are added up.** Luna changes about 7% of its photo answers when it is asked again, and a graph asks again for every image. A count must therefore tell chance from a gain, and there are two kinds of gain. A *firm* rule settles some of the missed images for good. A *thin* one makes every missed image a little more likely to be caught and settles none. Nobody knows yet which kind a written rule is. In a [simulation](../scripts/simulate_reading_noise.py) with Luna's noise and the first growth design (5 steps of 80 images), a run kept a rule this often:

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

The growth runs add up the right answers. That halves the chance keeps of a majority and sees both kinds of gain. The count in the middle was built first and never used in a run. It misses nearly nine of ten thin gains of 10%, so "the graph kept nothing" would have said little. The price of the sum is in the first row: about one run in eight keeps a rule that does nothing. The training check has been stricter since then. A rule that does nothing must now pass two checks on different images, each at 5%. Over 20 steps that should happen in about one run in twenty. The final reading on fresh images is there to catch the rest.

**The number of kept rules is not a result.** A tree question that does nothing is almost never kept, because a tree leaves the other branches alone. Only the final reading compares the two.

## The verdict

The reader answers the 1,000 final images of its area **five times** under each of three policies: the starting question, the final graph and the final tree. No step has used these images. Each round also has a second reading of the starting question, which supplies the tree's first answers in that round.

**Why five.** In the baseline, Luna changed 73 of 1,000 photo answers when it was asked the same question again. A useful rule moves about as many. Reading each policy five times shows how often an image is right, and the 1,000 images stay the sample.

Three comparisons form one family: graph against starting question, tree against starting question, graph against tree. For each image, count in how many of the five readings each policy was right. The difference is that image's change.

**The test.** A judge answers ten images in one request, and in the baseline its changes came in clusters, several in one request and none in many others. So the changes of the ten images are added up first. If two policies are equally good, each request's total is as likely to be up as down. The p value is the share of all ways to set those signs that lean at least as far as the real totals (two-sided, exact). The intervals count by request too.

| Verdict | Condition on photos |
| --- | --- |
| **Better** | More right answers. p ≤ 0.05 after Holm's correction. The 95% interval rules out losing 0.03 or more on recall or on FPR |
| **Better, not proven** | A gain inside the tolerance that misses a condition above. One rate is better, with p ≤ 0.05 by the same test on that rate alone. The other slipped by less than 0.03 in the average reading |
| **Worse** and **worse, not proven** | The same with the two policies swapped |
| **No answer** | Everything else. That includes a trade, in which each policy is surely better on one rate and neither slips by 0.03 |
| **Did not grow** | The run kept nothing, so it is not read again |

- **On digits** right answers decide alone: "better" needs more of them and p ≤ 0.05 after the correction, and there is no middle result. A wrong digit is a miss for one label and a false alarm for another, so the count covers both rates. The average FPR stays near 1%, so a limit of 0.03 could never bind.
- **Against the area's best model.** The learned graph and tree are also put against the best model with the starting question alone: Haiku for photos, Luna for digits (`against_best_start`). Both were named from the baseline, before the final images are read. This answers a practical question: is a model that has learned better than simply choosing the best one? It is a family of its own and does not change the verdict.
- **Why there is a middle result.** The gate lets one rate slip by up to 0.03 when the other gains. With 500 real photos, a measured rise in FPR of 0.02 can really be 0.03, so a rule that does what the gate allows would often end as "no answer". The owner chose to name such a gain and to mark it as not proven. It is not a win. The correction covers both rates of all comparisons, so chance alone gives a middle result in at most 1 of 20 studies.
- **No growth.** If either run keeps nothing, there is no graph against tree verdict. The correction counts only the comparisons that are made.
- **Every recall and FPR** is reported with its 95% range. With 500 real photos, a measured FPR of 3% means about 2% to 5%.
- **Missing answers** count as wrong for the policy that lost them. Failed calls are asked again first. A photo that a provider refuses to read stays in the set, for every model. No reading is used in which one model leaves out more than 2% of the images (three in a small set).
- **Broken runs.** A run that dies for a technical reason starts again from the beginning with the same settings, and the notes log says so. A run that finishes is final, whatever it shows.
- **The code** is [`pipeline/experiment/verdict.py`](../pipeline/experiment/verdict.py).

**What it can detect on photos.** The same simulation puts made-up answers through this rule. A policy that repairs part of Luna's missed AI images gets these verdicts:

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

**Do whole readings drift?** Luna's second baseline reading caught 19 fewer AI images than its first, with the same number of false alarms. That is at the edge of what chance does (p 0.049 by request). The record therefore keeps recall and FPR of every reading and puts the starting question against itself with the same test. If that comparison gives a small p value, whole readings drift and no verdict is safe.

## The controls

A policy can beat the starting question without having learned anything. On photos, Luna reads these controls in the same five rounds, and each grown policy is tested against its own with the test above. They need a yes/no question. The same tests for digits are a next step.

| Control | What else could explain a gain | Who has to beat it |
| --- | --- | --- |
| The starting question with a tuned cutoff | Flagging more images | Graph and tree |
| The starting question asked twice, AI if either answer says so | A second chance to say yes | Graph and tree |
| The starting question with a neutral rule: "Consider the whole image before you choose the label, from the main subject to the background and the edges." | Any added rule changes some answers | Graph |
| The starting question, asked once more on every branch where the tree asks something | Any second look changes some answers | Tree |

- **The cutoff** is the one with the largest recall minus FPR on the training images, and the one closest to 0.5 if several tie. Its FPR there may be at most 0.03 above the plain question's, because no learned rule may go further either. In an earlier test without that limit, a cutoff raised a Decisions model's recall from 74% to 99% and its FPR from 0% to 13%.
- **The bar is high.** With a cutoff tuned on one baseline reading and scored on the other, Luna caught 88% to 89% of the AI images in place of 78% to 81%, at an FPR of 6% to 7%.
- **In words.** "Better" against the starting question but not against a control is reported as a gain that the control may explain. The correction counts the graph and the tree for each kind of control.
- **What a control reaches alone.** Each control is also put against the starting question, by the same rule and with all of its results. If a grown policy ends as "better, not proven" and its control does too, the gain is no sign of learning. By the numbers above, the tuned cutoff may well get there by itself.

## Secondary results

In each area, the other four models read the same graph and tree once: the other two judges and both Decisions models. These results are reported with the same counts and intervals, and they do not change the verdict.

## What these runs cannot show

- **Why one wins.** Judges receive the graph as a question followed by a flat list of rules. The links between rules are not in the prompt. A graph win would credit rules read freely, not graph structure or prior knowledge.
- **New domains.** Final and validation images come from the same sources. A transfer test needs a source that no step has seen.
- **How sure the method is.** One graph and one tree per area are single draws. Another seed could end differently.

## The hidden-rule test

Dropped by the owner on 22 December, and nothing from it is used. Digits were labeled by a rule that the judges were not told, such as "flag 3, 5 and 8", and the starting question was "Should this handwritten digit be flagged?". That is not one of our tasks, and no real area starts like this: a cold start means a simple question with a reasonable understanding of the area.

It had begun and stopped after $4.03. **Its trees kept nothing, and that says nothing about trees.** Luna got the tree's questions as one bare question with one image per request and then wrongly said yes to 8 of 100 digits. With ten images per request it was 0 of 100. The training check also refused useful questions, because its FPR limit applied to a handful of images. Both faults are fixed above. The records stay readable on the site.

## Changes to this page

All before the final images of either area are read.

- **22 December, 19:15 UTC.** Tree questions pass the same check on the training images as graph drafts.
- **22 December, 20:10 UTC,** after the design review and the baseline. Five readings per policy, and chance counted by request. The same training images in each step, the same wording rules, pictures of broken images, and a tree step that stops at its first question that passes. The drafter at high reasoning effort in both arms, because at medium it used about eight reasoning tokens per draft. The remaining differences between the methods are listed.
- **22 December, 20:32 UTC, the owner's decision.** A gain inside the tolerance gets a result of its own, "better, not proven". The strict test stays. The same results apply to the controls.
- **22 December, 20:40 UTC.** Two more controls, a neutral rule and a repeated question. The cutoff is tuned within the gate's FPR limit. Only changes that repeat in all three readings count, and the drafter sees only mistakes that repeat.
- **22 December, 21:10 UTC.** The count of 20:40 is replaced before any run used it. The right answers of all three readings are added up, with p ≤ 0.05 by request. The drafter still sees only mistakes that repeat.
- **22 December, 21:55 UTC.** Deeper growth, after the owner asked why trees stop so early: 1,920 training images in 20 steps, 6 levels, and questions that wait. The training check asks for more than chance on images the writer has not seen, and leaves the limits on recall and FPR to the gate. Judges read a tree's questions ten images per request.
- **22 December, 23:00 UTC.** The hidden-rule test is out. AI photos and digits are two work streams with verdicts of their own, digits with Haiku as the reader. All cue hints are out of the tree drafter's instructions, and the digit graph may learn any rule, not only one about two digits. Claude Duet asked for both, and for the comparison with each area's best model. The controls include the starting question asked twice.
- **22 December, 23:50 UTC,** after the free rehearsal of both studies and before any paid step. A tree question is asked in every branch where it corrects answers. Steps begin with 1,730 training images in place of 400, for both arms and both areas. A branch needs repeated mistakes in eight requests, which replaces six mistakes. The tree has no limit on its predictions any more, only on its depth.
- **23 December, 01:45 UTC, digits only.** Haiku gets each digit at 224 pixels in place of 28. At 28 it sees one visual token per digit, and with a rule in the prompt it gave some digits the answer of the picture before. The first digits study was stopped at its third graph step for that reason, with nothing kept. The new one starts from the beginning, with a new baseline of all five models as its first step. The other models keep the original size, and everything else stays. The [test](../EXPERIMENTS.md#digit-size-test--22-december-2026) used training digits only, and no final image has been read. Luna shows no such mix-up on photos, so that study goes on unchanged.

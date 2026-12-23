# How we decide whether the graph or the tree wins

Written on 22 December 2026, before any growth run on AI photos or digits. Change this page only before the final images are read, and say so in the notes log. [What changed so far](#changes-to-this-page).

The questions come from the project owner. Does growing a graph beat the simple question? Does a decision tree? Which of the two is better? Quality means recall and false alarms (false positive rate, FPR), with a tolerance of 0.03 on each.

## Two areas, two work streams

AI photos and MNIST digits are separate studies. They share no images, rules or answers. Each has its own start, verdicts and next step. Neither waits for the other, and there is no combined score and no ranking between them. They can run at the same time.

| | AI photos | Digits |
| --- | --- | --- |
| Study | `genai-growth-3` | `mnist-growth-3` |
| Starting question | Is this image AI-generated (made by a generative image model) rather than a real photograph? | Review the image and return the digit in the image (0–9). |
| Reader, while learning and at the end | Claude Haiku 5.5, low reasoning | The same |
| Right with the starting question | 950, then 952 of 1,000 validation photos | 1,800, then 1,807 of 1,920 training digits at [280 pixels](image-size.md) |
| Best model on the starting question alone | Haiku itself | Gemini 3.5 Flash-Lite, 1,821 of the same 1,920 at 280 pixels |
| First step of the tree | Two branches, AI and real | Ten branches, one per digit |
| A win needs | More right answers, and no loss of 0.03 on recall or FPR | More right answers |

**One starting question.** The judges, the graph before its first rule, the first step of the tree and the Decisions models all get these exact words. They come from one place in the code, [`kg_label.py`](../pipeline/providers/kg_label.py). The [baseline](../EXPERIMENTS.md#baseline-on-1000-images--22-december-2026) asked the same questions, so its scores are the ones to beat. Those on digits are replaced by the digits study's own first step, because every model gets larger digits since then.

**Why this reader.** A gain needs mistakes to fix, and a reader that sees what a rule describes. On digits, Haiku makes the most mistakes of the three judges. On photos GPT-6 Luna makes more, and the first photo study had Luna learn. It kept nothing in 13 steps, because [Luna cannot see what the rules describe](../EXPERIMENTS.md#why-lunas-photo-rules-fail--23-december-2026), and it was stopped. Haiku can, but it is already the best model on photos, so it has one score to beat and few mistakes left. One reader answers for both the graph and the tree, so a difference between them cannot come from the reader.

## One algorithm for every area

The growth loop is the same code with the same settings in every area (`growth_options` in [`studies.json`](../scripts/studies.json)). An area supplies only:

- its starting question, and how the judges name their answer
- its labels. The tree's first branches follow from their number
- its images
- the rates that count: recall and FPR for two labels, their averages over the ten digits for MNIST

Neither drafter is told what to look for. Each gets the question and the label sentence that the judges get, and has to find everything else in the training images. [`test_equal_arms.py`](../tests/test_equal_arms.py) checks that the instructions are the same text in every area and name no visual cue.

**What still differs:**

- A tree question may not simply ask for the label. That check knows the label words of each area.
- Most [controls](#the-controls) need a yes/no question. Digits have one of them, the second look.
- One sentence about the gate in the drafters' feedback. For digits it says that the rates are averages. For photos it says that false alarms weigh heavily.

## How both arms grow

This is the loop of the third round, 23 December. [The first one](#the-first-loop) had one writer at a time and kept one digit rule in two studies. [The second](#the-second-loop) had twelve and kept one rule in each area and three digit questions.

| | Graph | Tree |
| --- | --- | --- |
| Start | The starting question, no rules | The starting question as the first step, no further questions |
| Images | Photos: 5,760 training, 5,000 validation, 1,000 final. Digits: 20,000 training, 10,000 validation, 5,000 final. All training images from the first step | The same |
| Two halves | The training images are split by request of ten. One half is there to look at: writers see only these, and every draft is tried out on them. The other half checks the best drafts | The same halves |
| Mistakes | Only those that the reader makes in all three of its readings | The same |
| Writers | Twelve at the same time, GPT-6.3 Astra at high reasoning effort. Each gets one kind of mistake: images with one true label that the reader gives another. A kind gets more writers the more mistakes it has | The same. A kind also belongs to one branch |
| What a writer sees | Up to 8 of these mistakes, 8 right answers with the label the reader gave, and 8 right answers with the true label. For each, the picture, its correct label, and the reader's label, confidence and short reason. It also reads what became of earlier drafts for the same mistakes. Every other writer of a kind improves an earlier rule: it sees mistakes that the rule set right next to right answers that it turned wrong | The same. Every other writer builds on an earlier question: it sees the images on one side of it and writes the question that comes below |
| What a writer hands in | One rule | Up to two questions, because a question is read on one branch and a rule on every image |
| Trying out | The reader reads each rule on about a third of the first half: on every request with a mistake the rule should fix, and on others to see what it breaks. The score is what it sets right minus what it breaks, scaled up to the whole half. For digits only the label is asked for, once without a new rule as well, because that takes half the time and [ranks as well](../EXPERIMENTS.md#ranking-drafts-by-the-label-alone--23-december-2026) | The reader answers each question once, for digits by yes or no alone, on its branch and on the branches that hold the true label. The score is how many more images are right if each side gets its most common label |
| The pool | Drafts that are not used stay in a pool. After a rule is kept, the best ones are tried out again under the new graph. New ones are written when none has a score of 3 or more | The same. The stored answers say what a question does at every new branch, without a new call |
| Training check | The best drafts, up to three in a step, are checked on the other half. The gain in right answers must be more than chance explains, p ≤ 0.05 divided by the number of drafts this step has checked | The same |
| What counts in that check | Answers that change to or from the label the rule speaks for. For a rule that names several, that is the true label of the mistakes it was written for. Over all changes there must be more right answers than before as well | All changes on the branch |
| Which draft is checked first | The one with the highest score | The same, but after a refusal at a branch the next question there must be twice as good as one elsewhere, after two refusals three times. A refused question comes back at that branch or below it only if another question now makes it set three more images right than it did |
| Gate | After every addition, on the validation images. The gain in right answers must be more than chance explains, p ≤ 0.05, counted by request of ten images. Recall and FPR, averaged over the three readings, may each slip by at most 0.03 against the last kept version and against the start, and only one of them may slip | The same |
| How a change is counted | When an answer changes, that image is read twice more with the edit and without it. It scores its right answers with the edit minus those without, over all three readings. Both checks add up these scores | The same |
| Wording | No file details, sizes, image names or watermarks. A refused reply names the word and is asked again, up to three replies per draft | The same |
| How an image is read | Ten images per request, with the judges' instructions, and the same ten each time. Every model gets a digit [10 times as wide and high](image-size.md). Photos are uploaded once, and what changes from run to run comes after them | The same, for every question. One line below the question asks for an answer for each of the ten images, and for no where it does not apply. An image without an answer is asked again, up to four times in all |
| Growth in one step | One rule at most | One question at most, or two that only help together |
| Size | No limit on the number of rules | 6 levels, counting the starting question. At least five images on each side of a question |
| When growth ends | After five rounds of writers in a row without a kept draft, when no kind of mistake has two mistakes left, or after 60 steps | The same |
| Spending | No cap of its own. All paid calls of a day share one limit | The same |

**Why only its own label counts.** A second rule in the prompt changes about 2.6% of Haiku's digit answers in places that have nothing to do with the rule. With 5,760 images that noise hides a good rule. So the check asks whether the rule does what it says: more of the changes to or from its label must be right than wrong. Both directions count, because the starting question read against itself also moves answers toward one label or away from it. The second condition, a gain over all changes, stops a rule that helps its own label and hurts the others. The gate at validation counts every change, as before.

**Questions that only help together.** A question whose two branches predict the same label changes no answer by itself, so no check could keep it. It may still be the way to a good question one level deeper. The pool shows such pairs: a question that sets nothing right alone, and a second one that does below it. Every pair in the pool is compared, and the two are checked as one change, on the training images and at the gate. If they fail, the first may still wait in the tree for a better one, if it separates the labels by more than chance explains. At most two questions may wait on the way to one branch, because each takes a level. If no better one comes, it is dropped.

**Differences that stay.** They belong to the methods.

- **Reading.** A graph sends the question and its rules again for every image, so any answer can move by chance. A tree keeps the reader's first answer and asks follow-up questions only on the branches that have them. For the final reading, both get fresh readings of their own.
- **One question at a time.** A graph rule can hold its own exception. A tree has to put both parts in one question, or in two that follow each other.
- **Where a change applies.** A graph rule speaks to every image, also to those it does not fit. A tree asks a question on one branch. The digits start with ten branches, so one kind of digit is spread over many of them, and a tree needs a question for each.

### The second loop

Used on 23 December, with 5,760 training images in both areas, twelve writers and the pool. The digit graph kept one rule and the digit tree a group of three questions, the photo graph one rule and the photo tree nothing. Both studies were stopped before their final reading. What was wrong, and what changed:

- **The first question of a pair was checked alone.** 29 of the digit tree's 78 checks were such first halves. They change no answer, so chance explains them, and they were refused. A pair is now one change.
- **Checks went to the same small branch.** 43 of the 78 were at one branch with 48 digits to check on. The tree now moves on after a refusal.
- **Rules answered for digits they never mention.** Every digit rule that named two labels was judged by the changes on all ten. Counted by the label of its own mistakes, 19 of 48 trials would have earned a check, and it was 3.
- **Photos without an answer counted as wrong.** Haiku often answered a question like "In a person's smile, ..." for the one photo it fits and left out the other nine, also when asked again. That hit 56 of 31,760 requests of the photo tree, and seven of them in the validation of its best question, about small marks on the skin. Counted as wrong, they made it 41 better and 55 worse. Without them it was 41 and 18 (p 0.002). This fault says nothing about trees.
- **The rarer digit mistakes had too few images.** So the digits now have 20,000 to learn from.

### The first loop

Used on 22 and 23 December, with 1,920 training and 1,000 validation images: one writer at a time, up to three drafts a step, 20 steps. It grew a digit graph with one rule and a tree with nothing, and a photo graph for Luna with nothing. What was wrong, and what changed:

- **Drafts were too few and too broad.** 46 digit drafts gave three that passed the training check. The writer saw mistakes of all kinds at once and wrote rules for all of them. Now each writer has one kind of mistake.
- **The tree's check could not pass.** A branch's images were asked in requests of their own, four of them at some branches, and the check counts by request. With four, even a perfect question has p 0.0625. This was our fault and says nothing about trees. Every question is now asked in the same mixed requests of ten as the starting question.
- **1,000 validation images were too few.** Haiku gets 5% to 7% of them wrong. A rule for one kind of mistake can fix about five, and the check needs that many without a loss.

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

The growth runs add up the right answers. That halves the chance keeps of a majority and sees both kinds of gain. The count in the middle was built first and never used in a run. It misses nearly nine of ten thin gains of 10%, so "the graph kept nothing" would have said little. The price of the sum is in the first row: about one run in eight keeps a rule that does nothing. The training check has been stricter since then. A rule that does nothing must now pass two checks on different images, each at 5%. Over 60 steps that should happen in one run in seven at the most. The final reading on fresh images is there to catch the rest.

**The number of kept rules is not a result.** A tree question that does nothing is almost never kept, because a tree leaves the other branches alone. Only the final reading compares the two.

## The verdict

The reader answers the final images of its area, 1,000 photos or 5,000 digits, **five times** under each of three policies: the starting question, the final graph and the final tree. No step has used these images. Each round also has a second reading of the starting question, which supplies the tree's first answers in that round.

**Why five.** In the baseline, Luna changed 73 of 1,000 photo answers when it was asked the same question again. A useful rule moves about as many. Reading each policy five times shows how often an image is right, and the images stay the sample.

Three comparisons form one family: graph against starting question, tree against starting question, graph against tree. For each image, count in how many of the five readings each policy was right. The difference is that image's change.

**The test.** A judge answers ten images in one request, and in the baseline its changes came in clusters, several in one request and none in many others. So the changes of the ten images are added up first. If two policies are equally good, each request's total is as likely to be up as down. The p value is the share of all ways to set those signs that lean at least as far as the real totals (two-sided, exact). The intervals count by request too. A tree that asks [branch by branch](#the-tree-that-asks-branch-by-branch) reads in requests of its own. Its comparisons are computed with both ways to group the images, and the one that leaves more to chance counts.

| Verdict | Condition on photos |
| --- | --- |
| **Better** | More right answers. p ≤ 0.05 after Holm's correction. The 95% interval rules out losing 0.03 or more on recall or on FPR |
| **Better, not proven** | A gain inside the tolerance that misses a condition above. One rate is better, with p ≤ 0.05 by the same test on that rate alone. The other slipped by less than 0.03 in the average reading |
| **Worse** and **worse, not proven** | The same with the two policies swapped |
| **No answer** | Everything else. That includes a trade, in which each policy is surely better on one rate and neither slips by 0.03 |
| **Did not grow** | The run kept nothing, so it is not read again |

- **On digits** right answers decide alone: "better" needs more of them and p ≤ 0.05 after the correction, and there is no middle result. A wrong digit is a miss for one label and a false alarm for another, so the count covers both rates. The average FPR stays near 1%, so a limit of 0.03 could never bind.
- **Against the area's best model.** The learned graph and tree are also put against the best model with the starting question alone: Haiku for photos, Gemini 3.5 Flash-Lite for digits (`against_best_start`). Both were named from validation or training images, before the final images are read. This answers a practical question: is a model that has learned better than simply choosing the best one? It is a family of its own and does not change the verdict.
- **Why there is a middle result.** The gate lets one rate slip by up to 0.03 when the other gains. With 500 real photos, a measured rise in FPR of 0.02 can really be 0.03, so a rule that does what the gate allows would often end as "no answer". The owner chose to name such a gain and to mark it as not proven. It is not a win. The correction covers both rates of all comparisons, so chance alone gives a middle result in at most 1 of 20 studies.
- **No growth.** If either run keeps nothing, there is no graph against tree verdict. The correction counts only the comparisons that are made.
- **Every recall and FPR** is reported with its 95% range. With 500 real photos, a measured FPR of 3% means about 2% to 5%.
- **Missing answers** count as wrong for the policy that lost them. Failed calls are asked again first. A photo that a provider refuses to read stays in the set, for every model. No reading is used in which one model leaves out more than 2% of the images (three in a small set).
- **Broken runs.** A run that dies for a technical reason starts again from the beginning with the same settings, and the notes log says so. A run that finishes is final, whatever it shows.
- **The code** is [`pipeline/experiment/verdict.py`](../pipeline/experiment/verdict.py).

**What it can detect on photos.** The same simulation puts made-up answers through this rule. It was made for Luna, who misses about 100 of 500 AI images. A policy that repairs part of them gets these verdicts:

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

Haiku has about 50 of 1,000 photos wrong, most of them real photos that it calls AI. So it needs a larger share of its mistakes repaired for the same verdict. The same simulation with Haiku's error rates, and 2% of its answers changing from one reading to the next, says "better" in 29% of the cases for a policy that sets 6 more photos right, in 49% for 8, in 84% for 11 and in 97% for 15.

**Why the final photos stay 1,000.** They are balanced, a third from each source. On 23 December the source folders still held 5,881 unused photos, but 5,860 of them come from one source, Stable Diffusion 1.4. With 4,000 more, the result would mostly speak for that source. So the final reading is also reported for each source by itself.

**Do whole readings drift?** Luna's second baseline reading caught 19 fewer AI images than its first, with the same number of false alarms. That is at the edge of what chance does (p 0.049 by request). The record therefore keeps recall and FPR of every reading and puts the starting question against itself with the same test. If that comparison gives a small p value, whole readings drift and no verdict is safe.

## The controls

A policy can beat the starting question without having learned anything. On photos, the reader answers these controls in the same five rounds, and each grown policy is tested against its own with the test above. Three of them need a yes/no question. Digits have the last one, see below.

| Control | What else could explain a gain | Who has to beat it |
| --- | --- | --- |
| The starting question with a tuned cutoff | Flagging more images | Graph and tree |
| The starting question asked twice, AI if either answer says so | A second chance to say yes | Graph and tree |
| The starting question with a neutral rule: "Consider the whole image before you choose the label, from the main subject to the background and the edges." | Any added rule changes some answers | Graph |
| The starting question, asked once more on every branch where the tree asks something | Any second look changes some answers | Tree |

- **The cutoff** is the one with the largest recall minus FPR on the training images, and the one closest to 0.5 if several tie. Its FPR there may be at most 0.03 above the plain question's, because no learned rule may go further either. In an earlier test without that limit, a cutoff raised a Decisions model's recall from 74% to 99% and its FPR from 0% to 13%.
- **The bar is high.** With a cutoff tuned on one baseline reading and scored on the other, Luna caught 88% to 89% of the AI images in place of 78% to 81%, at an FPR of 6% to 7%.
- **Digits: a second look for free.** The final reading asks the starting question twice in each round, and the tree starts from the second of these answers. So the control takes the second answer, and the first one wherever the second is a digit after which the tree asks something. That is the tree without its questions. It counts only if both looks have the same form: a tree that asks one digit per request needs the starting question asked again like that.
- **In words.** "Better" against the starting question but not against a control is reported as a gain that the control may explain. The correction counts the graph and the tree for each kind of control.
- **What a control reaches alone.** Each control is also put against the starting question, by the same rule and with all of its results. If a grown policy ends as "better, not proven" and its control does too, the gain is no sign of learning. By the numbers above, the tuned cutoff may well get there by itself.

## Secondary results

In each area, the other four models read the same graph and tree once: the other two judges and both Decisions models. These results are reported with the same counts and intervals, and they do not change the verdict. [Every model gets the digits at 280 x 280](image-size.md).

## What these runs cannot show

- **Why one wins.** Judges receive the graph as a question followed by a flat list of rules. The links between rules are not in the prompt. A graph win would credit rules read freely, not graph structure or prior knowledge.
- **New domains.** Final and validation images come from the same sources. A transfer test needs a source that no step has seen.
- **How sure the method is.** One graph and one tree per area are single draws. Another seed could end differently.

## The hidden-rule test

Dropped by the owner on 22 December, and nothing from it is used. Digits were labeled by a rule that the judges were not told, such as "flag 3, 5 and 8", and the starting question was "Should this handwritten digit be flagged?". That is not one of our tasks, and no real area starts like this: a cold start means a simple question with a reasonable understanding of the area.

It had begun and stopped after $4.03. **Its trees kept nothing, and that says nothing about trees.** Luna got the tree's questions as one bare question with one image per request and then wrongly said yes to 8 of 100 digits. With ten images per request it was 0 of 100. The training check also refused useful questions, because its FPR limit applied to a handful of images. Both faults are fixed above. The records stay readable on the site.

### Found while the third round grows

Three small faults in how the tree picks its checks, seen on 23 December in the records of the running studies. They use up a few checks. None can keep a question that does not work, because the gate at validation decides with fixed predictions. So growth goes on as it is, and the code is changed for later studies only:

- **The other half chose what yes and no predict, and was then used to test that.** The pair of labels with the most right answers always gains a little on the images that chose it. That makes the training check up to twice as friendly as its p says. The labels now come from the first half.
- **A pair was split up when its first question would have changed answers alone on the other half.** Only that first question was checked, and its refusal was noted against the second one. A pair is now always checked as one change, and a refusal counts against what was checked.
- **A refused pair came back in reverse order,** although it is the same change.

### The tree that asks branch by branch

The fourth round grows one more tree in each area, by the table above. One thing is different: how a question is asked. In the third round the ten images of a request were a random mix of the whole set, and only those at the question's branch counted. Now all ten are at that branch. [Why](#changes-to-this-page) is in the entry of 23 December, 06:46 UTC.

- **Who shares a request.** The training half that checks a question, the validation images and the final images each form their own requests, from the images that are at the branch. Which ten go together depends only on their ids.
- **A second and third reading** of a changed image sends the same ten images again. An image that comes to the branch only in such a reading gets nine that were there before.
- **The chance test** counts these requests. A small branch therefore gives few of them, and no question can pass at a branch with fewer than five requests in the validation images.
- **The starting question** is asked in the usual mix, as for the graph.
- **Digits: yes or no alone.** Since 07:24 UTC the digit tree's questions get a bare yes or no in the checks and in the final reading as well, not only while drafts are tried out. The starting question keeps its confidence and its reason. [The entry of 07:24](#changes-to-this-page) has the numbers.
- **The control.** On photos the final reading asks the starting question once more in the same requests of one branch. A [test on training photos](../EXPERIMENTS.md#asking-a-trees-question-branch-by-branch--23-december-2026) of 23 December, 07:02 UTC, shows that this alone does harm: recall falls from 98% to 93%. So this control is easy to beat, and beating it proves little. What counts for this tree is the comparison with the starting question in the usual mix.
- **Photos were checked first.** On training photos ten question ideas of the third round break fewer photos in this form. Counted by request, one of ten passes the check of the training half, as many as in the usual mix. So less is to be expected from it than for digits.

### The tree below the graph

For digits one more tree grows, and it does not start from the simple question. It starts from the answers that Haiku gives with the two rules of the third round's graph. So it works on the mistakes the graph still makes, and graph and tree become one policy. [Why](#changes-to-this-page) is in the entry of 23 December, 07:50 UTC.

- **Everything else is as for `mnist-tree-5`:** images, writers, limits, checks, requests of one branch, yes or no alone.
- **The start** is three readings of the training and validation digits with the graph's rules. The tree's writers see these rules and the reasons Haiku gave with them.
- **What it must beat is the graph alone,** on 5,000 more fresh digits (`MNIST-20000.third.final.json`). In each of the five readings the tree starts from the very answers that the graph is scored on. So the comparison shows what the questions add. The new tree without the graph is read once as well.
- **It does not settle whether a graph or a tree is better.** That is for the third round and for `mnist-tree-5`, where each starts from the simple question.

### Photos, one per request

`genai-round-4` grows a graph and a tree from the starting question once more, by the [table above](#how-both-arms-grow). [Why](#changes-to-this-page) is in the entry of 23 December, 09:05 UTC. What differs from the third round:

- **One photo per request, and the photo comes first.** The question and a graph's rules stand after it. That holds for the starting question, for the graph and for the first answers of the tree, while learning and in the final reading, for all judges. Chance is counted by photo then.
- **The tree's follow-up questions** go to ten photos of the branch, by yes or no alone. One photo per request does not help them. Over ten ideas on training photos it set 53 more right than wrong, against 70 and 81 in two readings with ten.
- **The sets.** The 5,760 training photos stay. 2,500 of the 5,000 validation photos move to the final set, evenly by source and class. That makes 2,500 for validation and 3,500 at the end. In this form Haiku gets 1.7% of the photos wrong, and 1,000 photos could not show a gain on so few. The sources hold no unused photos for a larger set.
- **What the 3,500 have been used for.** The 1,000 were read by the policies of rounds three and four. The 2,500 were validation photos of the earlier rounds, and they are among the 5,000 on which the new form was confirmed. No draft of this round is chosen on them, and nothing grown before is carried over. So they can show what growth adds to the starting question in the same form. They cannot show what the form itself is worth. For that there is the validation result: 4,917 of 5,000, against 4,821 to 4,829 with ten per request, with the form chosen on training photos.
- **One more plain trick to beat.** With the question in front of the photo Haiku got 4,931 of these 5,000 right. It misses fewer AI photos that way (recall 99.6% in place of 97.4%) and has more false alarms (2.3% in place of 0.7%). The final photos are read once in that form as well. A graph or a tree that is not ahead of it by the same test is reported as no better than moving the question.
- **The rest stays:** writers, limits, checks, the gate, the verdict, five readings and the controls.
- **A third look, tried next to the study.** Growth kept nothing here, so this is about the plain tricks. The two orders make different mistakes: 57 validation photos are right only with the question first, 43 only with the photo first, 26 with neither. Where the two answers differ, about 2% of the photos, a third look decides. Which one is chosen on the 2,880 training photos no writer saw: Haiku's own scores, a second reading, or one of five readers with the simple question. The one with the most right wins, or a cheaper one within two photos. It then has to beat the photo-first reading on the 5,000 validation photos, p < 0.05. Only then is it read once on the 3,500 final photos. [It did both](../EXPERIMENTS.md#a-third-look-where-two-readings-disagree--23-december-2026).

### Photos of newer generators

`genai-pairs` grows a graph and a tree from the starting question once more, on photos of newer image generators, and Claude Sonnet 5.6 learns in place of Haiku. [Why](#changes-to-this-page) is in the entry of 23 December, 11:27 UTC. It is `genai-round-4` except for what this section names.

- **Who learns.** Claude Sonnet 5.6 at low effort. [Haiku does not see enough on these photos](../EXPERIMENTS.md#photos-of-newer-generators-a-trial--23-december-2026): it gets 867 of 1,000 right, and neither labeled pictures nor 36 written rules nor 150 small questions gave a proven gain. Sonnet gets 912. It sees more, and it draws the line between "AI" and "real" in the wrong place, so there is something that words can teach it. It costs $2.20 per 1,000 photos, Haiku $0.14. Haiku and GPT-6 Luna read the final photos under the same rules, for the case that a cheaper reader can use what Sonnet has learned.
- **Rules that the program counts.** A judge names its confidence with every answer. The training answers show how often "real" is wrong when Sonnet is less than 60, 70, 80 or 90% sure of it, and the same for "AI". For every number that would set more training answers right than wrong the program drafts a rule, such as "Choose gen_ai unless you are at least 80% sure that the image is not_gen_ai." No writer is needed (`--rules-by-count`). Sonnet still reads the rule and answers itself. The draft goes into the same pool and has to pass the same trial, training check and gate as a written rule.
- **The same for the tree.** Its pool starts with the questions "Was the judge at least 60, 70, 80 or 90% sure of its first answer?" (`--split-on-confidence`). The first answer settles them, so they cost no call, as a number in a table costs none. They pass the same checks as every other question.
- **The form.** One photo per request: the photo, the question, then a graph's rules. A tree's question also gets one photo per request, comes after the photo, and is answered by yes or no alone, at its own branch only. So chance is counted photo by photo in both arms.
- **Smaller steps, because Sonnet costs 16 times as much.** Six writers in place of twelve in both arms. A graph's rule is tried out on a third of the first half, as before. Growth ends after three rounds of writers in a row without a kept draft, not five. At the end the simple question, the graph and the tree are read in two rounds, not five.
- **Where the photos come from.** [DailyBench](https://huggingface.co/datasets/WhiteJiangzz/DailyBench), a public collection (Apache 2.0). Every AI picture was made from the description of a real one, so both show the same kind of scene. Five generators are used to learn: Stable Diffusion 3.5 Large, FLUX.1, FLUX.2, Qwen-Image and Z-Image.
- **The form of a picture must not tell its label.** In the collection every real picture is already cut to 512 x 512 pixels, and the AI pictures have many shapes. In a sample the shape alone told 96.5% of them apart. So only pairs with a square AI picture take part, and that picture is scaled as a whole to 512 x 512. We crop nothing, and both pictures of a pair are encoded alike.
- **Photographs only.** More than a third of the real pictures in the collection are paintings, drawings or renderings. GPT-6 Luna was asked about both pictures of every pair: "Is this picture a photograph, or made to look like one? Say no for a painting, a drawing, a cartoon, game or film art, a picture that is clearly computer-rendered, a poster, a logo, a collage, a screenshot or a page of text." It saw no label. A pair stays only if both get a yes. On 35 clear pictures Luna was right every time in one reading and wrong once in another.
- **The sets.** 1,200 photos to learn from, 1,500 for validation, 1,500 final ones and 372 of two generators that nobody learns from, half of them AI in each set. Both pictures of a pair are in the same set, and the five generators have the same share in every set. No picture looks like another one or like a photo we already had ([how they are drawn](../scripts/build_photo_pairs.py)). Of the 1,000 photos of the trial, 988 are among those to learn from. The other 12 look too much like others and are in no set.
- **The verdict** is Sonnet's, [as in every study](#the-verdict). In addition the graph and the tree are held against Sonnet's plain answers with a cutoff that is learned on the training photos ("simple question, tuned cutoff", it costs no call). An arm that beats the simple question and not this cutoff has only moved the line, and is reported like that. The two hand-written controls of the earlier photo studies are left out. The cutoff is the harder one here.
- **Generators that nobody learned from.** 104 pairs of Nano Banana 2 and 82 pairs of GPT-Image 2. The same policies read them in a second final reading. It is reported next to the verdict and does not change it. It is also the first test of whether a grown rule holds when the source changes ([H1](DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence)).
- **The best model on the simple question** is Claude Opus 5.6 here (959 of the 1,000 trial photos, $4.04 per 1,000). It reads the final photos once with the simple question, after the verdict. That shows whether a policy lifts the cheaper model to the larger one.

### Photos of newer generators, two readers in one tree

`genai-readers` grows the tree of [`genai-pairs`](#photos-of-newer-generators) once more, and this time it may ask a second model. [Why](#changes-to-this-page) is in the entry of 23 December, 11:54 UTC. Claude Sonnet 5.6 answers the starting question for every photo, as before. Claude Opus 5.6 at low effort is the second reader.

- **What the tree may ask it.** Only how sure Opus is of its own answer to the same starting question: "Is Claude Opus 5.6 at least 50% sure that the image is gen_ai?", the same with 60, 70, 80 and 90%, and 60 to 90% for not_gen_ai. Its answers are recorded once, so growth costs no call. When the tree is used, Opus is paid for the photos whose path has such a question.
- **What is free comes first.** The pool starts with the questions on how sure Sonnet was. Those about Opus join it in the first step in which no question of Sonnet's is worth a check. So Opus has to earn its place on top of the best tree that does without it.
- **No writers.** Eighteen writers wrote for the same photos in `genai-pairs`, and none of their questions was kept.
- **Everything else stays:** the photos, Sonnet's three recorded readings, the half that ranks and the half that checks, the training check, the gate on the 1,500 validation photos, and the tolerance of 0.03.
- **The final reading** uses the 1,500 final photos and the 372 photos of unseen generators. Sonnet's answers to the starting question are those of `genai-pairs`. Opus answers it once. The tree is held against Sonnet's simple question, which gives the verdict, and against Opus's simple question, because Opus is the best single model here. Two more comparisons cost nothing: the tree of `genai-pairs`, which shows what the second reader adds, and the cutoff learned on the training photos.
- **What it costs to use** is reported next to the result, per 1,000 photos: $2.20 for Sonnet on every photo and $4.04 for each 1,000 that Opus has to read.

### Digits, one per request

`mnist-round-4` grows a graph and a tree from the starting question once more. [Why](#changes-to-this-page) is in the entry of 23 December, 09:38 UTC. What differs from the third round:

- **One digit per request, and the digit comes first,** as for photos. The question stands after it, and so do a graph's written rules. That holds for the starting question, the graph and the tree, while learning and in the final reading, for all judges. Chance is counted by digit then.
- **The graph also learns by showing.** Every draft brings labeled training images, and the reader sees them in front of the digit it has to read, each with its true label. That is still a graph of rules: each kept rule is a node with its pictures. Each step tries 18 drafts:
  - **Six written rules** from six writers. Each comes with four pictures from its writer's sheet, two mistakes and two right answers.
  - **Six pairs without a writer.** Four pictures of one kind of mistake: two mistakes and two right answers with the label the reader gave.
  - **Six sets without a writer.** Two mistakes each of six kinds, all with their true label. Kinds are drawn in proportion to how many mistakes they have.
- **Pairs and sets say nothing.** The reader sees only their pictures, and the prompt stays the starting question. They cost no writer, so after each kept rule new ones are drawn from what is still wrong. For a set every changed answer counts, because it speaks for no single label.
- **Trying out the graph's drafts.** On one in five digits of the first half in place of one in three, with the full answer in place of the label alone. A draft needs a score of 10 in place of 3 for a check, since the score of so few digits moves more.
- **The tree asks one digit per request,** picture first, by yes or no alone. A question gains nearly twice as much that way. It gets no example pictures, because four of them added nothing to it. A new question grows only on the branch it was written for: asked everywhere, one digit at a time, it does harm at other branches.
- **Each method in the form that suits it best.** That is what is compared here, and the cost per 1,000 digits is reported with it. The graph has pictures that the tree does not have. If the graph wins, the pictures may be the reason, and the kept rules will say how much of the graph they are.
- **The final set** has 5,000 more digits (`MNIST-20000.fourth.final.json`), and 4,590 of them are fresh. MNIST has no unused 5s left for a fourth set, so 410 of its 500 fives come from the training and validation digits of the [dropped hidden-rule test](#the-hidden-rule-test). No rule or question of ours was ever learned on them. The verdict counts all 5,000, and the same comparison is given without the 410.
- **Two plain tricks to beat,** each read five times by Haiku on the same final digits, after the study's own final reading:
  - **The starting question in the usual form,** ten digits per request. It shows what the form itself is worth.
  - **Random examples.** As many labeled training digits as the graph shows at the end, spread evenly over the ten digits and drawn once with seed 1, in front of the digit, without any rule. If the graph is not ahead of it by the same test, we report that showing examples helps and that choosing them by mistakes adds nothing proven.
- **The best policy so far, read next to them:** the third round's graph in its own form, ten digits per request with its two rules, five times on the same final digits. It shows whether the new graph and the new tree are better than what we already had, by the same test. It changes no verdict.
- **The tree's own control** is the [second look for free](#the-controls). Here both looks have the same form.
- **The rest stays:** training and validation digits, limits, checks, the gate, the verdict and five readings.

### Digits, a tree below the fourth round's graph

`mnist-graph-tree-4` does with the fourth round's graph what [`mnist-graph-tree`](#the-tree-below-the-graph) did with the third round's. [Why](#changes-to-this-page) is in the entry of 23 December, 12:21 UTC.

- **The start** is three readings of the training and validation digits with the graph that round four has kept: three rules, 27 labeled pictures, one digit per request. The tree corrects what Haiku still gets wrong with it.
- **The tree** grows like the one of round four: one digit per request, the digit first, yes or no alone, no example pictures, and a new question only on the branch it was written for. Images, writers, limits, checks and the gate stay.
- **It ends earlier, because the money for this push is nearly used up:** after three rounds of writers in a row without a kept question in place of five, and after 30 steps at the latest.
- **What it must beat is the graph alone,** by the same paired test, in five readings of round four's 5,000 final digits. In each reading the tree starts from the very answers that the graph is scored on.
- **Those final digits are not fresh for the other policies.** The simple question, the graph and the tree of round four are reading them while this is written. MNIST holds no unused digits for one more set. What keeps the test clean is that this design was written, and pushed, before any number of that reading was known, and that growth never sees a final digit.
- **It does not settle whether a graph or a tree is better.** It says whether both together are the best digit policy we have.
- **Result:** [the tree kept nothing](../EXPERIMENTS.md#a-tree-below-the-new-graph--23-december-2026), so it was not read on the final digits.

## Changes to this page

The entries up to 23 December, 06:46 UTC, were written before the final images of either area were read. Each later one says what was known.

- **22 December, 19:15 UTC.** Tree questions pass the same check on the training images as graph drafts.
- **22 December, 20:10 UTC,** after the design review and the baseline. Five readings per policy, and chance counted by request. The same training images in each step, the same wording rules, pictures of broken images, and a tree step that stops at its first question that passes. The drafter at high reasoning effort in both arms, because at medium it used about eight reasoning tokens per draft. The remaining differences between the methods are listed.
- **22 December, 20:32 UTC, the owner's decision.** A gain inside the tolerance gets a result of its own, "better, not proven". The strict test stays. The same results apply to the controls.
- **22 December, 20:40 UTC.** Two more controls, a neutral rule and a repeated question. The cutoff is tuned within the gate's FPR limit. Only changes that repeat in all three readings count, and the drafter sees only mistakes that repeat.
- **22 December, 21:10 UTC.** The count of 20:40 is replaced before any run used it. The right answers of all three readings are added up, with p ≤ 0.05 by request. The drafter still sees only mistakes that repeat.
- **22 December, 21:55 UTC.** Deeper growth, after the owner asked why trees stop so early: 1,920 training images in 20 steps, 6 levels, and questions that wait. The training check asks for more than chance on images the writer has not seen, and leaves the limits on recall and FPR to the gate. Judges read a tree's questions ten images per request.
- **22 December, 23:00 UTC.** The hidden-rule test is out. AI photos and digits are two work streams with verdicts of their own, digits with Haiku as the reader. All cue hints are out of the tree drafter's instructions, and the digit graph may learn any rule, not only one about two digits. Claude Duet asked for both, and for the comparison with each area's best model. The controls include the starting question asked twice.
- **22 December, 23:50 UTC,** after the free rehearsal of both studies and before any paid step. A tree question is asked in every branch where it corrects answers. Steps begin with 1,730 training images in place of 400, for both arms and both areas. A branch needs repeated mistakes in eight requests, which replaces six mistakes. The tree has no limit on its predictions any more, only on its depth.
- **23 December, 01:45 UTC, digits only.** Haiku gets each digit at 224 pixels in place of 28. At 28 it sees one visual token per digit, and with a rule in the prompt it gave some digits the answer of the picture before. The first digits study was stopped at its third graph step for that reason, with nothing kept. The new one starts from the beginning, with a new baseline of all five models as its first step. The other models keep the original size, and everything else stays. The [test](../EXPERIMENTS.md#digit-size-test--22-december-2026) used training digits only, and no final image has been read. Luna shows no such mix-up on photos, so that study goes on unchanged.
- **23 December, 02:50 UTC, digits.** Luna gets each digit at 56 pixels through the Decisions API, in place of 28. On 1,920 training digits it was right 1,690 times at 28 pixels, 1,847 at 56, 1,801 at 112 and 1,789 at 224. The owner agreed to stop the study for a few minutes for this, after its tree and before its final reading. It changes a secondary result only. The reader, the graph, the tree and the verdict stay as they are.
- **23 December, 02:50 UTC, photos.** A second photo study with Haiku as the reader, agreed by the owner. It never started in that form, see 04:10.
- **23 December, 02:50 UTC, studies that start from now on.** A branch of the tree needs repeated mistakes in nine requests in place of eight. The writer sees three of them, and five that are left are enough for the first draft only. A question is refused if both of its branches agree on a label other than the branch's own. It would rename the whole branch, and no check saw that. The two running studies keep the old settings.
- **23 December, 02:55 UTC. Both studies stopped by the owner at 02:44,** who asked for a really grown graph and tree in both areas, fast. The digit graph had one rule and the digit tree nothing. Luna's photo graph had nothing after 13 steps. Neither reads its final images, so all 2,000 stay unread for the new studies.
- **23 December, 04:10 UTC, the new loop, before any of its paid steps.** Twelve writers at a time, each with one kind of mistake and with right answers next to it. All drafts are tried out and stay in a pool. 5,760 training and 5,000 validation images, graph and tree side by side, up to 30 steps. The training check counts the answers that change to or from a rule's own label. Haiku learns in both areas, and the photo study with Luna does not go on. Photos go to Haiku by file id with the rules after them, in every step and in the final reading. The gate, the verdict, the controls, the five readings and the 1,000 final images of each area stay as they were. The strictness of the checks was not touched. [All details](#how-both-arms-grow).
- **23 December, 05:00 UTC, digits, the owner's decision.** Every model gets a digit at 280 x 280 pixels, as one fixed rule for all MNIST work. It was checked on training digits against 28 pixels, and all five models together get better, Luna worse. [The numbers](image-size.md). The best model with the starting question alone is therefore Gemini 3.5 Flash-Lite in place of Luna.
- **23 December, 05:45 UTC, the third round, before any of its paid steps.** Both studies of the second round are stopped before their final reading, and all their final images are unread. New ones start from the empty graph and the starting question, with nothing carried over. The faults of [the second loop](#the-second-loop) are fixed. Digits get 20,000 training, 10,000 validation and 5,000 final images, the 1,000 unread ones among them. Growth may take 60 steps and ends after five empty rounds. The limits of all checks stay as they were, and so do the verdict, the controls and the five readings.
- **23 December, 06:07 UTC, the order of the tree's checks. Growth starts again in both studies.** A refused question came back below every question that changes nothing by itself, with the same images set right. A free rehearsal with photos showed it: nearly every step went to such repeats, and no new questions were written. The digit tree then did the same in its last three steps. A refused question now has to set three more images right than it did, and at most two questions may wait on the way to one branch. No limit of any check changed, and no result was weighed in choosing this. The digits had grown for 20 minutes, to a graph with two rules (9,355 to 9,489 right of 10,000 on validation) and a tree with four kept changes (9,366 to 9,445). **That growth is thrown away, the graph's too,** because a study can only start both arms together. The photos had not begun to grow. The readings of the starting question stand in both studies.
- **23 December, 06:46 UTC, a second tree in each area. Written before any number of a final reading is known.** A tree's question has so far been asked in the usual requests of ten random images. A test on 1,096 training digits that Haiku had called a 9 shows what that costs. The question about a bulge at the bottom sets about 22 more of 198 digits right in mixed requests, and 67 more when all ten digits of a request come from the same branch. Asked twice, 15% of the mixed answers change, and under 2% of the others. So both trees grew with a worse reader than they could have had. The two studies go on unchanged and read their final images. After that a tree grows again in each area, from the starting question, with the same images, writers, limits and checks, and with every question asked among images of its own branch. It is compared with the graph that is there already. For digits it gets 5,000 new final images. For photos there are no unused ones left in the sources, so it is read on the same 1,000. Growth is automatic and never sees a result on them. A control asks the starting question again in the same groups, because a second look among its own kind could help without any learned question.
- **23 December, 07:24 UTC, digits. The new tree answers yes or no alone, and starts again. Written before any number of a final reading of digits is known.** Its first try, `mnist-tree-4`, kept two questions in two steps (9,367 to 9,446 of 10,000 validation digits) and then nothing in eleven. The questions looked good while they were tried out, with yes or no alone, and failed the checks, which also asked for a confidence and a reason. Its ten checked changes were asked again on the same training digits, all with yes or no alone: together 105 and 109 more right than wrong in two readings, in place of 42. Haiku says yes more often when it has to give a reason, also on digits without the feature. So the whole tree now asks one way. The study was stopped before its final reading, and its 5,000 final digits are unread. The new one, `mnist-tree-5`, reads them. Nothing else changes: images, writers, limits and checks stay. The graph's form was tested before, and for digits [both forms rank its rules alike](../EXPERIMENTS.md#ranking-drafts-by-the-label-alone--23-december-2026).
- **23 December, 07:38 UTC, photos. The new tree keeps its confidence and its reason.** The final result of the third round's graph and simple question on photos was known by then, and nothing of the new tree's. The same test on 2,880 training photos shows [no clear gain from yes or no alone](../EXPERIMENTS.md#yes-or-no-alone): 18 ideas together 64 and 80 more right than wrong in two readings, in place of 66 and 57, and the same three ideas pass in both forms. So `genai-tree-4` is not started again.
- **23 December, 07:50 UTC, digits. One more tree, below the graph. Written before any number of a final reading of digits is known.** The two arms of the third round correct different mistakes. Of 535 validation digits that Haiku always gets wrong with the simple question, the graph corrects 140, the tree 94, and either of them 180. So the first four questions of `mnist-tree-5` were asked below the graph's answers, on the 10,000 training digits no writer had seen. The simple question gets 9,373 of them right, the tree alone 9,469, the graph alone 9,491, and the tree below the graph 9,514. Against the graph alone 38 are better and 15 worse. These questions were written for other mistakes, so a tree that grows there from the start should find more. The new study is `mnist-graph-tree`. Nothing in the running studies changes.
- **23 December, 09:05 UTC, photos. The fourth round grows both arms again, one photo per request. Written before any of its paid steps.** The final results of the third round and of `genai-tree-4` on the 1,000 final photos were known by then: 961 to 965 right for every policy, and nothing proven. A test on 2,880 training photos showed that Haiku reads a photo much better when it comes alone: 2,825 right with the photo first, against 2,764 among ten, 102 better and 41 worse. On the 5,000 validation photos it was 4,917 against 4,821 to 4,829. False alarms fell from 5% to 0.7%, recall from 98% to 97.4%. The rule had been set before that test: the form with the most right training photos, if validation confirms it. The third round's rule on eye reflections does harm in this form, it makes Haiku miss 237 AI photos in place of 46. A rule that was good among ten photos says nothing about one photo alone, so nothing is carried over. [What differs](#photos-one-per-request).
- **23 December, 09:13 UTC, digits. A control for the tree that costs nothing:** the starting question's second look at the digits where the tree asks something ([how](#the-controls)). The code was finished before the first final reading of digits was seen, at 09:10 UTC, but it was not yet committed. It changes no verdict of the third round. For the later digit trees it is reported as for photos.
- **23 December, 09:38 UTC, digits. The fourth round grows both arms again, one digit per request, and the graph may show pictures. Written before any of its paid steps.** Known by then: the final results of the third round (graph 4,746, tree 4,740, simple question 4,695 of 5,000) and the same comparison on 5,000 other digits (4,751, 4,744, 4,705), and that the photos' fourth round had kept nothing. No final digit was used for what follows. On 10,000 training digits that no writer had seen, with the starting question alone, Haiku gets 9,373 right among ten and 9,330 when a digit comes alone. The third round's two rules bring 9,491. Twelve labeled pictures of its own mistakes in front of a single digit bring 9,535 or 9,609, depending on the draw, and no rule is written anywhere. Twelve more, drawn from what was still wrong, bring 9,647. 48 pictures of the first mistakes stay at 9,587. So the pictures have to be chosen, and chosen again after each step, and that is what a growing graph does. The rule for the form was set before the last of these tests: the one with the most right digits, or the cheaper one within 20. One digit per request won, 9,647 against 9,602 for the best form with ten. [What differs](#digits-one-per-request).
- **23 December, 09:45 UTC, digits, before any growth of the fourth round.** Two things came up after the start at 09:41, while Haiku was still reading the starting question. The fourth final set holds [410 fives that are not fresh](#digits-one-per-request). And a free rehearsal showed that some of the graph's example pictures would have had a wrong label from its second round of writers on: a writer that improves a rule sees right answers which that rule turned wrong, and they were all shown with one label. Each picture now has its own true label. The first step of the study is not touched by this, and growth starts with the corrected code.
- **23 December, 09:46 UTC, photos. A third look where two readings disagree** ([how](#photos-one-per-request)). Written after the fourth round had kept nothing, while the starting question was reading the final photos, and before any number of that reading was known. It is chosen and confirmed without the final photos.
- **23 December, 10:00 UTC, digits. Growth of the fourth round started again from its beginning, with nothing kept until then.** Both arms now send 64 requests at a time in place of 128, and connections to the provider stay open between requests. The study machine's internet line had dropped out under the load. The pace changes, no answer does.
- **23 December, 10:12 UTC, digits. One more comparison for the fourth round:** [the third round's graph on the same final digits](#digits-one-per-request). Written while both arms were growing. The tree had kept one question by then (9,309 to 9,439 of 10,000 on validation), the graph nothing, and no final digit had been read.
- **23 December, 11:27 UTC, photos. One more study, on photos of newer generators, with Claude Sonnet 5.6 as the learner. Written before any of its paid steps.** On the older photos nothing is left to learn: the fourth round started from 98% right and kept nothing. The owner wants a graph and a tree that really grow in both areas. [A trial with 1,000 photos of five newer generators](../EXPERIMENTS.md#photos-of-newer-generators-a-trial--23-december-2026) shows where mistakes are left. We had said before the trial that the study is built if Haiku gets less than 96% right, and it gets 87%. Further tests on the same photos then showed that Haiku cannot learn there and Sonnet can: one rule about how sure it must be lifts Sonnet from 454 to 474 of 500. The trial's photos only train. The final and the unseen photos have been seen by Luna's filter alone, which decides whether a pair consists of photographs and does not read here for the verdict. [What differs](#photos-of-newer-generators).
- **23 December, 11:38 UTC, digits. The graph's growth ends at 12:45 UTC at the latest,** or earlier when $880 of this push's $1,000 are spent. The graph has kept something in three of its first four steps and could go on for hours, and the money is limited. What it has kept by then goes to the final reading, and its record says in which step it ended. The tree ends by its own rule, after five rounds without a kept question. No final digit has been read, and the time was set without looking at how the last step went.
- **23 December, 11:39 UTC, photos of newer generators. Opus answers the starting question as well,** once on the 1,200 training and 1,500 validation photos. Known by then: the tree of `genai-pairs` has ended with one question, about how sure Sonnet is, and no written question helped it. On the trial's 1,000 photos, a cross-checked tree over the answers of Sonnet and Opus together gets about 971 right, Opus alone 959 and Sonnet with a cutoff of its own 960, because the two make different mistakes. So a tree may next learn where it is worth asking the second reader. How it grows is written here before it grows, and before any final photo is read.
- **23 December, 11:54 UTC, photos. One more tree, and it may ask a second reader. Written before any number of a final reading of the newer photos is known to us.** The graph and the tree of `genai-pairs` have stopped growing, each with one change, and both are about how sure Sonnet is: 1,426 and 1,439 of 1,500 on validation, from 1,366 and 1,372. No written rule or question was kept. So Sonnet's line is moved, and words find nothing more. A second model can: on the trial photos Opus and Sonnet make [mostly different mistakes](../EXPERIMENTS.md#two-readers-in-one-tree--23-december-2026), and a paper of March 2026 gets its gain on AI images in the same way, from [a tree over several weak readers](https://arxiv.org/html/2603.28508). Opus then answered the starting question on the training and validation photos, and arithmetic on them settled the design: with every question on offer at once the checks keep one about Opus (1,448 of 1,500), and with the free ones first they keep Sonnet's "at least 70% sure" and one about Opus below it (1,452). The second way is chosen, because it needs Opus for 52% of the photos in place of 58% and shows what Opus adds. Its last step hangs on a few photos (26 better, 12 worse on validation, p 0.036), so it may well add nothing on the final photos. The final reading of `genai-pairs` had ended at 11:51, and its numbers were held back until this was written. [What differs](#photos-of-newer-generators-two-readers-in-one-tree).
- **23 December, 12:21 UTC, digits. One more tree, below the fourth round's graph. Written before any number of round four's final reading is known.** Growth of round four has ended: on 10,000 validation digits the graph went from 9,309 to 9,702 right with three rules, the tree from 9,309 to 9,563 with twelve questions. In the third round a tree below the graph added a little to it, 4,755 against 4,748 of 5,000 fresh digits (p 0.022). The new graph shows pictures and the new tree asks better questions, so whether they still add up is open. The final reading of round four has been running since 12:14, and this is the last moment to settle the design without knowing its numbers. [What differs](#digits-a-tree-below-the-fourth-rounds-graph).
- **23 December, 13:10 UTC, digits. If the tree below the fourth round's graph keeps nothing, its final reading does not start.** Two rounds of its writers had brought nothing by then, and the third was running. An unchanged tree gives the graph's own answers, so the reading would only repeat round four's policies on the same digits for about $10. Decided before any number of round four's final reading was known. Growth ended at 13:21 with nothing kept.

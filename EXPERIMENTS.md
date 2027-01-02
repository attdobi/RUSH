# RUSH experiments

**Does a policy that grows from labeled examples improve decisions over the simple question?** Compare the last retained policy with step 0 of the same run, for each labeler alone and for their majority vote. A better vote alone cannot establish that every labeler benefited. [The answer so far](#the-answer--22-and-23-december-2026) stands first, then every run behind it.

**Who should decide, at the best price?** That is RUSH's second pillar, with a section of its own: [Graduation & Escalation](#graduation--escalation-know-when-to-pay-for-a-second-opinion--24-december-2026). On digits, asking a stronger judge only where a cheap one was unsure was nearly as accurate as asking the stronger one every time, for 63% less.

**[Results report for 20 to 22 December](docs/RESULTS-2026-12-22.md)** · [Technical reference](docs/TECHNICAL-REFERENCE.md) · [Standard growth protocol and diagram](docs/standard-growth.md) · [Round-one run log](EXPERIMENTS-AND-LEARNINGS.md) · [Handoff](HANDOFF.md)

## The answer · 22 and 23 December 2026

**Can a growing policy improve AI labeling?** AI models can label images, but they make mistakes. RUSH tries to make them better with a policy: guidance that grows step by step out of those mistakes. This section covers the runs of 22 and 23 December 2026, on handwritten digits (MNIST) and on AI-generated photos. These are two separate studies, and each has its own answer. The runs have ended. The owner's report, a Google Doc, tells the same story with the same numbers.

- **The question.** An AI model, the drafter, grows a policy as a graph or as a tree. Does that label images better than one simple question?
- **What we did.** We fixed one model as the labeler, Claude Haiku 5.5, and tried to improve its decision quality. GPT-6 Luna and Gemini 3.5 Flash-Lite then labeled the final images with the same policies.
- **Digits: yes.** Haiku went from 94% right to 95% with rules in words. With labeled digits, which only the graph could show, it reached 97%.
- **AI photos: no proven gain.** Haiku already got 96% to 98% right with the simple question.
- **The rules do not carry over reliably.** They were written from Haiku's mistakes. Luna got worse with them in eight of nine comparisons. Gemini got better in two of seven and worse in one.
- **Three labelers together know more than one.** With the simple question their majority vote got more digits right than any one of them in both tests that all three labeled. On photos Haiku alone was better. The images on which the three disagree hold 85% to 97% of each labeler's mistakes.
- **[The Decisions APIs on the grown tree](#the-decisions-apis-on-the-grown-tree).** The digit tree did not help the Decisions APIs of OpenAI and Google. In test 3 OpenAI's fell from 92.7% right with the simple question to 78.3%. Google's shows no clear change, 95.2% and 94.8%. The tree had grown from Haiku's mistakes.
- **[Next step](#next-steps).** We try to improve the decision quality of a group of labelers in place of one. It has not been started.

The older sections of this page also call a labeler a judge or a reader, and the drafter a writer.

### What we tested

**One simple question is the baseline.** Digits: "Review the image and return the digit in the image (0–9)." Photos: "Is this image AI-generated (made by a generative image model) rather than a real photograph?" A labeler is an AI model that answers this question for an image. What it gets right with the question alone is the score to beat.

**We fixed one model as the labeler, Claude Haiku 5.5, and tried to improve its decision quality.** With one labeler for every policy, a difference between graph and tree cannot come from the labeler. On digits we chose Haiku because it made the most mistakes of the three models, so it had the most to learn. On photos GPT-6 Luna came first. Its graph kept nothing in 13 steps, because [Luna could not see what the rules described](#why-lunas-photo-rules-fail--23-december-2026). So Haiku took over there too.

**A policy grows in steps.** An AI drafter, GPT-6.3 Astra, looks at images that Haiku got wrong, next to images it got right, with their true labels. It writes a rule or a question. The change stays only if Haiku then gets more images right, first on training images and then on separate validation images ([the checks in detail](docs/graph-vs-tree-rule.md#how-both-arms-grow)). We grew policies in two shapes:

- **A graph** puts pieces of guidance around the question: rules in words or labeled examples. The labeler gets all of them with every image.
- **A tree** starts with the labeler's own answer to the question. Where training showed repeated mistakes it asks yes or no questions, one after another, until it reaches a label.

![How the knowledge graph of digit test 3 grew, step by step, from the question alone to one rule in words and 27 labeled digits](https://raw.githubusercontent.com/attdobi/RUSH/6ddecc0877da31ba765280216b1ce8b48e517e84/docs/figures/graph-growing-digits-test-3.jpg)

*A graph while it grows, in digit test 3. Each step adds one piece of guidance that passed both checks. The counts are right answers on 10,000 validation digits, the mean of three readings by Haiku.*

![The decision tree of digit test 3 with its yes or no questions](https://raw.githubusercontent.com/attdobi/RUSH/6ddecc0877da31ba765280216b1ce8b48e517e84/docs/figures/grown-tree-digits-round-four.png)

*A grown tree, also from digit test 3. Haiku reads the digit first. Next to each end: how many of the validation digits that arrive there are right.*

**Three final tests in each study.** At the end all labelers read images on which the tested policy had not been grown or checked. Haiku read them five times with each policy. One reading is one pass over all of these images. Luna and Gemini read them once with each policy and twice with the simple question.

| Final test, and its record | What was tested | Why | Images: training, validation, final | Cost |
| --- | --- | --- | --- | ---: |
| **Digits, test 1:** [the third round](#the-third-round-digits--23-december-2026), `mnist-growth-3` | A graph and a tree with rules in words, ten digits per request | The main question: does either one beat the simple question, and which is better? | 20,000, 10,000, 5,000 | $125.59 |
| **Digits, test 2:** [the new tree](#the-new-digit-tree--23-december-2026), `mnist-tree-5` | The same graph on other digits, and a new tree | On training digits a tree's questions had worked better [among digits of the same branch and with yes or no alone](#asking-a-trees-question-branch-by-branch--23-december-2026). So the tree grew again | 20,000, 10,000, 5,000 others | $40.62 |
| **Digits, test 3:** [the fourth round](#the-fourth-round-digits--23-december-2026), `mnist-round-4` | A new graph that may also keep labeled digits, and a new tree, one digit per request | On training digits, [labeled examples of Haiku's own mistakes](#example-pictures--23-december-2026) had helped more than rules in words, 9,647 against 9,491 of 10,000 right | 20,000, 10,000, 5,000 others, 4,590 of them read for the first time | $119.65 |
| **AI photos, test 1:** [the third round](#the-third-round-ai-photos--23-december-2026), `genai-growth-3` | A graph and a tree with rules in words, ten photos per request | The main question, as for digits | 5,760, 5,000, 1,000 | $72.61 |
| **AI photos, test 2:** [the new tree](#the-new-photo-tree--23-december-2026), `genai-tree-4` | The same graph, and a new tree | The tree grew again, with its questions asked among photos of the same branch. No other balanced photos were left for the final test | 5,760, 5,000, the same 1,000 | $49.28 |
| **AI photos, test 3:** [the fourth round](#the-fourth-round-ai-photos--23-december-2026), `genai-round-4` | A new graph and a new tree, one photo per request | Haiku [reads a photo better when it comes alone](#one-image-per-request--23-december-2026), 4,917 against 4,821 to 4,829 of 5,000 validation photos right | 5,760, 2,500, 3,500 | $59.65 |

**Which labeler labeled which images:**

| Different images | What they were for | Haiku 5.5 | GPT-6 Luna | Gemini 3.5 Flash-Lite |
| --- | --- | ---: | ---: | ---: |
| 20,000 training digits | Finding mistakes, trying rules out | all | 1,920 | none |
| 10,000 validation digits | Deciding whether a rule stays | all | 5,000 | 1,271 |
| 15,000 final digits | Tests 1, 2 and 3 | all | all | 10,000, tests 1 and 2 |
| 5,760 training photos | Finding mistakes, trying rules out | all | 1,920 | none |
| 5,000 validation photos | Deciding whether a rule stays | all | 2,991 | 998 |
| 1,000 final photos | Tests 1 and 2 | all | all | all |
| 3,500 final photos | Test 3: the same 1,000, and 2,500 that had been validation photos | all | all | not read in test 3 |
| Image answers, every reading counted | | 6.8 million | 0.24 million | 0.06 million |
| Cost of these answers | | $391 | $26 | $40 |

Every rule in the final tests was written from Haiku's mistakes and kept on Haiku's scores. Luna's and Gemini's other answers come from the baseline, from smaller checks and, for Luna, from the first photo round. Gemini has no reading in test 3 of either study, because Google's monthly spending limit was reached. A policy grown from all three labelers has not been tested.

### What we learned

The next two tables show right answers in percent. "Better" and "worse" compare a labeler with its own simple question on the same images, and mean that chance alone would rarely do this (p below 0.05). Haiku's numbers are the mean of five readings. Luna's and Gemini's rest on one or two readings, so they are less certain. [The exact counts](#exact-counts-for-each-labeler) follow below.

**Digits: the grown policies made Haiku better.**

| Digits, right answers | Haiku 5.5 | GPT-6 Luna | Gemini 3.5 Flash-Lite | Majority vote of the three |
| --- | --- | --- | --- | --- |
| **Test 1,** 5,000 digits: simple question | 93.9% | 94.0% | 95.4% | 96.0% |
| Graph, rules in words | 94.9%, better | 91.8%, worse | 96.3%, better | 96.2%, no clear change |
| Tree | 94.8%, better | 94.4%, better | 95.4%, no clear change | 96.4%, better |
| Price of 1,000 digits: question, graph, tree | $0.040, $0.041, $0.200 | $0.05, $0.05, $0.24 | $0.48, $0.48, $2.16 | $0.57, $0.58, $2.59 |
| **Test 2,** 5,000 other digits: simple question | 94.1% | 94.2% | 95.0% | 95.9% |
| The graph of test 1 | 95.0%, better | 92.2%, worse | 95.9%, better | 96.1%, no clear change |
| A new tree | 94.9%, better | 93.6%, worse | 93.8%, worse | 96.0%, no clear change |
| Price of 1,000 digits | $0.040, $0.040, $0.051 | $0.05, $0.05, $0.06 | $0.48, $0.48, $0.60 | $0.57, $0.58, $0.71 |
| **Test 3,** 5,000 other digits: simple question | 93.5% | 93.4% | no reading | no vote |
| A new graph with labeled digits | 97.3%, better | 88.5%, worse | no reading | no vote |
| A new tree | 96.1%, better | 84.4%, worse | no reading | no vote |
| Price of 1,000 digits | $0.108, $0.096, $0.264 | $0.11, $0.17, $0.26 | | |

- **Haiku got better in all six comparisons.** With rules in words graph and tree bring the same, from 94% to 95%.
- **Labeled examples did more than words.** In test 3 the graph could also show digits that Haiku had misread, with their true labels, and it reached 97.3%. 27 labeled digits drawn at random, without any rule, already brought 95.5%.
- **Most of the gain is one digit, the 8,** which Haiku often took for a 9.
- **Graph or tree is still open.** With rules in words they tie. In test 3 the graph is 1.2 points ahead, but the tree had no place for labeled digits.

**AI photos: no proven gain.**

| AI photos: right answers, AI photos found, false alarms | Haiku 5.5 | GPT-6 Luna | Gemini 3.5 Flash-Lite | Majority vote of the three |
| --- | --- | --- | --- | --- |
| **Test 1,** 1,000 photos: simple question | 96.2%<br>found 98.5%<br>false alarms 6.2% | 87.5%<br>found 78.7%<br>false alarms 3.8% | 85.6%<br>found 83.6%<br>false alarms 12.6% | 94.6%<br>found 93.9%<br>false alarms 4.7% |
| Graph, one rule | 96.5%, no clear change<br>found 97.9%<br>false alarms 5.0% | 83.5%, worse<br>found 69.2%<br>false alarms 2.2% | 86.2%, no clear change<br>found 80.6%<br>false alarms 8.4% | 94.5%, no clear change<br>found 91.6%<br>false alarms 2.4% |
| Tree | nothing kept | nothing kept | nothing kept | nothing kept |
| Price of 1,000 photos: question, graph | $0.045, $0.055 | $0.13, $0.13 | $0.50, $0.50 | $0.67, $0.68 |
| **Test 2,** the same 1,000 photos: simple question | 96.1%<br>found 98.3%<br>false alarms 6.2% | 88.2%<br>found 79.9%<br>false alarms 3.6% | 85.6%<br>found 83.1%<br>false alarms 12.1% | 94.4%<br>found 93.6%<br>false alarms 4.5% |
| The graph of test 1 | 96.3%, no clear change<br>found 97.7%<br>false alarms 5.0% | 83.8%, worse<br>found 70.2%<br>false alarms 2.6% | 85.6%, no clear change<br>found 81.0%<br>false alarms 10.0% | 94.0%, no clear change<br>found 91.4%<br>false alarms 3.4% |
| A new tree | 96.3%, no clear change<br>found 97.8%<br>false alarms 5.2% | 85.4%, worse<br>found 74.0%<br>false alarms 3.2% | 86.5%, no change<br>found 84.2%<br>false alarms 11.4% | 95.1%, no clear change<br>found 93.6%<br>false alarms 3.0% |
| Price of 1,000 photos: question, graph, tree | $0.045, $0.055, $0.255 | $0.13, $0.13, $0.21 | $0.50, $0.50, $0.51 | $0.67, $0.68, $0.98 |
| **Test 3,** 3,500 photos: simple question | 98.1%<br>found 97.1%<br>false alarms 0.9% | 92.9%<br>found 88.5%<br>false alarms 2.7% | no reading | no vote |
| Graph and tree | nothing kept | nothing kept | nothing kept | nothing kept |
| Price of 1,000 photos: question | $0.07 | not counted alone | | |

"Found" is the share of AI photos that a labeler calls AI (recall). "False alarms" is the share of real photos that it calls AI (false positive rate, FPR). Half of the photos are AI-generated. Photo prices are for photos that are already in the provider's cache. A single reading that keeps nothing costs Haiku about $0.14 per 1,000 photos with ten per request and $0.20 with one.

- **Gemini's 86.5% with the tree is no gain,** although it stands above the 85.6% of the simple question. That 85.6% is the mean of two readings, 846 and 864 right. A tree starts from the second reading, and this one asked Gemini further questions about 477 of the 1,000 photos without changing one answer. So the whole difference is the one between two readings of the same question. A paired test against both readings gives p 0.03, and this page first counted that as a gain. Corrected on 23 December, after a review of the report and [a count of every tree against its own start](#exact-counts-for-each-labeler).
- **Haiku had little left to learn.** It already gets 96% of these photos right with ten per request and 98% with one. The graph kept one rule and the tree of test 2 three questions, and their gains could be chance. In test 3 none of 60 rules and 120 questions passed the checks.
- **The graph's rule makes every labeler slower to say "AI".** It describes when a portrait is probably real. With it all three raise fewer false alarms, and all three find fewer AI photos.

**Why the graphs stayed small.** The graph of digit test 3 kept three changes, the tree beside it twelve, and the two photo graphs one rule and none. [The stored records show what held them back](#why-the-graphs-stayed-small--23-december-2026): one change per step, rules that also change answers they were not written for, a check that made later rules look worse than they were, a limit on time and money, and on photos little left to learn and a first trial that was blind on one side. That a bigger graph would have done better is the owner's explanation. It is not tested.

### What the labels of Luna and Gemini taught us

The policies helped Haiku on digits. Do they help other labelers too? And what do three answers to the same image tell us that one does not? Counted on 23 December from the stored final answers, with no new call.

- **A rule fits the labeler it was written for.** The same policies made Luna worse in eight of nine comparisons, by half a point to nine points. Gemini got better with the digit graph in both tests, worse with one digit tree, and showed no clear change in the other four. So a grown policy has to be tested anew on every labeler that will use it.
- **The three make different mistakes.** On photos with the simple question Haiku finds almost every AI photo and calls 6% of the real ones AI. Luna misses one AI photo in five and calls only 4% of the real ones AI. Gemini misses one in six and calls 12% to 13% of the real ones AI.
- **On digits the majority vote beats each labeler alone,** as long as all get the simple question: 96.0% and 95.9% right, against 95.4% and 95.0% for the best single labeler, Gemini. On photos it does not. There Haiku alone gets 96% right and the vote 94% to 95%. Picture size matters too: on [1,000 validation digits](#baseline-on-1000-images--22-december-2026) at their original size for Luna, Luna alone got 967 right and the vote 962.
- **Rules written for one labeler hardly help the vote.** One of seven comparisons shows a clear gain, the tree in digit test 1. Test 2 did not repeat it. Asking the simple question a second time already moves the vote by 7 to 12 images.
- **A split vote points to the hard images,** without any true label:

| Simple question, first reading | Images | All three agree | Right where all agree | Votes split | Mistakes that lie in split votes: Haiku, Luna, Gemini | Cost of the three readings |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Digits, test 1 | 5,000 | 4,482 (90%) | 99.3% | 518 (10%) | 274 of 307, 275 of 308, 200 of 233 | $2.84 |
| Digits, test 2 | 5,000 | 4,475 (90%) | 99.3% | 525 (10%) | 267 of 297, 262 of 292, 214 of 244 | $2.84 |
| AI photos, test 1 | 999 | 750 (75%) | 99.3% | 249 (25%) | 31 of 36, 129 of 134, 143 of 148 | $0.87 |
| AI photos, test 2 | 999 | 764 (76%) | 99.2% | 235 (24%) | 35 of 41, 105 of 111, 147 of 153 | $0.67 |

The three split on one digit in ten and one photo in four. A vote cannot flag an image that all three get wrong alike: 33 and 30 of 5,000 digits, 5 and 6 of 999 photos. The same shows on [339 validation digits that Haiku missed in one reading](#the-second-round--23-december-2026): the vote repairs 47% of these mistakes, and 92% lie in split votes.

**A vote also loses right answers.** The 339 digits were picked because Haiku missed them, so they cannot show that side. The full final tests can. For each labeler and each reading of the simple question: its mistakes, how many of them the vote corrects, and how many of its right answers the vote loses. Here the vote takes one reading of each labeler. The [exact counts](#exact-counts-for-each-labeler) give the mean over Haiku's five readings, so they differ by a few images.

| Simple question | Reading | Vote right | Haiku: mistakes, corrected, lost | Luna: mistakes, corrected, lost | Gemini: mistakes, corrected, lost |
| --- | ---: | ---: | --- | --- | --- |
| Digits, test 1, 5,000 digits | 1 | 4,789 | 307, 122, 26 | 308, 146, 49 | 233, 72, 50 |
| | 2 | 4,802 | 303, 131, 26 | 289, 133, 42 | 228, 77, 47 |
| Digits, test 2, 5,000 others | 1 | 4,795 | 297, 124, 32 | 292, 138, 51 | 244, 88, 49 |
| | 2 | 4,792 | 299, 126, 35 | 291, 132, 49 | 252, 90, 46 |
| AI photos, test 1, 999 photos | 1 | 940 | 36, 14, 37 | 134, 90, 15 | 148, 91, 2 |
| | 2 | 950 | 34, 14, 29 | 117, 81, 13 | 140, 93, 2 |
| AI photos, test 2, the same 999 | 1 | 941 | 41, 19, 36 | 111, 69, 16 | 153, 95, 0 |
| | 2 | 948 | 40, 21, 32 | 126, 89, 14 | 135, 86, 2 |

- **On digits the vote helps every labeler.** It corrects about 40% of Haiku's mistakes and loses about one in 160 of Haiku's right answers.
- **On photos it helps Luna and Gemini, and it costs Haiku** more right answers than it gives back.
- **Images without a majority count as lost.** They are a third to a half of the losses. A person or a stronger model could still decide them.

### The Decisions APIs on the grown tree

The Decisions APIs of OpenAI and Google answer a question about an image with a probability for each allowed answer. They are cheap, and small yes or no questions are what a tree asks. So on 23 December both read the 5,000 final digits of digit test 3 one time, first with the simple question, then down that test's tree, [drawn above](#what-we-tested). The tree had grown from Haiku's mistakes. It has to beat the same model's own simple question. For photos nothing was read again: the numbers come from the stored answers of photo tests [1](#the-third-round-ai-photos--23-december-2026) and [2](#the-new-photo-tree--23-december-2026).

| Right answers, one reading each | OpenAI's API (Luna) | Google's API (Gemini Decision 2) |
| --- | --- | --- |
| **Digits, test 3,** 5,000 digits: simple question | 4,636, 92.7% | 4,758, 95.2% |
| The tree of test 3 | 3,916, 78.3%, worse | 4,742, 94.8%, no clear change |
| Digits that the tree set right, and set wrong | 63 and 783, p < 0.001 | 45 and 61, p 0.14 |
| Price of 1,000 digits: question, tree | $0.03, $0.07 | $0.13, $0.27 |
| **AI photos, tests 1 and 2,** 1,000 photos: simple question | 856, 85.6%<br>found 71.6%<br>false alarms 0.4% | 865, 86.5%<br>found 78.8%<br>false alarms 5.8% |
| The graph of test 1 | 758, 75.8%, worse<br>found 51.8%<br>false alarms 0.2% | 862, 86.2%, no clear change<br>found 74.0%<br>false alarms 1.6% |
| The tree of test 2 | 816, 81.6%, worse<br>found 63.4%<br>false alarms 0.2% | 884, 88.4%, better<br>found 81.2%<br>false alarms 4.4% |
| Price of 1,000 photos: simple question | $0.08 | $0.12 |

- **The digit tree does not carry over.** It lifts Haiku, whose mistakes it grew from, by 130 of these 5,000 digits. It costs Luna 448 as a chat labeler and 720 through OpenAI's Decisions API, and Google's API shows no clear change. A tree grown from an API's own mistakes has not been tested.
- **The whole change comes from the tree's own questions.** Its first question is the simple question, and both APIs gave every digit the same answer both times. After it OpenAI's API got further questions for 3,147 digits and Google's for 3,077, five at most.
- **OpenAI's API loses the most among the digits it first called 2, 7 or 4,** 641 of the 720. One question for a 7 asks: "Does the long downward stroke start at or just below the left end of the top bar, leaving the right end of the bar free?" Of the digits that ended there it set 8 right and 211 wrong.
- **With the simple question Google's API reads digits better than OpenAI's:** 229 digits only Google's gets right, 107 only OpenAI's (p < 0.001). It costs four times as much. Its 95.2% also stands above Haiku's 93.5% and Luna's 93.4% in chat on the same digits.
- **On photos both miss more than one AI photo in five** with the simple yes or no question. Haiku gets 96% of the same photos right. The photo tree helped Google's API. OpenAI's whole loss with it came from another opening sentence in the tree's first question ([more](#the-new-photo-tree--23-december-2026)).
- **Google's safety filter refused 3 of the 5,000 digits,** all of them fours, with the question and with the tree. They count as wrong.
- **Cost:** $3.03, of it $0.70 for a first try that broke off before the tree. Each API read once.

Record: `mnist-decisions`, `study-20261223T183339-6744b8`.

### What it cost

| | Digits: image answers | Digits: cost | AI photos: image answers | AI photos: cost |
| --- | ---: | ---: | ---: | ---: |
| Simple question before growth | 591,800 | $34.78 | 129,380 | $11.32 |
| Growing graphs | 1,574,428 | $99.01 | 468,947 | $96.40 |
| Growing trees | 1,657,578 | $142.06 | 1,491,433 | $129.27 |
| Final tests | 457,220 | $48.15 | 123,928 | $13.28 |
| Broken off and started again | 611,658 | $51.33 | none | $0 |
| **Sum** | **4,892,684** | **$375.33** | **2,213,688** | **$250.27** |

An image answer is one image answered once. The same image counts again in every reading, and in a tree once for every question.

- **Growing cost far more than labeling.** Trees took $271.33 and graphs $195.41 to grow. The first answers with the simple question cost $46.10 and the final tests $61.43. The drafter took $170.98 of the whole. The rest paid for labels, most of them read while a policy grew.
- **Everything together cost $966.09.** The two studies are $625.60 of it. Smaller tests took $180.27, a side test with [Claude Sonnet and Opus](#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026) $153.01, the baseline $3.29 and a stopped test with a hidden rule $3.92. The [Decisions APIs on the digit tree](#the-decisions-apis-on-the-grown-tree) came after this count, for $3.03. [Every run, by model](#what-the-whole-push-cost--22-and-23-december-2026), and [what would have cost less](#what-the-push-could-have-cost--23-december-2026).

### Next steps

One step is planned: from one labeler to a group of labelers. Rules written for one labeler do not carry over reliably, and a split vote shows which images are hard. The step has not been started, and no paid call follows without the owner's word.

**Improve the decision quality of a group of labelers.** The same loop, with Haiku, Luna and Gemini 3.5 Flash-Lite together in place of Haiku alone:

- Every labeler labels every training, validation and final image.
- The drafter gets the images on which the majority is wrong or the vote is split.
- A change stays only if the majority vote gets better.
- The score to beat is the majority vote with the simple question, 96% right on digits and 94% to 95% on photos. Digits and photos stay two separate studies.

All three together cost $0.57 per 1,000 digits, Haiku alone $0.04. That is 14 times as much for every image, so the sizes of the image sets have to be chosen with this price in mind.

**For the next time a graph grows,** a setting lets it grow faster: several clusters of rules, each for another kind of mistake, and more than one new rule per step ([why](#why-the-graphs-stayed-small--23-december-2026), [how it works](docs/TECHNICAL-REFERENCE.md#clusters)). It is off by default, and no run has used it.

### How far these results reach

- **One labeler.** The policies grew on Haiku's answers. They show how to improve one labeler, not what a policy grown from a group would do.
- **Tests that share parts.** Digit tests 1 and 2 use the same graph. The photo tests share 1,000 final photos. 410 of the final digits of test 3 had been read before, and without them every verdict stays the same.
- **Many comparisons.** The two tables of results hold 32 of them, and the table of the Decisions APIs six more. One or two may look clear by chance.
- **Why a graph helps is open.** No test shows that it helps because of prior knowledge ([the hypotheses](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence)).
- **Older photos.** The AI photos come from Midjourney, Stable Diffusion 1.4 and the WFIR portraits. [Newer ones are harder](#photos-of-newer-generators-a-trial--23-december-2026).

### Exact counts for each labeler

| Right answers | Images | Simple question | Graph | Tree | Price of 1,000: question, graph, tree |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Digits, test 1,** Haiku | 5,000 | 4,695 | 4,746 (+51.8, p < 0.001) | 4,740 (+45.0, p < 0.001) | $0.040, $0.041, $0.200 |
| Luna | 5,000 | 4,692 and 4,711 | 4,589 (-112.5, p < 0.001) | 4,720 (+18.5, p < 0.001) | $0.05, $0.05, $0.24 |
| Gemini | 5,000 | 4,767 and 4,772 | 4,817 (+47.5, p < 0.001) | 4,772 (+2.5, p 0.76) | $0.48, $0.48, $2.16 |
| Majority vote | 5,000 | 4,793 and 4,804 | 4,811 (+13, p 0.22) | 4,821 (+23, p < 0.001) | $0.57, $0.58, $2.59 |
| **Digits, test 2,** Haiku | 5,000 | 4,705 | 4,751 (+46.2, p < 0.001) | 4,744 (+39.2, p < 0.001) | $0.040, $0.040, $0.051 |
| Luna | 5,000 | 4,708 and 4,709 | 4,611 (-97.5, p < 0.001) | 4,682 (-26.5, p 0.004) | $0.05, $0.05, $0.06 |
| Gemini | 5,000 | 4,756 and 4,748 | 4,797 (+45, p 0.001) | 4,688 (-64, p < 0.001) | $0.48, $0.48, $0.60 |
| Majority vote | 5,000 | 4,797 and 4,789 | 4,804 (+11, p 0.31) | 4,799 (+6, p 0.43) | $0.57, $0.58, $0.71 |
| **Digits, test 3,** Haiku | 5,000 | 4,673 | 4,866 (+192.4, p < 0.001) | 4,804 (+130.4, p < 0.001) | $0.108, $0.096, $0.264 |
| Luna | 5,000 | 4,668 and 4,669 | 4,426 (-242.5, p < 0.001) | 4,221 (-447.5, p < 0.001) | $0.11, $0.17, $0.26 |
| **AI photos, test 1,** Haiku | 1,000 | 962 | 965 (+3.2, p 0.43) | nothing kept | $0.045, $0.055 |
| Luna | 1,000 | 866 and 883 | 835 (-39.5, p < 0.001) | nothing kept | $0.13, $0.13 |
| Gemini | 999 | 851 and 859 | 861 (+6, p 0.57) | nothing kept | $0.50, $0.50 |
| Majority vote | 999 | 940 and 950 | 944 (-1, p 0.89) | nothing kept | $0.67, $0.68 |
| **AI photos, test 2,** Haiku | 1,000 | 961 | 963 (+2.6, p 0.55) | 963 (+2.6, p 0.42) | $0.045, $0.055, $0.255 |
| Luna | 1,000 | 889 and 874 | 838 (-43.5, p < 0.001) | 854 (-27.5, p < 0.001) | $0.13, $0.13, $0.21 |
| Gemini | 999 | 846 and 864 | 855 (0, p 1.0) | 864 (no answer changed) | $0.50, $0.50, $0.51 |
| Majority vote | 999 | 940 and 947 | 939 (-5, p 0.43) | 950 (+6, p 0.05) | $0.67, $0.68, $0.98 |
| **AI photos, test 3,** Haiku | 3,500 | 3,433 | nothing kept | nothing kept | $0.07 |
| Luna | 3,500 | 3,254 and 3,250 | nothing kept | nothing kept | not counted alone |

Haiku's numbers are the mean of five readings. Luna and Gemini read once with each policy and twice with the simple question, and each change is counted against both. The two Decisions APIs have [a table of their own](#the-decisions-apis-on-the-grown-tree). Where all three votes differ there is no majority, and the image counts as wrong. Gemini did not answer one photo. The p value comes from a paired test, counted by request, because answers in one request move together. Not in the table: on another 5,000 digits [a tree below the graph of test 1](#a-tree-that-starts-from-the-graph--23-december-2026) adds 6 right answers to that graph (4,755 against 4,748, p 0.022).

**What each tree changed against its own start.** A tree starts from the second of the two readings, so part of a change in the table above can be the difference between two readings of the same question. Counted against the reading it started from, answer by answer:

| Tree | Haiku, mean of five | Luna | Gemini | Majority vote |
| --- | ---: | ---: | ---: | ---: |
| Digits, test 1 | +44.2 | +9: 9 right, 0 wrong (p 0.004) | 0: 9 right, 9 wrong | +13 (p 0.002) |
| Digits, test 2 | +40.6 | -27 (p < 0.001) | -60 (p < 0.001) | +7 (p 0.35) |
| Digits, test 3 | +133.8 | -448 (p < 0.001) | no reading | no vote |
| AI photos, test 2 | +2.8, no clear change | -20 (p < 0.001) | 0: no answer changed | +4 (p 0.29) |

Haiku's digit gains are clear in each of its five readings (p < 0.001). Every other verdict stays as it is in the tables of results.

### The standard run and these runs

The [README](README.md#the-standard-method-every-run-starts-cold) names the standard run, and the [growth protocol](docs/standard-growth.md) has its details. These runs were set up for one labeler and a wider search. The next growth study goes back to all three labelers.

| | The README's standard run | These runs | What it means for the results |
| --- | --- | --- | --- |
| Who labels | Luna, Gemini 3.5 Flash-Lite and Haiku label every image | Haiku while a policy grows (Luna in the first photo round), all three on the final images | The rules fit Haiku and have to be tested on every other labeler |
| What the drafter gets | Images that the majority got wrong, then split votes, with the votes of all three | Images that Haiku got wrong in all three of its readings, next to right answers | Split votes did not pick or weight the hard images |
| What decides | The majority vote | Haiku's answers | No rule was tried on the vote before it was kept |
| What a rule can be | A sentence with its exception | The same. In digit test 3 the graph could also keep labeled digits, the tree could not | Test 3 does not say which shape is better |
| Images per request | Ten | Ten in tests 1 and 2, one in test 3 | Test 3 has its own simple question to beat, and other prices |
| Image sets | 200 training digits in 5 steps of 40, or 80 photos in 5 steps of 16, and 200 validation images | 20,000 and 10,000 digits, 5,760 and up to 5,000 photos, all of them in every step. So there were no small batches of new images | Gains below one point can be measured. Each step costs more. The runs don't show how a policy improves while new images come in |
| Drafts | One per step and one retry, medium effort | Up to twelve at a time, at most one kept per step, high effort | More ideas tried, more money for the drafter |
| Chance | A change must be unlikely as chance, p up to 0.10 | p up to 0.05, counted by request | Small real gains may have been refused |
| Who walks the tree | The Decisions API, 4 levels and 16 ends | Haiku, 6 levels, up to 320 ends | Graph and tree had the same labeler |
| Review | A person can review each new version | The kept rules were judged by their numbers | |

## Every model out of the box · 1 January 2027

<a id="out-of-the-box"></a>**Which model reads images best before it has learned anything here?** Twenty models got the [baseline request](docs/COORDINATION.md#baseline-request), the same words with one image at a time: 500 handwritten digits, 50 of each, and 400 pictures, 200 made by AI and 200 real photos. Ten are open models on our own two graphics cards. Ten are paid, and their 9,000 requests cost $17.43. The two datasets have separate answers.

- **Digits.** Claude Opus 5.6 and Claude Sonnet 5.6 got 495 of 500 right, GPT-6.3 Astra 494, Gemini 4 Carbon 493 and GPT-6.2 Sol 492. Gemma 4 31B, the best of our own models, got 492 too. Chance alone can explain these gaps. The five cheap paid models got 457 to 482.
- **AI photos.** Opus 5.6 found 190 of the 200 AI pictures and flagged 1 of the 200 real photos. Sonnet 5.6 found 172 and flagged 3, Claude Haiku 5.5 167 and 11, Gemini 4 Carbon 177 and 68, GPT-6.2 Sol 115 and 7, GPT-6.3 Astra 81 and 3. Muse Glimmer 1.5 did best on our own cards, with 135 and 9. **This is [no ranking of companies](#no-ranking-of-companies):** two choices of ours can hold back the models of OpenAI and of others.
- **How they are counted.** A reply that is cut off, can't be read or gives a reason of more than 25 tokens is asked for once more. What is still missing counts as wrong.
- **How sure that is.** Each model read each image once. On 500 digits a gap under about 2.5 points of recall can be chance. On 200 AI pictures and 200 real photos it takes about 10 points of recall or 5 points of false positives.

The site shows every run with the exact prompt, its date, settings, tokens, speed and cost: **Run**, then **Baseline runs**, for [digits](https://rush.attiladobi.com/?demo=mnist#baselineRuns) and for [AI photos](https://rush.attiladobi.com/?demo=genai#baselineRuns). All models side by side stand on [a page of their own](https://rush.attiladobi.com/zero-shot.html?demo=mnist), **Out of the box** in the menu. All counts are in [`web/baseline-runs.json`](web/baseline-runs.json).

### The photo results are no ranking of companies · 2 January 2027

<a id="no-ranking-of-companies"></a>An OpenAI model helped to pick these photos: AI pictures that didn't look like photographs to it were left out. So the ones here may be the hardest for OpenAI's models. Every model also got the photo before the question. Anthropic recommends that, Google the opposite. Don't read this as a ranking of companies.

Both were choices of Claude, the Anthropic model that runs these experiments for the owner, made on 23 December. Each of them stood in our notes. But nobody had said that they can tilt a comparison between companies, until the owner asked whether this one is fair.

- **Who picked the photos.** [The filter](docs/graph-vs-tree-rule.md#photos-of-newer-generators) was meant to keep photographs only. GPT-6 Luna saw each picture without its label, and a pair of a real and an AI picture stayed only if Luna called both a photograph. What that did can be counted on the first 1,832 pairs, where Luna was always asked about both. In 1,018 of them it called the real picture a photograph. In 421 of these, 41%, it said no to the AI picture, and the pair was dropped. No model has read the dropped pictures with our question, so nobody knows who would have found them.
- **What came first.** Every model got the image first and then the question, photos and digits alike. Anthropic [recommends that](https://platform.claude.com/docs/en/build-with-claude/vision) for its models. For a single image Google [recommends the question first](https://ai.google.dev/gemini-api/docs/image-understanding). OpenAI names no order, and [its examples](https://developers.openai.com/api/docs/guides/images-vision) put the text first. We had set the order from the answers of Claude Haiku 5.5 alone, because it [flagged fewer real photos](#one-image-per-request--23-december-2026) that way. No model of another company has read enough images in both orders to say what this costs it.
- **The order can move a model far.** On 1,000 of these newer photos Haiku found 398 of the 500 AI pictures and flagged 31 of the 500 real photos with the photo first. With the question first it was 448 and 69 ([the trial](#photos-of-newer-generators-a-trial--23-december-2026)). So it isn't clear that our order is the better one on these photos, even for Haiku.
- **Digits.** Nothing was left out there, but the digit came before the question too. Only Haiku has been tried both ways: [9,330 of 10,000 digits right](#one-image-per-request--23-december-2026) with the digit first, 9,371 with the question first.
- **What the counts still say.** Every model got the same images and the same words, and its count is right for them. They don't say which company's models see AI photos best. Asking once more with the same photos and the same request would keep both faults.
- **What a fair comparison takes.** Photos that no compared model has picked, and no other model of its company either, each read by every model in both orders. That hasn't been done.

## Graduation & Escalation: know when to pay for a second opinion · 24 December 2026

RUSH has two pillars. *Learning* improves a judge's accuracy through trees, graphs and examples: that is every other section on this page. *Graduation & Escalation* brings down the cost of decisions while the required quality is kept. Where a cheap judge is unsure, a stronger, more expensive one decides (escalation). As the cheap judge gets better, more decisions can move down to it (graduation). This test is about escalation. No rule changes in it.

**Can the cheap judge's own doubt tell where the stronger one should decide?** On digits, yes. GPT-6 Luna read 8,500 digits, and Gemini Decision 2 decided the 2,909 on which Luna was less than 90% sure. That left 173 mistakes. With as many digits picked at random it would have been 294. Gemini alone makes 169, for $10.44 in place of $3.87.

Another agent ran this test outside this repository, on the owner's word, for $11.08. Its write-up: **[When is a second opinion worth paying for?](https://drive.google.com/file/d/1ebCxdFWinXLLIIm_HTe-0pTGIc9uXZ-f/view)** (PDF, 3 pages). Only its totals were shared. The single answers are neither here nor on the site.

**How it was done**

- **The digits.** The 10,000 official MNIST test digits without the 1,500 that RUSH had set aside for older tests. A search of all records by id, file and pixels found no other one that a language model had read for RUSH. Only a small trained network had been scored on all 10,000 before, and its answers play no part here.
- **One reading by each judge,** all at 280 x 280 pixels. Luna answered through OpenAI's Decisions API, 25 digits per request, and Gemini Decision 2 through Google's, one per request. Each saw ten labeled example digits of its own, one for every digit, picked earlier from training digits. Claude Haiku 5.5 got the simple question for ten digits at a time.
- **Every way of deciding was worked out from these answers,** and so was its cost. No digit was read twice. Picks at random are the average of 1,000 draws of 2,909 digits.
- **Fixed before the first paid call:** the list of digits, the prompts, the limit of 90% and the two goals (`ce45efd` in that agent's own repository). Where Luna was exactly 90% sure, its answer stayed.

| Who decides | Mistakes | Right | Mistakes per 1,000 digits (95% interval) | Digits Gemini reads | Cost | Cost per 1,000 right answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna alone | 359 | 95.78% | 42.2 (38.0 to 46.6) | none | $0.29 | $0.036 |
| Luna, and Gemini on as many digits picked at random | 294.2 | 96.54% | 34.6 (31.3 to 38.0) | 2,909 | $3.87 | $0.471 |
| **Luna, and Gemini where Luna is unsure** | **173** | **97.96%** | 20.4 (17.5 to 23.4) | 2,909 | **$3.87** | $0.464 |
| Gemini alone | 169 | 98.01% | 19.9 (16.9 to 22.9) | 8,500 | $10.44 | $1.253 |
| Majority vote of the three | 176 | 97.93% | 20.7 (17.8 to 23.8) | 8,500 | $11.07 | $1.330 |
| Claude Haiku 5.5 alone, for comparison | 436 | 94.87% | 51.3 (46.9 to 55.8) | none | $0.34 | $0.042 |

**What came out**

- **First goal, met: better than picking at random.** 14.3 fewer mistakes per 1,000 digits (95% interval 11.6 to 16.9), which is 41% fewer. The cost is the same, so the gain comes from Luna's doubt alone.
- **Second goal, met: nearly as accurate as Gemini alone, and cheaper.** 0.05 percentage points less accurate (from 0.14 less to 0.05 more), where half a point was allowed, for 63% less.
- **Gemini corrected 250 of Luna's mistakes** and turned 64 right answers wrong.
- **The vote of all three** costs the most and does no better than this rule. On 71 digits the three gave three different answers, and Gemini's counted.
- **By digit** it helped on nine of ten against picks at random, most on the 8, and it was a little worse on the 2. The test was not planned to decide this.

| Mistakes by digit | Images | Luna alone | At random | Where Luna is unsure | Gemini alone | Majority vote | Haiku alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 830 | 31 | 21.0 | 5 | 2 | 10 | 23 |
| 1 | 985 | 10 | 8.7 | 6 | 6 | 6 | 7 |
| 2 | 882 | 24 | 27.4 | 32 | 34 | 20 | 55 |
| 3 | 860 | 26 | 21.1 | 12 | 12 | 11 | 25 |
| 4 | 832 | 6 | 5.3 | 2 | 4 | 3 | 19 |
| 5 | 742 | 29 | 21.9 | 8 | 8 | 12 | 25 |
| 6 | 808 | 24 | 20.3 | 11 | 13 | 13 | 36 |
| 7 | 878 | 62 | 45.4 | 17 | 13 | 14 | 18 |
| 8 | 824 | 96 | 80.3 | 53 | 50 | 62 | 197 |
| 9 | 859 | 51 | 42.9 | 27 | 27 | 25 | 31 |

**How far it reaches**

- **One test, on digits only.** It says nothing about other images or real traffic. Before real use, check samples of both groups: what Luna keeps and what goes to Gemini.
- **These 8,500 digits are used now.** Never tune anything on them and never call them fresh again. Of the 10,000 official test digits only 480 have no answer of a language model on record, and they are part of the 1,500 set aside.
- **Do not compare these numbers with the digit tests above.** The digits and the prompts are others, and Gemini is Gemini Decision 2 here, not Gemini 3.5 Flash-Lite. Its price is another one too: $1.23 per 1,000 digits, against [$0.13 with the simple question](docs/decisions-audit.md), because its ten example pictures go with every single digit. Luna reads 25 digits per request, so its examples hardly cost anything.
- **Earlier tests with other judges** also asked a stronger model about doubtful images: [Opus where Sonnet was unsure](#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026), [a third look where two readings disagree](#a-third-look-where-two-readings-disagree--23-december-2026), and the second look at 4,000 digits that Findings lists under "Other ways to read digits".

## Qwen 4 on our own cards, the first part · 27 December 2026

<a id="qwen-4-first-part"></a>**Qwen 4 is to learn on digits as Claude Haiku did in December, with nothing else changed.** Before that: how much does it get wrong with the simple question alone, does thinking help it, and does the graph that Haiku grew? What the answers would decide was [fixed beforehand](docs/COORDINATION.md#qwen-4-on-decembers-path). The study is `mnist-qwen4-first`, its run `study-20261227T211340-49dd37`. The 2,500 digits come from December's training and validation digits, half from each, and Qwen 4 had read none of them. It read one digit per request, on two RTX 3090s. That took 76 minutes and no paid call.

| What Qwen 4 read | Digits | Right | Seconds per digit |
| --- | ---: | ---: | ---: |
| **The simple question, without thinking** | 2,500 | **2,399, 96.0%** (95% range 95.1 to 96.7) | 0.54 |
| The same, 500 of them three times in all | 500 | 477, 478 and 475 | 0.54 |
| The same 500 with low thinking | 500 | 447. Another 44 ran into the limit of 2,048 tokens | 2.49 |
| The same 500 with Haiku's graph of the fourth round and its 27 labeled digits | 500 | 486. It repaired 15 and spoiled 6, p 0.08 | 2.86 |

- **Qwen 4 starts ahead of Haiku.** In December Haiku read the same 2,500 digits with the same question, also one per request, and got 2,349 right. Only Haiku is wrong on 105 of them, only Qwen 4 on 55 (p < 0.001). With ten digits per request, which costs a third, Haiku got 2,351 to 2,372 right in eleven readings.
- **Its mistakes last.** Of the 500 digits that it read three times, 22 were wrong at least twice. That is 94% of the mistakes of one reading, so one reading is enough to learn from.
- **A few kinds make up half of them:** a 7 read as a 2 (24 of 101), an 8 as a 6 (12), a 0 as a 6 (6), an 8 as a 4 (5).
- **Thinking does not pay here.** Where it came to an answer, it repaired five digits and spoiled none. But it lost 44 to the limit and took almost five times as long.
- **Haiku's graph brings no proven gain.** It holds examples of Haiku's mistakes, and Qwen 4 makes others.

### Asking again only where it is in doubt

<a id="only-in-doubt"></a>**Seen afterwards, without a model.** For each of the 2,500 digits we looked up the labeled digit that looks most like it, by the plain distance between the pixels, among 18,750 other training digits. Where both name the same digit, Qwen 4 is nearly always right. Where they differ, more than half of its answers are wrong:

| | Digits | Wrong |
| --- | ---: | ---: |
| The most similar labeled digit has the same label as Qwen 4's answer | 2,320 | 7 |
| It has another one: **in doubt** | 180, 7.2% | 94 |

- **More labels make the doubts fewer, not worse.** With 1,000 labeled digits 14.8% are in doubt, with 5,000 it is 9.8%, with 18,750 it is 7.2%. Each time they hold 93 or 94 of the 101 mistakes.
- **The lookup reads digits well by itself.** The label of the most similar digit, without any model, is right for 2,393 of the 2,500, nearly as many as Qwen 4 gets. So a gain over the simple question can come from the lookup alone. It does not show that a graph or a tree has learned something.
- **A vote for free.** Where all seven most similar digits agree on another label, take theirs. That repairs 56 and spoils 12. A second question has to do better.
- **The rule was picked after seeing these answers.** So we tried it on other stored answers, those of Claude Haiku for [10,000 training digits](#examples-chosen-for-each-digit) of 23 December, with the other 10,000 as labeled ones. In doubt are 953 digits, and they hold 615 of the 668 mistakes. A second question with labeled digits in front does as well there as with all 10,000:

| Haiku's second answer | In doubt: repaired / spoiled | All others: repaired / spoiled | Right if it counts for all | Right if it counts only in doubt |
| --- | ---: | ---: | ---: | ---: |
| The graph's 27 labeled digits, then the six nearest | 495 / 4 | 25 / 26 | 9,822 | **9,823** |
| The six nearest alone | 430 / 7 | 15 / 24 | 9,746 | 9,755 |
| Three each of the two most common labels nearby | 416 / 7 | 17 / 27 | 9,731 | 9,741 |
| The finished graph | 415 / 9 | 16 / 46 | 9,708 | **9,738** |
| *No model:* the vote of the seven nearest | 324 / 27 | | 9,629 | 9,629 |
| *No model:* the label of the nearest one | | | 9,542 | 9,542 |

- **The finished graph gets better by staying silent** where there is no doubt (46 better, 16 worse, p < 0.001). For the other three the difference is chance. Each of the four beats the free vote by far.
- **A graph helps on top of the most similar digits, not in their place.** Asked only in doubt, the finished graph alone does no better than the six nearest digits alone, which no one had to grow (76 better, 93 worse, p = 0.22). With the graph's 27 digits in front of the same six it does (90 better, 22 worse, p < 0.001).
- **The limits.** These are training digits, and the graph's rules were checked on them while it grew. 626 of the 10,000 are also in the first part. Without those it looks the same. It has not been tried on new digits yet, nor on photos, where a distance between pixels says little.

This is what the [next growth method](docs/COORDINATION.md#branch-growth) builds on.

## Qwen 4 looks again beside similar labeled digits · 28 December 2026

<a id="qwen-4-looks-again"></a>**On a second look beside six similar labeled digits Qwen 4 gets 98.8% of 4,600 training digits right, in place of 96.3%.** Study `study-20261228T040256-7b3e2d`, free, 80 minutes on our own cards. Only the 297 [digits in doubt](#only-in-doubt) were asked again. [All ways to ask, the rules fixed beforehand and what follows](docs/COORDINATION.md#small-test-result).

| What Qwen 4 gets | Right of 4,600 | Repaired / spoiled |
| --- | ---: | ---: |
| The simple question | 4,432 | |
| **Similar digits alone,** six labeled ones beside each digit in doubt | 4,546 | 114 / 0 against the question |
| On top of them a graph with one level, written by hand | 4,535 | 1 / 12 against similar digits alone (p 0.003) |
| On top of them six hard cases | 4,547 | 10 / 9 against similar digits alone (p 1.0) |

- **Three contributions stay apart:** finding similar labeled digits, the rules that a graph learns from mistakes, and the questions of a tree. This test shows the first one only. A graph and a tree get credit for what they repair of the 54 mistakes that similar digits leave.
- **29 of these 54 are in reach of words,** because the right label is one of the two in question. So a graph or a tree can add 0.6 points at most here.
- **The words by hand say nothing about learned rules.** They were [a mistake in the design](docs/DESIGN-priors-and-fundamental-rules.md#hand-written-hints).
- **The limits.** These are training digits, read once by one model. Beside them the vote of the seven most similar digits, which asks no model again, gets 4,509 right.

<a id="qwen-4-decembers-digits"></a>**The same on all of December's digits that the graph and the tree may learn from: 98.6% right in place of 95.9%.** Study `study-20261228T053355-8de559`, 28 December, free, 4 hours and 51 minutes on our own cards. The 4,600 from above are among the 26,278, and 1,831 (7.0%) are in doubt. Two separate counts from the raw answers agree.

| What Qwen 4 gets | Right of 26,278 | Repaired / spoiled against the question |
| --- | ---: | ---: |
| The simple question | 25,210, 95.9% | |
| *No model:* the label of the most similar digit | 25,285, 96.2% | 898 / 823 |
| *No model:* seven similar digits that all agree outvote Qwen 4 | 25,720, 97.9% | 609 / 99 |
| **Similar digits alone,** six labeled ones beside each digit in doubt | 25,900, 98.6% | 707 / 17 |
| On top of them six hard cases | 25,940, 98.7% | 739 / 9 |

- **378 mistakes are left, and a line or a question can repair at most 225 of them,** 151 in training and 74 in validation. There the right label is one of the two in question. Another 93 are in doubt between two wrong labels, and 60 are never in doubt.
- **So December's digits are enough.** The 225 are 12.3% of the digits in doubt (95% range 10.8 to 13.9), and [the rule fixed before the run](docs/COORDINATION.md#in-reach) asks for more digits only below 11%. That holds for every model alike. *Corrected later that day:* the rule looked at a whole round of growth. To judge a single line or question they are [not enough](docs/GROWTH-ALGORITHM.md#validation-size).
- **Most of them go one way.** Qwen 4 says 6 for 52 zeros, 16 eights and 15 fives, and 2 for 35 sevens. These four make up more than half of the 225.
- **Hard cases help a little after all.** They get 87 digits right that similar digits alone get wrong, and lose 47 (p 0.0007). In the small test it was 10 and 9. [The method](docs/COORDINATION.md#frozen-method) was frozen without them before this was known, and it stays that way for every model.
- **Three digits have no first answer** and count as wrong. No request was lost.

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
- **The Decisions models read the digits with other words,** "Which handwritten digit, 0 to 9, does the image show?".
- **All models read the digits at 28 pixels here.** They now get them at 280 ([why](docs/image-size.md)).

**The digits were read again on 23 December,** as the first step of the digits study: the same 1,000 digits, Haiku with enlarged digits, and the Decisions models with the judges' own question. Compare later digit runs with these numbers. Cost $1.03.

| Reader | Digits right, of 1,000 |
|---|---:|
| GPT-6 Luna | 967, then 968 |
| Majority of the three judges | 962, then 963 |
| Gemini 3.5 Flash-Lite | 950, then 948 |
| Gemini Decision 2 | 936 |
| Haiku 5.5, enlarged digits | 925, then 930 |
| Luna through the Decisions API | 871 |

These are validation images, so later runs will choose rules on them. They are not a final test.

## The two growth studies · 22 and 23 December 2026

**AI photos and digits are separate studies,** each with its own result and next step. Each grows one graph and one tree from the simple question, with the same loop, and ends with images that no step has used. [How the winner is decided](docs/graph-vs-tree-rule.md) was written before either ran.

Haiku was the labeler in all rounds but the first photo round. The final tests of all rounds stand [in one table](#exact-counts-for-each-labeler) at the top.

**First round, stopped by the owner at 02:44 UTC on 23 December** to start again with a much wider search. No final image was read.

| | AI photos, `genai-growth` | Digits, `mnist-growth` |
| --- | --- | --- |
| Who learned | GPT-6 Luna | Claude Haiku 5.5, enlarged digits |
| Images | 1,920 training, 1,000 validation | The same |
| Graph | Nothing kept in 13 steps. 36 drafts, 4 passed the training check | **One rule kept** in 16 steps. 46 drafts, 3 passed the training check |
| Its effect on validation | None | Right answers 92.1% to 94.0%, false alarms 0.9% to 0.7% |
| Tree | Not started | Nothing kept, because of a fault in its check ([what was wrong](docs/graph-vs-tree-rule.md#the-first-loop)). This says nothing about trees |
| Records and cost | `study-20261223T010407-cec4bb`, $17.62 | `study-20261223T015745-5027d4`, $9.37. An earlier try, `study-20261223T010408-e5fcc9`, was stopped ($1.48) |

The kept digit rule: "Favor 8 when a lower loop meets an upper stroke that folds back into a second lobe at a pinched or crossed waist, even if one lobe is open, angular or filled with ink. Do not apply this when a single rising stem extends above the lower loop without folding back into a lobe."

### The second round · 23 December 2026

`genai-growth-2` and `mnist-growth-2`. Haiku learned in both areas, from 5,760 training and 5,000 validation images, with twelve writers at a time. Both grew from 04:37 to 05:25 UTC. We stopped them before their final reading, because their records showed [what held growth back](docs/graph-vs-tree-rule.md#the-second-loop). No final image was read. All numbers are from validation.

| | AI photos | Digits, at 224 pixels |
| --- | --- | --- |
| Simple question, three readings | 4,820, 4,829 and 4,829 of 5,000 right. Recall 97.8% to 98.0%, false alarms 4.7% to 5.0% | 4,661, 4,672 and 4,659 of 5,000 right |
| Graph | **One rule kept** of 60 drafts. Right answers 4,828 to 4,854, false alarms 4.9% to 3.9%, recall 98.0% to 98.1% | **One rule kept** of 48 drafts. Right answers 4,676 to 4,718 |
| Its changes | 65 better, 38 worse (p < 0.001) | To or from an 8: 64 better, 25 worse (p < 0.001) |
| Tree | Nothing kept, after 144 questions and 34 checks | **Three questions kept as one change,** depth 3 below one of ten answers, after 78 checks. Right answers 4,661 to 4,681: 41 better, 21 worse |
| Records | `study-20261223T043749-54c257` | `study-20261223T043742-d8b529` |
| Cost of graph and tree | $22.10 and $25.65 | $6.96 and $7.71 |

The records missed what the tree's writers cost, about $19 for photos and $3 for digits (fixed in `0b29a06`).

- **The photo rule** speaks for a real photo when a close portrait shows matching reflections in both eyes and the skin differs a little from side to side.
- **The digit rule:** "Favor 8 when the stroke rounds the bottom and returns toward the waist along a distinct second side, even if the lower loop is narrow, slanted or filled in, or the upper loop is open. Keep 9 when a single descending stroke ends freely, even if it hooks left."
- **The digit tree's questions,** asked one below the other of digits that were read as 9: does the stroke below the middle end in a single free tip? If not, is there a closed loop in the lower half? If so, is there a second patch of dark background, completely enclosed, below the upper loop? Then it is an 8.
- **The 339 digits that Haiku got wrong in its first reading** were read by the two other judges as well, with the simple question at 28 pixels. Haiku had seen them at 224. **A majority vote repairs almost half of these mistakes, and disagreement points to most of the others.** Luna is right on 216 and Gemini on 209. On 158 (47%) both are, so the vote corrects Haiku. On 312 (92%) at least one of the two gives another digit than Haiku, so the split vote flags the digit. On 27 all three give the same wrong digit, so a vote cannot flag those. The digits were picked because Haiku missed them. So this does not compare the judges, and it cannot show where a vote overrules Haiku although it was right. [The full final tests can](#what-the-labels-of-luna-and-gemini-taught-us).
  - [All 339 digits as a table](docs/data/hard-digits-339.csv) (CSV): one row for each digit with its true label and, for each of the three judges, the answer, the confidence, the reason, the size of the picture and the run it comes from.
  - 68 of them had been read in the baseline, whose first reading the table takes. The owner asked for the other 271 on 23 December, as examples for a review. Of those GPT-6 Luna got 166 right (`20261223T161204-01d5b824`, $0.02) and Gemini 3.5 Flash-Lite 167 (`20261223T163637-0011ff5f`, $0.13), both 122, neither 60, and on 20 all three give the same wrong digit.
- **The photo tree lost its best question to a reading fault.** 37 of 55 answers that counted as worse were photos that Haiku had left out. Without them the question about small marks on the skin was 41 better and 18 worse (p 0.002).

**20 minutes of digit growth before that do not count.** They were stopped because refused questions came back in the tree and used up its steps ([the entry of 06:07 UTC](docs/graph-vs-tree-rule.md#changes-to-this-page)). By then the graph had two rules after four steps, 9,355 to 9,489 right on validation, for $15.05. The tree had four kept changes after eleven steps, 9,366 to 9,445, for $9.64. Both records stay readable.

### The third round, AI photos · 23 December 2026

`genai-growth-3`, record `study-20261223T055407-a77cdb`, with [those faults fixed](docs/graph-vs-tree-rule.md#the-second-loop). Haiku learned from 5,760 training photos, 5,000 validation photos decided what stays, and 1,000 fresh photos were read once at the end. $72.61, finished 07:08 UTC.

**No proven gain. The graph kept one rule, and the tree kept nothing.** On the final photos, five readings each:

| Haiku with | Right of 1,000 | Recall (95% range) | False alarms (95% range) |
| --- | ---: | ---: | ---: |
| the simple question | 962 | 98.5% (97.0 to 99.3) | 6.2% (4.4 to 8.7) |
| **the graph, one rule** | **965** | 97.9% (96.3 to 98.9) | 5.0% (3.4 to 7.2) |
| *Control:* the simple question again | 962 | 98.6% (97.1 to 99.3) | 6.1% (4.3 to 8.6) |
| *Control:* a neutral rule | 960 | 98.4% (96.9 to 99.2) | 6.5% (4.6 to 9.0) |
| *Control:* a lower cutoff, 0.65 | 963 | 97.9% (96.2 to 98.8) | 5.4% (3.7 to 7.7) |
| *Control:* asked twice, one yes is enough | 961 | 99.1% (97.8 to 99.6) | 6.9% (5.0 to 9.5) |

- **Graph against simple question: no answer.** 34 photos are right more often and 22 less often (p 0.43). False alarms fall by 1.2 points (0.0 to 2.4) and recall by 0.6 (from 0.3 up to 1.5 down). A lower cutoff does nearly the same (p 0.60), so this may be no more than a shift between the two rates.
- **The rule:** "In tight headshots showing little below the chin, favor not_gen_ai despite smooth skin, symmetry or background blur when both eyes reflect light in corresponding positions and retain distinct, slightly different lashes or lid folds. Do not extend this preference to wider staged portraits or when iris edges, eyelids or glasses rims visibly melt together."
- **It does what it says:** 24 real photos are right more often and 10 less often. It costs 12 AI photos and wins 10. The second round had found nearly the same rule from a separate start.
- **It speaks to Haiku only.** Read once by the other models, it costs each of them recall: Luna 77.2% to 69.2%, Gemini 3.5 Flash-Lite 83.8% to 80.6%, Gemini Decision 2 78.8% to 74.0%, Luna through the Decisions API 71.6% to 51.8%.

| Source | Simple question: right, recall, false alarms | Graph |
| --- | ---: | ---: |
| Midjourney, 334 photos | 314.4, 97.2%, 9.0% | 316.2, 95.7%, 6.3% |
| Stable Diffusion 1.4, 334 | 331.2, 98.3%, 0.0% | 330.4, 98.2%, 0.4% |
| WFIR portraits, 332 | 316.0, 100.0%, 9.6% | 318.2, 99.9%, 8.2% |

**On validation** the graph went from 4,825 to 4,838 right of 5,000, false alarms from 5.0% to 4.6%, recall from 98.0% to 98.1%. The rule came in its second step, after 9 minutes. Graph and tree took seven steps each and ended after five rounds of twelve writers without a kept draft, in 29 and 35 minutes. The tree's writers had handed in 120 questions. All were asked in mixed requests, which [turned out to be the wrong way](#asking-a-trees-question-branch-by-branch--23-december-2026).

**Costs:** simple question $3.17, graph $31.06, tree $35.12, final reading $3.25. By model: Astra as writer $40.04, Haiku $30.47, Gemini 3.5 Flash-Lite $1.32, Luna $0.53, Gemini Decision 2 $0.24. Reading 1,000 photos costs $0.045 with the simple question and $0.055 with the graph, with the photos already in the provider's cache.

### The new photo tree · 23 December 2026

`genai-tree-4`, record `study-20261223T070802-763a72`, grew once more from nothing with [every question asked among photos of its own branch](#asking-a-trees-question-branch-by-branch--23-december-2026). Same photos, writers and checks. $49.28, finished 08:09 UTC.

**No proven gain either, and it is as good as the graph.** No unused balanced photos are left, so it was read on the same 1,000 final photos as the third round, together with that round's graph. Nothing was chosen by a result on them. Five new readings each:

| Haiku with | Right of 1,000 | Recall (95% range) | False alarms (95% range) |
| --- | ---: | ---: | ---: |
| the simple question | 961 | 98.3% (96.7 to 99.1) | 6.2% (4.4 to 8.6) |
| the graph of the third round, one rule | 963 | 97.7% (96.0 to 98.7) | 5.0% (3.4 to 7.3) |
| **the new tree, one change** | **963** | 97.8% (96.2 to 98.8) | 5.2% (3.6 to 7.5) |
| *Control:* the simple question again | 960 | 98.6% (97.2 to 99.3) | 6.6% (4.7 to 9.1) |
| *Control:* a neutral rule | 962 | 98.6% (97.2 to 99.3) | 6.2% (4.4 to 8.6) |
| *Control:* a lower cutoff, 0.65 | 963 | 98.0% (96.3 to 98.9) | 5.3% (3.6 to 7.6) |
| *Control:* asked twice, one yes is enough | 958 | 99.1% (97.8 to 99.6) | 7.4% (5.4 to 10.0) |
| *Control:* the simple question again, among photos of the tree's branch | 920 | 87.8% (84.6 to 90.4) | 3.9% (2.5 to 6.0) |

- **All three answers are open.** Tree against simple question: 33 photos right more often, 29 less often (p 0.42). Graph against simple question: 36 and 29 (p 0.55). Graph against tree: 40 and 37 (p 1.0).
- **A lower cutoff does the same as both.** Tree against cutoff 26 and 33, graph against cutoff 29 and 33.
- **What the tree asks.** In step 3 it kept three questions in a row below the answer "AI". The first two pick out tight portraits. The third asks for at least three separate freckles, moles or raised blemishes, and yes turns the answer into "real". It does so for 7 to 18 photos per reading. Compared with the reading it starts from, 15 real photos are right more often and 14 AI photos less often.
- **They help on different sources.** The tree is better on Midjourney's AI photos (10 against 4), the graph on AI portraits from WFIR (14 against 5).
- **The other models,** one reading each: Gemini Decision 2 gets 884 right with the tree and 865 without (36 against 17, p 0.013, one of several comparisons). Luna loses with it, 854 against 889, and through the Decisions API 816 against 856 (27 against 67, p < 0.001). Gemini 3.5 Flash-Lite does not change one answer. All four lose recall with the graph's rule again.
- **The Decisions models got another first question.** In a tree their opening sentence was "Inspect the image. Judge each question only from what is directly observable in it." With the simple question it is "Look at the image and answer the question." That alone took Luna from 856 to 816 and Gemini Decision 2 from 865 to 872 (p 0.36). The tree's own questions then changed nothing for Luna, and for Gemini Decision 2 they set 14 photos right and 2 wrong (p 0.004). On digits both requests are equal. For photos they are too, in the code of [pull request 48](https://github.com/attdobi/RUSH/pull/48).

| Source | Simple question: right, recall, false alarms | Graph | New tree |
| --- | ---: | ---: | ---: |
| Midjourney, 334 photos | 316.8, 97.1%, 7.4% | 315.2, 95.4%, 6.7% | 316.6, 97.2%, 7.7% |
| Stable Diffusion 1.4, 334 | 330.0, 97.7%, 0.1% | 330.4, 98.2%, 0.4% | 331.8, 98.7%, 0.0% |
| WFIR portraits, 332 | 313.8, 100.0%, 11.0% | 317.6, 99.4%, 8.1% | 314.8, 97.6%, 8.0% |

**On validation** the tree went from 4,821 to 4,831 right of 5,000, false alarms from 5.1% to 4.5%, recall from 97.9% to 97.7%. It grew for 15 steps and 36 minutes, and ended after five rounds of twelve writers without a kept draft. Its three questions reach level 4, with the starting question as level 1.

**Costs:** simple question $1.42, tree $43.00, final reading $4.87. By model: Astra as writer $22.88, Haiku $23.70, Gemini 3.5 Flash-Lite $1.50, Luna $0.73, Gemini Decision 2 $0.46. Reading 1,000 photos costs $0.255 with the tree, $0.055 with the graph and $0.045 with the simple question, with the photos already in the provider's cache.

### The fourth round, AI photos · 23 December 2026

`genai-round-4`, record `study-20261223T090614-7f0d55`. Graph and tree grew once more from nothing, now with [one photo per request and the photo first](#one-image-per-request--23-december-2026). They learned from the same 5,760 photos, and 2,500 validation photos decided what stays. The final set has 3,500 photos: [the 1,000 of the third round and 2,500 that were validation photos until then](docs/graph-vs-tree-rule.md#photos-one-per-request).

**Neither arm kept anything, because little is left to learn on these photos.** Haiku starts with 2,456, 2,462 and 2,457 of the 2,500 validation photos right.

- **Graph:** 6 steps in 27 minutes. All 60 rules were tried out on 960 training photos, and 16 were checked on the 2,880 of the other half. The best one, about impossible connections, set 13 photos right and none wrong in its trial, then 28 right and 27 wrong in the check. The worst set 12 right and 165 wrong.
- **Tree:** 5 steps in 15 minutes and 120 questions. None did well enough in its trial to be checked. The best one, about stripes on a child's clothing, set 3 photos right and none wrong.
- **Why the graph kept nothing** is counted further down: [little was left to learn, and the first trial of a rule was blind on one side](#why-the-graphs-stayed-small--23-december-2026).

**The final photos,** 1,749 AI photos and 1,751 real ones, mean of five readings:

| Haiku with the simple question, one photo per request | Right of 3,500 | Recall (95% range) | False alarms (95% range) |
| --- | ---: | ---: | ---: |
| **The photo first** | **3,433** (98.1%) | 97.1% (96.2 to 97.8) | 0.9% (0.6 to 1.5) |
| *Control:* read again | 3,434 (98.1%) | 97.1% | 0.9% |
| The question first | 3,441 (98.3%) | 99.6% | 3.0% |

- **Neither order is better.** With the question first 67 photos are right more often and 52 less often (p 0.36). The two make opposite mistakes: the photo first misses AI photos, the question first accuses real ones.
- **49 photos are wrong in all five readings,** 35 of them AI photos.
- **GPT-6 Luna** reads the same photos in this form once: 3,254 right, 93.0%, with 88.6% recall and 2.7% false alarms. Gemini did not answer because of the spend cap.
- **Costs:** $59.65, of it Astra as writer $33.30, Haiku $24.46 and Luna $1.89.

| Source | The photo first: right, recall, false alarms | The question first |
| --- | ---: | ---: |
| Midjourney, 1,409 photos | 1,369.8, 95.5%, 1.1% | 1,373.2, 99.4%, 4.5% |
| Stable Diffusion 1.4, 1,500 | 1,489.8, 98.9%, 0.2% | 1,496.4, 99.7%, 0.2% |
| WFIR portraits, 591 | 573.6, 96.1%, 2.0% | 571.8, 99.9%, 6.4% |

**One photo per request is better than ten.** The 1,000 final photos of the third round had no part in finding this form. Five readings each:

| Haiku with the simple question | Right of 1,000 | Recall | False alarms |
| --- | ---: | ---: | ---: |
| Ten photos per request, in `genai-growth-3` | 962 | 98.5% | 6.2% |
| Ten photos per request, in `genai-tree-4` | 961 | 98.3% | 6.2% |
| **One, the photo first** | **977** | 96.8% | 1.3% |
| One, the question first | 979 | 99.6% | 3.8% |

![False alarms against missed AI photos, for the ways to show Haiku a photo](docs/figures/photos-one-at-a-time.svg)

The photo first is right more often on 48 photos and less often on 21 (p 0.011, counted by the requests of ten 0.009), against the second row on 52 and 21 (0.007 and 0.006). The question first has 39 and 3, 42 and 5 (p < 0.001). The gain is fewer false alarms. The photo first pays for it with recall, 96.8% against 98.5% (p 0.03) and 98.3% (p 0.06).

### Photos of newer generators, a trial · 23 December 2026

On the photos so far little is left to learn. Their AI pictures come from Midjourney, Stable Diffusion 1.4 and the WFIR portraits. So Haiku read 1,000 pictures out of [DailyBench](https://huggingface.co/datasets/WhiteJiangzz/DailyBench), a public collection in which newer generators remade real pictures from their description. 100 pairs of a real and an AI picture for each of five generators, one picture per request, one reading. [How pairs were chosen](docs/graph-vs-tree-rule.md#photos-of-newer-generators).

**Haiku gets 87% right there, against 98% on our photos.** Labeled pictures, written rules and small questions did not help it, as shown below. So no graph or tree was grown there with Haiku, and there was no final test. All tests on these photos cost about $45, readings by [larger models](#larger-models-on-the-trial-photos--23-december-2026) included.

| Right, recall, false alarms | The photo first | The question first |
| --- | ---: | ---: |
| **All 1,000** | **86.7%**, 79.6%, 6.2% | **87.9%**, 89.6%, 13.8% |
| Stable Diffusion 3.5 Large | 86.0%, 82%, 10% | 86.5%, 91%, 18% |
| FLUX.1 | 93.5%, 90%, 3% | 95.0%, 96%, 6% |
| FLUX.2 | 83.5%, 75%, 8% | 85.0%, 87%, 17% |
| Qwen-Image | 86.0%, 74%, 2% | 86.0%, 86%, 14% |
| Z-Image | 84.5%, 77%, 8% | 87.0%, 88%, 14% |

- **The two orders make the same opposite mistakes as before.** The photo first misses AI photos, the question first accuses real ones.
- **Two traps in this collection.** All real pictures are already cut to 512 x 512, and the AI pictures have many shapes. In a sample the shape alone told 96.5% of them apart. And more than a third of the real pictures are paintings, drawings or renderings, not photographs. We use only pairs with a square AI picture, scaled as a whole, and only pairs in which GPT-6 Luna calls both a photograph. That last rule is [a trap of its own](#no-ranking-of-companies) when models of several companies are compared.
- **Nothing simple is left to go by:** the size of the files alone gets 53.1% right.
- **GPT-6 Luna finds these photos harder still:** 74.2% right with the photo first, 74.6% recall and 26.2% false alarms.

**Labeled pictures of its own mistakes do not help here,** other than [on digits](#example-pictures--23-december-2026). They come from half of the 500 pairs, and Haiku reads the 500 photos of the other half, one reading each:

| In front of the photo | Right of 500 | Recall | False alarms | Better / worse |
| --- | ---: | ---: | ---: | ---: |
| Nothing | 431 | 78.8% | 6.4% | |
| Nothing, read again | 431 | 79.2% | 6.8% | 1 / 1 |
| 8 misread photos, first draw | 429 | 82.8% | 11.2% | 19 / 21 |
| 8 misread photos, second draw | 406 | 86.4% | 24.0% | 26 / 51 |
| 8 misread photos, third draw | 422 | 89.2% | 20.4% | 30 / 39 |
| 12 misread photos | 431 | 82.8% | 10.4% | 18 / 18 |
| 8 photos that Haiku reads right | 434 | 82.0% | 8.4% | 20 / 17 |
| *For comparison:* nothing, the question first | 439 | 90.8% | 15.2% | 30 / 22 |

They make Haiku say "AI" more often. Recall and false alarms rise together, so they move its threshold and add no knowledge.

**Written rules do not help Haiku either.** GPT-6.3 Astra wrote 36 rules from mistakes and right answers of the first half. Haiku read the other half with each of them.

| The rules, and the order in a request | Rules with a gain | Better / worse, all twelve together |
| --- | ---: | ---: |
| 12 rules: photo, question, rule | 0 of 12 | 126 / 414 |
| The same 12: rule, photo, question | 0 of 12 | 144 / 316 |
| 12 others: question, rule, photo | 6 of 12 | 138 / 170 |
| 12 short ones: photo, question, rule | 0 of 12 | 161 / 590 |

The best one goes from 439 to 447 of 500 (17 better, 9 worse, p 0.17) and on the first half from 440 to 448. Haiku reads a rule as a list of faults that an AI photo has to show, and calls a photo real when it finds none.

**Nor do 150 small questions, weighed together.** A [paper of March 2026](https://arxiv.org/html/2603.28508) gets its gain on AI images from a tree that weighs several weak detectors. So Haiku answered 150 yes/no questions about all 1,000 photos, written for the photo trees so far. Cross-checked by pair, boosted trees over all answers get 882 right, and the question first alone 879. The questions are too narrow. Half of them get a yes on fewer than 2 photos in 100.

### The third round, digits · 23 December 2026

`mnist-growth-3`, record `study-20261223T054448-eba98c`, digits at 280 pixels, 20,000 to learn from, 10,000 for validation and 5,000 fresh ones, read once at the end. Haiku learned. $125.59.

**Growing helps, as a graph and as a tree, and neither is better than the other.** On the final digits, five readings each:

| Haiku with | Right of 5,000 | Share (95% range) | Against the simple question: right more / less often | p |
| --- | ---: | ---: | ---: | ---: |
| the simple question | 4,694.6 | 93.9% (93.2 to 94.5) | | |
| **the graph, two rules** | **4,746.4** | 94.9% (94.3 to 95.5) | 170 / 101 | < 0.001 |
| **the tree, six changes** | **4,739.6** | 94.8% (94.1 to 95.4) | 136 / 78 | < 0.001 |
| *Control:* the simple question again | 4,695.4 | 93.9% (93.2 to 94.5) | 70 / 61 | 0.87 |

- **Verdicts, by the rule set before:** graph better than the simple question, tree better than the simple question, graph against tree no answer (148 / 124, p 0.49). Against the control the graph has 167 / 102 and the tree 80 / 26, both p < 0.001.
- **Both repair the 8.** The simple question misses more than a quarter of the 8s and mostly calls them 9. Of 500, 364 are right with it, 438 with the graph and 418 with the tree.
- **The graph's rules spread.** They cost it a few of almost every other digit, most of all the 2 (17 right more often, 31 less often than in the control).
- **The tree touches little else.** Its price is the 9: 19 of 500 are right less often.
- **Against the best model with the simple question,** Gemini 3.5 Flash-Lite with 4,770, neither is better: the graph has 24.5 fewer right (p 0.13), the tree 30.5 (p 0.06), both no answer. Haiku costs a twentieth of it.

| Right of 500, Haiku | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple question | 488.4 | 494.0 | 457.0 | 484.0 | 484.6 | 484.6 | 479.0 | 478.8 | **364.2** | 480.0 |
| Graph | 481.2 | 493.0 | 448.2 | 481.2 | 479.8 | 482.6 | 474.4 | 482.2 | **438.0** | 485.8 |
| Tree | 486.8 | 494.4 | 458.2 | 483.2 | 483.6 | 484.8 | 478.6 | 480.0 | **418.0** | 472.0 |

**The same policies with the other labelers.** They help Gemini 3.5 Flash-Lite with the graph and harm GPT-6 Luna with it. One reading each, right of 5,000:

| | Simple question | Simple question again | Graph | Tree |
| --- | ---: | ---: | ---: | ---: |
| Gemini 3.5 Flash-Lite | 4,767 | 4,772 | **4,817** | 4,772 |
| GPT-6 Luna | 4,692 | 4,711 | 4,589 | 4,720 |
| Luna through the Decisions API | 4,637 | | not read | not read |
| Gemini Decision 2 | not read | | not read | not read |

With the graph, Gemini 3.5 Flash-Lite gets 117 digits right that it had wrong in its second reading and loses 72 (p 0.003). That is the best score of the study. Luna loses 183 and wins 61 with the same rules. The tree changes nothing for Gemini (9 / 9) and helps Luna a little (9 / 0). The reading of the two decision models was stopped at 09:05 UTC by Google's monthly spend cap and was not taken up again. They read [the digits and the tree of test 3](#the-decisions-apis-on-the-grown-tree) later that day.

**Costs:** simple question $3.62, graph $36.08, tree $36.19, final reading $25.02, without most of the two decision models. By model: Haiku $90.63, Astra as writer $16.97, Gemini 3.5 Flash-Lite $15.61, Luna $1.68, Luna through the Decisions API $0.48, Gemini Decision 2 $0.22. Reading 1,000 digits with Haiku costs $0.040 with the simple question, $0.041 with the graph and $0.200 with the tree.

**On validation** both arms ended after five rounds of twelve writers without a kept draft:

| | Kept | Steps | Minutes | Right of 10,000, three readings | Cost |
| --- | --- | ---: | ---: | ---: | ---: |
| Graph | 2 rules | 15 | 57 | 9,372 to 9,456 | $36.08 |
| Tree | 6 changes | 54 | 86 | 9,366 to 9,445 | $36.19 |

![Right answers on validation while the third round's graph and tree and the new digit tree grow](docs/figures/growth-digits-round-three.svg)

- **The graph's rules.** Step 1: "Favor 8 when the upper strokes converge at a narrow waist and widen again below into a loop or rounded teardrop, even if the top is open or the lower loop is filled in. Keep 7 when the descending stroke remains a single stem, even with a crossbar or short terminal hook." Step 3: "Trace the apparent tail below the waist. If it returns to the waist around even a tiny dark hole or narrow slit, choose 8, even when the upper loop is angular or partly open. Keep 9 when the upper loop leads to a single free-ended stroke that bends or thickens without enclosing a lower space."
- **The tree's questions** look for an 8 below the answers 9, 7 and 4 (does the digit narrow in the middle and widen again, is there a closed loop in the lower half) and below 2 and 6 (do two strokes cross in the middle). The first four changes came in the first 18 minutes, the last at 44. The six changes hold eleven questions: three each below 2 and 9, two each below 4 and 6, one below 7. The deepest one is on level 4, with the starting question as level 1. Six levels were allowed.

**What is left to win.** Haiku gets 736 of the 10,000 validation digits wrong in at least one of three readings of the simple question, and 535 in all three. The graph corrects 140 of these steady mistakes and the tree 94, 54 of them the same. 355 are untouched by both. The price: of 9,264 digits that were always right, the graph gets 61 wrong and the tree 20. Mistakes by true digit in the first reading, 1,000 of each:

| | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple question | 36 | 14 | 83 | 39 | 36 | 41 | 35 | 19 | 293 | 38 | 634 |
| Graph | 42 | 13 | 98 | 41 | 48 | 47 | 43 | 20 | **145** | 32 | 529 |
| Tree | 36 | 14 | 86 | 39 | 39 | 41 | 36 | 19 | **182** | 51 | 543 |

The graph helps with 8s that were read as 2, 5 or 6, where the tree hardly does. The tree helps with 8s read as 7, where the graph does nothing. Nobody has improved the 2 yet. Photos have less to win: 28 of 2,500 AI photos and 98 of 2,500 real ones are wrong in all three readings.

### The new digit tree · 23 December 2026

`mnist-tree-5`, record `study-20261223T072519-6e2467`, grew once more from nothing, with every question asked [among digits of its own branch and by yes or no alone](#asking-a-trees-question-branch-by-branch--23-december-2026). Same digits, writers and checks as in the third round. $40.62.

**The third round's result holds on 5,000 other fresh digits, and the new tree is as good as the old one at a fourteenth of its cost.** Five readings each:

| Haiku with | Right of 5,000 | Share (95% range) | Against the simple question: right more / less often | p |
| --- | ---: | ---: | ---: | ---: |
| the simple question | 4,705.2 | 94.1% (93.4 to 94.7) | | |
| **the graph of the third round, two rules** | **4,751.4** | 95.0% (94.4 to 95.6) | 171 / 102 | < 0.001 |
| **the new tree, four questions** | **4,744.4** | 94.9% (94.2 to 95.5) | 147 / 90 | < 0.001 |
| *Control:* the simple question again | 4,703.8 | 94.1% (93.4 to 94.7) | 78 / 74 | 0.74 |

- **Verdicts, by the rule set before:** graph better, tree better, graph against tree no answer (171 / 133, p 0.47). Against the control the graph has 178 / 101 and the tree 78 / 30, both p < 0.001. Against Gemini 3.5 Flash-Lite with the simple question (4,752) neither gives an answer: the graph has 3.5 more right (p 0.84), the tree 13 fewer (p 0.40).
- **The 8 again.** Of 500, 372 are right with the simple question, 440 with the graph and 421 with the tree. The tree pays with a few 4s, 7s and 9s, the graph with a few of most digits.
- **What the tree asks.** Below the answer 9: "Does the mark have a narrow waist near the middle where strokes spread apart on both sides below the waist as well as above it?" Below 7, 9 and 4: is there a dark spot in the lower part that the white stroke surrounds. All four came in the first seven minutes (9,362 to 9,443 right of 10,000 on validation). 28 more steps kept nothing. The deepest question is on level 3, with the starting question as level 1.
- **Why it stopped.** Of the 70 questions checked after that, 25 had no gain on the other half of the training digits, 36 were too close to chance, and 9 were refused only because digits in one request lean the same way, so chance is counted by request.
- **The third round's tree,** read once here, gets 4,739.
- **What others found.** [MYOPIA](https://arxiv.org/abs/2610.21573), a paper of October 2026, let three vision models walk through trees of questions, one question per request, on four datasets. The trees lost to the direct question in all 12 cases. On 1,000 MNIST digits GPT-4o fell from 91.5% to 34.6%. Those trees were written from the names of the classes and decide everything by questions. Ours start with the reader's own answer and ask only where training showed repeated mistakes.
- **The other models,** one reading each. The graph lifts Gemini 3.5 Flash-Lite again, 4,797 in place of 4,756 (131 / 82 against its second reading, p 0.002), and harms Luna again, 4,611 in place of 4,708. The new tree suits only Haiku: Gemini 3.5 Flash-Lite falls to 4,688 with it (9 / 69) and Luna to 4,682 (12 / 39). Most of the Decisions models' reading is missing, for the same reason as above.

**Costs:** simple question $3.62, tree $16.19, final reading $20.81. By model: Haiku $18.50, Gemini 3.5 Flash-Lite $13.30, Astra as writer $6.07, Luna $2.23, Luna through the Decisions API $0.48, Gemini Decision 2 $0.04. The new tree's questions cost $0.011 per 1,000 digits, the old tree's $0.159. With the first answer that is $0.051 per 1,000, against $0.040 for the simple question and for the graph.

### A tree that starts from the graph · 23 December 2026

`mnist-graph-tree`, record `study-20261223T075525-ee15af`. Its first answer is the one Haiku gives with the two rules of the third round's graph, and it grew from there on the same digits. The final reading used a third set of 5,000 fresh digits, five readings each:

| Haiku with | Right of 5,000 | Against the simple question: right more / less often | p |
| --- | ---: | ---: | ---: |
| the simple question | 4,692.8 | | |
| the graph of the third round | 4,748.4 | 166 / 111 | < 0.001 |
| **the tree that starts from this graph** | **4,754.8** | 182 / 121 | < 0.001 |
| *Control:* the simple question again | 4,695.4 | | |

- **One question below the graph adds 6.4 digits in 5,000.** The test says that this is no accident (26 / 10, p 0.022), but it is small. Growth found nothing more below the graph in 24 minutes, although six levels were open.
- **The graph keeps its lead on fresh digits for the third time,** by 52, 46 and 56 digits in 5,000 over the simple question.
- **Without a graph below it** the four-question tree of `mnist-tree-5` gets 4,753 here in one reading (91 / 30 against the simple question, p < 0.001).
- **Only for Haiku.** Luna gets 4,755 with the simple question and 4,647 to 4,714 with the three policies. Gemini 3.5 Flash-Lite's part is not complete because of the spend cap.

### The fourth round, digits · 23 December 2026

`mnist-round-4`, record `study-20261223T094113-3a4e0b`. Haiku learned again, in the forms that had won the tests before: [one digit per request](#one-image-per-request--23-december-2026), [labeled digits of its own mistakes](#example-pictures--23-december-2026) as rules of the graph, and [tree questions by yes or no alone](#yes-or-no-alone). Same 20,000 training and 10,000 validation digits. The final test has 5,000 others, 4,590 of them fresh ([why not all](docs/graph-vs-tree-rule.md#digits-one-per-request)). $119.65, $47.47 of it for growing the graph and $43.13 for the tree.

**On the final test,** 5,000 digits, five readings each. "Better / worse" counts digits that are right more often and less often than with the simple question.

| Haiku reads | Right of 5,000 | | Better / worse | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| The simple question, one digit per request | 4,673.4 | 93.5% | | $0.108 |
| The same once more | 4,670.0 | 93.4% | no change, p 0.19 | $0.108 |
| Free control: a second look where the tree asks | 4,678.2 | 93.6% | 23 / 3 | |
| **The tree** | **4,803.8** | **96.1%** | **194 / 52, p < 0.001** | $0.264 |
| **The graph** | **4,865.8** | **97.3%** | **259 / 39, p < 0.001** | $0.096 |
| *Beside it:* the simple question, ten digits per request | 4,682.0 | 93.6% | no difference, p 0.41 | $0.040 |
| *Beside it:* the third round's graph, ten digits per request | 4,748.8 | 95.0% | | $0.040 |
| *Beside it:* 27 random labeled digits and no rule, one digit per request | 4,775.2 | 95.5% | | $0.086 |

**Verdicts, by the rule set before:** graph "better", tree "better", and the graph ahead of the tree (160 better, 59 worse, 62 more digits right, p < 0.001).

- **This does not say which shape is better, because only the graph could show labeled digits.** With rules in words the two had tied twice. A tree's yes or no question has no place for pictures here. In the tests before, pictures next to a tree's question had added nothing.
- **Half of the gain comes from any labeled digits.** 27 random ones bring 101.8 more right answers than the simple question in the same form. Choosing them by Haiku's own mistakes, together with the one written rule, brings another 90.6 (136 better, 40 worse, p < 0.001).
- **The tree is only just ahead of 27 random digits** (117 better, 111 worse, 28.6 more right, p 0.011) and costs three times as much.
- **Both are ahead of the third round's graph:** the new graph by 117.0 (215 better, 41 worse), the tree by 55.0 (186 better, 112 worse), each p < 0.001.
- **A digit alone in its request does nothing for the simple question.** It only pays together with pictures or with a tree's questions.
- **Without the 410 fives** that are not fresh, 4,590 digits remain: 4,283.2 for the simple question, 4,407.0 for the tree, 4,472.2 for the graph. Every verdict stays the same.
- **The same graph and tree make GPT-6 Luna worse,** in one reading each: 4,668 with the simple question, 4,426 with the graph, 4,221 with the tree. Gemini 3.5 Flash-Lite did not answer because of Google's spend cap, so there is no comparison with the best model and no majority vote here. [Both Decisions APIs](#the-decisions-apis-on-the-grown-tree) read the question and the tree later that day.

Right of 500 by digit:

| | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple question | 473.2 | 495.8 | 459.0 | 491.8 | 489.2 | 472.0 | 481.6 | 487.0 | **339.8** | 484.0 |
| Tree | 482.6 | 495.4 | 463.6 | 491.4 | 485.4 | 480.6 | 477.2 | 486.8 | **457.4** | 483.4 |
| Graph | 488.6 | 497.0 | 486.8 | 489.0 | 489.0 | 478.2 | 486.0 | 486.0 | **481.8** | 483.4 |

The 8 explains three quarters of the graph's gain and nine tenths of the tree's. The graph also repairs the 2 and the 0. No digit loses more than three right answers with it.

**On validation**

| | Kept | Steps | Minutes | Right of 10,000 | Cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Graph | 3 rules, 27 labeled pictures | 7 | 132 | 9,309 to 9,677 | $47.47 |
| Tree | 12 changes, 11 questions in 18 places, 6 levels | 38 | 105 | 9,309 to 9,531 | $43.13 |

![Right answers on validation while graph and tree grow](docs/figures/growth-digits-round-four.svg)

The counts are what the kept changes did, as the mean of three readings each time. The third round had come to 9,456 and 9,445. One reading of the finished tree gives 9,563. Three later readings with the finished graph give 9,696, 9,706 and 9,704, so this way of counting is a little low. The same graph gets 19,439, 19,441 and 19,445 of the 20,000 training digits right. That is 97.2% there and 97.0% on validation, so it has hardly learned its training digits by heart.

![The question, one rule in words and 27 labeled digits](docs/figures/grown-graph-digits-round-four.svg)

**What the graph kept.** 126 rules were drafted, 42 in words and 84 as labeled pictures without a word. 108 of them were tried out. Counts are validation digits that are right more often and less often over three readings:

| Step | Rule | More / less often | p | Gains most | Loses most |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | "At the top of the lower loop, trace both strokes away from the junction. Choose 8 if they outline opposite sides of an upper loop, even if their tips don't meet. Choose 2 if only one rises into an arch and the other trails rightward or downward as a free foot." With four pictures, two 8s and two 2s | 387 / 95 | < 0.001 | 8 (269 / 1), 2 (66 / 3) | 6 (3 / 27), 9 (3 / 15) |
| 2 | Twelve labeled digits, no words: 8s read as 9 and as 2, 5s as 2, 4s as 7, 0s as 8, 6s as 2 | 134 / 73 | < 0.001 | 8 (47 / 16), 6 (24 / 4), 0 (21 / 2) | 2 (5 / 17), 1 (3 / 13) |
| 4 | Twelve more, from what was still wrong: 9s read as 7, 4s as 7 and as 9, 5s as 2, 7s as 2 and as 4 | 80 / 40 | < 0.001 | 1 (13 / 3), 9 (9 / 0), 6 (9 / 1) | 7 (3 / 6) |

- **Words first, then pictures.** The first rule was written, and its four pictures show what it means. After that no written rule passed in six steps, and sets of labeled mistakes passed twice.
- **A later step repairs what an earlier one broke.** The first rule costs some 6s, and the second one, drawn from what was wrong then, gets them back.
- **27 pictures, not 28.** One 4 that Haiku took for a 7 is in both sets and is sent once.
- **Steps 3, 5, 6 and 7 kept nothing.** The growth was then ended by hand, [by the limit that was set before](docs/graph-vs-tree-rule.md#changes-to-this-page). The graph might have gone on.

![The digit tree with its eleven questions on six levels](docs/figures/grown-tree-digits-round-four.svg)

**What the tree kept.** 192 questions were written and 109 checks made at a branch.

| Step | At the branch | Question | Yes | No | More / less often | p |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | read as 9 | Does the white shape widen out below a narrow waist and then narrow again toward the bottom, forming a rounded lower bulge? | 8 | 9 | 144 / 3 | < 0.001 |
| 2 | read as 2, bulge | Does the upper half of the digit contain a dark pocket completely enclosed by the white stroke? | 8 | 2 | 22 / 2 | < 0.001 |
| 3 | read as 4 | The bulge question | 8 | 4 | 16 / 4 | 0.002 |
| 4 | read as 9, no bulge, a dark pocket below the junction | Does the bottom half of the digit contain a closed loop surrounding a patch of black background, even if that patch is very small? | 8 | 9 | 9 / 0 | 0.002 |
| 5 | read as 6 | Are there two separate black holes enclosed by white strokes, one above the other? | 8 | 6 | 14 / 0 | < 0.001 |
| 9 | read as 5, loop at the bottom | Are there two separate white stroke tips pointing to the right in the upper half of the digit, one below the other with black space between them? | 8 | 5 | 5 / 0 | 0.031 |
| 11 | read as 6, no two holes, loop at the bottom | The same about two stroke tips | 8 | 6 | 8 / 2 | 0.013 |
| 12 | read as 7 | Does the long downward stroke start at or just below the left end of the top bar, leaving the right end of the bar free? | 5 | 7 | 11 / 0 | < 0.001 |
| 14 | read as 2, bulge, no pocket at the top | The same about the downward stroke | 8 | 2 | 13 / 0 | < 0.001 |
| 16 | the same, and no to that | Does the upper curve form a C-shaped hook open to the right, with its left side continuing down to the middle junction? | 8 | 2 | 11 / 0 | < 0.001 |
| 18 | read as 6, five questions deep | The bulge question | 6 | 0 | 14 / 8 | 0.038 |
| 24 | read as 7, two questions deep | Does the bottom edge of the white mark have an upward-pointing black notch between two downward-pointing white ends? | 2 | 7 | 6 / 0 | 0.016 |

- **This is what a grown tree looks like when the checks are as strict as before:** six levels with the starting question, 28 leaves, 18 places with a follow-up question. Six changes brought a question with them that changes no label by itself and only prepares the next one.
- **Nine of the twelve look for an 8** that Haiku took for a 2, 4, 5, 6 or 9. The 8 is what both arms repair, as in every round before.
- **After 0, 1, 3 and 8 the tree asks nothing.** 64% of the digits get at least one question, 1.28 on average. 339 answers change, and 273 of those are right afterwards.
- **It stopped by itself,** after five rounds of twelve writers without a keeper. The last changes set six to fourteen digits right each, so there is little left at any single branch.

### Why the graphs stayed small · 23 December 2026

In digit test 3 the graph kept three changes and the tree beside it twelve. The two photo graphs kept one rule and none. The owner asked what in the algorithm prevented more. The answer comes from the stored records of the four graphs that grew in the agreed studies. No model was asked again.

**Where the drafts fell.** A draft has to pass three readings: a first trial on part of the training images that writers look at, a check on the training images that no writer has seen, and validation.

| | Digits, test 3 | Digits, test 1 | AI photos, test 1 | AI photos, test 3 |
| --- | ---: | ---: | ---: | ---: |
| Study | `mnist-round-4` | `mnist-growth-3` | `genai-growth-3` | `genai-round-4` |
| Drafts tried out | 108 | 72 | 84 | 60 |
| Score too low in the first trial | 85 | 38 | 78 | 44 |
| Good score, never checked | **19** | 0 | 0 | 0 |
| Refused by the check on unseen training images | 1 | **30** | 4 | **16** |
| Refused at validation | 0 | 2 | 1 | 0 |
| **Kept** | **3** | **2** | **1** | **0** |
| Mistakes that writers could look at, before and after growth | 610, 243 of 10,000 | 520, 420 of 10,000 | 70, 47 of 2,880 | 41 of 2,880 |
| Steps, minutes, cost | 7, 132, $47.47 | 15, 57, $36.08 | 7, 29, $31.06 | 6, 27, $26.56 |
| What ended the growth | A limit, by hand | Five rounds of writers with nothing kept | The same | The same |

A mistake counts here if Haiku makes it in all three readings. A good score is 10 more digits right than wrong in digit test 3, and 3 more in the others (`--pool-min-net`).

**What the records show**

1. **Digits, test 3: one change per step, and each one costs a full reading.** The loop checks up to three drafts of a step one after the other and stops at the first that passes. In step 1, 13 of 18 drafts had a good score, for three different kinds of mistake. One was kept. In step 2 it was 8, and one was kept. The other 19 were never checked, because they were sets of labeled digits, and these are drawn anew after each change. A graph's rule goes along with every image, so after a kept change Haiku read 10,000 training digits three times again, and trying out 18 new drafts took another 45,000 to 57,000 answers. A step took 13 to 24 minutes. The tree's question concerns one branch, and its stored answers can be used again at the next one. Its median step took a minute and a half. So the tree made 109 checks in 105 minutes and the graph four in 132.
2. **Together the unused drafts would have added little.** The best draft of step 1 set 212 more digits right than wrong in its trial. Counting every digit once, the second one would have added 38, and no third one as many as 10. They repaired the same mistakes, most of all the 8.
3. **A limit ended it.** It was [set at 11:38 UTC](docs/graph-vs-tree-rule.md#changes-to-this-page), when the graph had kept something in three of four steps: 12:45 at the latest, or $880 of the $1,000, because the money was limited. Growth ended at 12:12, in the third of the five rounds of writers without a kept draft that its own rule allows. In the last three steps no new draft had a better score than 7.
4. **Digits, test 1: a rule also changes answers it was not written for.** The check refused 30 rules. Among the answers that changed to or from its own digit, 21 of them set more right than wrong. But 29 made the sum over all ten digits worse. All 30 together changed 917 answers of their own digits for the better and 747 for the worse, and of the other digits 1,338 for the better and 2,012 for the worse. Six rules had shown a gain on their own digit that chance does not explain, and fell only because of the others. The closest one was about a 0 taken for a 6: 26 better and 7 worse for the 0, but 71 better and 80 worse over all digits. The final test shows the same of the two rules that were kept: [they cost the graph a few of almost every other digit](#the-third-round-digits--23-december-2026). A tree's question cannot do that, because it only reaches the images of its branch. **Most of the harm in the check was luck: [see the correction](#graph-harm-corrected).**
5. **AI photos, test 3: the first trial was blind on one side.** It counts the answers that a rule turns to its own label, not those it turns away from it. A rule that tells Haiku what an AI photo looks like got credit for each AI photo it found. Nobody saw that Haiku now called other AI photos real, because they lack the fault that the rule names. 16 rules went to the check with scores of 3 to 13, and 15 did more harm than good there. With the worst one Haiku found 86% of the AI photos in place of 97%. Counted both ways from the stored answers, 14 of the 16 have a score between -7 and -145.
6. **Closing the blind spot alone would not have grown that graph.** Counted both ways, only one of the 60 rules has a good score, 14. It was checked too: 28 photos better, 27 worse. For the other three graphs the count explains little:

| Did the score say whether a rule helps in the check? | Checked rules | The trial's score | Counted both ways |
| --- | ---: | ---: | ---: |
| AI photos, test 3 | 16 | 1 right | 15 right |
| AI photos, test 1 | 6 | 5 right | 4 right |
| Digits, test 1 | 34 | 6 right | 11 right |
| Digits, test 3 | 4 | too few to say | |

7. **AI photos: little was left to learn.** Haiku began with 96.5% of the validation photos right in test 1 and 98.3% in test 3. In test 1, 78 of 84 rules already broke more than they repaired in the first trial, or about as much. The one that was kept brought the lasting mistakes from 70 to 47.

<a id="graph-harm-corrected"></a>**Corrected on 25 December: most of the harm in point 4 was luck.** Each rule was compared with a stored reading of the current graph, and that reading had been kept because it came out high: 9,504 of 10,000 digits right. The same graph then got 9,479, 9,469 and 9,484 on the same digits. This page first said that a part of the loss can be luck. The two further readings that each check made show how large that part is, because nobody picked them:

| Right answers that the 30 refused rules of digit test 1 gained or lost, all together | First reading | Two further readings |
| --- | ---: | ---: |
| Where the answer changed to or from the rule's own digit | +119 | +147 |
| Where another digit was concerned | -781 | -101 |
| All | -662 | +46 |
| Rules that were ahead, of 30 | 1 | 18 |

So the rules did help their own digit and did cost some of the others, but far less than the check made it look. Taken together they changed next to nothing. Three or four small ones might have passed a fair check, with about five more right answers of 10,000 each. The harm of the 16 rules in point 5 is real: it is there in the further readings as well. A graph now reads its training images again after a kept rule ([what changed](docs/graph-vs-tree-rule.md#changes-to-this-page)). Many rules were checked on the same half of the training images, so these sums count some images more than once.

**The owner's explanation, not tested:** the results stayed thin because the graph did. With many more rules, in clusters for different kinds of mistakes, it would have got further, as the tree did with its depth.

| | Speaks for it | Speaks against it |
| --- | --- | --- |
| Digits | The graph of test 3 kept something in three of its first four steps and was stopped by hand. Good drafts were never checked | Its last three steps kept nothing. The unused drafts repaired the same mistakes |
| | [Pictures of what is still wrong help after the first ones](#example-pictures--23-december-2026): 9,647 of 10,000 in place of 9,535 or 9,609. [The six nearest labeled digits](#examples-chosen-for-each-digit) behind the finished graph bring 9,822 in place of 9,708 | 48 pictures of the first mistakes were no better than 12. [Three more written rules next to the first one](#many-focused-rules-and-the-reason-before-the-label--23-december-2026) set 34 right and 25 wrong, which chance can do |
| | In test 1 graph and tree repaired different mistakes: of 535 lasting ones the graph 140, the tree 94, either of them 180 | [A tree below the finished graph](#a-tree-below-the-new-graph--23-december-2026) kept none of 72 questions. The graph of test 1 ended by its own rule, with time and money left |
| | 134 of the 5,000 final digits are still wrong with the graph | The graph with three changes beat the tree with twelve, 97.3% to 96.1%. But only it could show labeled digits |
| AI photos | Nothing in these records | 144 rules were written and one was kept. The trees, free to grow deep, kept nothing in tests 1 and 3, and three questions without a proven gain in test 2 |

**For the next time.** With the setting `--clusters` a graph can grow faster: several clusters of rules, each for another kind of mistake, more than one new rule per step, and a first trial that counts both ways ([how it works and what it trades away](docs/TECHNICAL-REFERENCE.md#clusters)). It is off unless it is switched on, and no run has used it. More growth costs money and needs the owner's word.

**What it would find in these four graphs.** The new code sorted the stored mistakes of their first step, as if three rounds of writers kept nothing. No model was asked.

| | Digits, test 3 | Digits, test 1 | AI photos, test 1 | AI photos, test 3 |
| --- | ---: | ---: | ---: | ---: |
| Lasting mistakes | 610 | 520 | 70 | 41 |
| Kinds of mistakes made at least twice | 44 | 47 | 2 | 2 |
| Clusters in the first round, at most 8 | 8 | 8 | 5 | 3 |
| Different clusters after three rounds | 14 | 15 | 5 | 3 |
| The same with at most 12 in a round | 21 | 21 | 5 | 3 |

So on digits there is room for a wide graph. On these photos there is not, with this setting or without it: too few mistakes are left to sort. A large photo graph needs photos on which more mistakes are left. Whether more rules in more clusters also make a better graph is [H9](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence), and still open.

### A tree below the new graph · 23 December 2026

`mnist-graph-tree-4`, [its rule](docs/graph-vs-tree-rule.md#digits-a-tree-below-the-fourth-rounds-graph). The third round's graph had left something for a tree to do. The fourth round's has not: **the tree kept nothing.** $23.72, $8.56 of it for the first reading.

- **What was tried.** Haiku read all 30,000 digits three times with the graph. About 560 of the 20,000 training digits are still wrong each time. Twelve writers at a time wrote 72 questions about them in three rounds. 19 checks on training digits and 3 on validation digits followed, and none passed. Six questions that change no label by themselves were left waiting for a partner.
- **The closest one,** after a first answer of 9: "At the top of the digit, are there two separate upward-pointing stroke ends with a black gap between them that opens into the space below?" Yes means 4, no means 9. It had 12 better and 3 worse on training digits (p 0.007), and 9 better and 3 worse on validation (p 0.07).
- **No final reading.** An unchanged tree has nothing to test. [This was settled](docs/graph-vs-tree-rule.md#changes-to-this-page) before any number of the fourth round's final reading was known.
- **What it says.** After the pictures the mistakes that are left are few and of many kinds, so no single question gathers enough of them to show more than chance. That is a limit of these checks as much as of the tree.

## Digit size test · 22 December 2026

**Since 23 December 2026, 05:00 UTC, every model gets the digits at 280 x 280 pixels.** The owner set that once for all our MNIST work. [All sizes, all models and the reasons](docs/image-size.md). This section is the first test, which led to it.

**Haiku could not see the digits properly, and that broke the first digits study.** Each digit went out at its native 28 x 28 pixels. Claude cuts an image into blocks of that size, so a digit was one single visual token, and [its guide](https://platform.claude.com/docs/en/build-with-claude/vision) warns of mistakes below 200 pixels. With a rule in the prompt, Haiku also gave some digits the answer of the picture before them: in 19 to 56 of 174 requests, and never with the simple question alone. All seven drafts were refused, partly for that reason. The study was stopped at growth step 3 of 20.

Haiku read the 1,920 training digits again, with the simple question and with two rules that the study had refused:

| Picture | Simple question | With the rule about eights (first draft) | With the worst rule (third draft) |
|---|---:|---:|---:|
| 28 pixels, as in the study | 1,623 to 1,646 right | not read on all 1,920 | not read on all 1,920 |
| 28 pixels, with an end mark after each picture | 1,634 | 1,649 (+54 / -39) | 1,620 (+33 / -47) |
| **224 pixels, used in the first two growth rounds** | **1,792** | **1,819 (+39 / -12)** | 1,796 (+24 / -20) |
| 224 pixels, with an end mark | 1,801, then 1,802 | 1,816 (+32 / -17) | 1,800 (+21 / -22) |

- **Size is the fix.** Haiku goes from 85% to 93% right. An end mark also stops the mix-up, but adds nothing at 224 pixels, so the request stays as it was.
- **There is still something to learn.** 108 digits are wrong in both readings at 224 pixels, and 52 of them are eights. The refused rule about eights now helps. One reading is no proof, so the study has to find that out by itself.
- **Luna as a judge reads the original size best.** With the simple question it got 1,867 right at 28 pixels and 1,820 at 224.
- **The other models were tested on 23 December.** [All sizes and models](docs/image-size.md#what-the-size-does-to-the-answers).
- **The tree's way of asking works too.** Haiku answered two yes or no questions about 600 training digits at 224 pixels, twice, ten digits per request. On "Is the handwritten digit one of 3, 5, or 8?" it got 574 of 600 right both times. Its wrong answers match the digit before about as often as chance (12 of 23, chance 10.5).
- **Luna does not mix up neighboring photos.** Of its 66 newly wrong photo answers under a first draft, 55% matched the photo before. Chance gives 48%, and two readings of the simple question gave 50% and 51%.
- **Cost.** $1.03 for the tests in this table and $1.48 for the stopped study. The tests used training digits only.

## Why Luna's photo rules fail · 23 December 2026

**Luna does not see what the rules describe.** The photo graph kept nothing in 13 steps: 36 drafts, four of them passed the training check, and none was confirmed on the validation photos. So we looked at the 106 training photos that Luna got wrong in all three of its readings, next to 106 photos of the same sources and labels that it always got right. Every reader got the simple question alone:

| Reader | Right, of Luna's 106 lasting mistakes | Right, of the 106 others |
|---|---:|---:|
| GPT-6 Luna, low reasoning, as in the study | 31, then 25 | 99, then 99 |
| GPT-6 Luna, medium reasoning | 26, then 24 | 97, then 99 |
| **Haiku 5.5, low reasoning** | **96, then 95** | 106, then 106 |
| GPT-6.3 Astra, medium reasoning | 94 | 105 |

- **The photos can be read.** Only 2 of the 106 were missed by every reader. A rule that names the cue does not help a reader that cannot see it, and more reasoning does not help either.
- **Where the mistakes are.** 91 of the 106 are AI images that Luna calls real, 55 of them from `sdv1_4` and 28 from `wfir`.
- **What this does not show.** The 106 were picked because Luna failed on them, so they do not rank the models. Fifteen real photos are too few to say anything about false alarms. For ten images the label AI is only taken from their folder, and Haiku and Astra call nine of them AI.
- **What followed.** Luna's study was stopped, and [Haiku learns on photos too](docs/graph-vs-tree-rule.md#two-areas-two-work-streams). Haiku errs in the other direction: on the validation photos it finds 98% of the AI images and flags 7.6% of the real ones.
- **For the next area.** Check that the reader can see before paying for growth. Let a stronger model read its lasting mistakes with the simple question alone. This check cost $2.14.

## Ranking drafts by the label alone · 23 December 2026

A growth run spends most of its answers on ranking drafts, and the provider's limit on output tokens sets its pace. So Haiku answered 1,920 training images of each area with the label alone, without the confidence and the reason, once with the simple question and once with the rule that round two kept. Three readings each, $1.46.

| | Right, full answers | Right, label alone | Output tokens per ten images | Seconds per request |
| --- | ---: | ---: | ---: | ---: |
| Digits, simple question | 1,800, 1,806, 1,806 | 1,804, 1,803, 1,803 | 554 → 169 | 2.8 → 1.3 |
| Digits, with the rule | 1,820, 1,821, 1,825 | 1,816, 1,819, 1,822 | 548 → 169 | 2.8 → 1.3 |
| Photos, simple question | 1,843, 1,852, 1,843 | 1,862, 1,862, 1,862 | 684 → 219 | not comparable |
| Photos, with the rule | 1,858, 1,855, 1,859 | 1,888, 1,880, 1,876 | 694 → 621 | 7.9 → 7.1 |

- **Digits: use it.** The two forms agree, in 11 images only the short answer is always wrong, in 13 only the full one. The rule sets 16 right and 5 wrong with full answers, 19 and 3 with short ones, and no image goes one way in one form and the other way in the other.
- **Photos: keep the full answers.** With a rule in the prompt and no reason to write, Haiku starts to think first, in 495 of 576 requests. That takes nearly as many tokens, and the rule looks twice as good (34 against 12) as it does in the full answers that decide (21 against 10).
- **Not tested:** whether many drafts come out in the same order, and a tree's questions. Every check that decides reads full answers.

## Many focused rules, and the reason before the label · 23 December 2026

Tests on training images that prepared the second round, about $20. Haiku reads, Astra writes. All rules were written for these same images, so the numbers show which way to go and are no result. Validation decides.

**48 rules, one kind of mistake each.** 24 writers per area got 8 mistakes of one kind and 8 right answers. Each rule was read alone on the 1,920 training images, and the best ones together, twice. Right answers, of 1,920:

| | Simple question | Best rules together |
| --- | ---: | ---: |
| Digits, four rules | 1,791, then 1,795 | 1,822, then 1,822 |
| Photos, three rules | 1,847, then 1,852 | 1,864, then 1,865 |

- **On digits** the four rules fix 54 answers in the two readings and break 17 (p < 0.001, counted by request). To or from their own labels, 2 and 8, it is 38 against 7. Most of it comes from the rule of the first round, which reaches 1,810 and 1,820 alone. The other three add 34 against 25, which is not proven (p 0.13).
- **On photos** the three rules fix 44 and break 22 (p 0.009). False alarms fall from 5.2% to 3.2% and 2.8%, and the share of AI images found stays (97.6%, then 97.4% and 97.1%). They help on the portraits and on all other photos.
- **One rule alone,** about the tail below the waist of an 8, was read three times: 19 against 3, p 0.001. All eleven rules about eights gain.
- **What Haiku still gets wrong.** 53 of the 1,920 photos in every reading. Astra gets 49 of them right with the simple question alone, so they can be read.

**The reason before the label.** Haiku writes its short reason after the label. In a test it wrote the reason first. That costs nothing extra. Right of 1,920:

| | Label first | Reason first |
| --- | ---: | ---: |
| Digits, simple question, read twice | 1,791, 1,795 | 1,810, 1,810 |
| Digits, four rules | 1,822 | 1,835 |
| Photos, simple question | 1,847 | 1,834 |
| Photos, three rules | 1,864 | 1,798 |

It helps the digits a little and harms the photos, a lot once rules are there. So the label stays first in both areas.

**Rules after the photos.** In the second round the rules come after the ten photos of a request ([why](docs/TECHNICAL-REFERENCE.md#studies)), and the question stays in front. The three photo rules above were read together in that order. Read one by one, they stood in front of the photos, so a part of their gain together could come from the order. An older rule did about the same both ways: 1,857 right in front, 1,852 and 1,845 after the photos.

**A tree's question after the photos** was checked before the second round, on 500 training portraits, 250 AI and 250 real, with three questions made from the rules above. A good question gets yes on real portraits and no on AI ones. Two readings per order, 6,000 answers, no request failed ($0.85).

| Question from rule | Yes on AI / real, question first | Yes on AI / real, question after the photos |
| --- | ---: | ---: |
| 07 | 30% / 62% | 35% / 95% |
| 09 | 54% / 84% | 57% / 95% |
| 10 | 43% / 82% | 59% / 98% |

- **It works at least as well after the photos,** clearly better for one question (p 0.004) and the same within chance for the others. Haiku says yes more often this way.
- **The two orders disagree on a quarter to a third of the photos.** So one study uses one order throughout.
- **The place in the request matters more:** AI portraits among the first five of ten got yes more often than those among the last five (43% against 28%, 70% against 46%, 61% against 57%). Every photo keeps its place in all readings of a study, so this does not favor a draft.

## Asking a tree's question branch by branch · 23 December 2026

A tree asks a question only on one branch, but Haiku got it in the usual requests of ten random images, and the answers for the other branches were thrown away. These tests on training images show what that cost, all with Haiku, digits at 280 x 280 pixels. No final image was read, and the running studies did not change.

**One question, four ways.** 1,096 digits that Haiku had called a 9. After a first question, 198 of them are on one branch: 82 eights, 96 nines and 20 others. The question there: "Does the digit narrow at the middle and then widen again into a rounded or teardrop-shaped bulge near the bottom?"

| How it is asked | Yes on eights | Yes on nines | Right of 198 |
| --- | ---: | ---: | ---: |
| Not at all | | | 96 |
| Ten random digits, read twice | 70, then 72 of 82 | 47, then 51 of 96 | 119, then 117 |
| Ten random digits, yes or no alone | 67 | 27 | 136 |
| Ten digits that Haiku called a 9 | 66 | 5 | 157 |
| Ten digits of the branch itself | 76 | 9 | 163 |
| The same, yes or no alone | 69 | 2 | 163 |

Read twice, 15% of the answers change among random digits, and under 2% among digits of one branch. It also takes a sixth of the requests.

**The whole tree, and a second look without any learned question.** The digit tree of the third round as it stood at its step 19, on the 10,000 training digits that no writer saw:

| | Right of 10,000 | Set right / broken |
| --- | ---: | ---: |
| Simple question, read three times | 9,357, 9,361, 9,367 | |
| **Control:** the simple question again, among digits with the same first answer, twice | 9,317, 9,321 | 240 / 280, 234 / 270 |
| The tree, asked among random digits | 9,427 | 82 / 12 |
| The tree, asked branch by branch, twice | 9,436, 9,438 | 99 / 20, 97 / 16 |
| The same, and each branch gives the label that the other half of the training digits shows there, twice | 9,464, 9,465 | 148 / 41, 148 / 40 |

- **The learned questions do the work.** A second look by itself makes things worse. It helps where Haiku had said 9 (57 set right, 24 broken) and 7 (43 / 26), a little at 3 and 6, and it breaks 83 of 716 eights. Haiku seems to expect some variety among ten digits.
- **Questions must be chosen in the form they are asked in.** One kept question only repaired what random requests had broken: 32 / 9 there, and 0 / 5 branch by branch. At 7 the old form was better (18 / 1 against 25 / 16).
- **So the tree grows again** instead of being moved over: [what changes and what stays](docs/graph-vs-tree-rule.md#the-tree-that-asks-branch-by-branch).

**Photos, the same two tests.** On the 2,880 training photos that no writer saw. The photo tree of the third round had checked these questions and kept none. Here they are asked again, once, among photos of their own branch. What yes and no mean comes from the other half.

| First question, then second question | Random photos: set right / broken | Own branch | p, by request |
| --- | ---: | ---: | ---: |
| Freckles, then a baby's head | 13 / 4 | 12 / 2 | 0.016 |
| A face fills half the picture, then small skin marks | 21 / 18 | 19 / 6 | 0.062 |
| A baby's head, then a hand at chin height | 4 / 3 | 6 / 0 | 0.125 |
| Green leaves, then a blurred background | second one never asked | 6 / 0 | 0.25 |
| Close-up of a face, then lips at a fixed point | 7 / 3 | 8 / 1 | 0.125 |
| Skin blemishes and a close-up, in both orders | 19 / 20 | 8 / 4 and 14 / 9 | |
| Upper front teeth | 18 / 13 | 18 / 15 | |
| Upper front teeth, then hair cut off by the edge | second one never asked | 9 / 7 | |
| A white dot in the eye and a loose strand of hair, in both orders | 2 / 4 | 3 / 0 and 3 / 4 | |
| Light irises and eyelashes, in both orders | 1 / 4 | 4 / 6 and 4 / 3 | |

- **The counts favor the own branch, but only one idea of ten passes the check, as among random photos.** The first five break fewer photos this way, and all stand where Haiku had said AI, so they remove false alarms. A small branch has few requests, though, and the check counts by request. An earlier version of this page counted by photo and said that five pass.
- **Expect little.** Each of the five sets 6 to 13 more photos right than it breaks, out of 2,880, and they overlap.
- **Control:** the simple question again, among photos with the same first answer, does clear harm. 2,664 and 2,688 photos right in two readings, against 2,768 to 2,777 with random photos. Recall falls from 97.8% to 93%, and false alarms rise from 5.2% to 7.3%. So what helps is the question, not the grouping.

### Yes or no alone

The first try of the new digit tree, `mnist-tree-4`, kept two questions in its first two steps and nothing in the next eleven. Its questions were tried out with yes or no alone and then checked with a confidence and a reason. So its ten checked changes were asked again with yes or no alone, twice: the same 10,000 training digits that no writer saw, the same requests of ten from one branch.

| Haiku said | Question. Yes means | With confidence and reason: set right / broken | Yes or no alone, twice |
| --- | --- | ---: | ---: |
| 9 | Pinched in the middle, then a rounded lobe. 8 (kept) | 104 / 60 | 76 / 28, 75 / 31 |
| 9 | Black hole in the lower half, one level deeper. 8 (kept) | 40 / 3 | 24 / 3, 27 / 2 |
| 4 | Black hole in the lower half. 8 | 14 / 6 | 11 / 1, 10 / 1 |
| 7 | Black hole in the lower half. 8 | 22 / 41 | 13 / 4, 14 / 4 |
| 7 | Closed loop in the lower half. 8 | 20 / 37 | 16 / 5, 16 / 4 |
| 7 | Two strokes meet in the middle. 4 | 2 / 24 | 4 / 9, 4 / 10 |
| 5 | Crossing strokes. 8 | 7 / 2 | 3 / 0, 3 / 0 |
| 6 | Two strokes a quarter of the way down. 8 | 16 / 10 | 10 / 4, 10 / 0 |
| 9 | Dark pocket at the bottom. 2 | 2 / 5 | 2 / 1, 1 / 0 |
| 1 | Black hole in the lower half. 2 | 3 / 0 | 1 / 0, 1 / 0 |
| | **All ten** | **230 / 188** | **160 / 55, 161 / 52** |

- **A reason pulls toward yes.** Asked for one, Haiku finds more of the real cases and more than three times as many false ones. Of 976 real sevens, 41 get a "black hole in the lower half" with a reason and 4 without. Of 30 eights that it took for a 7, 22 do with a reason and 13 or 14 without. The reasons show how it goes wrong: a crossbar on a seven becomes "an enclosed black triangular region".
- **It is steady and cheaper.** Two readings differ on 1.4% of the answers. 1,000 answers cost $0.025 in place of $0.040.
- **So the digit tree starts again,** with yes or no alone for every question below the first, in the checks and in the final reading too (`mnist-tree-5`, `--short-answers`). The ten changes overlap, so the sums show a direction and are no forecast. Cost $0.53.

**Photos: about as good, and cheaper.** 18 question ideas of the photo trees, ten from the test above and eight that `genai-tree-4` had checked, were asked again in both forms on the 2,880 training photos no writer saw. Each form was read twice, p is counted by request.

| | With confidence and reason, two readings | Yes or no alone, two readings |
| --- | ---: | ---: |
| Set right / broken, all 18 ideas | 147 / 81, 118 / 61 | 106 / 42, 106 / 26 |
| Ideas with p of at most 0.05 | 3, 3 | 3, 3 |
| AI photos that get a yes | 7.0%, 6.9% | 6.5%, 6.6% |
| Answers that differ between the two readings | 3.1% | 2.4% |
| Seconds for a request of ten | 3.2 | 2.1 |
| 1,000 answers, photos already in the cache | $0.045 | $0.028, $0.031 |

- **The same three ideas pass in every reading.** The short form has the better sum for ten ideas, the worse for six. That is chance.
- **Why photos differ from digits:** with a reason Haiku invents hardly anything here. On digits the short form cut the false yes to less than a third.
- **So `genai-tree-4` goes on as it is.** The next photo tree should use the short form, for speed and cost. Cost $3.79.

### The tree below the graph

The digits' graph and tree help in different places ([what is left to win](#the-third-round-digits--23-december-2026)). So the first four questions of `mnist-tree-5` were also asked below the answers that Haiku gives with the graph's two rules, on the 10,000 training digits no writer saw. One reading each, 23 December, 07:44 UTC:

| | Right of 10,000 | Mistakes on the 1,000 eights |
| --- | ---: | ---: |
| Simple question | 9,373 | 277 |
| Tree alone, four questions | 9,469 | 174 |
| Graph alone, two rules | 9,491 | 129 |
| **Tree below the graph** | **9,514** | **91** |

- **Better than each alone.** Against the graph 38 digits are better and 15 worse (p 0.001 by request), against the tree 157 and 112 (p 0.004).
- **A little flattering.** Rules and questions had passed their check on these same digits.
- **One known harm:** the graph calls 14 twos an 8, and with the four questions it is 33. They were written for the mistakes of the simple question. A tree that grows below the graph can work on that, and `mnist-graph-tree` tries it. Cost $0.52.

**A step back, and our own doing.** The first round asked branch by branch. Its images were too few for that: some branches had four requests, and the chance test counts by request. We then moved every question into the mixed requests, and did not measure what that did to the answers. With 10,000 validation digits a branch has enough requests of its own.

## One image per request · 23 December 2026

Every request had held ten images. Here Claude Haiku 5.5 read the same training images again, alone, in different orders. No writer had seen these images. "Better / worse" counts the images that are right only in the new form and only in the usual one. The tests cost $16.

**Photos, the simple question,** on 2,880 training photos:

| Photos per request, and what comes first | Right | AI photos found | False alarms | Better / worse |
| --- | ---: | ---: | ---: | ---: |
| Ten, the question first (the usual form) | 2,764 | 97.6% | 5.7% | |
| Ten, the photos first | 2,755 | 94.0% | 2.6% | 59 / 68 |
| **One, the photo first** | **2,825**, then 2,828 | 96.8%, 97.0% | 0.6%, 0.6% | 102 / 41, 103 / 39 |
| One, the question first | 2,842 | 99.6% | 2.2% | 86 / 8 |
| One, the photo first, the label alone as the answer | 2,807 | 95.5% | 0.6% | 99 / 56 |
| One, the photo first, with the third round's rule after the question | 2,639 | 83.6% | 0.3% | 98 / 223 |

On the 5,000 validation photos the usual form had 4,821, 4,825 and 4,829 right. One photo per request, photo first, has 4,917: 148 better and 52 worse than the first of these readings, 147 and 55, 145 and 57 for the others (each p < 0.001). False alarms fall from about 5% to 0.7%, and recall from about 98% to 97.4%.

- **The company makes the difference, not the order.** Among nine others a real photo is called AI eight times as often as alone.
- **Where the gain comes from.** Real Midjourney-set photos called AI fall from 83 to 12 on validation, real portraits from 32 to 3. A few more AI images are missed: 44 in place of 35 and 10 in place of 0.
- **The question first** has 4,931 right, with 99.6% recall and 2.3% false alarms. Against the photo first that is 57 better and 43 worse (p 0.19), a trade more than a gain. The studies keep the photo first, as set before this test, because false alarms weigh more here.
- **Reading every photo in both orders** and taking the second answer where the first says "real" gives 4,928, no more than the question first alone.
- **A rule does not move to another form.** The eye rule was good among ten photos. Read alone with one photo it makes Haiku miss 237 AI images in place of 46. So a graph has to grow in the form it is read in.
- **GPT-6 Luna gains, too:** 913 of 1,000 training photos in place of 882 (67 better, 36 worse, p 0.003).
- **Cost per 1,000 photos.** A single reading that keeps no photo costs about $0.14 with ten per request and $0.20 with one. With the photos already in the provider's cache it is $0.044 and $0.07. An earlier version of this page put $0.044 next to $0.20, which are not alike.

**Digits, the simple question and the two rules of the third round's graph,** on 10,000 training digits:

| Digits per request, and what comes first | Simple question | With the two rules |
| --- | ---: | ---: |
| Ten, the question first (the usual form) | 9,373, 9,368, 9,379 | **9,491** |
| Ten, the digits first | 9,380 | 9,441 |
| One, the question first | 9,371 | |
| One, the digit first | 9,330 | 9,269 |
| One, the digit first, the label alone as the answer | 9,358 | 9,318 |

One digit per request does nothing for the simple question, and it harms the rules. Right before the answer they are applied too widely: Haiku then gets 73 of the 8s wrong in place of 344, but 218 of the 2s in place of 91 and 147 of the 4s in place of 31.

**A tree's questions gain most.** 16 question ideas from the digit trees, asked on 7,242 digits of their branches, and ten from the photo trees. Yes or no alone, better and worse than Haiku's first answers, two readings where there are two:

| How the question is asked | Digits, better / worse | Photos, better / worse |
| --- | ---: | ---: |
| Ten images of the branch, the question first for digits, last for photos | 197 / 49, 203 / 53 | 91 / 21, 103 / 22 |
| One image, in the same order | 178 / 22, 180 / 25 | 72 / 19 |
| **One digit, then the question** | **314 / 39, 315 / 37** | |
| Ten digits of the branch, then the question | 267 / 99 | |

- **As one tree:** four kept questions and one more below Haiku's first answers give 9,496 and 9,498 of the 10,000 digits. In requests of ten they gave 9,469 (four of them).
- **What a second look does alone.** The simple question asked again at the same places, one digit per request, gives 9,426. So two fifths of the gain come from looking again, and the questions bring the rest (139 better, 69 worse than that control, p < 0.001).
- **The right place matters for rules as well.** The two rules read with one digit per request, but only where Haiku had first said 9 or 7, give 9,498. Read for every digit they give 9,318.
- **What we do with it.** Photos: the fourth round reads [one photo per request](docs/graph-vs-tree-rule.md#photos-one-per-request), and its tree asks ten photos of a branch. Digits: the next tree asks one digit per request.

## Example pictures · 23 December 2026

A graph's rule can also show something: labeled training images in front of the image to read. Claude Haiku 5.5 read 10,000 training digits and 2,880 training photos that no writer had seen. The pictures come from the other half of the training images and carry their true label. The tests cost $10.

**Digits.** The first twelve pictures are two each of the six most frequent mistakes that Haiku makes in all three readings. A draw picks them by chance. Right of 10,000:

| Pictures in front | Ten digits per request | Ten, with the two rules of the third round | One digit per request | One, with the two rules |
| --- | ---: | ---: | ---: | ---: |
| None | 9,373 | 9,491 | 9,330 | 9,269 |
| 12 mistakes, first draw | 9,433 | 9,547 | 9,535 | |
| 12 mistakes, second draw | 9,511 | 9,584 | 9,609 | 9,591 |
| 24 mistakes, both draws | | 9,574 | | |
| 48 mistakes, four draws | | 9,602 | 9,587 | |
| **12 of the second draw, and 12 of the mistakes that were left** | | | **9,647** | |
| 12 digits that Haiku reads right, two draws | | 9,528, 9,502 | | |

- **Pictures do more than the written rules.** With one digit per request and no rule at all, twelve of them set 372 digits right and 93 wrong, or 270 and 65 (each p < 0.001). They repair the 8 (277 mistakes to 82) and also the 2, which no written rule had improved (79 to 56).
- **The draw matters a lot.** Two draws from the same six kinds of mistake are 74 digits apart (143 against 69, p < 0.001). So several draws have to be tried, and the best one kept.
- **New mistakes help, more of the old ones do not.** 48 pictures of the first mistakes are no better than twelve (80 better, 102 worse, p 0.12). Twelve of what was still wrong with the first twelve set 97 right and 59 wrong (p 0.003).
- **Mistakes teach more than other digits.** Digits that Haiku reads right anyway bring less among ten (131 against 94, p 0.016, and 100 against 89, p 0.47). With one digit per request they do help a lot. In [the fourth round's final test](#the-fourth-round-digits--23-december-2026) 27 random labeled digits bring half of the graph's gain.
- **Rules and pictures add up among ten digits, not with one alone.** There the rules are applied too widely again (89 better, 107 worse, p 0.22).
- **A tree's question needs no pictures.** Four of them add nothing when each digit comes alone: 184 more right than wrong, against 186 and 187 without. Among ten digits of a branch they help (from about 100 to 148 and 137), but they do so with wrong answers next to them as well (130 and 146).
- **What we do with it:** [the fourth round of the digits](docs/graph-vs-tree-rule.md#digits-one-per-request) grew a graph from such pictures, step by step, next to written rules. [Its result](#the-fourth-round-digits--23-december-2026).
- **Cost per 1,000 digits:** $0.069 with 12 pictures, $0.082 with 24, $0.111 with 48. The usual simple question costs $0.040.

**Photos** gain little. Among ten photos, eight pictures bring 2,795 right in place of 2,764 of 2,880 (57 against 26, p < 0.001). The third round's rule alone has 2,791, and the rule with the pictures 2,784. With one photo per request eight pictures do harm: 2,758 in place of 2,825. So the photos' fourth round shows none.

### Examples chosen for each digit

The fourth round's graph shows the same 27 labeled digits in front of every digit. Is it better to show the ones that look most like the digit to read? Claude Haiku 5.5 read 10,000 training digits once in each of three ways, one digit per request. The other 10,000 training digits, the half that writers may look at, are its memory. Near means the plain distance between the pixels. No validation or final digit was read. [Written down before its numbers](docs/graph-vs-tree-rule.md#changes-to-this-page), with a limit: at least 50 more right than the graph, p below 0.017, and more than the nearest digits get by themselves.

| In front of the digit | Right of 10,000 | Against the graph: better / worse, p | Against the best vote of the nearest digits | Per 1,000 digits |
| --- | ---: | ---: | ---: | ---: |
| **The graph's 27, then the six nearest** | **9,822** | 149 / 35, < 0.001 | 388 / 111, < 0.001 | $0.166 |
| The six nearest alone, no rule | 9,746 | 142 / 104, 0.018 | 360 / 159, < 0.001 | $0.182 |
| Three each of the two most common labels nearby | 9,731 | 138 / 115, 0.17 | 365 / 179, < 0.001 | $0.182 |
| The finished graph, its 27 and a rule | 9,708 | | 365 / 202, < 0.001 | $0.095 |
| Nothing, the simple question | 9,332 | 55 / 431, < 0.001 | 313 / 526, < 0.001 | $0.108 |
| *No model:* the most common label among the 3 nearest | 9,545 | 202 / 365, < 0.001 | | |

- **The graph with the six nearest meets the limit by far.** Its mistakes fall from 292 to 178. The other two ways miss it.
- **The graph and the nearest digits add up.** The nearest alone still read 44 eights as 9. The graph has learned to look for that. Together they are better than the nearest alone (115 / 39, p < 0.001).
- **Haiku does not just copy.** Where it goes against the majority of its six, it is right 412 of 557 times and the six 117 times. Only when all six agree does it not pay to go against them.
- **It also knows better when it is unsure.** Where it is under 90% sure, or differs from the graph, are 1,280 digits with 146 of the 178 mistakes. The other 8,720 are 99.6% right.
- **A second question is needed for one digit in ten.** Counted on 27 December: with it only where the nearest labeled digit differs from the first answer, [as many are right](#only-in-doubt).
- **Balanced examples are no better than near ones** (61 / 76, p 0.23).
- **One reading each, on training digits.** The graph's rules were checked on these same digits while it grew, which can only flatter the graph. The cost was $5.31. A test on final digits was [written down](docs/graph-vs-tree-rule.md#digits-the-nearest-labeled-digits-join-the-graph) and never run, because the owner has ended the experiments.

## Newer photos with Claude Sonnet and Opus as labelers · 23 December 2026

An additional insight beside the two studies. It stands apart from [the answer](#the-answer--22-and-23-december-2026): other photos, and dearer labelers that start from a higher score of their own.

**What was tested.** The same question and the same way of growing on [photos of five newer generators](#photos-of-newer-generators-a-trial--23-december-2026), with Claude Sonnet 5.6 as the labeler. Claude Opus 5.6 was a second labeler in one tree.

**Why.** The older photos left little to learn. On the newer ones Haiku made more mistakes but learned nothing from rules or examples. In a first test one added rule took Sonnet from 454 to 474 of 500 photos right, so Sonnet could learn there.

| Final photos of newer generators | Images: training, validation, final | Simple question | Graph | Tree | Cost of the run |
| --- | --- | ---: | ---: | ---: | ---: |
| [Sonnet labels, Astra drafts](#the-study-on-newer-photos--23-december-2026) | 1,200, 1,500, 1,500 and 372 | 1,359 of 1,500 | 1,413 | 1,427 | $73.03 |
| [Sonnet labels, examples picked by a program](#the-second-photo-graph-grown-from-labeled-photos--23-december-2026) | 1,200, 1,500, 2,500 others | 2,276 of 2,500 | 2,409 | 2,387, the first run's tree | $55.14 |
| [Opus as a second labeler in the tree](#two-readers-in-one-tree--23-december-2026), two runs | 1,200, 1,500, the 1,500 and 372 | | | 1,444 of 1,500 | $24.85 |

- **A labeler that sees the evidence can learn here.** The graph beat Sonnet's own simple question in both final tests. The tree got more photos right too, with 2 to 3 points more false alarms.
- **Examples taught more than words.** In the first run graph and tree kept only a line on how sure Sonnet has to be, and a tuned cutoff did as well. In the second the graph kept twelve labeled photos: six AI photos that Sonnet had missed, each next to the real photo it was made from. It found 94.2% of the AI photos in place of 83.5%, with false alarms still at 1.4%. The tree had no place for labeled photos, so this does not compare the two shapes.
- **A second labeler pays where the first is unsure.** Opus decided the 5% of photos on which Sonnet with this graph was unsure. That gave 2,442 of 2,500 right for $2.45 per 1,000 photos. Opus alone got 2,400 for $4.04.
- **What it cost.** $153.01 for the four runs. With the tests beside them Sonnet cost $149.57 and Opus $40.79. Reading 1,000 of these photos once costs $2.20 with Sonnet, $4.04 with Opus and $0.14 with Haiku.

### A third look where two readings disagree · 23 December 2026

Haiku reads a photo twice, once with the photo first and once with the question first. Where the answers differ, a stronger model decides. This is a fixed order of models, not a grown graph or tree. It ran outside the studies, by [a rule set before](docs/graph-vs-tree-rule.md#photos-one-per-request).

**With Opus for the photos on which Haiku's two readings differ, 3,476 of 3,500 final photos are right (99.3%),** with 99.6% recall and 1.0% false alarms, for about $0.55 per 1,000 photos.

| One reading each | Validation, right of 5,000 | Final, right of 3,500 | Final: recall | Final: false alarms |
| --- | ---: | ---: | ---: | ---: |
| The photo first | 4,917 | 3,431 | 96.9% | 0.9% |
| The question first | 4,931 | 3,443 | 99.6% | 2.9% |
| **Claude Opus 5.6 decides where they differ** | **4,967** | **3,476** | 99.6% | 1.0% |

- **Against the photo first** 49 final photos are better and 4 worse, against the question first 33 and 0 (both p < 0.001).
- **The 1,000 final photos that no earlier test of this had used** agree: 991 right, against 978 with the photo first (14 better, 1 worse, p 0.001) and 980 with the question first (11 and 0, p 0.001). With ten photos per request it had been 962. The other 2,500 were among the validation photos of this test.
- **Opus sees few photos.** 2.0% of the validation photos and 2.5% of the final ones. It gets 93 of 100 and 82 of 86 right.
- **By source:** Midjourney 1,395 of 1,409, Stable Diffusion 1.4 1,498 of 1,500, WFIR portraits 583 of 591.
- **Where the two orders differ,** nearly all photos that only the photo first gets right are real (24 of 24 on training, 43 of 43 on validation), and nearly all that only the question first gets right are AI photos (40 of 41, 54 of 57).
- **Free ways to decide** do less. On 2,880 training photos: Haiku's higher score 2,837 right, a second reading with the photo first 2,833, the question first alone 2,842.

**Who should decide** was chosen on the 65 training photos where the two orders differ:

| Model | Right of 65 | All 2,880 photos | Cost of the 65 |
| --- | ---: | ---: | ---: |
| **Claude Opus 5.6, low** | **61** | **2,862** | $0.48 |
| GPT-6.3 Astra, medium | 53 | 2,854 | $0.97 |
| Claude Fable 5.2, low | 49 | 2,850 | $0.95 |
| GPT-6 Luna, low | 49 | 2,850 | $0.01 |
| Claude Haiku 5.5, high | 40 | 2,841 | $0.03 |

**Per 1,000 photos** Haiku costs $0.20 with the photo first and $0.19 with the question first, and Opus $0.17. The test itself cost $3.76, and five more readings of the final photos with the question first $3.37.

### Larger models on the trial photos · 23 December 2026

They read the 1,000 photos of [the trial with Haiku](#photos-of-newer-generators-a-trial--23-december-2026).

**Larger models see more.** One reading each of the 1,000 photos, the photo first, at low effort:

| Reader | Right | Recall | False alarms | Per 1,000 photos |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 867 | 79.6% | 6.2% | $0.14 |
| Claude Sonnet 5.6 | 912 | 84.0% | 1.6% | $2.20 |
| Claude Opus 5.6 | 959 | 93.0% | 1.2% | $4.04 |
| GPT-6.1 Terra | 828 | 84.4% | 18.8% | $0.90 |
| GPT-6 Luna | 742 | 74.6% | 26.2% | |

This is [no ranking of companies](#no-ranking-of-companies): GPT-6 Luna had picked these photos, and every model got the photo before the question.

**Sonnet sees the evidence and draws the line in the wrong place.** It misses 80 AI photos and accuses 8 real ones, and it is unsure about most of those it misses. Counting an answer as "AI" unless Sonnet is about 70% sure that the photo is real gets 960 of 1,000 right (recall 96.0%, false alarms 4.0%, cross-checked). The same trick gains nothing for Haiku or Opus.

**So Sonnet can learn from words.** The other half again, 500 photos, the rule after the question:

| Rule | Right of 500 | Recall | False alarms | Better / worse |
| --- | ---: | ---: | ---: | ---: |
| None | 454 | 82.8% | 1.2% | |
| "Choose gen_ai unless you are at least 70% sure that the image is not_gen_ai." | 469 | 89.6% | 2.0% | 18 / 3, p 0.001 |
| The same with 80% | 474 | 92.4% | 2.8% | 25 / 5, p < 0.001 |
| The best of 12 written rules | 468 | 88.8% | 1.6% | 16 / 2, p 0.001 |
| The 80% rule and that one | **480** | 94.4% | 2.4% | 8 / 2 against the 80% rule alone, p 0.11 |
| *For comparison:* no rule, a cutoff learned on the first half | 476 | 92.8% | 2.4% | |

All six rules by today's writers help (74 better, 21 worse together). With a changed instruction for the writers three of six did (43 and 44), so the instruction stays. The written rule was picked as the best of twelve on these same photos, so expect less of it on others.

**What this suggests, not tested on its own:** a rule may help where the reader sees the evidence and weighs it wrongly, and not where the reader does not see enough. A cheap look before any growth is whether a cross-checked cutoff on the reader's own confidence gains anything. The study below followed from this. Sonnet labels, and the program itself tries rules about how sure it must be ([how](docs/graph-vs-tree-rule.md#photos-of-newer-generators)).

### The study on newer photos · 23 December 2026

`genai-pairs`, record `study-20261223T112952-e86e0c`. Claude Sonnet 5.6 learned from 1,200 photos, one per request with the photo first, and 1,500 validation photos decided what stays. Half of each set is AI, from [five newer generators](#photos-of-newer-generators-a-trial--23-december-2026). At the end it read 1,500 fresh photos of the same kind, and then 372 of Nano Banana 2 and GPT-Image 2, two generators that no training photo came from.

**With graph and tree Sonnet gets more photos right than with its own simple question. Both learned the same thing, how sure it has to be before it calls a photo real.** Final photos, mean of two readings:

| Sonnet with | Right of 1,500 | Recall (95% range) | False alarms (95% range) | Against the simple question: right more / less often | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| the simple question | 1,359.0 (90.6%) | 82.1% (79.2 to 84.6) | 0.9% (0.4 to 1.8) | | |
| **the graph, one rule** | **1,412.5** (94.2%) | 90.3% (87.9 to 92.2) | 1.9% (1.2 to 3.2) | 85 / 17 | < 0.001 |
| **the tree, one question** | **1,427.0** (95.1%) | 93.5% (91.5 to 95.0) | 3.2% (2.2 to 4.7) | 105 / 24 | < 0.001 |
| *Control:* a cutoff tuned on the training answers | 1,427.5 | 93.5% | 3.2% | 112 / 25 | < 0.001 |
| *Control:* asked twice, one "AI" is enough | 1,368.5 | 83.6% | 1.1% | 23 / 4 | < 0.001 |
| *Control:* the simple question again | 1,351.5 | 81.1% | 0.9% | 17 / 28 | 0.06 |

- **Verdicts, by the rule set before.** The graph is better than the simple question. The tree is better, not proven: its false alarms rise by 2.3 points, and the range reaches 3.3, past the limit of 3. The tree gets more right than the graph (38 / 20, p 0.010) and pays with more false alarms.
- **What they kept.** The graph: "Choose gen_ai unless you are at least 80% sure that the image is not_gen_ai." (1,366 to 1,426 of 1,500 on validation). The tree, below the answer "real": "Was the judge at least 70% sure of its first answer?", no means AI (1,372 to 1,439). The program offered both lines itself. No written rule or question passed after that, and growth ended after three rounds of six writers, within ten minutes.
- **The tree is a cutoff by another name.** Against the tuned cutoff it has 18 photos right more often and 18 less often. So this gain comes from moving one line, not from knowledge about photos.

**It holds for generators that nobody learned from.** Right of 372, mean of two readings:

| Sonnet with | Right | Recall | False alarms | Against the simple question | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| the simple question | 344.0 (92.5%) | 87.6% | 2.7% | | |
| **the graph** | **356.0** (95.7%) | 95.4% | 4.0% | 21 / 4 | 0.005 |
| **the tree** | **356.0** (95.7%) | 96.2% | 4.8% | 21 / 4 | 0.010 |
| *Control:* the tuned cutoff | 355.5 | 96.0% | 4.8% | 20 / 4 | 0.007 |

Both are better, not proven, because 186 real photos leave a wide range for the false alarms.

| Generator, photos | Simple question: right, recall, false alarms | Graph | Tree |
| --- | ---: | ---: | ---: |
| FLUX.1, 300 | 298.5, 99.3%, 0.3% | 297.5, 100%, 1.7% | 295.5, 100%, 3.0% |
| FLUX.2, 300 | 273.5, 82.7%, 0.3% | 280.5, 88.3%, 1.3% | 285.5, 92.0%, 1.7% |
| Qwen-Image, 298 | 268.0, 80.5%, 0.7% | 283.0, 92.3%, 2.3% | 284.0, 94.6%, 4.0% |
| Stable Diffusion 3.5, 302 | 268.5, 80.8%, 3.0% | 284.5, 92.4%, 4.0% | 286.0, 95.7%, 6.3% |
| Z-Image, 300 | 250.5, 67.0%, 0.0% | 267.0, 78.3%, 0.3% | 276.0, 85.0%, 1.0% |
| *Unseen:* Nano Banana 2, 208 | 194.0, 90.4%, 3.8% | 200.0, 98.1%, 5.8% | 200.0, 98.1%, 5.8% |
| *Unseen:* GPT-Image 2, 164 | 150.0, 84.1%, 1.2% | 156.0, 92.1%, 1.8% | 156.0, 93.9%, 3.7% |

- **Z-Image stays the hardest.** Even with the tree 15% of its photos pass as real.
- **The graph's rule fits Sonnet only.** One reading each on the 1,500: Haiku falls from 1,290 to 1,169 with it, its false alarms rise from 6.0% to 37.1%, and Luna falls from 1,124 to 1,081. The tree changes little for them (1,303 and 1,122). A rule about being sure depends on how a model judges its own confidence.
- **Costs:** $73.03. The starting question three times $14.85, graph $24.48, tree $15.41, final readings $14.58 and $3.70. Sonnet reads 1,000 photos for $2.20 with any of the three policies, Haiku for $0.14.

### Two readers in one tree · 23 December 2026

**Sonnet and Opus make mostly different mistakes on the newer photos.** Of the 1,000 trial photos Opus gets 41 wrong and Sonnet with its best cutoff 38, and only 12 are the same. So a tree that hears both should beat either. The [paper of March 2026](https://arxiv.org/html/2603.28508) gets its gain on AI images from such a tree over several weak readers. Everything here is arithmetic on answers that were there already.

**On the trial photos,** trees over how sure each reader was that a photo is AI, right of 1,000, cross-checked by pair:

| Readers | One question | Two levels | Three levels | Weighed together |
| --- | ---: | ---: | ---: | ---: |
| Sonnet | 961 | 961 | 961 | 962 |
| Opus | 955 | 955 | 954 | 959 |
| **Sonnet and Opus** | 948 | **971** | **972** | 973 |
| Haiku in both orders, Sonnet and Opus | 948 | 971 | 971 | 972 |
| All seven, with GPT-6.1 Terra and Luna | 952 | 970 | 969 | 972 |

A third, cheaper reader adds nothing. The best of 35 variants on the same photos looks better than it is, so the next step used others.

**On photos that had no part in it.** Opus answered the starting question once for the training and validation photos of `genai-pairs` ($17.29). The trees grew on the 1,200 training photos and all three of Sonnet's readings, and then read the 1,500 validation photos:

| | Right of 1,500 | Recall | False alarms | Photos that need Opus | Per 1,000 photos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sonnet, the simple question | 1,376 | 84.0% | 0.6% | 0% | $2.20 |
| Opus, the simple question | 1,433 | 93.1% | 2.0% | 100% | $4.04 |
| Sonnet, "at least 70% sure of its first answer?" | 1,442 | 94.6% | 2.3% | 0% | $2.20 |
| **The same, then Opus where Sonnet is sure that a photo is real** | **1,452** | 97.6% | 4.0% | 52% | $4.28 |
| Opus wherever Sonnet says "real", then the 70% question | 1,453 | 97.7% | 4.0% | 58% | $4.53 |

- **The tree with both readers beats Opus alone** (38 better, 17 worse, p 0.007) for about the same price.
- **The free question does most of it.** It brings 66 photos. Asking Opus as well brings 10 more for twice the price (26 better, 13 worse, p 0.053).
- **Under the program's own strict checks** both questions are kept, the second one narrowly: 5 better and 0 worse on the training photos that check, 26 and 12 on validation (p 0.036). If a photo right is worth 50 answers of Opus, Opus is never asked.

**Then the program grew it, and the final photos were read.** `genai-readers`, record `study-20261223T121018-3d7560`, [written down before any final number was known](docs/graph-vs-tree-rule.md#photos-of-newer-generators-two-readers-in-one-tree). The tree came out as in the test: if Sonnet says "AI", the answer is AI. If Sonnet says "real" and was less than 70% sure, it is AI too. Else Opus decides. The first answers are the ones from [the study before](#the-study-on-newer-photos--23-december-2026), so only Opus had to read.

| Final photos | Right of 1,500 | Recall (95% range) | False alarms (95% range) | Right of 372 from unseen generators | Per 1,000 photos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sonnet, the simple question | 1,359.0 | 82.1% (79.2 to 84.6) | 0.9% (0.4 to 1.8) | 344.0 | $2.20 |
| Sonnet's graph | 1,412.5 | 90.3% (87.9 to 92.2) | 1.9% (1.2 to 3.2) | 356.0 | $2.20 |
| Sonnet's tree | 1,427.0 | 93.5% (91.5 to 95.0) | 3.2% (2.2 to 4.7) | 356.0 | $2.20 |
| **The tree with both readers** | **1,444.0** | **96.8%** (95.3 to 97.8) | 4.3% (3.0 to 6.0) | 356.0 | $4.29 |
| **Opus, the simple question** | **1,436** | 92.7% (90.6 to 94.3) | **1.2%** (0.6 to 2.3) | 358 | $4.04 |

![False alarms against missed AI photos, for the five ways to read the newer photos](docs/figures/photos-newer-generators.svg)

- **The second reader makes the tree better.** Against Sonnet's own tree 31 of the 1,872 photos are right more often and 12 less often (p 0.006). All of that comes from the five known generators.
- **But the tree does not beat asking Opus alone.** 38 photos are right more often and 33 less often (p 0.49). On validation, where the tree was chosen, it had led by 38 to 17.
- **They fail in opposite ways.** The tree misses fewer AI photos, most of all from Z-Image (recall 91% against 82%). It accuses more real ones, 4.3% against 1.2%, for the same money. Who needs few false alarms should ask Opus.
- **Verdict by the rule set before:** no answer, also against Sonnet's simple question (128 better, 31 worse). The false alarms rise by 3.4 points there, and 3 is the limit.
- **Where the false alarms come from:** mostly from the free question, which calls every photo AI where Sonnet is unsure. What if Opus decided those as well, that is wherever Sonnet says "real"? Arithmetic on the same final photos, so a hint and no test: 1,442 of 1,500 right, recall 94.4%, false alarms 2.1%, and 357.5 of the 372 (96.2% and 4.0%), for $4.58 per 1,000. That halves the false alarms and misses more AI photos. As many are right as with the tree (p 0.78), and the lead on Opus alone could be chance (6 photos, p 0.18). So one more tree of this kind is not worth new photos.
- **Why the tree did not find this itself:** the half of the training photos that ranks questions had 43 at that place, 35 of them AI. The best question about Opus set 6 right and 4 wrong there, and a check needs a lead of 3.
- **The other judges gain a lot from Opus,** because it decides for most of what they call real: Haiku goes from 1,290 to 1,404, Luna from 1,124 to 1,257.
- Opus was needed for 52% of the photos. The study cost $7.56, all of it Opus.

**Is it enough to ask Opus where Sonnet is unsure?** The tree calls those photos AI without asking. So the other way round, again from stored answers and at no cost: clearly real for Sonnet stays real, clearly AI stays AI, and Opus decides only in between. The two limits are the ones with the most right answers on the training photos, in the first of Sonnet's three readings, for at most 10, 20, 30, 40 or 50% of photos sent to Opus. From 20% on they are the same, because more questions bring nothing there. [`ask_where_unsure.py`](scripts/ask_where_unsure.py) does this arithmetic for any two readers.

| Final photos, mean of two readings | Right of 1,500 | Recall | False alarms | Right of 372 from unseen generators | Asked Opus | Per 1,000 photos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sonnet alone | 1,359.0 | 82.1% | 0.9% | 344.0 | | $2.19 |
| Sonnet with a tuned cutoff | 1,427.5 | 93.5% | 3.2% | 355.5 | | $2.19 |
| **Opus where Sonnet is unsure, up to 10%** | 1,443.0 | 94.7% | 2.3% | 356.5 | 9% | $2.55 |
| **The same, 20% and more** | **1,444.5** | 94.9% | **2.3%** | 356.5 | 12.5% | **$2.69** |
| The tree with both readers | 1,443.5 | 96.8% | 4.3% | 356.0 | 52% | $4.27 |
| Opus alone | 1,436.0 | 92.7% | 1.2% | 358.0 | all | $4.04 |

- **As many right as the tree, with about half its false alarms and for 63% of its price.** It misses more AI photos.
- **Against Opus alone** 29 photos are right more often and 16 less often (p 0.07), for two thirds of the price. On the unseen generators it is no better than Opus.
- **This is no fresh test.** The limits come from the training photos alone, but we knew the results on these final photos when we thought of it. [The fresh test](#the-second-photo-graph-grown-from-labeled-photos--23-december-2026) is in.

### Labeled photos for Sonnet · 23 December 2026

Labeled pictures were the strongest help for Haiku [on digits](#example-pictures--23-december-2026). On these photos they [gave Haiku nothing](#photos-of-newer-generators-a-trial--23-december-2026), because it does not see enough there. Do they teach Sonnet, which does? It read the 1,500 validation photos of `genai-pairs` with 12 labeled training photos in front. They are six pairs, an AI photo and the real one it was made from. In two draws the AI photos are ones that Sonnet had called real three times out of three. A third draw is random. No writer, no final photo, one reading each. [Written down before its numbers](docs/graph-vs-tree-rule.md#changes-to-this-page).

| In front of the photo | Right of 1,500 | Recall | False alarms | Against nothing: better / worse | With a cutoff learned on the other half of the pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nothing | 1,372 | 83.7% | 0.8% | | 1,443 |
| The graph's rule, "at least 80% sure" | 1,426 | 92.1% | 2.0% | 64 / 10 | 1,443 |
| **Six pairs Sonnet had misread, first draw** | 1,440 | 93.3% | 1.3% | 76 / 8 | 1,455 |
| **The same, second draw** | 1,447 | 94.3% | 1.3% | 82 / 7 | 1,457 |
| Six random pairs | 1,430 | 91.3% | 0.7% | 65 / 7 | 1,458 |
| **The second draw and the graph's rule** | **1,459** | 97.6% | 3.1% | 105 / 18 | 1,459 |

- **Twelve labeled photos find 8 to 11 more of 100 AI photos, and false alarms hardly move.** The second draw beats the graph's rule (32 better, 11 worse, p 0.002) with fewer false alarms. The first does so narrowly (29 / 15, p 0.049).
- **They cost next to nothing.** The 12 photos are read from the cache, $2.19 to $2.28 per 1,000 photos in place of $2.18.
- **They need not be mistakes.** Six random pairs do nearly as well, and just as well once a cutoff is learned. On digits half of the gain came from picking the mistakes.
- **Do they teach more than where to draw the line? Not shown.** With a cutoff on both sides the better draw gets 14 more right (p 0.029). We had asked for 15 and p below 0.025. All four variants separate the two labels better than Sonnet alone (area under the curve 0.993 to 0.995, against 0.988), so a small real gain may be there. One reading each cannot settle it: with a cutoff Sonnet alone gets 1,443, 1,442 and 1,452 in its three readings.
- **It fits what others found in 2026.** On portraits the best models now beat young adults, and [where they draw the line is what differs](https://arxiv.org/abs/2608.30210). Other labeled examples flip about one answer in four there, so the draw matters. About ten labeled examples in the prompt, among them pairs of like images with opposite labels, are also the core of [ArtifactLens](https://arxiv.org/abs/2602.09475), which finds faults in AI images better than models trained for it.
- **These photos chose the draw and the graph's rule,** so this is a hint and no final result. The cost was $13.79.

### The second photo graph, grown from labeled photos · 23 December 2026

`genai-pairs-2`, record `study-20261223T142603-50c22b`. Claude Sonnet 5.6 grew the graph of [`genai-pairs`](#the-study-on-newer-photos--23-december-2026) once more, and this time a rule may show labeled photos. No model wrote rules. [Written down before any of its numbers](docs/graph-vs-tree-rule.md#photos-of-newer-generators-a-graph-that-may-show-photos). At the end Sonnet read 2,500 photos that no model had judged, half of them AI, 250 pairs from each of the five generators.

**With twelve labeled photos in front Sonnet gets more right than with its own simple question, and more than with the first run's tree, which had no place for photos.** It finds 94.2% of the AI photos in place of 83.5%, and its false alarms stay where they were. One reading each:

| Sonnet with | Right of 2,500 | Recall (95% range) | False alarms (95% range) | Per 1,000 photos |
| --- | ---: | ---: | ---: | ---: |
| the simple question | 2,276 (91.0%) | 83.5% (81.4 to 85.5) | 1.4% (0.9 to 2.3) | $2.20 |
| the tree of `genai-pairs` | 2,387 (95.5%) | 94.9% (93.5 to 96.0) | 3.9% (3.0 to 5.1) | $2.20 |
| **the graph, 12 labeled photos** | **2,409** (96.4%) | 94.2% (92.7 to 95.3) | **1.4%** (0.9 to 2.3) | $2.24 |
| *Control:* a cutoff tuned on the training answers | 2,381 (95.2%) | 94.2% (92.8 to 95.4) | 3.8% (2.8 to 5.0) | $2.20 |
| *Control:* the simple question again | 2,266 (90.6%) | 82.5% (80.3 to 84.5) | 1.2% (0.7 to 2.0) | $2.20 |

| | Better / worse | p, corrected | Verdict, by the rule set before |
| --- | ---: | ---: | --- |
| **Graph against the simple question** | 145 / 12 | < 0.001 | **Better** |
| **Graph against the tree** | 59 / 37 | 0.031 | **Better** |
| Tree against the simple question | 142 / 31 | < 0.001 | Better, not proven. 2.5 points more false alarms |
| **Graph against the tuned cutoff** | 62 / 34 | 0.011 | **Better** |
| Tree against the tuned cutoff | 17 / 11 | 0.35 | No answer |

- **What it kept:** six AI photos that Sonnet had called real in all three training readings, each next to the real photo it was made from. Two pairs each are from FLUX.2 and Z-Image, one each from Stable Diffusion 3.5 and Qwen-Image. On validation 78 photos went from wrong to right and 3 the other way, recall 83.7% to 91.7%, false alarms 0.8% to 0.7%.
- **The lead on the tree is in the false alarms:** 2.5 points fewer (1.6 to 3.4). In AI photos found the two are level (0.7 points fewer, with a range from 2.0 fewer to 0.5 more).
- **It learned more than where to draw the line.** That was open [in the test before](#labeled-photos-for-sonnet--23-december-2026). The tuned cutoff finds exactly as many AI photos, 94.2%, and calls 3.8% of the real ones AI. The graph does so with 1.4%. The tree still is a cutoff by another name.
- **What it refused:** 14 other sets of photos and three rules about how sure Sonnet must be. In the first round two more sets of pairs came close, with 16 and 17 mistakes fixed and none broken. On top of the kept photos nothing helped any more. Of the 600 training photos to learn from, only 14 are still wrong in all three readings, before it was 45. Growth ended by itself after three rounds, within three minutes, for $26.37.
- **What this does not show.** The tree had no place for photos, so the photos are the likely reason, not the shape of the graph. A control with random photos was left out for money, and [in the test before](#labeled-photos-for-sonnet--23-december-2026) random pairs did nearly as well. We knew from the validation photos that this kind of draft helps. No answer to the final ones was known. All five generators were in the training photos. Of the two that were not, no unused photo is left.

| Right of 500, by generator (AI photos found of 250, false alarms of 250) | FLUX.1 | FLUX.2 | Qwen-Image | Stable Diffusion 3.5 | Z-Image |
| --- | ---: | ---: | ---: | ---: | ---: |
| The simple question | 494 (248, 4) | 458 (212, 4) | 452 (202, 0) | 456 (211, 5) | 416 (171, 5) |
| The tree | 484 (248, 14) | 469 (231, 12) | 485 (240, 5) | **486** (244, 8) | 463 (223, 10) |
| **The graph** | **495** (250, 5) | **478** (233, 5) | **487** (239, 2) | 484 (236, 2) | **465** (219, 4) |

**Then Claude Opus 5.6 read the same 2,500 photos once.** So there is a fresh test for the best model alone, for [the tree with two readers](#two-readers-in-one-tree--23-december-2026), and for asking Opus only where Sonnet is unsure. All limits come from training photos and were fixed before a final photo was read with them: 0.145 and 0.39 with the simple question, 0.265 and 0.465 with the graph.

| Policy | Right of 2,500 | Recall (95% range) | False alarms (95% range) | Asked Opus | Per 1,000 photos |
| --- | ---: | ---: | ---: | ---: | ---: |
| **The graph, and Opus where Sonnet is unsure** | **2,442** (97.7%) | 97.3% (96.2 to 98.0) | 1.9% (1.3 to 2.8) | 5.2% | **$2.45** |
| The tree with two readers | 2,410 (96.4%) | 97.4% (96.4 to 98.2) | 4.6% (3.6 to 6.0) | 50.6% | $4.24 |
| The graph, Sonnet alone | 2,409 (96.4%) | 94.2% (92.7 to 95.3) | 1.4% (0.9 to 2.3) | | $2.24 |
| The simple question, and Opus where Sonnet is unsure | 2,406 (96.2%) | 95.5% (94.2 to 96.5) | 3.0% (2.2 to 4.1) | 10.8% | $2.63 |
| Opus alone | 2,400 (96.0%) | 93.3% (91.8 to 94.5) | 1.3% (0.8 to 2.1) | all | $4.04 |

- **The graph with Opus behind it gets most right here.** It is better than Opus alone (62 better, 20 worse, p < 0.001) and better than the tree with two readers (48 / 16, p < 0.001), and it costs less than both. On the 130 photos in between, Opus is right 105 times and the graph 72 times.
- **With the simple question it is a saving and no gain,** as in the earlier test: as many right as Opus alone (46 / 37, p 0.98) for two thirds of the price.
- **Sonnet with twelve labeled photos is on a level with Opus** (67 / 58, p 0.60), for a little over half of its price.
- **58 photos are still wrong,** and Opus alone gets 38 of them wrong too.
- The study cost $55.14: growth $26.37, Sonnet's final reading $18.67 and Opus $10.10. The price per 1,000 is for a single reading that keeps no photo in the cache.

### What reading the newer photos costs

Real time, one reading that keeps no photo:

| Newer photos | Right | Recall / false alarms | Per 1,000 |
| --- | ---: | ---: | ---: |
| Haiku, simple question | 86.0%, 1,500 others | 78.0% / 6.0% | $0.14 |
| Sonnet, simple question | 91.0% | 83.5% / 1.4% | $2.20 |
| Sonnet with the graph | 96.4% | 94.2% / 1.4% | $2.24 |
| The same, and Opus for the 5% where it is unsure | 97.7% | 97.3% / 1.9% | $2.45 |
| Opus, simple question | 96.0% | 93.3% / 1.3% | $4.04 |

**Haiku first does not make it cheaper.** Haiku keeps what it is sure of and Sonnet, then Opus, read the rest. To stay within about a point it has to pass on two thirds of the photos: 95.3% right in place of 96.4%, 4.1% false alarms in place of 2.3%, for a quarter less. Limits were learned on one half of 1,500 final photos and tried on the other, 100 times.

## What 22 December cost, tests included

The site's counter reads the records in `data/`. The tests that prepared the second round ran outside it, so they are listed here. The day is a Pacific day and had cost $71.72 when the second round was ready to start.

| | On the site's counter | Tests before the second round | Question format check | Sum |
| --- | ---: | ---: | ---: | ---: |
| Anthropic | $6.45 | $16.22 | | $22.67 |
| OpenAI | $27.07 | $11.07 | $0.43 | $38.57 |
| Google | $8.91 | $1.57 | | $10.48 |
| Sum | $42.43 | $28.86 | $0.43 | $71.72 |

| Test, on training images unless named | Models that read or wrote | Cost |
| --- | --- | ---: |
| Small digits got the answer of the picture before | Haiku $0.69, Luna $0.25 | $0.94 |
| Can stronger models read the photos Luna keeps getting wrong? | Astra $1.97, Luna $0.12, Haiku $0.05 | $2.14 |
| Picture size for digits, for judges and Decisions models | Google $1.57, Luna $0.50, Haiku $0.28 | $2.36 |
| Haiku as the photo judge, and which of its mistakes can be read | Astra $1.34, Haiku $0.82, Luna $0.03 | $2.19 |
| Uploaded photos: speed, and the order of photos and rules | Haiku $1.51 | $1.51 |
| Two tree questions in mixed requests, on the first round's 1,000 validation digits | Haiku $0.13 | $0.13 |
| 48 rules, one by one and the best together | Haiku $10.67 as judge, Astra $6.86 as writer | $17.53 |
| Reason before the label, and second readings of the best rules | Haiku $2.07 | $2.07 |

**After that count,** between 04:32 and 05:41 UTC, more tests on training images ran outside the site's counter. They cost $10.01: Google $7.09, Anthropic $2.68, OpenAI $0.23.

| Test | Models | Cost |
| --- | --- | ---: |
| Photos before or after the question, 500 portraits | Haiku $0.85 | $0.85 |
| Gemini 3.5 Flash-Lite at six digit sizes, 1,920 digits each | Gemini 3.5 Flash-Lite $5.49 | $5.49 |
| The digit tree's three questions at three sizes, both Decisions models | Gemini Decision 2 $0.43, Luna $0.08 | $0.51 |
| Every model at 280 pixels, the same 1,920 digits | Gemini 3.5 Flash-Lite $0.92, Haiku $0.31, Gemini Decision 2 $0.25, Luna $0.09 as judge and $0.06 through the Decisions API | $1.63 |
| Unread photos, asked again | Haiku $0.06 | $0.06 |
| Label alone against full answers | Haiku $1.46 | $1.46 |

Later tests, also outside the site's counter: a tree question asked four ways $1.03, the whole digit tree and the second look $1.85, the photo tree's questions $1.27, the second look on photos $0.78, yes or no alone $0.53 on digits and $3.79 on photos, and the tree below the graph $0.52, all Haiku.

## What the whole push cost · 22 and 23 December 2026

Every paid call from 17:00 UTC on 22 December to 14:37 UTC on 23 December, inside and outside the studies. The owner paused all experiments at 14:41 and ended them later that day. Counted once from the token numbers in every raw answer, at list prices. The tests in the section above are part of the row of side tests. [What of it was needed](#what-the-push-could-have-cost--23-december-2026) comes after the tables. After that count came [two readings of 271 digits](#the-second-round--23-december-2026) for $0.15 and [the Decisions APIs on the digit tree](#the-decisions-apis-on-the-grown-tree) for $3.03.

**The two studies are $625.60 of the $966.09.** An image answer is one image answered once. The same image counts again in every reading, and in a tree once for every question.

| | Image answers | Labels | Drafter | Sum |
| --- | ---: | ---: | ---: | ---: |
| Digits: simple question before growth | 591,800 | $34.78 | | $34.78 |
| Digits: growing graphs | 1,574,428 | $81.43 | $17.58 | $99.01 |
| Digits: growing trees | 1,657,578 | $110.64 | $31.42 | $142.06 |
| Digits: final tests | 457,220 | $48.15 | | $48.15 |
| Digits: tries that broke off (graphs $17.04, trees $12.08, final tests $22.21) | 611,658 | $47.21 | $4.12 | $51.33 |
| AI photos: simple question before growth | 129,380 | $11.32 | | $11.32 |
| AI photos: growing graphs | 468,947 | $33.81 | $62.59 | $96.40 |
| AI photos: growing trees | 1,491,433 | $74.00 | $55.27 | $129.27 |
| AI photos: final tests | 123,928 | $13.28 | | $13.28 |
| **The two studies** | **7,106,372** | **$454.62** | **$170.98** | **$625.60** |
| Baseline of 22 December, five models | 19,076 | $3.29 | | $3.29 |
| Test with a hidden rule, stopped | 15,860 | $1.35 | $2.57 | $3.92 |
| [Newer photos](#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026): four runs with Sonnet and Opus as labelers | 76,516 | $147.53 | $5.49 | $153.01 |
| Tests beside the runs | not counted | | | $180.27 |
| **All** | | | | **$966.09** |

- **Growing cost more than labeling.** In the two studies trees cost $271.33 and graphs $195.41 to grow. About half of that went into trying drafts out on training images and a third to the drafter. First answers with the simple question cost $46.10 and final tests $61.43.
- **One finished run,** with graph, tree and final test, cost $73 for photos and $101 to $115 for digits.
- **An earlier version of this page** split the studies into $289 for growing trees, $247 for growing graphs, $131 for first answers and $117 for final readings. It counted the runs with Sonnet and Opus, and put tries that broke off under first answers. The total is the same.

**By study and model:**

| Study, or tests | Haiku 5.5 | Sonnet 5.6 | Opus 5.6 | Gemini 3.5 Flash-Lite | GPT-6 Luna | Decisions models | Writer, GPT-6.3 Astra | Other | Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: five models, simple question (`baseline`) | $0.47 |  |  | $1.98 | $0.46 | $0.38 |  |  | $3.29 |
| Hidden-rule test, dropped (`hidden-rule`) | $0.03 |  |  | $0.24 | $1.02 | $0.06 | $2.57 |  | $3.92 |
| Photos, round one, Luna learns, stopped (`genai-growth`) |  |  |  |  | $13.19 |  | $4.44 |  | $17.62 |
| Digits, round one, first try (`mnist-growth`) | $1.01 |  |  |  |  | $0.15 | $0.31 |  | $1.48 |
| Digits, round one (`mnist-growth`) | $4.93 |  |  | $0.73 | $0.08 | $0.15 | $3.47 |  | $9.37 |
| Digits, round two, stopped (`mnist-growth-2`) | $12.44 |  |  |  |  |  | $3.40 |  | $15.84 |
| Photos, round two, stopped (`genai-growth-2`) | $33.91 |  |  |  |  |  | $17.19 |  | $51.10 |
| Digits, round three (`mnist-growth-3`) | $90.63 |  |  | $15.61 | $1.68 | $0.70 | $16.97 |  | $125.59 |
| Photos, round three (`genai-growth-3`) | $30.47 |  |  | $1.32 | $0.38 | $0.39 | $40.04 |  | $72.61 |
| Digits, second tree, first try, stopped (`mnist-tree-4`) | $8.65 |  |  |  |  |  | $1.89 |  | $10.54 |
| Photos, second tree (`genai-tree-4`) | $23.71 |  |  | $1.50 | $0.46 | $0.73 | $22.88 |  | $49.28 |
| Digits, second tree (`mnist-tree-5`) | $18.51 |  |  | $13.30 | $2.23 | $0.52 | $6.07 |  | $40.62 |
| Digits, tree below the graph (`mnist-graph-tree`) | $15.92 |  |  | $5.21 | $0.83 | $0.48 | $6.07 |  | $28.51 |
| Photos, round four (`genai-round-4`) | $24.46 |  |  |  | $1.31 | $0.58 | $33.30 |  | $59.65 |
| Digits, round four (`mnist-round-4`) | $104.54 |  |  |  | $2.68 | $0.48 | $11.95 |  | $119.65 |
| Digits, tree below the new graph (`mnist-graph-tree-4`) | $20.73 |  |  |  |  |  | $2.99 |  | $23.72 |
| *Beside the studies:* newer photos, Sonnet learns (`genai-pairs`) | $0.69 | $65.94 |  |  | $0.91 |  | $5.49 |  | $73.03 |
| *Beside the studies:* newer photos, Opus answers (`genai-second-reader`) |  |  | $17.29 |  |  |  |  |  | $17.29 |
| *Beside the studies:* newer photos, tree with two readers (`genai-readers`) |  |  | $7.56 |  |  |  |  |  | $7.56 |
| *Beside the studies:* newer photos, second graph (`genai-pairs-2`) |  | $45.04 | $10.10 |  |  |  |  |  | $55.14 |
| In no study: mostly other models on doubtful digits | $0.25 |  |  | $0.10 | $0.44 |  |  | $24.43 | $25.22 |
| Side tests, before and between the studies | $74.13 | $38.59 | $5.84 | $7.35 | $2.81 | $1.80 | $13.09 | $6.14 | $149.75 |
| Second look at digits, GPT-6.2 Sol, paused |  |  |  |  |  |  |  | $5.30 | $5.30 |
| **All** | **$465.48** | **$149.57** | **$40.79** | **$47.34** | **$28.48** | **$6.42** | **$192.12** | **$35.87** | **$966.09** |

- **By agent:** judges with the simple question or a graph $514.29, readers of single tree questions $259.67, writers $192.13.
- **By provider:** Anthropic $664.51, never cut off. OpenAI $244.09, out of credit between 13:21 and 13:37 UTC. Google $57.49, refusing since its monthly spend cap was reached between 08:27 and 09:13 UTC.
- **Left undone:** Gemini's part of five studies, the rest of the second look at digits, and the six nearest digits as a rule of the graph. The owner has ended the experiments.
- **About $139 brought no result of its own:** the first two rounds and the stopped tries ($109.87), growth that was thrown away when the third round was started again ($24.69) and once in the fourth ($4.43).
- **An earlier count said $873.** It had counted side tests for $65.72 twice and left out others for $36.94. So tests outside `data/` need one list that every new test is added to at once.

## What the push could have cost · 23 December 2026

The owner asked where we could have saved. The answer comes from stored records alone. The script `cost_review.py` of [pull request 48](https://github.com/attdobi/RUSH/pull/48) counts them, and no model was called. The experiments have ended, so nothing here is a plan.

| What would have cost less | Spent | Needed | Why |
| --- | ---: | ---: | --- |
| A look before growing on the older photos | $250 | about $1 | Haiku gets 96% to 98% of them right without any rule. Three readings of 2,500 photos show that before anything grows |
| Only the three cheap labelers | $190 | $0 | [Sonnet and Opus](#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026) cost 16 and 29 times as much per photo as Haiku. What they showed stands beside the two studies |
| No stopped rounds, no second starts and no broken-off final readings | $161 | $0 | The loop works now, and every study is rehearsed first |

The first and the last row overlap by $69, the two stopped rounds on photos.

**1. Look before growing.** Two things to check on about 2,500 images, for $1 with Haiku: how many mistakes are left, and whether a cutoff on the reader's own confidence gains anything. If neither leaves room, nothing should grow.

**2. The drafter's bill is what it reads.** It cost $192 in all, and 90% of that is input: 14,400 tokens in and 310 out for one draft. Asking for four rules in one call would cut the price of a rule to a third. That is not tested. How many drafts were kept:

| Drafts | Tried | Kept | |
| --- | ---: | ---: | --- |
| Graph, rules in words | 384 | 6 | Four on digits. The two on photos brought nothing on final photos |
| Graph, labeled pictures | 87 | 3 | Two on digits, one in a run with Sonnet |
| Tree, questions | 1,527 | 28 changes | 26 on digits |

The first round is not in this table. Its drafts were recorded in another form, and one digit rule was kept.

**3. Half price for calls that can wait.** [Anthropic](https://platform.claude.com/docs/en/build-with-claude/batch-processing), [OpenAI](https://developers.openai.com/api/docs/guides/batch) and [Google](https://ai.google.dev/gemini-api/docs/batch-api) take half the price for requests they may answer within 24 hours, most within one. First answers cost $46 and final readings $61 in the two studies. Code for Claude's first answers and final readings is in [pull request 48](https://github.com/attdobi/RUSH/pull/48). No paid run has used it, and Luna and Gemini still need the same. It does not suit growth in a hurry, which needs one answer before the next question. And a request with labeled pictures in front saves only if at least four of five find the pictures in the cache. Anthropic names 30 to 98%.

**4. The start of every request can be kept.** Haiku's simple question on a digit sends 748 new tokens, and about 610 of them are the same each time. Claude keeps a shared start [from 512 tokens on](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), at a tenth of the price. We had not marked it, because older models needed 4,096. [Pull request 48](https://github.com/attdobi/RUSH/pull/48) marks it. The simple question should then cost $0.053 per 1,000 digits in place of $0.108, one digit per request, and a photo $0.09 in place of $0.14. This comes from token counts. No bill has shown it yet.

**5. Stop when it is clear.** The stored answers of the digits' fourth round, read again in 1,000 random orders. Every 250 images we look, and stop when p is below 0.001:

| Comparison, Haiku alone | Images we read | Clear after, on average | In nine of ten orders |
| --- | ---: | ---: | ---: |
| Graph against the simple question | 5,000 | 478 | 750 |
| Tree against the simple question | 5,000 | 837 | 1,250 |
| Graph against the tree | 5,000 | 1,348 | 2,000 |

- **Whether a policy beats the simple question is clear early.** These rows use five readings together, so one reading would need somewhat more.
- **False alarms need more than that.** To know them within one point takes about 500 real photos.
- **Hopeless drafts:** checks of drafts that failed on training images cost $31. Stopping one that is not ahead at half way saves $13 and would have stopped about 3 of the 25 that passed.

**6. Keep a photo in the cache only if it is read three times.** Keeping it for an hour doubles its price once.

**What would not save anything**

- **Leaving judges out.** Every labeler has to label every image, or their majority and their disagreement are not known. With the simple question all three together cost $0.57 per 1,000 digits and $0.67 per 1,000 photos, most of it Gemini.
- **Turning thinking off.** Haiku thinks on 0.8% of the digits and 4% of the newer photos. That is 1.5 of 67 tokens per digit.

**What reading 1,000 digits costs with Haiku, by how good it is.** Real time, one reading:

| | Right | Per 1,000 |
| --- | ---: | ---: |
| Simple question, ten per request | 93.6% | $0.040 |
| The graph of the fourth round, 27 labeled digits | 97.3% | $0.096 |
| That graph and the six nearest digits | 98.2%, training digits | $0.166 |

A small network trained on MNIST itself reads digits better than any of these, 99.5 to 99.7% right, and costs nothing to run (thread "Reach leading MNIST accuracy", on its own branch).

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

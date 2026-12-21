# The story so far: what does a written policy add over the model's own judgment?

*Started 21 December 2026. One document that ties the tree versus graph tests into one line of argument: each test below says what question it answered, what it ruled out, and why the next test followed. Numbers come from stored run records; the table behind every figure is [`docs/data/tree-vs-graph.comparison.json`](data/tree-vs-graph.comparison.json).*

## The question

RUSH asks whether an AI labeler can learn a small, readable policy from a few examples, the way a person does, and label with it reliably and cheaply. The project's bet is the stove example in [DESIGN-priors-and-fundamental-rules.md](DESIGN-priors-and-fundamental-rules.md): a person who touches a stove learns "fire causes heat, and heat damages skin", not "the blue ring hurts". Strong priors, written as fundamental rules, should beat rules grown from labeled examples, because they don't overfit.

The two ways of writing a policy we compare:

- **Knowledge graph:** a hand-written policy (v0.1) of rules, which a learning loop edits. A chat judge (Gemini 3.1 Flash-Lite or Luna low) reads the whole policy with each image.
- **Decision tree:** yes/no questions grown from labeled images by a drafter (Astra), one split at a time, walked per image by a judge or a Decisions API.

Every edit to either one has to pass the same gate on validation images: recall or false positive rate must improve and the other may get worse by at most 0.03. Nothing is chosen on the 200 benchmark images; they are read once per frozen policy.

## Chapter 1. Graph against tree (19 and 20 December)

*Question:* does the graph beat a tree on the same images?

*Result:* yes, clearly. On GenAI (is this image AI-generated?) the hand-written graph read by Gemini got 173 to 174 of 200 right, the tree compiled from the same v0.1 text 157 to 158, and the best tree grown from labels 151. On MNIST the graph read by Luna got 194, the best tree (an Astra merge of five grown trees) 153.

*What it left open:* whether the graph wins because of what it says (priors) or how it is read (one call with the whole text, against one question at a time). That is hypothesis H3 in the priors document.

## Chapter 2. Can either one learn? (20 December)

*Question:* do the learning loops improve the policy?

*Result:* barely. Six graph learning runs tried 26 cycles and kept 1 edit, which did not move the benchmark. Two GenAI tree runs kept 2 splits in 10 cycles. The MNIST forest grew five trees of 1 to 4 splits each (12 splits in 39 cycles, $9.85, 3.5 hours).

*Why:* the gate is right to refuse. With 100 to 200 validation images, one edit changes a handful of labels, and two identical readings of the same 200 GenAI images by Luna differ on 23 labels (Gemini on 0). The gate cannot tell a small real gain from that noise. The drafter is the second limit: on GenAI fewer than 1 in 10 drafted questions survive the screen on training images.

*What it ruled out:* that more cycles on the same small sets will help. The fix is more validation images, a steadier reader, or both.

![Cost and time of each learning run](figures/tree-vs-graph-growing.png)

## Chapter 3. Cost and speed of labeling (21 December, early)

*Question:* once built, is a tree cheaper to use? A tree asks only the questions on an image's path, and Decisions APIs answer yes/no questions for input tokens only.

*Result:* not cheaper than the graph. Walked by a Decisions API, a tree costs $0.14 to $0.16 per 1,000 images; Luna reading the whole MNIST graph, 10 images a call, costs $0.14. Walked by chat judges a tree is the most expensive and slowest option ($1.0 to $1.7 per 1,000, 5 to 12 minutes for 200 images), because each image takes several calls. Details: [speed-tree-vs-graph.md](speed-tree-vs-graph.md).

Google's Decisions API (Gemini Decision 2, added 21 December) walks the trees much better than OpenAI's: 120 against 34 of 200 on the MNIST merged tree.

*Why OpenAI's Decisions API walks the MNIST trees so badly* (checked from stored answers, no new calls; an independent check reproduced the numbers). The call is built as in OpenAI's guide, the image is sent and billed (the bill moves by one token per 32-pixel patch; a 28-pixel digit is about one token at OpenAI and about 1,100 at Google), and all 1,500 calls returned without error. The same call names the digit right on 80 of 100 validation images when asked the direct question, but walks the merged tree right on only 15 of the same 100. The failure is the trees' compound shape questions: over those questions OpenAI's answers are right on 326 of 500 question-image pairs, below always answering "no" (340), against Google's 437. Three shape questions get "yes" on 75 to 94% of all digits (Google: 5 to 9%), 13 to 16% of its answers sit between 0.4 and 0.6 (Google 1%), and two near-duplicate wordings agree on only 30 of 100 images. Per-question cuts picked on validation do not rescue MNIST (34, 48 and 12 of 200 rise to at most about 62, 68 and 42), but they do rescue GenAI for both APIs (post hoc: OpenAI 105 to 163, Google 114 to 171). On GenAI, OpenAI's Decisions answers match Luna's chat answers on 96 to 100% of images, so its weak plain-rule walk is Luna's caution, not a broken call. Untested differences, each a small paid check: the Decisions call sends no image detail setting where the chat path sends "high"; its input text has no hint that the image is a handwritten digit; and the digit is not enlarged. Lesson for tree growth: a reader that is good at the direct question can still be poor at the tree's narrow questions, so pick the reader by its answers to those questions (Gemini Decision 2 for chapter 5).

The validation-picked cut of the GenAI seed tree walk was picked on a 20-point grid of cuts; picked over every possible cut, Google's walk would reach 156 (derived, not in a run record).

## Chapter 4. The control we should have run first: one plain question (21 December)

*Question:* how good is the model with no policy at all? Asked once per image, "Is this image AI-generated rather than a real photograph?" or "Which handwritten digit, 0 to 9?", with the API's confidence. Method and records: [zero-shot-baseline.md](zero-shot-baseline.md).

*Result:* asked through a Decisions API, the plain question beats every tree and ties the graph (paired tests below).

| Right of 200 benchmark images | GenAI | MNIST |
|---|---|---|
| One question, Google Decisions | 172 | 185 |
| One question, OpenAI Decisions | 174 (186 at the cut picked on validation) | 169 |
| One question, Gemini chat judge | 162 | 187 |
| One question, Luna chat judge | 167 | 194 |
| Graph v0.1, read by Gemini | 174 (three readings: 174, 173, 173) | 185 (three times) |
| Graph v0.1, read by Luna | 144 (150, 144, 137; a fourth reading in a routing run, 131) | 194 (194, 194, 192) |
| Best tree, chat judge | 157 | 153 |
| Best tree, Decisions API (at the validation cut) | 152 | 120 |

Asked through a Decisions API, the plain question also costs least: $0.02 to $0.13 per 1,000 images and 3 to 7 seconds for 200 images.

![Quality, cost and time per method](figures/tree-vs-graph-labeling.png)

*The fair test of the graph:* the same chat judges, in the same call shapes as the graph readings, with the policy text replaced by the one question (21 December, 04:27 to 04:30 UTC, $0.40; runs `20261221T042653-41a64db9` and `20261221T042849-2a14a703`). Same reader, with and without the graph:

- **GenAI, Gemini:** the graph adds about 11 right answers (173 to 174 against 162), mostly by cutting false positives (FPR 0.09 against 0.25). Paired: 20 images gained, 8 or 9 lost, p 0.036 to 0.061 over the three graph readings. Likely real, not settled.
- **GenAI, Luna:** the graph costs 17 to 36 right answers (131 to 150 against 167). Reading the policy, Luna calls far fewer images AI (recall 0.45 against 0.70). Paired: 27 to 32 lost, 2 to 10 gained, p 0.008 down to under 0.0001. Settled.
- **MNIST, both:** no detectable difference (Gemini 185 against 187, Luna 192 to 194 against 194). Paired: 2 to 4 images flip each way, p 0.69 to 1.0.

One caveat: with the policy removed, the judge prompt still carries the rest of the labeler instructions (about 4,600 characters on GenAI, 3,800 on MNIST, including MNIST stroke hints), so this isolates the policy text, not the whole prompt.

*What it changes:* the bar for any policy is the model's own judgment, not the other policy. On these two areas the model already knows the label's meaning: what a digit is, and roughly what an AI image looks like. A written policy can only add what the model does not already know, and it can also take away: the same v0.1 text probably helps Gemini and clearly hurts Luna on GenAI. The best GenAI number so far needs no policy at all (OpenAI's Decisions API, 186 at the cut picked on validation), though its lead over Gemini reading the graph (173 to 174) is borderline: 23 or 24 images gained against 11 lost, p 0.041 to 0.058.

*How it fits the bet:* the plain question is the model's built-in prior. The graph is a written prior, the tree is rules learned from labels. Chapter 4 says that, on these areas, the built-in prior is already strong, and a tree grown from labels throws much of it away (one narrow question per step, hard yes/no at each step).

## Chapter 5. Grow from the prior, not from nothing (21 December, evening)

*Question:* can learned rules add to the model's own judgment, if they start from it? This is the tree version of the stove: keep the fundamental rule, learn the exceptions.

*Setup:* MNIST, Google's Decisions API as the only reader, a start tree that asks the plain question as nine yes/no steps ("Does the image show the handwritten digit 0?", then 1, and so on; a digit that gets no at every step is a 9). The drafter may not add more "is it a 4?" questions; it must add visual rules under the leaves where the start tree errs. 500 training and 1,000 validation images (100 per digit), so the gate can see a gain of about 1 percentage point; the same 200 benchmark images as every row above. 15 cycles of up to 2 splits, drafter `gpt-6.3-astra` medium, cap $14. Run `texp-20261221T043529-a24860` (started 04:35 UTC; a first start, `texp-20261221T043133-5fd584`, was stopped after 3 minutes and $0.47 because it used the runner's default drafter). Inputs: `data/seed-trees/MNIST_Digits.direct-question.tree.json`, `data/split-plans/MNIST_Digits.seed42.fit500.gate1000.val200.json`.

*Result* (04:35 to 04:45 UTC, 9.5 minutes, $3.07, 9,910 calls, 0 errors): **no split was accepted in 15 cycles, so the final tree is the start tree.** Reading the 1,000 validation images it is right on 91.5% (macro-F1 0.915); on the 200 benchmark images it gets 177, eight fewer than the same API asked "which digit?" once (185). Splitting the direct question into nine yes/no steps seems to cost accuracy (11 images lost, 3 gained, p 0.057: suggestive, not settled).

Size was not the limit this time: all 500 training images were used, every gate read 1,000 images, and $9.80 of the $14 was left. What stopped growth:

- The start tree is right so often that a leaf holds only 2 to 12 wrong training images among 12 to 59. Of 189 candidate readings, 61 would not change any label and 57 would leave a side with fewer than 3 images; 26 more failed the chance test, 24 gained too little and 12 had too few yes answers.
- 9 candidates passed the training checks and went to the gate in 7 decisions. In 6 of the 7, the new shape question moved about as many validation images the wrong way as the right way (for example +13 / -12 at the leaf for 2, +0 / -4 at the leaf for 4). The one that looked real, at the leaf for 1 ("Does the digit consist of a single unbranched stroke that runs from top to bottom without reversing its vertical direction?"), fixed 5 images and broke 1, a sign-test p of 0.109 against the 0.10 bar.

*What it means:* the answer to "a larger run or a better drafter?" is neither, on this reader. Starting from the model's own judgment, there is little left that a narrow visual rule can fix, and the rules the drafter writes are read less reliably than the direct question they are meant to correct. A tree only grows deep when it starts without the answer (the forest of chapter 2), and then it is deep but well below the one question (153 against 185). For the bet, this is the stove story seen from the other side: on MNIST the model's built-in prior already is the fundamental rule, and rules learned from a handful of examples are the "blue ring" that does not generalize. It also shows what the Decisions API does for speed: 15 cycles on 1,000 validation images in under 10 minutes, against about 32 minutes per tree for the chat-judge forest.

One open choice: the gate's flip check (good flips must outnumber bad ones at p 0.10) refused the +5 / -1 candidate by a hair. A looser level such as 0.2 would have let it in; that trades safety for growth and is the project owner's call.

## Paired tests: which claims hold

Each comparison counts the benchmark images one row gets right and the other wrong (exact two-sided sign test; computed on the Mac mini from stored answers, 21 December).

| Claim | Images gained / lost | p | Reading |
|---|---|---|---|
| Graph helps Gemini on GenAI (173 to 174 against 162) | 20 / 8 or 9 | 0.036 to 0.061 | likely, not settled |
| Graph hurts Luna on GenAI (137 to 150 against 167) | 2 to 10 / 27 to 32 | 0.008 to under 0.0001 | settled |
| Graph against the plain chat question on MNIST | 2 to 4 each way | 0.69 to 1.0 | no difference |
| Plain question (Decisions API) against Gemini's graph reading, GenAI | 15 / 16 and 19 / 18 | about 1 | tie, but they are wrong on different images (differ on 31 to 37) |
| Plain question (Decisions API) against the best chat-judge tree, GenAI (157) | +15 and +17 net | 0.014, 0.006 | the question wins |
| Plain chat question against that tree (162, 167 against 157) | | 0.58, 0.19 | no difference |
| Graph against that tree, same reader (Gemini) | 24 or 25 / 8 | 0.005 to 0.007 | the graph wins |
| OpenAI Decisions at the validation cut (186) against Gemini's graph | 23 or 24 / 11 | 0.041 to 0.058 | suggestive |
| The same cut against that API's plain rule (186 against 174) | 25 / 13 | 0.073 | suggestive |
| Growing the GenAI tree (seed to grown), Gemini 157 to 151 | 27 / 33 | 0.52 | no change |
| Growing the GenAI tree, Luna 108 to 119 | | 0.17 | no change |
| Nine yes/no steps against one digit question, Gemini Decision 2 (177 against 185) | 3 / 11 | 0.057 | suggestive |
| MNIST plain question: Luna chat (194) against Google Decisions (185) | 11 / 2 | 0.02 | Luna better |
| MNIST plain question: Google Decisions (185) against OpenAI Decisions (169) | 26 / 10 | 0.011 | Google better |

Repeat readings of the same graph by the same judge: Gemini differs on 0 or 1 image on GenAI and 0 on MNIST; Luna on 17 to 25 images on GenAI (reading 1 against reading 3: 19 against 6, p 0.015, so the runs' settings moved Luna, not only chance) and 2 to 4 on MNIST.

## Models

Checked on 21 December 2026 against each provider's own page.

| Role in the tables | Model id | Provider page | Newest of its kind? |
|---|---|---|---|
| Google Decisions API reader | `gemini-decision-2` (Gemini Decision 2, released 15 December 2026) | [launch post](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/), [API docs](https://aistudio.google.com/docs/decisions-api); no model card published | Yes; replaces Gemini Decision 1 |
| OpenAI Decisions API reader | `gpt-6-luna` through `POST /v1/decisions` | [Decisions guide](https://developers.openai.com/api/docs/guides/decisions), [model page](https://developers.openai.com/api/docs/models/gpt-6-luna) | Yes; the only model the API accepts, one snapshot |
| Chat judge | `gemini-3.1-flash-lite` (Gemini 3.1 Flash-Lite) | [model card](https://deepmind.google/models/model-cards/gemini-3-1-flash-lite/) (published 3 March 2026) | No: [Gemini 3.5 Flash-Lite](https://deepmind.google/models/model-cards/gemini-3-5-flash-lite/) is newer; the project uses 3.1 by the owner's choice (20 December 2026) |
| Chat judge | `gpt-6-luna`, reasoning effort low | [model page](https://developers.openai.com/api/docs/models/gpt-6-luna) | Yes; marked "Latest" |
| Drafter (writes tree questions and graph edits) | `gpt-6.3-astra`, reasoning effort medium | [model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | Yes; marked "Latest" |

Image sizes differ by provider: a 28-pixel MNIST digit reaches OpenAI as about one image token and Google as about 1,100 (chapter 3).

## Methodology

- **Same images.** Every row of an area is scored on the same 200 benchmark images (GenAI: 100 AI-generated, 100 real; MNIST: 20 per digit), from frozen split plans in `data/split-plans/`. Training and validation images come from the development pool and never overlap the benchmark.
- **Right of 200.** An unanswered image counts as wrong. "Plain rule" is the method's own answer (yes at P 0.5 or more at each tree step). "At the cut" uses a probability threshold picked on the validation images by best accuracy and then applied unchanged to the benchmark; it is post hoc on stored probabilities, with no extra call.
- **Cost** is list price times the token usage the APIs returned, per 1,000 images. OpenAI cache writes are priced at 1.25 times input (assumed). Gemini's graph cost relies on cache reads (about two thirds of its input).
- **Wall time** is first request to last response for the 200 benchmark images, as run. Runs had 4 or 16 calls in flight (shown in the figure), so compare times within the same setting.
- **Noise.** At about 170 of 200 right, the 95% range of one reading is roughly plus or minus 10 images (binomial). Rows of one area share the same images, so the claims above use paired tests: an exact two-sided sign test on the images where two rows differ, from stored per-image answers (57 comparisons, no calls). With 57 tests, one or two p values under 0.05 are expected by chance, so values from 0.04 to 0.07 are called suggestive.
- **Readers differ between rows.** Compare rows with the same reader to see what a method adds.
- **Best tree** rows show the best tree for each reader picked on the benchmark itself, which flatters the trees.
- **Estimates.** A single MNIST tree's own cost and time were never run alone (the forest read all its questions together); those are marked as estimates.
- The spare `test200` plans were not read.

## What we would test next, and why

1. **Why v0.1 hurts Luna on GenAI:** read Luna's answers where the graph flips a right plain answer to wrong (stored records, no calls). That tells which rules mislead a reader.
2. **GenAI from the plain question:** chapter 5 found nothing to add on MNIST, where the model already knows the label. GenAI leaves more to fix (13% of images wrong, and the graph's text did help Gemini there), so the same run on GenAI is the fairer test of learned rules on top of the prior. It needs a bigger validation set: the 19,000 unused source images, which wait on the project owner's OK.
3. **An area where the label is a local policy, not common knowledge** (for example adult or racy content under one platform's rules). There the model's own judgment should fall short of the policy, and a written policy should matter. That is the case RUSH exists for.
4. **H3 directly:** the 2x2 of priors and format (experiment E1 in the priors document) on the same images.

## Change log

- 2026-12-21: first version (chapters 1 to 5, figures, methodology). Plots: `scripts/plot_tree_vs_graph.py`.
- 2026-12-21: chat judges with no policy added to chapter 4 and the figure; Models section with each provider's page.
- 2026-12-21: chapter 5 result (no split in 15 cycles; 177 of 200), its row in both figures; chapter 3 diagnosis of OpenAI's Decisions walks; noise range.
- 2026-12-21: paired tests section; claims in chapters 4 and 5 qualified by them; Luna's fourth graph reading (131).

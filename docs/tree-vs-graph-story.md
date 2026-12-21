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

Google's Decisions API (Gemini Decision 2, added 21 December) walks the trees much better than OpenAI's: 120 against 34 of 200 on the MNIST merged tree. A 28-pixel digit reaches OpenAI as about one image token and Google as about 1,100.

## Chapter 4. The control we should have run first: one plain question (21 December)

*Question:* how good is the model with no policy at all? Asked once per image, "Is this image AI-generated rather than a real photograph?" or "Which handwritten digit, 0 to 9?", with the API's confidence. Method and records: [zero-shot-baseline.md](zero-shot-baseline.md).

*Result:* the plain question beats every tree and ties the graph.

| Right of 200 benchmark images | GenAI | MNIST |
|---|---|---|
| One question, Google Decisions | 172 | 185 |
| One question, OpenAI Decisions | 174 (186 at the cut picked on validation) | 169 |
| Graph v0.1, read by Gemini | 174 | 185 |
| Graph v0.1, read by Luna | 144 | 194 |
| Best tree, chat judge | 157 | 153 |
| Best tree, Decisions API (at the validation cut) | 152 | 120 |

The plain question also costs least: $0.02 to $0.13 per 1,000 images and 3 to 7 seconds for 200 images.

![Quality, cost and time per method](figures/tree-vs-graph-labeling.png)

*What it changes:* the bar for any policy is the model's own judgment, not the other policy. On these two areas the model already knows the label's meaning: what a digit is, and roughly what an AI image looks like. A written policy can only add what the model does not already know. So far, only Luna reading the MNIST graph (194 against 185) beats the plain question, and that compares different readers. The fair test, the same two chat judges asked the plain question with no policy, is the next row of the table.

*How it fits the bet:* the plain question is the model's built-in prior. The graph is a written prior, the tree is rules learned from labels. Chapter 4 says that, on these areas, the built-in prior is already strong, and a tree grown from labels throws much of it away (one narrow question per step, hard yes/no at each step).

## Chapter 5. Grow from the prior, not from nothing (21 December, evening)

*Question:* can learned rules add to the model's own judgment, if they start from it? This is the tree version of the stove: keep the fundamental rule, learn the exceptions.

*Setup:* MNIST, Google's Decisions API as the only reader, a start tree that asks the plain question as nine yes/no steps ("Does the image show the handwritten digit 0?", then 1, and so on; a digit that gets no at every step is a 9). The drafter may not add more "is it a 4?" questions; it must add visual rules under the leaves where the start tree errs. 500 training and 1,000 validation images (100 per digit), so the gate can see a gain of about 1 percentage point; the same 200 benchmark images as every row above. 15 cycles of up to 2 splits, cap $14. Inputs: `data/seed-trees/MNIST_Digits.direct-question.tree.json`, `data/split-plans/MNIST_Digits.seed42.fit500.gate1000.val200.json`.

*Result:* to be added when the run ends.

## Methodology

- **Same images.** Every row of an area is scored on the same 200 benchmark images (GenAI: 100 AI-generated, 100 real; MNIST: 20 per digit), from frozen split plans in `data/split-plans/`. Training and validation images come from the development pool and never overlap the benchmark.
- **Right of 200.** An unanswered image counts as wrong. "Plain rule" is the method's own answer (yes at P 0.5 or more at each tree step). "At the cut" uses a probability threshold picked on the validation images by best accuracy and then applied unchanged to the benchmark; it is post hoc on stored probabilities, with no extra call.
- **Cost** is list price times the token usage the APIs returned, per 1,000 images. OpenAI cache writes are priced at 1.25 times input (assumed). Gemini's graph cost relies on cache reads (about two thirds of its input).
- **Wall time** is first request to last response for the 200 benchmark images, as run. Runs had 4 or 16 calls in flight (shown in the figure), so compare times within the same setting.
- **Readers differ between rows.** Compare rows with the same reader to see what a method adds.
- **Best tree** rows show the best tree for each reader picked on the benchmark itself, which flatters the trees.
- **Estimates.** A single MNIST tree's own cost and time were never run alone (the forest read all its questions together); those are marked as estimates.
- The spare `test200` plans were not read.

## What we would test next, and why

1. **The chat judges with no policy** (running): says whether the graph's text adds anything over Gemini's and Luna's own judgment.
2. **Chapter 5's result:** if learned rules add to the prior on MNIST, repeat on GenAI with a bigger validation set (needs the 19,000 unused source images, which wait on the project owner's OK).
3. **An area where the label is a local policy, not common knowledge** (for example adult or racy content under one platform's rules). There the model's own judgment should fall short of the policy, and a written policy should matter. That is the case RUSH exists for.
4. **H3 directly:** the 2x2 of priors and format (experiment E1 in the priors document) on the same images.

## Change log

- 2026-12-21: first version (chapters 1 to 5, figures, methodology). Plots: `scripts/plot_tree_vs_graph.py`.

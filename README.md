# RUSH

**R**ules **U**pdated by **S**tudying **H**ard cases

*A self-correcting harness for AI judges*

**RUSH improves the written policy that people and AI models follow when they make a decision.** It finds the cases a policy gets wrong, drafts one clearer rule at a time, and keeps a rule only if it helps on images it has not learned from.

That is its first pillar, **Learning**. The second, **[Graduation & Escalation](#graduation--escalation-know-when-to-pay-for-a-second-opinion)**, keeps decisions cheap at the quality they need: a cheap judge decides what it can, and a stronger, more expensive one only the cases where the cheap one is unsure.

[Live site](https://rush.attiladobi.com/?demo=genai#about) · [Watch a Judge Learn, an interactive demo](https://judge-learning-loop.adobi.chatgpt.site/) · [Graph or tree?](#how-the-graph-differs-from-the-tree) · [Results so far](#what-the-tests-show-so-far) · [Graduation & Escalation](#graduation--escalation-know-when-to-pay-for-a-second-opinion) · [Glossary](#glossary) · [Run it yourself](#quickstart)

## The idea

Picture a social platform that shows millions of images a day. Some break the rules, and someone has to decide which ones: an AI model, a human labeler or both. Every one of them works from the same written policy.

**Our hypothesis: a clear policy makes every decider better.** If the policy has few ambiguities and covers the cases that really show up, both AI models and human labelers should catch more of what they should (higher recall) and wrongly flag less (lower false positive rate). That means more reliable labels at scale.

**The second goal is a faster way to develop policy.** AI models already know a lot, but not where a particular company draws its lines. Those boundaries have to be learned and clarified, and new threats keep appearing, so the policy has to keep changing. RUSH is meant to shorten that cycle for policy teams and subject matter experts.

**The intended use is active learning for AI.** Experts label only the hardest cases. Instead of someone writing a careful rule by hand, the optimizer works out the rule from those cases and patches the policy. The patch could be a new node in a graph, a new question in a tree or one changed line in a long policy document.

**This is not fine-tuning.** The AI models stay exactly as they are. Only the written rules change. This is called prompt optimization, or rule learning. The name says the same: studying hard cases updates the rules, not the models.

## The research question: what is the best way to write the rules?

RUSH compares two forms with a starting point that has no rules at all.

- **The simple question.** One sentence, such as "Is this image AI-generated?" It is the score to beat.
- **A knowledge graph.** A policy document: the rules and relationships needed for high decision quality. It serves as the prompt, for an AI or for a person.
- **A decision tree.** Yes or no questions in a fixed order. It is more predictable, and it can run through the Decisions APIs from OpenAI and Google, which answer with a probability.

### How the graph differs from the tree

**The graph is a cheat sheet. The tree plays 20 questions.** Both start from the same simple question. What differs is how the model gets the rest.

- **The knowledge graph is one page.** It holds the question, the written rules and, in the last digit test, labeled example pictures. The model gets the whole page in one request, together with the image. It uses what fits and answers once. There are no steps and no yes or no questions.
- **The decision tree asks one question at a time.** The simple question comes first. After that, each answer picks the next yes or no question, until a branch ends at a label. In these tests Haiku gets only the question at hand and never sees the rest of the tree.

Here is a real handwritten 8 from the run records, read both ways. With the simple question alone, Claude Haiku 5.5 took it for a 2 in all seven readings.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/figures/graph-or-tree.png">
  <source media="(max-width: 600px)" srcset="docs/figures/graph-or-tree-phone.webp">
  <img src="docs/figures/graph-or-tree.webp" alt="The same handwritten 8, read twice. Left: with the knowledge graph, one message holds the digit, the question and a cheat sheet with 1 rule and 27 examples, and Haiku answers 8. Right: with the decision tree, three messages follow one another. Haiku answers 2, then yes, then yes, and the branch ends at 8.">
</picture>

Each message in the picture is one request. The questions are shortened: [the same digit with the exact words](docs/figures/graph-or-tree-one-digit.png).

| | Knowledge graph | Decision tree |
| --- | --- | --- |
| What Haiku gets | The image and the whole graph, in one request | The image and one question per request |
| What happens after an answer | Nothing. The first answer is the label | The program looks up the next question and asks it |
| Requests for one digit | 1 | 1 to 6, about 2.3 on average |
| When a rule or a question counts | For every image | Only for the images that reach it |
| What the lines in the drawings mean | They show people which rules and examples belong together. Haiku does not walk along them | The route from each answer to the next question |
| The final one for digits | One rule in words and 27 labeled digits | 11 yes or no questions in 18 places, after the simple question |
| Where to see it | [The graph](https://rush.attiladobi.com/?demo=mnist#lab) and [everything Haiku gets, word for word](https://rush.attiladobi.com/?demo=mnist#lab-prompt) | [The tree](https://rush.attiladobi.com/?demo=mnist#policy-tree) |

**How to read the digits graph.** The ten answers form a ring. A green line leads from each labeled digit to its right answer. A dashed red line leads to the answer that Haiku once gave instead. **See an 8 once read as 2**, under the drawing, picks one out.

The site plays the same example [step by step, side by side](https://rush.attiladobi.com/?demo=mnist#about-graph-tree). The graph that it opens for AI-generated images is older and larger, from July. It works the same way: all of its rules go into one request, and the model answers once per image. [Both digit policies in full](EXPERIMENTS.md#the-fourth-round-digits--23-december-2026)

**Why a graph might suit people and AI better (a hypothesis, not a result).** Burn your hand on a stove and you don't learn "blue rings cause pain". You already know that fire causes heat and heat damages skin, so you never need to test the neighbor's stove, turn your hand or try a campfire. Strong prior knowledge lets you learn a general rule from one example. RUSH tests whether an AI model can do the same. [More on priors and fundamental rules](docs/DESIGN-priors-and-fundamental-rules.md).

## The standard method: every run starts cold

1. **Build a golden set.** Experts label a set of examples yes or no: is this image AI-generated, does it break the adult content policy, does it show self-harm? Those labels are the ground truth.
2. **Measure the baseline.** Off-the-shelf models answer that one simple question, with no rules.
3. **Grow the rules from the labels.** One algorithm grows a graph and another grows a tree, both from scratch. In each step, a stronger model, the drafter, studies the mistakes on training images and writes one new rule or question.
4. **Check each change on images the drafter never saw.** In the December 23 studies a change stayed only if the labeler got more images right than chance would explain, first on training images and then on separate validation images. There, recall and the false positive rate could each slip by at most 0.03, and only one of the two. The Run page has [its own gate](#the-gate-recall-and-fpr-not-f1), with the same limits and a milder test against chance.
5. **Test the result on fresh images** that played no part in the learning, and compare it with the baseline.

**The standard run, agreed for every new study.** Claude Haiku 5.5, GPT-6 Luna and Gemini 3.5 Flash-Lite label every image, and their majority vote is scored. The drafter gets the images that the majority got wrong, then those on which the three disagree, next to right answers. Each step labels a small batch of new images with the policy kept so far and tests one change. The studies of December 22 and 23 fixed one labeler instead and labeled all or nearly all images first ([what was different](EXPERIMENTS.md#the-standard-run-and-these-runs)). Any departure is agreed with the project owner before the run. [Growth protocol](docs/standard-growth.md)

## What the tests show so far

_Final results of December 22 and 23, 2026. All tests use public image sets and AI models. **No test has used human labelers or production traffic**, so the hypothesis above is still open. The experiments have ended._

One model was fixed as the labeler, Claude Haiku 5.5, and a graph and a tree were grown from its mistakes. The two areas are separate studies, each with its own answer.

### Handwritten digits (MNIST): yes, a grown policy helps

Starting question: "Review the image and return the digit in the image (0–9)." Right answers by Haiku on 5,000 final digits per test:

| Test | Simple question | Knowledge graph | Decision tree |
| --- | ---: | ---: | ---: |
| Rules in words | 94% | 95% | 95% |
| The graph may also show labeled digits | 93.5% | 97.3% | 96.1% |

**Graph against tree is still open.** With rules in words they tie. In the last test the graph was ahead, but only the graph could show labeled digits.

### AI-generated images: no proven gain

Starting question: "Is this image AI-generated (made by a generative image model) rather than a real photograph?" Haiku already gets 96% to 98% right with this question alone, so little was left to learn.

### What else came out

- **Rules fit the labeler they were written for.** GPT-6 Luna got worse with them in eight of nine comparisons. Gemini 3.5 Flash-Lite got better in two of seven and worse in one.
- **The Decisions APIs.** The digit tree, grown from Haiku's mistakes, helped neither OpenAI's nor Google's.
- **Next:** improve the decisions of a group of labelers instead of one. This has not been started.

Details: [current experiments](EXPERIMENTS.md#the-answer--22-and-23-december-2026) · [how graph and tree are compared](docs/graph-vs-tree-rule.md) · [results, 20 to 22 December](docs/RESULTS-2026-12-22.md) · [earlier runs](docs/RUN-HISTORY.md)

## Graduation & Escalation: know when to pay for a second opinion

**Learning, everything above, makes a judge more accurate, with trees, graphs and examples. Graduation & Escalation makes decisions cheaper while the required quality is kept.** It asks who should decide, not how.

- **Escalation.** A cheap judge reads every image and says how sure it is. Where it is unsure, the image goes up to a stronger, more expensive judge, whose answer counts.
- **Graduation.** As a cheap judge gets better, more decisions can move down to it, and it makes them alone.

The two pillars can feed each other. The cases a judge hands up are the hard ones to learn from, and a judge that learns has to hand up fewer. So far that loop is an idea. The test below is about escalation.

### Tested on digits: Gemini's quality for 63% less

On December 24, 2026, GPT-6 Luna read 8,500 official MNIST test digits that no RUSH judge had read before. Where it was less than 90% sure, Gemini Decision 2 decided. That was about one digit in three. Each judge read every digit once, and every row below is worked out from those answers.

| Who decides | Mistakes in 8,500 digits | Cost of reading them |
| --- | ---: | ---: |
| Luna alone | 359 | $0.29 |
| Luna, and Gemini on as many digits picked at random | 294 on average | $3.87 |
| **Luna, and Gemini where Luna is unsure** | **173** | **$3.87** |
| Gemini alone | 169 | $10.44 |
| Majority vote of Luna, Gemini and Claude Haiku 5.5 | 176 | $11.07 |

- **Luna's doubt points to the right digits.** It left 41% fewer mistakes than picking as many digits at random.
- **Gemini corrected 250 of Luna's mistakes** and turned 64 right answers wrong.
- **Both goals were set before the first paid call, and both were met:** beat random picks, and stay within half a percentage point of Gemini alone for less money.
- **This is one test, on digits only.** Before real use, check samples of what Luna keeps and of what goes to Gemini.
- **Don't compare these numbers with the digit tests above:** the digits are others, and Luna and Gemini each got ten labeled example pictures with the question. That makes Gemini about ten times as expensive as with the simple question alone.

**[When is a second opinion worth paying for?](https://drive.google.com/file/d/1ebCxdFWinXLLIIm_HTe-0pTGIc9uXZ-f/view)** The full results in three pages (PDF) · [See it on the site](https://rush.attiladobi.com/?demo=mnist#escalation) · [All numbers, and how it was done](EXPERIMENTS.md#graduation--escalation-know-when-to-pay-for-a-second-opinion--24-december-2026)

## Which models are tested

| Role | Model |
| --- | --- |
| Labeler the rules were grown for | Claude Haiku 5.5 |
| Other labelers on the final images | GPT-6 Luna, Gemini 3.5 Flash-Lite |
| Readers through a Decisions API | GPT-6 Luna, Gemini Decision 2 |
| Drafter | GPT-6.3 Astra |

## Glossary

| Term | Meaning |
| --- | --- |
| Policy | The written rules a decider follows. |
| Decider | Anyone or anything that applies the policy: an AI model or a human labeler. |
| Prompt optimization | Improving the written instructions an AI model reads, while the model stays the same. |
| Fine-tuning | Retraining a model so its internal numbers change. RUSH does not do this. |
| Active learning | Asking experts to label only the hardest cases, because those teach the most. |
| Knowledge graph | A policy document that serves as the prompt, for an AI or for a person: the rules and relationships needed for high decision quality, sometimes with labeled examples. The model reads all of it at once, applies what fits and answers once. [Next to the tree](#how-the-graph-differs-from-the-tree) |
| Decision tree | The policy as yes or no questions, asked one at a time. Each answer picks the next question. [Next to the graph](#how-the-graph-differs-from-the-tree) |
| Golden set | Examples that experts have labeled yes or no. They are the ground truth. The current tests use public image sets that come with labels. |
| Cold start | Starting a run from scratch: one simple question, no rules and nothing carried over from earlier runs. |
| Judge | A low-cost AI model that looks at an image and gives a label. |
| Panel | The three judges' answers combined by majority vote. |
| Drafter | The stronger AI model that studies mistakes and writes one new rule at a time. |
| Harness | The program around the AI models. It asks the judges, finds their mistakes, has the drafter write a rule and keeps the rule only if the gate lets it pass. RUSH is such a harness. |
| Decisions API | A service that answers a yes or no question, or picks from a list of answers, with probabilities instead of text. |
| Learning | RUSH's first pillar: a judge gets more accurate through trees, graphs and examples. |
| Graduation & Escalation | RUSH's second pillar: decisions get cheaper while the required quality is kept. Where a cheap judge is unsure, a case escalates to a stronger one. As the cheap judge gets better, more decisions can graduate to it. [The test](#graduation--escalation-know-when-to-pay-for-a-second-opinion) |
| Baseline | How off-the-shelf models score with one simple question and no rules. Every learned policy is compared with it. |
| Recall | Of the items that should be flagged, the share that was caught. |
| False positive rate (FPR) | Of the items that should not be flagged, the share that was flagged by mistake. |
| Training images | The only images the drafter learns from. |
| Validation images | Separate images that decide whether a change is kept. |
| Fresh images | Images read only after learning has ended, to check that a gain holds. |
| Benchmark | Images kept sealed for one last test. |
| Gate | The check every change must pass before it is kept. |

## For contributors

Read [HANDOFF.md](HANDOFF.md) for status and next steps, [AGENTS.md](AGENTS.md) for roles, the [technical reference](docs/TECHNICAL-REFERENCE.md) for how the system works, [experiment design](docs/RESEARCH.md) and [models and rate sources](docs/model-check.md). After an update to the running service, restart it and compare the public build ID with the server's `/api/build-id` response.

## Quickstart

From this checkout, install the dependencies in an isolated environment. The first two CLI checks use the committed fixtures with no live model requests.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_bulk_labeling.py --area MNIST_Digits --models openai/gpt-5.5 --split dev_golden --limit 5 --plan-only
RUSH_PORTABLE=1 .venv/bin/python scripts/run_bulk_labeling.py --area Generative_AI --models local/qwen3.8-27b,local/gemma-4-26b-a4b-qat --split dev_golden --limit 2 --batch-size 1 --plan-only
.venv/bin/python scripts/rush_web_server.py --host 127.0.0.1 --port 8876
```

Runs made in another checkout reach the site with `scripts/publish_runs.py --source <path-to-runs-checkout> --target <path-to-site-checkout>`: it reports what it would copy (finished runs, their scoring runs, kept policy versions and finished sets of trees from `data/tree-forests/`; a simulated set is never copied), checks each text file for a home folder or a pattern from a local file, never overwrites, and copies only with `--apply`, writing a manifest that `--rollback` undoes. The site reads the new folders on the next request.

The UI uses the RUSH HTTP server for run history, evaluation and labeling. The Allow paid calls control starts unchecked. Starting a live run can incur charges, even with local judges if a hosted drafter or critic is selected. Provider access, authorization and a verified local endpoint are separate from a successful dry run. No key is required to inspect About.

Every run and every saved change needs a launch password. Set `RUSH_LAUNCH_CODE` in the server's environment or its `.env` file, at least 12 characters, and restart the server. The site asks for the password once and forgets it when the page closes. With no password set, runs and changes are off and reading still works. Never write the password in a tracked file, an issue or a chat.

## Website and demos

The overview is the default landing page. It opens in light mode, and the header toggle switches to dark mode and remembers the choice. Two datasets stand side by side at the top of every page, GenAI images and MNIST digits, and each has its own question, runs and results. The menu has five items: Overview, Prompt lab, Run, Results and Out of the box. Results opens on Findings, with Summary, Review and the Archive beside it. Out of the box is a page of its own with every model side by side. Open [Watch a Judge Learn](https://judge-learning-loop.adobi.chatgpt.site/) for the interactive RUSH demo hosted on ChatGPT. On small screens the Run view starts with selected judges, and the advanced controls expand on demand. The About view walks through a disputed example in both the GenAI image and MNIST digit demos. Switch demos to change the example. The walkthrough is illustrative. It cannot change a label, approve a release or start a paid run.

Each link below opens a section of the [web app guide](docs/web-app-guide.md), which names the view's address and links it on the hosted site.

| Where to start | What to do |
| --- | --- |
| [Graph or tree](docs/web-app-guide.md#graph-or-tree) | Watch one real digit being read both ways: with the whole graph in one request, and with the tree one question at a time. |
| [About](docs/web-app-guide.md#about) | Follow a decision, check the human reference, compare the revised instruction and inspect the proposed production review. |
| [Out of the box](docs/web-app-guide.md#baseline-comparison) | See how well 20 models read the same images with the simple question alone, before any rule. |
| [Model costs](docs/web-app-guide.md#model-costs) | Enter the same token budget for all judges. Change call volume and compare uncached list rates. |
| [Prompt lab](docs/web-app-guide.md#prompt-lab) | Read the policy the judges use as a knowledge graph or a decision tree and watch it grow. For every change that a run kept, see the images it was written from and the images it turned right or wrong. |
| [Run the loop](docs/web-app-guide.md#run-the-loop) | Use Edit panel to see every judge. Filter by provider or selection. A hidden checked judge still runs. Check the panel estimate, drafter and validation settings before starting. |
| [Run summary](docs/web-app-guide.md#run-summary) and [Adjudicate](docs/web-app-guide.md#adjudicate) | Inspect votes, clause citations and disputed labels. A majority can repeat a common error. |
| [Findings](docs/web-app-guide.md#findings) | Read whether a grown graph or tree beat the simple question on new images, for digits and for AI photos, each on its own. |
| [Archive](docs/web-app-guide.md#archive) | Open the runs from before 22 December 2026 and their benchmark scores. Not every run used the same images, so compare only rows with the same set. |
| [Technical reference](docs/web-app-guide.md#technical-reference) | Expand the architecture diagrams, scoring definitions, label experiments and parameter defaults. Old links to `#about-knobs` still work. |

## What the loop learns

1. Two to five judges label a seeded batch. Each records a decision and confidence. The system compares agreement with the reference and consensus among models separately.
2. The drafter uses the labeled examples and judges’ cues to propose a single rule. A training screen can send it back for one retry. Only retained rules carry forward to the next step in this run.
3. The metric gate checks recall and false positive rate independently against the incumbent and step 0. [The gate](#the-gate-recall-and-fpr-not-f1) describes the tolerance and paired checks. Selection on development data cannot establish performance on unseen data.
4. A reviewer can inspect the new version, examine residual disagreements and review the gate. Shared citations and near constant votes are diagnostic signals. Inspect prompt length and class balance before blaming a rule.

### Names for the image sets

RUSH splits labeled images into two pools, development and benchmark (test) (names since 2026-12-20; older docs, data keys and flags still use the old ones):

| Pool | Set | What it does | Older names you will still see |
| --- | --- | --- | --- |
| Development | Training set | The images the drafter learns from, a batch per cycle. | “fit”, “train pool”, `fit_ids`, `--batch-n` |
| Development | Validation set (the gate) | Scores every proposed edit and decides keep or reject. The same images every cycle; they never reach the drafter. | “gate”, “test”, “selection partition”, `gate_ids`, `--test-n` |
| Benchmark (test) | Benchmark (test) set | Locked away from development and never seen until the end of the whole job, after all iterations. Read once per frozen policy to report a result; it never decides anything. | “held-out test”, “holdout”, “locked validation”, “validation” (no longer used for this set), `validation_ids`, `--validation-final`, `--holdout-final` |

“Validation” always means the development pool’s gate set, never the benchmark. The validation set is read by every decision, so a policy slowly fits it; only the benchmark (test) set gives an unbiased number. A benchmark set that has been read many times becomes a second validation set, so keep a fresh one for the final claim. In the data files `dev_golden` is the development pool. A graph run without a split plan can read two benchmarks: the cross-run benchmark (the data’s `validation` split, the same images every run, `--validation-final`) and the locked benchmark (the `holdout` pool, `--holdout-final`). With a split plan, `--validation-final` reads the plan’s locked benchmark ids, drawn from `holdout`; the tree arm has one benchmark. The GenAI sampler’s separate `benchmark` split is a benchmark set too.

### What the drafter sees

The graph drafter receives up to ten misaligned training examples and five correct examples with images, reference labels, votes, confidence and visual cues. The current Gemini drafting adapter carries text only, so the hosted drafter picker offers image-capable adapters. Gemini remains a judge. The tree splitter receives examples from the selected leaf.

### Images per call

**Images per API request.** Hosted graph studies use ten images per judge request. A training batch may span several requests. Rechecks preserve the original groups. The [fixed-policy comparison](docs/image-batching.md) found that twenty cost 22% less but the majority caught fewer AI images in both rounds.

**Picture size.** An MNIST digit has 28 x 28 pixels, which is one single token for some models. Every model gets it at 280 x 280, a fixed rule for all our MNIST work. [Why, and what it does to each model](docs/image-size.md).

### The gate: recall and FPR, not F1

Since 2026-12-20 both the knowledge graph loop (`scripts/run_experiment.py`) and the decision tree loop (`scripts/run_tree_experiment.py`) accept an edit with a two-dimensional rule. The aim is to raise recall and lower FPR, while keeping time and cost down. A single F1 score can hide a trade: recall climbs while FPR slips, and the score still rises. In trust and safety work a rising FPR is the costly error, so macro F1 is a legacy option.

The rule counts every validation (gate) item, with gen_ai as the positive class for a binary task and macro averages for a multiclass task. An item the panel leaves undecided (the judges tie) counts as not flagged: a miss if it is positive, no false alarm if it is negative. The judges the gate counts are fixed at the run’s baseline, so a judge flagged as one-sided on a later training batch still counts at the gate.

- FPR may rise by at most a fixed amount (`--gate-fpr-tol`, 0.03) as long as recall improves, and recall may fall by at most a fixed amount (`--gate-recall-tol`, 0.03) as long as FPR improves.
- At least one of the two must strictly improve.
- The same tolerance holds against the run’s starting policy, so small allowed regressions cannot add up over many cycles. Against the start, too, only one of the two may be worse at a time: a candidate below the start on recall and above it on FPR is refused.
- The slack is never less than one image’s worth of the rate (`--gate-min-items 1`), and `--gate-rel-tol` can add a share of the value before (off by default).
- The images the edit changed must lean right (paired flip check, `--gate-flip-alpha 0.10`). Rates on 100 gate images move in steps of 2 to 3 points, so a “gain” can be two or three images flipping by chance. The check counts only the gate images whose answer changed from wrong to right (good flips) or right to wrong (bad flips), and passes when a one-sided sign test gives p ≤ 0.10. Four good flips and no bad one pass (p 0.0625); three and none do not (p 0.125); five good and one bad do not (p 0.109). `1` turns it off.
- Before that check, the flipped images are read twice more under both versions (`--gate-reask 2`), and each judge’s answer on them is its majority over the three readings. A flip that is the judge’s own noise rarely survives that. Only flipped images are re-read, so the extra cost is a few dozen calls per edit. `0` turns it off.
- After a kept rule, a graph has all validation images read again before the next rule is checked on them. The kept rule passed partly because its own reading came out high, and next to that luck every later rule would look worse than it is. This is one more reading for each kept rule: $0.57 per 1,000 digits or $0.67 per 1,000 photos with all three labelers. A tree needs none, because both sides of its checks share every answer except those to the new question.

| Option | Default | Meaning |
| --- | --- | --- |
| `--gate-objective` | `recall_fpr` | In offline replay, `macro_f1` brings back the old rule (F1 must rise by more than `--epsilon`). |
| `--gate-fpr-tol` | `0.03` | How far FPR may rise per step, and over the run, while recall improves. |
| `--gate-recall-tol` | `0.03` | How far recall may fall per step, and over the run, while FPR improves. |
| `--gate-rel-tol` | `0.0` | Optional extra allowance as a share of the value before. The first setting was 0.05. |
| `--gate-abs-tol` | `0.0` | Optional floor for both rates at once. |
| `--gate-basis` | `all` | `common` counts only the items both versions decided, as the F1 rule does. That basis cannot see an edit that makes the judges agree on more positives. |
| `--gate-min-items` | `1` | The tolerance is at least this many images’ worth of each rate on the compared items: 1 / positives for recall, 1 / negatives for FPR. `0` turns it off. |
| `--gate-flip-alpha` | `0.10` | The paired flip check: good flips must outnumber bad flips with a one-sided sign test p at or below this. `1` turns it off. |
| `--gate-reask` | `2` | Extra readings of the flipped gate images under both versions; the rule then uses each judge’s majority. `0` turns it off. |
| `--sum-readings` | off | Add up the right answers of all readings of each changed image, instead of counting images by their majority. The gain must be more than `--gate-flip-alpha` allows for chance, counted by request of ten. Applies to the training screen and the gate, in graphs and single trees. The gate also holds the first reading, the one of all images, to its limits. The drafter then sees only mistakes that repeat. On in the MNIST and GenAI growth studies, with a limit of 0.05. |
| `--gate-reask-original-groups` | on for standard KG groups of ten | Keep each changed case with its original neighbors. Only cases where panel correctness changed are rescored. Requires fixed recall/FPR validation and hosted judges at ten images per request. [Cost and repeatability](docs/repeatability.md). |

Why fixed amounts: the first setting, 5% relative, was very strict on a small gate set. With 50 negatives one extra false positive moves FPR by 0.02, while 5% of an FPR of 0.10 is only 0.005, and a start at FPR 0 has no relative slack at all. A fixed 0.03 means the same thing on every set: on 50 negatives it allows one extra false alarm, on 100 it allows three. On the first two runs (50 positives and 50 negatives on the gate) it made exactly the decisions the one-image rule made. Each cycle records `gate.objective`, `gate.rule` (pass, reason, both slacks, the anchor check, and `flips_good`, `flips_bad`, `flip_p`, `flip_ok`), `gate.flips` (the image ids each way and the counts by true class), `gate_reask` (the re-read ids, the flips before and after, the extra runs and their cost), `gate.recall_before/after`, `gate.fpr_before/after` and `learned` (the question or nodes the cycle tried, and whether it was kept). F1 is still recorded for the existing plots.

### The graph drafter (since 20 December 2026)

The [December review](docs/drafter-acceptance-review.md) motivated these settings. Live graph growth requires feedback, a training screen and one proposal at a time. Options for reproducing older designs are included below.

| Option | Default | Meaning |
| --- | --- | --- |
| `--drafter-feedback` | `on` | The drafter's packet carries the gate rule, the current gate recall and FPR, this run's earlier edits with their outcomes, and the error mix by class. `off` sends the old packet. |
| `--aligned-mode` | `contrast` | The correct calls shown next to the errors are, first, images of the other class that cite the same nodes. `random` is the old sample. |
| `--draft-screen` | `on` | Before the gate, the judges read the cycle's training batch under the draft. A draft must fix more of those images than it breaks, within the rate tolerances. Otherwise it goes back to the drafter with the numbers, and a cycle whose last draft still fails skips the gate. `off` sends one draft straight to the gate. |
| `--draft-attempts` | `2` | Drafts per cycle with the screen on: the draft and one redraft. |
| `--drafter-effort` | the model id's | Reasoning effort for an OpenAI drafter. Each cycle records the drafter's reasoning tokens. |
| `--stack-size` | `1` | Screened drafts the gate judges together. With K above 1 (needs the screen on), a draft that passes its screen joins a working candidate instead of going to the gate alone. The next cycles read their training batch and draft against that candidate, and their drafter is told which edits are waiting. Once K edits wait, or at the last cycle, the gate judges the whole stack against the accepted version and keeps or rejects it as one. Waiting cycles have status `stacked`; the gating cycle has `stack_gate` (the cycles and the net file changes), and every member gets `stack_outcome` and `stack_gated_at`. If the last cycle's own draft fails, the waiting stack still goes to the gate, and a training batch the working candidate reads without a single mistake sends the stack to the gate at once. Added 20 December 2026 so small gains can add up before the sign test. |

Each run summary has `drafter_funnel`, which counts where each cycle stopped: no edit, failed the screen, stacked, moved no gate image, broke a rate limit, chance, or kept.

### Speed: calls per iteration, tree versus graph (21 December 2026)

Why a tree run is slower than a graph run, call by call, what changed (`--concurrency` is calls in flight per judge on the tree runner since PR 10 `5eefd1d`), and what turning Luna's reasoning off does: [docs/speed-tree-vs-graph.md](docs/speed-tree-vs-graph.md).

### Iterations, cycles and the size of each step

A run begins with a scored, rule-free question. Each graph iteration tests one rule. Each ordinary tree growth step tests one split. A retained change becomes the next iteration’s starting point. A new run resets to the question, including after a successful run. The launcher checks that its training schedule fits the frozen pool without repeats.

Read the chart as recall against the false positive rate. Up means more positives found, left means fewer false alarms, so the top left is best. Open an iteration to see the rule, paired corrections and losses, and gate decision. The [standard protocol](docs/standard-growth.md) describes which scores belong in the step-zero comparison.

The separate [cascade](scripts/run_cascade.py) escalates ambiguous votes to a stronger judge and sends unresolved cases to expert review. Sample agreements and early exits too when estimating quality in live traffic. Track recall among positives, false positive rate among negatives, coverage, abstention and cost per completed decision. Keep failure counts visible.

## What production would require

Reviewers first assess evidence against the current policy independently. A correction can favor either the model or a human.

| Finding | Next action | Evidence required |
| --- | --- | --- |
| Wrong reference | Publish a corrected Golden Set release. Rerun the same comparison. | Old and new labels, clause, review rationale, version and scope. |
| Wrong instruction | Change the prompt under unchanged policy. | Incumbent and candidate scored on the same references, including regressions. |
| Policy meaning changes | Ask Policy for a separate ruling and an effective date. | Signed rule, affected cases, updated references and rollback target. |

Before deployment, bind Policy approval to the evaluated bundle. Test independently, stage the rollout and verify the deployed version. A demo gate does not provide release authority. Audit model decisions on a representative sample and validate downstream effects separately.

## Stress tests

The Corrupt labels setting changes a seeded fraction of eligible references in memory for a single experiment. Pair seeds and freeze a clean audit. Random mode in this demo changes labels across the development pool. Targeted mode uses initial disagreements as its denominator. Record realized counts. Numerical simulations in [the label noise lab](sim/label-noise/README.md) do not establish the robustness of textual optimization.

## Historical evidence

The July MNIST cascade run `20260706T042415-1b258772` recorded 387 correct decisions among 396 decisive majorities on 400 images. It escalated 142 images. The panel completed 1,920 of 2,000 attempted calls and logged $4.28 at the old rates. Preserve those ledger entries. The historical estimate may differ from the provider invoice. This result describes a digit demo, with no implication for production safety.

The [September README](https://github.com/attdobi/RUSH/blob/51354e93ff3c15c3f27f5d10d51a3dc7bb9b2ba0/README.md) preserves the earlier research hypotheses, economics scenarios and rollout assumptions.

## Models and prices

The [model note](docs/model-check.md) records the official sources, the recommended defaults and the benchmark design. The catalog was checked against the provider pages on 18 December 2026. It holds the current OpenAI tiers (GPT 6 Luna, 6.1 Terra, 6.2 Sol and 6.3 Astra), the current Claude tiers (Haiku, Sonnet and Opus 5.5, and Fable 5.2) and the current Gemini tiers (3.5 Flash Lite, 3.8 Flash, Helium, 4 Neon and 4 Carbon) as hosted judges, drafters and critics. Gemini drafting accepts text only. Qwen3.8 27B and Qwen4 35B A3B are local judge candidates.

The website starts with `openai/gpt-6-luna-low`, `google/gemini-3.5-flash-lite` and `anthropic/claude-haiku-5-5-low`. All three judge every image. Gemini 3.5 Flash-Lite replaced 3.1 on 22 December because it [flagged about half as many real photos](docs/cold-start.md#gemini-flash-lite-on-the-simple-base-prompt). Records from earlier runs keep 3.1. The separate [third-vote experiment](scripts/score_graph_ties.py) calls Haiku only on disagreements between two valid full-graph votes. Selecting a third judge on the regular panel runs that judge on every image. Local models are optional.

For **two RTX 3090s**, test Qwen3.8 27B in place of Qwen2.5 VL 7B with Gemma 4 26B A4B QAT as the common second judge. Try Qwen4 separately across both cards. Confirm exact model IDs, vision projectors, device placement, JSON parsing and peak memory. Start at one request per model. Evaluate full and compressed prompts separately.

Use [the rate registry](pipeline/providers/pricing.py) as the source of truth. Standard input and output per million tokens are $0.10 and $0.50 for GPT 6 Luna and Claude Haiku 5.5, $0.25 and $1.50 for Gemini 3.1 Flash Lite, $0.30 and $2.50 for Gemini 3.5 Flash Lite, $2 and $10 for GPT 6.2 Sol, $5 and $30 for GPT 5.5. Google routes the older 3.5 Flash name to 3.6 Flash. Gemini 3.6 Flash and 3.8 Flash double on 1 January 2027, so restart workers and reload clients at the UTC boundary. Gemini 4 starts charging for cache writes on 12 January 2027. Helium, Neon and Carbon requests opt out of cache writes, so the ledger carries no Gemini write rate. Historical rows retain their recorded prices.

The calculator holds input and output fixed. The picker estimates 7,500 input tokens plus an effort dependent output allowance for each call. Reconcile estimates against actual invoices, particularly for incomplete responses. It uses cost tiers of $5 and $20 per thousand calls. Neither estimate covers the full experiment. Add repeated passes, drafting, critics, retries, infrastructure, local electricity and reviewer time. Actual usage can differ, especially for reasoning and cached prompts.

## Operations


### Data and fixtures

The portable fixture includes these assets.
- **MNIST** the full 2,500-image demo gold set as PNGs under `data/images/mnist-classification/source-datasets/mnist/<digit>/` (~1.6 MB), plus the entire 70k MNIST set packed compactly in `data/images/mnist-classification/mnist_full.npz` (~11.5 MB).
- **GenAI** a balanced 900-image sample under `data/images/genai-classification/sample/`, with `manifests/combined_labels.portable.jsonl`. The fixture is 450 `ai_generated` / 450 `not_ai_generated`, exactly 150 images for each dataset×class pair (`midjourney`, `sdv1_4`, `wfir` × AI/not-AI). Split counts are `dev_golden=446` (222 AI / 224 not-AI) and `holdout=454` (228 AI / 226 not-AI). Images are JPEG derivatives at longest edge ≤1024px / quality 82, generated from the local full source tree.
- **Source archives** `data_sources/genai-sample.zip` and `data_sources/mnist_png.zip` preserve portable source bundles for setup/rebuild workflows.

### Full datasets

Only needed to resample gold sets larger than the committed fixture.

Expand the full 70k MNIST set locally from the committed archive, then resample any size:
```bash
./.venv/bin/python scripts/unpack_mnist.py            # writes all 70k PNGs into source-datasets/mnist/<digit>/
./.venv/bin/python scripts/sample_mnist_gold_sets.py \
  --n-train 2000 --n-val 500 --seed 20260703 --source-root ~/Downloads/mnist_png --force
```

Use the same underlying source tree and seed to reproduce the full GenAI manifest. The default sizes are 2,000 development items (training and validation), 1,000 holdout items (benchmark) and 200 more benchmark items with seed 20260510.
```bash
rsync -avh /path/to/genai/source-datasets/ \
  data/images/genai-classification/source-datasets/
./.venv/bin/python scripts/sample_genai_gold_sets.py --force
```
Or, once the source tree is present, mint from the web UI: the GenAI demo's **Splits** row shows the
current state and re-mints with the same seed/sizes at the click of a button (no terminal).

### Where to find the full datasets

- **MNIST (70k):** shipped compact in-repo as `mnist_full.npz` unpack with `scripts/unpack_mnist.py`, or regenerate from `~/Downloads/mnist_png/` with `scripts/pack_mnist_full.py`. Publicly, MNIST as image files + labels is widely available on Kaggle and many GitHub repos (e.g. `mnist_png`-style exports).
- **GenAI (~12 GB, ~20k raw images):** the canonical local tree is `data/images/genai-classification/source-datasets/{midjourney,sdv1_4,wfir}/{ai_generated,not_ai_generated}/` `rsync` from there for full parity (command above). Dataset identities: `midjourney` = Midjourney-generated vs real, `sdv1_4` = Stable Diffusion v1.4 generated vs real, `wfir` = StyleGAN faces ("Which Face Is Real"-style) vs real. No single canonical public URL is recorded in-repo; retain the source archive hashes for replication.

Portable source bundles are also committed under `data_sources/`: `mnist_png.zip`
keeps an upstream-style MNIST PNG export, and `genai-sample.zip` keeps the GenAI
portable sample plus manifest. `data_sources/genai-sample.zip` is 93,464,198
bytes (GitHub reports 89.13 MiB), contains 900 `.jpg` image files plus
`data/images/genai-classification/manifests/combined_labels.portable.jsonl`,
and mirrors the same class/source/split counts listed above.

### Local image storage

The full source datasets are never committed to git: the ~12 GB GenAI source tree and the full 70k MNIST expansion stay local. `.png`, `.jpg`, and `.jpeg` files under the `data/images/**` source trees are excluded by `.gitignore`. The committed portable fixture (the MNIST demo gold set + `mnist_full.npz`, and the 900-image compressed GenAI sample) is the deliberate exception, so a fresh clone runs end to end. Beyond the fixture, the repo tracks manifests that reference local files.

Generate manifests with `python3 scripts/sample_genai_gold_sets.py` against ignored `data/images/genai-classification/source-datasets/` folders. The CLI reads local images and writes ignored manifests without adding bytes to git.

### API entry points

The run form sizes itself from `GET /api/area-stats`. Use `POST /api/experiments/start` for a policy experiment. The bulk and cascade endpoints are `POST /api/runs/start` and `POST /api/runs/start-cascade`. Replacing splits through `POST /api/genai/splits/mint` changes the basis for comparisons. Preserve existing manifests before reminting.

An experimental version lives in `policy-graph/<area>/v<run>.<k>/`. Inspect it through `GET /api/policy/render?area=…&version=…&render=full|compressed|judge`. Different versions can expose different evidence to judges. Keep the prompt, sampling seed, policy, model revision and rate epoch with the run.

### Local endpoints

Use an LM Studio OpenAI compatible server. Set `RUSH_LOCAL_BASE_URL` when it differs from `http://127.0.0.1:1234/v1`. Confirm loaded identifiers with `curl http://127.0.0.1:1234/v1/models`. The GPU bridge and embedding service can be offline independently of RUSH.

### Learning with 20 or 40 training images

The [GenAI schedule comparison](docs/kg-schedules.md) tests four steps of 20 training images against two of 40. Each of the three judges sees up to 10 images per call. The writer sees up to 10 challenging examples and 5 correct controls per step. Select GenAI → Results → Findings to inspect each proposal, its training check, the validation comparison and any repeated readings. The [aggregate download](web/kg-schedules.json) includes the component run IDs. The protected benchmark stayed sealed.

### Token costs and batching

OpenAI, Gemini and Anthropic standard KG judges each send one policy followed by image blocks with temporary IDs. The model returns one JSON item per image. A missing, duplicate or invalid answer is recorded as an error for the affected image. A failed batch never fans out into individual retries. A short final group may be smaller than the limit. A one-item recheck can still require one image. The ledger prices each request once at its full context tier and allocates usage across the images, including paid failures. Keep unanswered counts beside quality metrics. See [the image selection and gate logic](docs/drafter-and-gate.md).

Requests to hosted [OpenAI GPT-6 judges](https://developers.openai.com/api/docs/guides/prompt-caching) mark the end of the shared policy explicitly. [Gemini](https://ai.google.dev/gemini-api/docs/caching) can reuse matching prefixes automatically. The [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) judge requests a cache breakpoint on the shared instructions and policy by default. Set `--anthropic-prompt-cache off` to omit it. Cache hits depend on provider eligibility. No asynchronous provider batch job or discount is assumed. Inspect reported usage and actual request counts under **Run history → Judge requests, prompt caching and cost**. The [price notes](docs/model-check.md) explain context tiers.

### Label cache

Saved answers are off by default in the web launcher. Batched judges bypass the label cache for both reads and writes, including a one-image tail. For single-image judges, the label cache in Postgres is separate from token caching. It identifies a vote by image hash, prompt hash and model ID. The prompt hash includes the policy render, instructions, schema and runtime settings. Pin the exact model revision when collecting paper results. A provider alias can move between runs.

At temperature zero the cache can serve a single recorded vote. Other settings require three samples and use a majority vote. Inspect the cache marker and self disagreement rate in `label_votes.jsonl`. A cache hit creates no new billed call. If Postgres is unavailable a live run can still issue paid requests. Dry runs leave the database untouched. See [the cache implementation](pipeline/label_cache.py) and [schema](pipeline/labelstore/schema.sql).

## Ontology

Ontology is **per project**, so the same engine supports different decision shapes:

- **Generative_AI** binary L1 decision (`gen_ai` / `not_gen_ai`) with expandable L2 nodes such as hands and plastic-skin artifacts, plus boundary/hard-negative nodes.
- **MNIST_Digits** multiclass ontology, one node per digit.

Ambiguity is explicit: `is_boundary` marks gray-zone concepts, and `is_boundary_between` links the classes involved. The same structure can support rating and relevance scales with boundaries between adjacent grades.

## Labels and guardrails

Initial labels: `gen_ai` means likely fully/materially AI-generated or synthetic; `not_gen_ai` means likely authentic, conventionally edited, CGI/game/rendered, or insufficiently evidenced.

Expandable positives cover impossible hands/fingers/limbs, garbled text/logos/symbols, plastic skin, inconsistent perspective/reflections/shadows/geometry, and synthetic disclosure metadata/watermark/context. Boundary nodes cover photo editing, CGI/game/3D assets, and low-quality uncertain cases.

Subject matter experts can correct any reference through independent review. Consensus helps prioritize cases. Keep legacy labels, model votes, arbiter decisions, SME canonical labels, tiers, and exports separate. Use reviewable Markdown/JSON graph diffs. Metrics must be split-aware, denominator-explicit, confidence-interval-aware, and based on gold/platinum labels. Benchmark, boundary and sentinel examples must not leak into prompts, policy tuning, or adaptive discovery. Adaptive batches improve coverage; sentinel/random batches measure prevalence. Seed metrics report `not_enough_data` until real media, truth, and paired predictions exist.

## Validate

```bash
python3 scripts/validate_foundation.py
node scripts/validate_web_sampler.js
```

Foundation validation checks graph IDs, single `GA.root`, parent chains, edges, seeds, schemas, mock metric safety, and required web/docs assets. Web sampler validation checks deterministic sampling, split disjointness, balanced totals, assumptions, and SME overrides. The Python test suite covers the consensus layer, escalation trigger, gate/clip guards, and honest error handling.

## More detail

- [Current handoff: the Mac mini's live build](docs/ai-handoff/HANDOFF-mini-live-build.md)
- [Repository map and historical handoff](docs/ai-handoff/HANDOFF.md)
- [Decision-tree policies and the tree vs graph comparison](docs/ai-handoff/HANDOFF-decision-trees.md)
- [Bulk labeling runbook](docs/runbook-bulk-labeling.md)
- [Tree versus knowledge graph runbook](docs/runbook-tree-vs-graph.md)
- [Why drafted rules fail the gate (review and plan)](docs/drafter-acceptance-review.md)
- [Original demo walkthrough](docs/DEMO-FLOW.md)
- [Technical report, July 2026 (historical)](docs/TECHNICAL-REPORT.md)
- [Round-one architecture (historical)](docs/ARCHITECTURE-apo.md)
- [Specialist ownership and verification](AGENTS.md)

The July handoff and local memory index are historical. Check current code, supported models and pricing before following older operational instructions.

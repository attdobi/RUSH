# RUSH: shared working notes (start here)

The running record for everyone who works on RUSH: Claude Code threads, Codex sessions and the project owner. It is a shared log, not a one-way handover. Read it before you start. Before you stop, add a dated entry to the [notes log](#notes-log): what you did, on which branch, and what is left.

The repository is public. Keep personal names, home folders, host names and machine commands out of tracked files ([AGENTS.md](AGENTS.md); `tests/test_public_hygiene.py` checks). Machine notes go in `local-notes/` or a `*.local.md` file, which git ignores.

**Current research.** See [research coordination](docs/COORDINATION.md) for active comparisons, responsibilities and pending decisions, and **read its [rules for every experiment](docs/COORDINATION.md#experiment-rules) first.** Does a model improve by growing a graph and a tree from its own mistakes? Since 28 December the Codex session leads that experiment, with one method for every model and Qwen 4 on our own cards as the first: [the handover on one page](#one-method-handover). **On 29 December the owner went back to the agreed loop with small batches,** and every departure from it needs the owner's yes before a run: [what was wrong, and what counts now](#agreed-loop). [How the first run on our own cards worked, and what was weak in it](docs/GROWTH-ALGORITHM.md) is a record now. Newest results: Qwen 4 gets [96.0% of 2,500 digits right](#qwen-4-first-part-done) with the simple question, and [98.8% of 4,600 others](docs/COORDINATION.md#small-test-result) with a second look beside six similar labeled digits. Newest code: [growth for all pairs of digits at once](#pair-growth-built), [growth with decision models and with models on our own cards](#growth-with-other-models), [limits for models that think](#own-card-limits), [trees for models on our own cards](#own-card-tree), [the form of their answers](#own-card-form) and [a second look at the digits in doubt](#second-look-built). Record completed checks in the [notes log](#notes-log).

## Taking over · 23 December 2026

Enough to go on without the people and agents who did the work so far. Everything below it is detail or history.

**Where things stand.** The experiments of 22 and 23 December have ended. We fixed one model as the labeler, Claude Haiku 5.5, and tried to improve its decision quality with a policy that grows from its mistakes, as a graph or as a tree. On digits both beat the simple question. On AI photos there is no proven gain. Rules written for Haiku do not carry over reliably to GPT-6 Luna and Gemini 3.5 Flash-Lite. Nor does the digit tree help the Decisions APIs of OpenAI and Google. [What we tested, learned and spent](EXPERIMENTS.md#the-answer--22-and-23-december-2026) is the first section of the experiment log, and the owner's report in Google Docs tells the same story. Nothing paid is running and nothing restarts by itself.

**RUSH has two pillars since 25 December.** All of the above is the first, *Learning*. The second is *Graduation & Escalation*: bring down the cost of decisions while the required quality is kept. Its test of 24 December is on record: on digits, a stronger judge that decides only where a cheap one is unsure came within 0.05 points of the stronger one alone, for 63% less ([README](README.md#graduation--escalation-know-when-to-pay-for-a-second-opinion), [all numbers](EXPERIMENTS.md#graduation--escalation-know-when-to-pay-for-a-second-opinion--24-december-2026)). On AI photos it saves less so far. On newer photos the designs that stay within 0.5 points of Opus save about 25%, and no mix of cheap judges without Anthropic models reaches Haiku alone ([stored answers, 25 December](#haiku-pairings-on-ai-photos)).

**Where everything is.**

| What | Where |
| --- | --- |
| The code that ran the studies | `main`. The [technical reference](docs/TECHNICAL-REFERENCE.md) explains it: map, judges, gate, trees, records, costs, known limits |
| The studies, step by step | `scripts/studies.json`, run by `scripts/run_study.py`. [Why each one looks as it does](docs/graph-vs-tree-rule.md) |
| Every answer, rule, tree and cost | On the machine that serves the site, in the `data` folder that the site reads: `studies/`, `experiments/`, `tree-experiments/`, `final-readings/` and `runs/` ([what each one holds](docs/TECHNICAL-REFERENCE.md#8-records)). Git has no copy of them |
| The image sets | On the same machine: the plans and manifests `MNIST-20000.*` and `GenAI-5760.*`, in the folder that holds `study.PLAN` ([how they were drawn](docs/TECHNICAL-REFERENCE.md#2-image-sets)). Git has no copy |
| Folders that must stay | The prepared release folders and the shared Python environment on that machine. The studies ran from them |
| Keys | `OPENAI_API_KEY`, `GEMINI_API_KEY` and `ANTHROPIC_API_KEY`, in an untracked `.env` on that machine. Never in Git, a pull request or a chat |
| Which provider does what | The drafter is OpenAI's GPT-6.3 Astra. The three labelers come from OpenAI, Google and Anthropic, and a study step names its own in `models`. The two Decisions APIs are OpenAI's and Google's |
| The site | A checkout of its own on that machine. A merge does not deploy. `GET /api/build-id` says which build is live, and each release needs the owner's yes |
| Paths, services and commands of that machine | `local-notes/` there, which Git ignores |

**Open branches.**

| Pull request | Branch, and where it goes | What it holds |
| --- | --- | --- |
| [49](https://github.com/attdobi/RUSH/pull/49) | `claude/project-thread-xmmus4` to `claude/project-thread-whtpy4`, whose own pull request (48) is on `main` since 23 December | A tree compiled from a pool of questions, a second look learned from right answers, and a small digit network for reference |
| [10](https://github.com/attdobi/RUSH/pull/10) | `claude/project-thread-e3gvoa` to `main` | Growth by purity, boosting and forests, from 21 December. Not brought up to date with `main` since |
| [5](https://github.com/attdobi/RUSH/pull/5) | `claude/project-thread-sm1qim` to `main` | A note on the research plan of 21 December, which is out of date |
| [1](https://github.com/attdobi/RUSH/pull/1) | `codex/labeling-workspace` to `main` | An earlier labeling workspace, a draft since November, not reviewed |

**Checking without spending.** The scripts that label, grow, read or run a study call no model unless they get `--live --allow-spend`. `python -m pytest -q tests` and `node --test tests/*.test.cjs` call no provider. [All commands](docs/TECHNICAL-REFERENCE.md#11-run-and-verify).

**The owner's rules for any next run.** The [standing decisions](#standing-decisions-set-by-the-project-owner) hold too.

- **The [rules for every experiment](docs/COORDINATION.md#experiment-rules)** come first: the simple, generic question as the start, [one request for every model](docs/COORDINATION.md#baseline-request) with thinking off, the loop with small batches, one method for every model, every departure agreed beforehand, no side test without asking, and labels from models on our own cards. The points below on the three paid labelers hold again when the owner wants paid labels.
- No paid call without the owner's word. After it, $60 a day.
- Every labeler labels every training, validation and final image: Claude Haiku 5.5, GPT-6 Luna and Gemini 3.5 Flash-Lite. Their majority is scored, and the drafter gets the images it gets wrong and those on which the vote is split. That is the standard run in the [README](README.md#the-standard-method-every-run-starts-cold).
- Only these three label. A dearer labeler, or any other change to the standard run, is asked about before the run, with its price.
- The simple question comes first, and every graph and tree is compared with it on the same images. Before growing anything, count how many mistakes it leaves.
- Digits and AI photos are two studies. No shared score and no ranking.
- The 10,000 official MNIST test digits are used. 8,500 of them were read in the test of 24 December, and the other 1,500 had been set aside for older tests. Never tune on them and never call them fresh.
- Every model gets a digit at [280 x 280 pixels](docs/image-size.md). Photos keep their size.
- Results go into the [table of hypotheses](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence), whichever way they point.

## What is left

There are [no paid labels for now](docs/COORDINATION.md#experiment-rules), so points 1 and 2 wait.

**1. Improve the decision quality of a group of labelers.** Planned, not started, and it needs the owner's word. The growth loops already take several labelers per step (`models` in `scripts/studies.json`) and then decide by their majority. A paid study that leaves out one of the three does not start ([pull request 48](https://github.com/attdobi/RUSH/pull/48), on `main`, not yet on the host). What the code still lacks:

- Split votes for the drafter in the wide search. It gets only images that the majority gets wrong in every reading.
- A final verdict on the majority vote. Today `--primary` names one labeler. The vote can be counted afterwards from `answers.json`.
- Smaller image sets. All three labelers together cost 14 times as much as Haiku alone, and most of that is Gemini. That is too much for sets of 20,000 digits ([what would have cost less](EXPERIMENTS.md#what-the-push-could-have-cost--23-december-2026)).

**2. Half-price readings.** [Pull request 48](https://github.com/attdobi/RUSH/pull/48) is on `main` since 23 December. No paid run has used its half-price readings yet. The first one should be a single judge pass on 50 images. The host gets this code with the next site release.

**3. A graph that grows faster.** The graphs of 23 December kept three changes at most, and [the records show why](EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026). The owner wants a setting for next time, with many more rules in several clusters. It is built: [`--clusters`](docs/TECHNICAL-REFERENCE.md#clusters) ([pull request 56](https://github.com/attdobi/RUSH/pull/56), on `main` since 23 December), off by default and tested without any paid call. To use it, add `"--clusters", "8"` to the `options` of a graph step in a new study. No run has used it, and a run needs the owner's word. On the AI photos of these runs it would find only [three to five clusters](EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026), because few mistakes are left there.

**4. Two faults in the checks of the growth loop, repaired.** The validation gate saw less change than there was, and a graph's later rules were compared with a lucky reading. Neither improved a final result. [What was found and what changed](#25-december-2026--is-the-logic-sound-a-check-against-the-stored-answers). The repair is on `main` since 25 December ([pull request 65](https://github.com/attdobi/RUSH/pull/65)), and no run has used it. The site's host has it since 25 December, 15:33 UTC. Start no growth run from a version without it. Since the same day a free test holds the graph to it: [a rule that does nothing has to score zero](#25-december-2026--a-rule-that-does-nothing-has-to-score-zero). It found the second fault at validation too, in a smaller form. That is repaired as well, at the owner's word, because it costs one more validation reading for each kept rule. The host does not have this last repair yet.

**5. Not to be continued.** The study of the Decisions APIs (`mnist-decisions`), which the owner wanted once, Gemini's open parts of the fourth rounds, the six nearest labeled digits as a rule of the graph, and the stopped studies of the first two rounds.

## The core idea

**Learn the rule, not the example.** Burn a hand on a stove and you don't learn "blue rings cause pain". You already know that fire causes heat and heat damages cells, so you don't test the neighbor's stove, turn your hand or try a campfire. The project owner calls this the core of RUSH: with strong priors, a labeler should learn a rule that holds from a few examples. [Priors and fundamental rules](docs/DESIGN-priors-and-fundamental-rules.md) has the reasoning, nine hypotheses and what the results show for each. That the graph will beat the tree is one of those hypotheses. On 23 December both beat the simple question on digits, and neither did on AI photos. With rules in words the two tied on digits, twice. The graph got ahead once, in a test in which it alone could show labeled digits, so that does not say which form is better.

## Read in this order

1. [AGENTS.md](AGENTS.md): repo rules, who owns which files, how to verify a change.
2. This file: status, branches, standing decisions, next steps. Then [docs/DESIGN-priors-and-fundamental-rules.md](docs/DESIGN-priors-and-fundamental-rules.md), the core idea and the hypotheses the experiments test.
3. [The answer of 22 and 23 December](EXPERIMENTS.md#the-answer--22-and-23-december-2026): the newest results, and the first section of the experiment log.
4. [EXPERIMENTS-AND-LEARNINGS.md](EXPERIMENTS-AND-LEARNINGS.md): every round-one run in one table, with its cost and result and whether the site shows it, and the ten lessons.
5. [docs/RESULTS-2026-12-22.md](docs/RESULTS-2026-12-22.md): what the 20 to 22 December studies found, pooled in one report. Then [docs/FINDINGS-round-one.md](docs/FINDINGS-round-one.md) for round one in detail.
6. [docs/TECHNICAL-REFERENCE.md](docs/TECHNICAL-REFERENCE.md): how the system works now, checked against the code. [docs/ARCHITECTURE-apo.md](docs/ARCHITECTURE-apo.md) and [docs/TECHNICAL-REPORT.md](docs/TECHNICAL-REPORT.md) are the historical versions.
7. [The tree versus graph story](docs/tree-vs-graph-story.md) tells the round-one tests as one argument, with figures and paired tests. One note is only on an open pull request, not on `main`: [the impurity growth handoff](https://github.com/attdobi/RUSH/blob/claude/project-thread-e3gvoa/docs/ai-handoff/HANDOFF-impurity-growth.md) (PR 10) covers purity growth, boosting and forests.
8. The handoff for your area in `docs/ai-handoff/`: `HANDOFF-decision-trees.md` for the tree arm and `HANDOFF-ui-design-system.md` for the site.

## AI photos and digits, two separate growth studies · 22 and 23 December 2026

**Two work streams.** Each area has its own start, result and next step. No score or conclusion covers both, neither waits for the other, and they may run at the same time. They share the growth loop, which is generic: [how both arms grow and how the winner is decided](docs/graph-vs-tree-rule.md), written before either ran.

**The experiments have ended, on the owner's word of 23 December: no more data collection.** No paid call of any kind, and nothing restarts by itself. [What we tested, learned and spent](EXPERIMENTS.md#the-answer--22-and-23-december-2026) is at the top of the experiment log, and [what is left](#what-is-left) at the top of this page.

| | AI photos | Digits |
| --- | --- | --- |
| Studies in `scripts/studies.json` | `genai-growth-3`, `genai-tree-4`, `genai-round-4` | `mnist-growth-3`, `mnist-tree-5`, `mnist-round-4`, and a tree below each round's graph (`mnist-graph-tree`, `mnist-graph-tree-4`) |
| Starting question | Is this image AI-generated (made by a generative image model) rather than a real photograph? | Review the image and return the digit in the image (0–9). |
| Who labeled while the policies grew | Claude Haiku 5.5, the one model whose decision quality we tried to improve. [How that differs from the standard run](EXPERIMENTS.md#the-standard-run-and-these-runs) | The same. Every digit at [280 x 280 pixels](docs/image-size.md) |
| Also compared with | Nobody, Haiku is the best model here | Gemini 3.5 Flash-Lite with the question alone, the best of five models at 280 pixels |
| Images | 5,760 training, 5,000 validation, 1,000 final. In the fourth round 5,760, 2,500 and 3,500 (`GenAI-5760.*`) | 20,000 training, 10,000 validation, three final sets of 5,000 (`MNIST-20000.*`) |
| Rules in words, ten images per request | **No proven gain.** [Graph 965, simple question 962 of 1,000](EXPERIMENTS.md#the-third-round-ai-photos--23-december-2026). [Another tree 963, the question 961](EXPERIMENTS.md#the-new-photo-tree--23-december-2026) | **Both beat the question, and tie.** [Graph 4,746, tree 4,740, simple question 4,695 of 5,000](EXPERIMENTS.md#the-third-round-digits--23-december-2026), [and on 5,000 others](EXPERIMENTS.md#the-new-digit-tree--23-december-2026) 4,751, 4,744 and 4,705 |
| Fourth round, one image per request | [Neither the graph nor the tree kept anything](EXPERIMENTS.md#the-fourth-round-ai-photos--23-december-2026). The question alone gets 3,433 of 3,500 | [Graph 4,866, tree 4,804, simple question 4,673 of 5,000](EXPERIMENTS.md#the-fourth-round-digits--23-december-2026). Only the graph could show labeled digits, so this does not say which form is better |
| [The other labelers with the same policies](EXPERIMENTS.md#what-the-labels-of-luna-and-gemini-taught-us) | Luna worse in all three comparisons, Gemini without a clear change. The majority vote: no clear change | Luna worse in five of six, Gemini better with the graph twice and worse with one tree. The majority vote: one clear gain of four, the tree of the first test, and the second test did not repeat it |
| [The Decisions APIs with the grown trees](EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree) | OpenAI's 856 with the simple question, 758 with the graph, 816 with the tree, of 1,000. Google's 865, 862 and 884 | OpenAI's 4,636 with the simple question and 3,916 with the tree, of 5,000. Google's 4,758 and 4,742, no clear change |
| Beside the two studies | [Four runs on newer photos](EXPERIMENTS.md#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026) in which Claude Sonnet 5.6 or Opus 5.6 labeled (`genai-pairs`, `genai-second-reader`, `genai-readers`, `genai-pairs-2`) | |
| Never finished, and not to be continued | Gemini's part of `genai-round-4` | Gemini's part of `mnist-round-4` and `mnist-graph-tree`, and most of the two Decisions models' part of `mnist-growth-3` and `mnist-tree-5`. The [six nearest labeled digits](docs/graph-vs-tree-rule.md#digits-the-nearest-labeled-digits-join-the-graph) as a rule of the graph, designed and not built |

**The first round was stopped by the owner** at 02:44 UTC on 23 December: a digit graph with one rule, a digit tree with nothing, and nothing for Luna on photos ([results](EXPERIMENTS.md#the-two-growth-studies--22-and-23-december-2026)). The owner wanted a really grown graph and tree in both areas, fast, and allowed up to $1,000 for it. The site must not break. **The second round was stopped by us** at 05:25 UTC, before its final reading: one rule for each graph, three questions for the digit tree, nothing for the photo tree. It showed [what held growth back](docs/graph-vs-tree-rule.md#the-second-loop), and the third round has that fixed. The studies run from prepared release folders that are not live. Leave those folders and the shared Python environment in place. If an account runs empty, a run waits up to half an hour for it to be topped up.

**What each one must answer,** against the simple question: does growing a graph help, does a tree improve recall and false alarms within the 0.03 tolerances, and which of the two is better? That the graph should win because of its priors is a hypothesis, and these runs cannot show why one wins. The benchmark stays sealed.

**The start.** A cold start is one simple question that shows a reasonable understanding of the area, and it is also the baseline. Judges, graph, tree and Decisions models get it word for word. The [baseline](EXPERIMENTS.md#baseline-on-1000-images--22-december-2026) with these questions is done ($3.29). The hidden-rule test, which had another question, was [stopped and dropped](EXPERIMENTS.md#hidden-rule-test--stopped-on-22-december-2026).

**Spending.** [$966.09 is spent](EXPERIMENTS.md#what-the-whole-push-cost--22-and-23-december-2026) of the $1,000 that the owner allowed for this push: $625.60 for the two studies, $153.01 for the runs with Sonnet and Opus, $180.27 for tests beside the runs, the rest for the baseline and a dropped test. After that count came [two readings of 271 digits](EXPERIMENTS.md#the-second-round--23-december-2026) for $0.15 and [the Decisions APIs on the digit tree](EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree) for $3.03. No paid call follows without the owner's word. If there is one, $60 a day counts again. Only the three cheap labelers label. A dearer one is the owner's decision, asked for before the run with its price. Before planning a paid run, read [what the push could have cost](EXPERIMENTS.md#what-the-push-could-have-cost--23-december-2026).

**Every model gets a digit at 280 x 280 pixels,** the owner's decision of 23 December and one fixed rule for all MNIST work. A 28-pixel digit is a single visual token for Haiku, and with a rule in the prompt it gave some digits the answer of the picture before. All five models together read the large digits better, Luna as a judge reads them worse. [Tokens and numbers for every model](docs/image-size.md). Photos keep their own size. Digit scores from before that decision are for other sizes, so always name the size next to a digit score.

**How a study runs.** From a prepared release folder that is not live, started with `tools/start_study.py` on the machine that hosts the site. A running study survives a restart of the web server. A study that stops early goes on with `--resume`, from the same folder or a later one with the same steps. The stopped studies of the first two rounds cannot go on, because their steps have changed.

**What a study needs.** The site needs a release with this code. A study runs everything from that release, the judge worker too. The service checkout only supplies data, settings and Python. The image sets `GenAI-5760.*` and `MNIST-20000.*` go in the folder that holds `study.PLAN`. A study without its files shows as not ready and cannot start. `run_study.py`, `studies.json`, `run_zero_shot_baseline.py` and `run_experiment.py` must sit in one folder. The first rule a new area keeps creates that area's folder, so the data checkout's `policy-graph/` must be writable by the site's user.

**Refused photos.** Gemini answers `PROHIBITED_CONTENT` for some harmless face portraits and drops the whole request of ten with them. It is not a prompt or safety setting: both photos were refused again with every adjustable filter off, and on 3.1 Flash-Lite. The judge worker now splits a refused group until the photo is alone. Expect a few in every large set. They stay in the set and count as unanswered.

**Who does what.** Experiments and their code: thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48 and 56, both on `main`). Site pages, everything in `web/` and releases: thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`. Claude Duet reviews independently and only reads. Its findings and what we did about them are in the notes log.

## MNIST trees enabled · 22 December 2026

**Polishing handoff.** Start with **MNIST digits → Prompt lab → Tree**. The stable preview link is `?demo=mnist&tree=mnist-start#policy-tree`. Keep the diagram first and the selected details below. The preview is explicitly unscored. History stays accessible from the picker. Use [the tree protocol](docs/standard-growth.md#mnist-tree-growth) and [experiment status](EXPERIMENTS.md) when writing the results.

* The GenAI and MNIST graph protocol is unchanged. The separate tree and forest drivers now accept the direct MNIST digit choice on both Decisions routers. The choice root has depth one, ten outputs and no learned rules. Each accepted yes/no split refines a leaf. The first split faces the regular gate. Boosting and the optional model-based forest merger remain binary-only.
* Preserve the exact direct question and ten answer labels. The initial choice is sent alone. Read the provider’s selected digit and preserve the complete distribution and confidence separately. An unusable choice stops scoring. A valid panel disagreement is recorded as a tie. Review each router separately before interpreting a combined panel.
* The new `cycles[].validation_panel` readings include every validation image. The original decision paths supply the first pass. The extra readings explain selection. The historical system metric may exclude undecided cases. The step-zero comparison must keep the same denominator. The protected benchmark remains closed.
* No new paid evidence. A rehearsal with offline routers and a separate synthetic learned correction verified the plumbing. The next research step after polishing is to run each Decisions router from the same direct root and frozen split. Record validation deltas and cost before drawing conclusions. Public merges and hosted build IDs have separate records.

## Standard starts and the baseline comparison · 22 December 2026

**Start every new study from the task.** [Current experiments](EXPERIMENTS.md) records the evidence. [Standard growth](docs/standard-growth.md) documents the data roles, diagram, defaults, checks and remaining limitations. This entry supersedes older guidance about chaining runs, warm starts and the first-split exception.

* GenAI and MNIST KGs start from `v0.0`, one question with no edges. The ten digit options are outputs. The project owner identifies `v0.1` as a round-one AI draft. A saved version in Prompt lab is for inspection. Dry KG runs also default to the question. Specify an older version only to reproduce history offline.
* The web launcher, dispatch guard and KG worker enforce the start. Hosted presets use 80 training images for GenAI or 200 for MNIST and 200 separate fixed validation images. Verified schedules also constrain custom settings. Missing or altered seed files and plans stop launch. Check the manifest and historical roles whenever extending the pool. Do not silently substitute another plan.
* Record step 0 before any proposal. The brief judge response includes a label, confidence and a short visual cue. Each step tests one rule using up to ten misalignments and five correct training images. The drafter sees the prior outcomes within this run. The metric gate checks recall and FPR against the incumbent and start. Preserve ten-image groups on recheck. F1 alone can hide an increase in false alarms.
* Run history reads first-pass `cycles[].validation_panel` on the same validation set and panel. Gate rechecks belong to the iteration record. No accepted edit means zero change by construction. The published GenAI 21 and MNIST 15 comparisons appear separately from older run records. Their historical scores remain development evidence. Neither establishes a gain from prompt optimization.
* GenAI trees, boosted models and forests start with the direct Decisions question and require a development-only plan for live growth. The root has depth one and zero learned splits. Forest readout and reanalysis respect the plan. The subsequent MNIST update above enables the ten-way root. The hosted Run tab starts KGs. Tree experiments use their own drivers.

No new paid study ran. The protected benchmark remains unscored. A fresh start prevents a prior policy entering the next study. It cannot undo repeated validation selection. Freeze the method and use independent test data for final claims. The public merge and the hosted build are separate releases.

## Prompt lab and Results · 22 December 2026

The graph opens the latest saved map unless the reader chooses a run. GenAI v5.3 came from run 5 and MNIST v9.2 from run 9. Both began at round-one v0.1. The new simple-prompt runs (GenAI 21, MNIST 15) kept zero rules. Results separates their scores from the older maps. GenAI Tree opens the four-round Luna run. Its initial leaf predicted AI for every image. One split survived. Direct questions were scored separately.

Results shows the paired validation checks, training mistakes seen by the drafter, earlier outcomes included in each step and estimated costs. Open Study notes for the detailed plots. Traces uses the existing authenticated download account. Only the three training galleries can be served. Keep the files outside the web root and out of Git.

## Tree growth and larger cold starts · 21 December 2026

[Run card](docs/tree-growth.md) · [Tree comparisons](web/tree-study.json) · [GenAI 21](web/cold-expanded.json) · [MNIST 15](web/digit-expanded.json) · [Difficulty counts](web/training-impact.json).

The direct Decisions question beat the learned tree for both routers on these development images. Choosing 12 uncertain examples surfaced more training errors. Luna's new split also produced 40 more false alarms than its random alternative. Gemini kept no split. Keep the direct baseline. The historical first-split exception is restricted to offline comparisons. Later splits still face both rate gates. Both larger graph runs kept zero rules.

Use the revised role plans. Prior image aliases crossed training and validation roles across historical runs. The hosted GenAI preset checks the strict 80/200 fingerprint and fails closed. The larger 200/200 studies used the offline driver. Development validation is reused. Leave the protected benchmark sealed. Training image traces remain private. Difficulty and observed fixes or losses are descriptive only. Golden labels and objective weights are unchanged.

## Simple base prompt and cold starts · 21 December 2026

[Findings and plot](docs/cold-start.md) · [GenAI 19](web/cold-start.json) · [GenAI 20](web/cold-wide.json) · [MNIST 14](web/digit-start.json) · [Drafter feedback](web/drafter-memory.json). The two datasets have separate Graph views in Prompt Lab. Dashed branches show unapproved drafts. Select a rule to see the exact text and paired validation results. Select a judge to inspect costs and, on MNIST, the confusion matrix. The older graph explorer is historical. Judge and Drafter include GenAI prompt comparisons and the feedback experiment.

Both v0.0 seeds start with no visual rules. The three standard judges use ten images per full request, a forced choice, confidence and a visible cue capped at 25 stored tokens. The drafter gets at most ten errors or disagreements plus five correct controls, with images, votes, labels and prior gate feedback. It proposes one relationship and exception. The worker constructs and checks the graph. The metric gate tracks recall and FPR separately. A higher F1 can hide more false alarms, particularly costly at low prevalence.

GenAI 19 and 20 had 12 proposals combined, three training wins and no retained rule. MNIST 14 had two training wins, also zero retained. Luna led MNIST with 193/200. Haiku led GenAI 20 with 98% recall and 4% FPR. The drafter feedback pilot tied. The protected benchmark stayed closed. Keep the gate fixed. The next tree test needs matched direct controls. The existing tree router asks several questions about a single image per call, so check grouping before comparing with ten-image KG requests.

On installations with the frozen study plan, Run offers the GenAI cold-start preset. MNIST 14 used the CLI. The hosted MNIST defaults are unchanged. At handoff the public changes are ready for review and the separate site release is pending. Check the site build before inferring deployment from the public branch.

## GenAI judge prompt audit · 21 December 2026

[Findings](docs/genai-judge-prompts.md) · [Aggregate audit](web/luna-audit.json) · [Templates](web/judge-prompts.json). Open Prompt Lab → Judge to compare instructions, model scores, panel results and cache controls. Prompt Lab → Drafter covers runs 14–16 and separates the historical instructions from the proposed revision. The graph picker marks the run that produced the viewed version separately from the selected run. A rejected draft does not create a retained version.

The detailed prompt cut Luna recall from 77% without a graph to 39% with v0.1. Explicit short KG instructions gave 78% and a repeat gave 74%. Their FPRs were 4%, 1%, 4% and 3%, respectively. Removing cache reads gave just 42% recall on the detailed prompt. All standard requests ended normally. The three-reader panel moved from 70% recall / 1% FPR to 94% / 1% and then 91% / 3%. The plain question got 95% / 4%. No score proves a benefit from learned rules. All 5,400 labels reuse 200 development images. The protected benchmark stayed closed. Total estimated cost was $1.1870.

New GenAI web studies use `kg-label-v1` with majority errors first. The three supported readers see the KG once per batch. They return the image ID and one label without rule citations or confidence. Malformed answers stay missing. Choose Detailed in custom settings for node attribution. Existing API and CLI clients that omit the prompt version keep the historical behavior. The new opt-in contrastive writer marks paired mistakes and correct controls, separates feedback and allows a pair to suggest a rule. Only its input construction has been tested. The numerical gate still evaluates recall and FPR independently. Next measure targeted edits against unchanged readings with one frozen judge template and grouped rechecks. Do not use the benchmark for this.

## Mixed versus focused GenAI training · 21 December 2026

**[Report and limitations](docs/focused-batches.md)** · [Figure](docs/focused-batches.svg) · [Aggregate evidence](web/focused-batches.json). Fresh runs 15 and 16 used the same 80 training images once each and the same 200 development validation images. The focused schedule paired ten prior training misses by visual challenge and prioritized correct controls. It sent three edits to validation versus one for the original mixed schedule. All four lost recall without an FPR reduction on recheck. Both runs ended at v0.1. Neither used the protected benchmark. Estimated cost $5.5422, including all 46 judging passes and both writer ledgers.

The identical starting policy disagreed on nine images across two readings. Luna was dropped from selecting writer examples in mixed steps 3–5 after predicting one class on 15 of 16 images. All three judges scored both runs. Eight unmatched Luna replies in the last recheck of focused step 4 included one scored case. Its earlier votes agreed. Both possible third votes leave every majority unchanged. Keep the original evidence. The study was exploratory and combines regrouping, prioritization and control selection. The next proposed experiment marks paired mistakes explicitly in the writer prompt and adds unchanged-policy training checks.

**Release record.** Branch `codex/focus-training-batches` from `500a954`, implementation `c0468a8`. The new private training schedule is opt-in via `scripts/run_experiment.py` and `pipeline/experiment/focused_training.py`. It preserves the existing split and default behavior. Changes cover the selector, offline audit builders, GenAI report and chart, Run and Findings links, audit inventory, experiment log, plan, README and tests. The schedule and per-image records stay private. The aggregate route is `?demo=genai#focused-batches`. Verified 1,808 Python tests with three private-fixture skips, 85 web tests, foundation and sampler checks, plus read-only desktop and phone previews and delayed loads. The prior growth report regenerated unchanged. This handoff precedes the hosted release. Verify the public download and site after deployment.

## GenAI graph growth · 21 December 2026

**[Run 14 and the cumulative replay](docs/kg-growth.md)** · [Plot](docs/kg-growth.svg) · [Aggregate report](web/kg-growth.json). In five batches of 16, Astra saw the 10 panel mistakes first within their respective batches, 22 other splits and 25 unanimous controls. The writer had image and text evidence with feedback from earlier steps. One of ten drafts failed structural checks. One of nine scored drafts improved training. After rechecks it reduced recall by two points without reducing FPR. No edit survived, so the final version remains v0.1. Reusing the starting score is intentional.

The separate replay applied one proposal per batch without promotion. It grew from 17 nodes and 30 links to 20 nodes and 33 links. Mean recall across three paired readings rose from 69.7% to 70.3% while FPR rose from 1% to 3%. Majority voting across readings gave 71% → 70% recall and 1% → 3% FPR. Do not treat the 200 reused development images as a fresh benchmark. The protected set stayed closed. The estimated $4.3352 includes one full replacement for a pass with eight unmatched image IDs. All 30 judging pass IDs and the parent ID are in the experiment log.

**Release handoff.** Branch `codex/measure-kg-growth`, implementation `c14be18`, base `3fd538d`. The two offline scripts build the report from private records and reconstruct the proposed edits separately. Changes cover the README, experiment plan and log, study notes and plot, GenAI Findings, Run link, audit inventory, browser checks and Python and JavaScript tests. The site route is `?demo=genai#kg-growth`. Local checks passed for the foundation, sampler, 80 web tests and read-only phone and desktop previews, including delayed report loading. The isolated suite passed 1,761 tests with three private-fixture skips. This entry precedes the separate hosted release. Verify the build and report after deployment. The site exposes aggregate evidence only. It does not install the replay policy.

**Next test.** Group recurring majority errors with matched correct controls, then compare against mixed batches at equal cost. Hold the two rate gates fixed. Keep the protected benchmark for a frozen final comparison.

## Dashed paths on the two-rate plots · 21 December 2026

The dashed line in [GenAI Findings](docs/rule-study.md) follows proposal order from the starting point. All six drafts independently changed v0.1. In Run and Audit, the dashed path follows scored iterations in order, including rejected proposals, and stops at unmeasured steps. Gain labels still compare the actual parent with the retained edit. No new scoring or billing.

## One-rule GenAI comparison · 21 December 2026

[Results and plot](docs/rule-study.md) · [Aggregate report](web/rule-study.json) · [Training options](docs/drafter-and-gate.md). All 18 independent proposals passed structural checks after three format repairs. All selected images led the edited conditions at 73% recall and 1.5% FPR. The starting KG averaged 74% and 1.33% over three readings. No repeatable gain, adoption or benchmark access. The separate eight-image follow-up added one majority error and seven split votes across two larger batches. All 31 passes were complete. Estimated total for this study including the follow-up was $10.2457.

New custom GenAI jobs use up to ten difficult and five correct examples with images, majority mistakes first and one rule per batch. Lower either limit or choose four images or scaled sampling for cost tests. These defaults are a research choice. The replay kept the original training selections. It did not test the new ranking or grow a cumulative KG. Historical presets and CLI defaults are unchanged. The numerical gate still tracks recall and false positives independently. F1 can rise while false alarms worsen.

**Next.** Run a short gated sequence under frozen settings. Review repeated unchanged controls, per-reader rates and the largest retained changes against their actual parents. Keep protected evaluation closed. The separate website release record tracks deployment.

## Automatic graph checks and GenAI training images · 21 December 2026

**[Study, limitations and plots](docs/anchor-study.md)** · [aggregate data](web/anchor-study.json). Four-image drafts cost $0.186 versus $0.254 for all selected images, based on recorded token usage. On the three complete steps they averaged 74.7% recall and 1.0% false positives. The larger selection averaged 73.3% and 1.3%. One step drove the difference. The seven rejected drafts all changed the authentic-photo header. Both steps from the 40-image training batches are missing from the paired results. Do not generalize or change the default from this sample.

**Implementation.** Check each clipped edit before scoring, validate stacked edits and verify proposals at adoption. New graph nodes must declare valid relationships. Existing nodes have immutable metadata. The worker asks for Markdown bodies and supplies the original header. The separate six-request body check passed on all six with no further judgments. This is structural evidence only. The guard covers typed graphs. Initial imports and unstructured Markdown retain their prior behavior.

**Original follow-up, now covered above.** Repeat the comparison with this format in all three conditions, independent writer draws and the same unchanged controls. Keep ten images per judge call and unchanged recall/FPR thresholds. No policy changes or protected evaluation occurred. Estimated follow-up cost $7.4455. See the ledger for 11 scored drafts and two controls.

## GenAI writer images and original groups · 21 December 2026

**Development results.** [Six pairs, costs and plots](docs/repeatability.md) and [public aggregates](web/repeatability.json). On the same 200 validation examples, text → images moved panel recall from 71.7% to 74.0% and false positives from 2.0% to 1.7%. Both run 12 step 2 drafts and the original candidate included a comment naming a judge. Without this pair, recall moved 72.6% → 73.2% and false positives held at 1.8%. A fresh writer call adds about $0.109 with images under matched caching. The full follow-up cost an estimated $5.125 including one incomplete pass and its replacement. No benchmark, adoption or new policy version.

**Rechecks.** Repeating the unchanged graph changed 12–16 majority decisions out of 200 between readings. Preserving the original groups gave two net fixes and zero in steps 2 and 3. Neither met the evidence threshold. Keep the current recall and false positive limits and ten images per judge request. Custom fixed validation can now opt in to `gate_reask_original_groups`. It rescores only changes in panel correctness, logs the extra context and costs more. The fixed schedules stay unchanged.

**Follow-up complete.** See the new automatic graph checks and focused training image comparison above.

## GenAI KG training and Haiku replies · 21 December 2026

**[Runs 12 and 13](docs/kg-schedules.md) are complete.** The two schedules used the same 80 training images in order, the same separate 200 validation images and groups of up to ten per API request. Four batches of 20 produced two proposals that passed training. Neither passed validation. Both proposals from two batches of 40 stopped in training. Each run retained KG v0.1. The unedited starting policies already differed on 13 decisions. The benchmark stayed sealed.

**Reliability.** Grouped and single Haiku 5.5 judgments now use a constrained response schema with active labels. A standalone repeat of the same 20 groups returned 200 of 200 usable votes. Across that check and the learning runs, Haiku returned 1,440 of 1,440. Original failure text was unavailable. Fixed failure categories now distinguish incomplete replies and missing arrays. All six drafts included challenging and correct training images, text and votes. Later steps received edit feedback. See [the ledger](EXPERIMENTS-AND-LEARNINGS.md) and Results → GenAI → Findings for per-step outcomes and the [aggregate download](web/kg-schedules.json).

**Follow-up complete.** See the original-group comparison above. The earlier rechecks grouped 15 changed cases into calls of ten and five.

## Three judges and images per request · 21 December 2026

**First request-size study complete.** [GenAI validation findings](docs/image-batching.md) cover four passes on the same 200 development images with KG v0.1. Keep 10 for all three judges. At 20, total cost fell 22% but majority recall fell outside the prespecified margin. Three unreadable Haiku replies in round 2 at 10 caused 30 missing votes and 12 images without a majority. Among the 188 with majorities at both sizes, batches of 10 caught 71 of 91 AI images and batches of 20 caught 64. The benchmark stayed sealed. No policy updates were attempted.

**Cache behavior.** In a separate three-call check on 30 of those images, an explicit boundary after the shared text let hosted Luna read 6,838 cached tokens on each of two new groups. The four earlier passes used implicit caching. All five runs cost an estimated $0.78069 combined. See [aggregate data](web/image-batching.json) and Results → GenAI findings.

**Earlier interruption.** Run 11 stopped during starting-policy validation, before any training. No benchmark was requested. The [run ledger](EXPERIMENTS-AND-LEARNINGS.md) reports $0.4458 from the child logs, including two rejected Haiku replies. The interrupted parent had no completed pass to total. Exclude this attempt from quality comparisons.

**Run → Custom settings → Images per API request** sets independent limits for OpenAI, Google Gemini and Anthropic Claude. The KG default and both fixed GenAI schedules use 10. The three judges were GPT-6 Luna low, Gemini 3.1 Flash-Lite and Claude Haiku 5.5 low (3.5 Flash-Lite replaced 3.1 on 22 December). Each judge processes the full pass. A provider can reuse the policy prefix, but batched judges never reuse saved answers. Open the request section in new run histories to see observed request sizes, cache usage and costs. Old records retain their original settings.

**Request limits.** Keep 10 for all three. In the separate fixed-policy comparison, Luna alone gained seven catches with one extra false alarm at 20 in each round. Keep any future change of grouping separate from the test of policy edits.

## MNIST digit errors · 21 December 2026

**Live at 16:46:23 UTC.** Build `20261221-1646-8cf5` adds a confusion matrix below the two-axis plot in **Run** and **Prompt lab → Audit**. The [web guide](docs/web-app-guide.md#see-which-mnist-digits-were-confused) explains rows, columns and undecided votes. Select a reader and a scored iteration to see its initial validation counts. A rejected proposal can have a reading without becoming the final policy.

In run 13 the start and iteration 3 had the same two wrong predictions. One 1 was read as 7 and one 8 as 6. Correct answers went from 89 to 90 while undecided votes fell from 9 to 8. The proposal was dropped. The matrix uses the saved first reading, so repeat votes or changes in which images count can make gate rates differ. No protected test data enters this view.

## Tree selection and error rates · 21 December 2026

**Live at 16:38:24 UTC.** Build `20261221-1638-6e2d` keeps tree questions and leaves in place on tap, including a sideways pan. Read the selected details below the diagram on phones and beside it on desktop. In **Run** and **Prompt lab → Audit**, each axis fits the measured rates independently. Open **Axis ranges** for percent limits, **Auto** per axis, **Show 0–100%** or **Reset** for both axes. A change of run or reader restores Auto. See the [web guide](docs/web-app-guide.md#inspect-small-changes-in-error-rates).

GenAI run 6 had zero panel FPR at every plotted point. The old collision handling moved nearby points sideways. The chart now moves only a crowded label and draws a line to its measurement. The table follows the selected reader. Scale changes have no effect on model scores or decisions.

## Hosted graph experiments and Prompt lab · 21 December 2026

**Live at 16:12:29 UTC.** Build `20261221-1612-ff89` runs the current knowledge graph worker from **Run**. Both dataset endpoints advertise `recall_fpr`, with separate recall and false positive rate limits of three percentage points and a one-image minimum. One rate must improve. The other must stay within tolerance against the previous and starting policies. Rechecks bypass the label cache. Macro F1 is available for legacy comparisons because a gain can hide a rise in false alarms and wrongful removals in trust and safety. Cost and time are recorded and remain future objectives. The numerical rule is binding in metric and veto modes. Critic-only and off are experimental overrides.

**What to open.** In Prompt lab the selected run shows the final version it kept. MNIST run 13 kept v0.1. The v9.2 edit came from run 9, iteration 2. The number identifies a saved edit and says nothing about quality. The tree explains multiple paths to the same digit. **Results → Findings → December records** inventoried 45 IDs that day, including 14 full trials, 21 summaries, eight log-only entries and two stopped runs. It now lists 391, of which 323 are scoring passes inside runs. One-offs without IDs remain explicitly separate. Tree and forest launch controls remain future work.

**Next research step (done).** The [fixed development schedules](docs/experiment-plan.md) ran later that day as [runs 12 and 13](docs/kg-schedules.md) and kept no rule. Both started with KG v0.1 to compare retained versus starting instructions for each reader. The two presets appeared on the GenAI endpoint only. Dry runs confirmed identical training order. The historical pilot and these dry runs establish no repeatable improvement from prompt edits. The source families overlap. Keep the protected benchmark closed until prompts, readers, cutoffs and analysis are frozen.

## Learning follow-up · 21 December 2026

**Live since 15:36 UTC, PR 22.** Build `20261221-1536-dc86` shows the separate effect on each model in development run 8. Analysis reconstructed every panel comparison from the saved votes after selective rechecks. Iteration 5 improved one reader and harmed the other while leaving the panel unchanged. A policy that clarifies a boundary should help across readers. That hypothesis still needs independent readers and blinded human evaluation.

**Start with the [experiment plan](docs/experiment-plan.md).** The main comparison is retained versus starting policy for the same reader. A direct question, a cutoff change, a tree and subgraph routing each need separate controls. See the [drafter and gate investigation](docs/drafter-and-gate.md) and [aggregate evidence](web/apo-comparison.json). The pilot has not established a repeatable learning gain.

**Development only.** The repeatedly read pilot sets are exploratory. The fresh protected evaluation stays closed until policies and comparisons are frozen. Run 8 completed all five training cycles and was stopped before the scheduled benchmark read. No benchmark job launched for it. Four proposals reached validation and the numerical check rejected all four. GPT-5.5 agreed each time. No reviewer veto, no threshold change. The paired tree pilots kept zero splits. Estimated total across all three runs was $4.44. Keep raw transcripts, images, split lists and private document links local.

**Next training comparison (since run as [runs 12 and 13](docs/kg-schedules.md)).** The archived roles across 23 runs reveal crossovers. The replacement GenAI development plan, fingerprint `a018fbd7046646e8e1d03f32671b15afb44a5acfcbf715c697cf2c1bffcf90a9`, excludes them. It uses 80 training images and 200 validation images, with four groups of 20 or two of 40 in matching order. The KG and tree drivers refuse benchmark scoring on this plan. Check near duplicates and group by source before any confirmatory study. The later 16:12 release replaced that hosted F1 worker.

## Decisions follow-up · 21 December 2026

**Live since 2026-12-21 14:56 UTC.** Build `20261221-1456-6a02` includes PRs 15, 19 and 20 plus the four one-question controls and the cutoff explanation. All 64 public web assets matched the release. Both dataset pages passed the public browser checks. The hosted launcher remains on the older worker.

**Latest code.** Start with [the eight-run audit](docs/decisions-audit.md), [the threshold replay](docs/zero-shot-baseline.md) and [how the tree and graph grow](docs/DESIGN-impurity-guided-growth.md). Code from PRs 10 and 16 was integrated selectively on top of PR 19. Compare outstanding diffs before bringing any further work over from those branches. The notes below marked 06:00 describe the earlier state.

**Site.** Results → Findings has separate pages for GenAI images and MNIST digits. Inspect runs shows aggregates and links to replay code. All eight follow-up runs were started separately. They do not change the hosted job launcher. That worker still uses the older F1 gate. The interface reports the worker’s gate. The current command-line optimizers use the recall and false positive gates.

**Experiment boundaries.** Tune on the 100-image development gate only. The reused 200-image benchmark is exploratory. The fresh final evaluation remains locked. A fall in either error rate can hide a rise in the other when summarized by F1. Show misses (1 − recall) against false positives with lower left as the goal, annotate the rule at each step, and retain the separate checks against the previous and starting policies. Keep the default 0.03 absolute tolerance with a one-item floor. Do not relax the paired flip check based on these replays.

**Open work.** Make the current launcher record new runs on the site, retain audit records for historical one-off checks, and test the optional Haiku vote on fresh development data. Check the reliability of Gemini chat parsing before interpreting small routing gains. Local accelerators stay opt-in.

## Historical status (21 December 2026, 06:00 UTC)

**Live on the site.** Build `20261221-0147-f17f` (PR 13 at `054f241`), live since 01:47 UTC. Rollback: `20261220-2306-c8d9`. It has the new look; the Prompt lab (graph with its growth strip, decision tree, many trees and their merge, learning sandbox, audit trail, judge prompt); the Findings page, with each finding linked to its run; the plot of missed against false positives with the key rule behind each step; and the stove example on About. Runs on the site: the 20 December graph and tree runs, and the five-tree MNIST forest since 03:25 UTC. Finished runs publish every 15 minutes. A new build goes live only with the owner's word.

**On `main`, not live.** PR 15 (site) merged at 05:51 UTC on 21 December and goes live with the next release, on the owner's go. It adds a Findings figure comparing tree, graph and one plain question on quality, cost and time, plus the story, a models table, the chat judges with no policy and the deeper MNIST tree, and run links that open the run. These notes (PR 14) merged at the same time.

**On `main`, not used by the site's Run page.** PR 7 (which carried PR 3) merged at 03:32 UTC on 21 December. It brought the tree arm, the split plans, the recall and FPR gate with the flip check and re-asks, the drafter fixes, stacked drafts, the MNIST graph arm, the Decisions API read-outs and cascade, the routed sub-graph and the speed note. The Run page still starts the July runner with the F1 gate.

**Built, not live** (open PRs):
- PR 16: the plain-question baseline (`scripts/run_zero_shot_baseline.py`, `pipeline/providers/decisions.py`, `docs/zero-shot-baseline.md`); the story and its figures (`docs/tree-vs-graph-story.md`, `scripts/plot_tree_vs_graph.py`, `docs/data/tree-vs-graph.comparison.json`); and the graph arm at 8 calls in flight.
- PR 10: purity-guided growth, boosted question trees, forests and merges, the cue bank, the shortcut check, one call shape from screen to gate, a lane per judge (4.8 times faster), stops on provider errors, the Gemini Decision 2 reader, and Astra as the default tree drafter.
- PR 12: the priors note (docs only). Merged since, on 22 December.

**Not built:**
- The first gap: the Run page does not start graph, tree, boosted or forest runs on the current code, and one-off checks are not saved as site records. That covers the plain question, chat judges with no policy, Decisions read-outs, call shape, the third judge, images per call and Luna with reasoning off.
- A third judge or a confidence-weighted tie-break; the cue bank for the graph arm; the first cycle's start as the anchor across chained cycles, and credit for each rule inside a stack.
- A proposal funnel for the tree arms; the three accounting fixes; validation sets of 500 to 1,000 images; isolation-forest mining of hard items; stronger protection for paid runs started from the public site.

## Pull requests at 06:00 UTC

| PR | Branch | State | What it holds |
| --- | --- | --- | --- |
| 7, 3 | `claude/project-thread-8i5h30`, `claude/project-thread-3uzc1s` | merged 21 Dec 03:32 UTC | Tree arm, recall and FPR gate, drafter fixes, stacked drafts, MNIST graph arm, Decisions read-outs; runbook `docs/runbook-tree-vs-graph.md` |
| 16 | `claude/project-thread-8i5h30` | open, tip `cdef3d3` | Plain-question baseline, story and figures, graph arm concurrency |
| 10 | `claude/project-thread-e3gvoa` | open, tip `c889e57` | Purity growth, boosting, forests, cue bank, shortcut check, lanes per judge, Gemini Decision 2 reader |
| 15 | `claude/project-thread-q6v8xe` | merged 21 Dec 05:51 UTC, not released | Site: tree against graph against the plain question, story, models table |
| 12 | `claude/project-thread-753lba` | merged 22 Dec 18:12 UTC (`fee9559`) | Priors and fundamental rules note |
| 5 | `claude/project-thread-sm1qim` | open | Research plan note |
| 1 | `codex/labeling-workspace` | draft since November | Earlier Codex labeling workspace, not reviewed |
| 14 | `claude/project-thread-9sqwn2` | merged 21 Dec | These notes, EXPERIMENTS-AND-LEARNINGS.md, findings, architecture (docs only) |
| 2, 4, 6, 8, 9, 11, 13 | | merged | Model catalog, site redesign, Prompt lab, Findings page, web app guide |

Start new work from the latest `main`. Preserve other branches. A merge and a site deployment are separate events.

## How to run things

- Set up as in the [README](README.md) Quickstart. Tests: `python -m pytest -q tests`; site unit tests: `node --test tests/*.test.cjs`.
- Every experiment script is a dry run unless it gets `--live --allow-spend`. Tree arms take `--estimate`. Fake judges (`pipeline/tree/simulate.py`, the graph loop's dry judges) are rehearsals, not measurements.
- With the full source images on disk, set `RUSH_PORTABLE=1`, or the committed GenAI split plan fails to load. Point `RUSH_DB_URL` at a scratch database for test runs.
- Current commands are in the [technical reference](docs/TECHNICAL-REFERENCE.md#11-run-and-verify). Round-one commands are in `docs/runbook-tree-vs-graph.md` (graph and tree arms, Decisions read-outs) and `docs/zero-shot-baseline.md` (plain question). `scripts/run_tree_forest.py` and `scripts/run_tree_experiment.py --mode boost` describe their own options. For an offline check of the three-judge settings, run `python -m pytest -q tests/test_study_schedule.py tests/test_experiment_batching.py tests/test_provider_image_batches.py`. The hosted GenAI study menu owns the fixed panel, frozen split and launch settings. Avoid the old benchmark commands during development.

- The GenAI seed tree (`data/seed-trees/Generative_AI.v0.1.tree.json`) is not committed. Build it from the v0.1 bundle with `scripts/compile_policy_tree.py`. The MNIST plain-question seed tree (`data/seed-trees/MNIST_Digits.direct-question.tree.json`) and its 500/1,000/200 split plan (`data/split-plans/MNIST_Digits.seed42.fit500.gate1000.val200.json`) are committed.
- **No paid experiment is running at handoff.** Do not restart an interrupted job automatically. Use the approved budget and the web launcher for learning runs. Validation-only comparisons use the same worker directly to keep training disabled. Keep keys in the environment.

## Standing decisions (set by the project owner)

- **Learn the rule, not the example (core principle, 20 and 22 December).** The [stove example](docs/DESIGN-priors-and-fundamental-rules.md#the-stove-example) is a core part of RUSH and stays documented for every handoff.
- **Two pillars, by name (25 December).** *Learning* makes a judge more accurate, through trees, graphs and examples. *Graduation & Escalation* brings down the cost of decisions while the required quality is kept. Use these names everywhere, and give the second a section of its own, not one under graphs and trees.
- **The start of an area (22 December).** A baseline and a cold start are the same thing: one simple question that shows "a reasonable understanding of the domain or area", such as "what number is this, 0 to 9?" or "is this image AI-generated?". No made-up tests ahead of the real tasks. Show the exact starting question at the top of every plan.
- **MNIST and GenAI are separate work streams (22 December).** No shared score, no ranking, and neither waits for the other. The optimization loop is generic. An area supplies its question, labels, images and the rates that count, and no drafter is told what to look for.
- **Baseline first (22 December).** Compare with the simple question before anything else. Then answer, in order: does growing a graph help, does a tree improve recall and FPR within the tolerances, and which of the two is better.
- **Everything through the site (first rule, 21 December).** Every experiment and finding, one-off checks included, is started from the web UI and leaves a run record that the site shows with its audit trail. A result that lives only in a command-line run folder or a chat message is not a finding yet. *Not met yet:* GenAI run 21, MNIST runs 14 and 15 and all the tree studies were started from the command line. Their aggregates are on the site.
- **Gate:** recall and FPR are two gates with a fixed 0.03 tolerance each. One must improve and only one may get worse, per step and against the run's start. The gate is hard in every arm; a soft gate is opt-in for the boosted arm only. F1 stays only in the one-dimensional plots. In trust and safety work a rising FPR is the costly error.
- **Plots:** keep the one-dimensional plots and the 2D plot of missed positives (1 − recall) against FPR. Each step on the 2D path names the key rule that drove it (the primary driver).
- **Growth pace:** grow one or two rules per iteration, run 10 to 20 iterations per cycle, and allow several cycles in a row. In the code an iteration is a cycle (`k`) and a cycle is a run. Since 22 December every live run starts from the plain question (`v0.0`), and the worker refuses to start from an earlier kept policy, so runs are not chained.
- **Names:** training; validation (the gate set, part of development); benchmark, or test (locked and read once at the end). Never call the benchmark "validation".
- **Judges.** The standard KG panel is GPT-6 Luna low, Gemini 3.5 Flash-Lite and Claude Haiku 5.5 low. The owner chose 3.5 over 3.1 on 22 December for its lower false positive rate (9.5% against 19.5% over two readings, [measurements](docs/cold-start.md#gemini-flash-lite-on-the-simple-base-prompt)). Earlier runs used 3.1, so label the version and never pool the two. Terra costs about ten times Luna and is not a default. Drafter: GPT-6.3 Astra at medium. Image labels use reasoning off or the lowest setting, but trees keep Luna at low (see the findings).
- **No image cropping** unless an attention layer is added. A size or shape rule stays only if it really helps to classify; the shortcut check decides.
- **Data:** 1,000 validation images per dataset since 22 December, strictly separate from training, so that false alarms can be measured. Report every rate with its range. The final benchmark `test200` stays unread until the end.
- **Trees:** depth, maximum leaves and split purity matter. Up to six levels (22 December), and every report says how deep a tree grew and why it stopped. Growing several trees and merging them is the planned convergence test for a paper.
- **Write-ups** go to Google Docs in the owner's Drive; working notes go here.
- **Pace:** few, bundled updates. Every status report labels each item as live on the site, built but not live, or not built.

## Research documents

The analysis and research plan include plots of both datasets, routing costs and error tradeoffs. Keep their private links in local notes. The [public audit](docs/decisions-audit.md) is the source for sharing aggregate results.

## Next steps (round two: more tests, solidify the logic)

Written on 21 December and overtaken: [what is left now](#what-is-left). The [results report](docs/RESULTS-2026-12-22.md#what-we-recommend-next) had this recommendation on 22 December: a task where the written policy matters, or about 1,000 validation images.

0. **Put every experiment on the site first** (the first gap). The Run page starts every arm on the current code, and every one-off check leaves a run record with its audit trail.
1. **Use the plain question as the control.** Compare every policy and tree with the plain question asked of the same reader. On these areas the model's own judgment is the bar (GenAI 172 to 174, MNIST 169 to 194).
2. **Test where a written policy should matter:** an area whose label is a local rule (adult or racy content) rather than a fact about the image. Then the [priors 2x2](docs/DESIGN-priors-and-fundamental-rules.md#experiments) (rich or poor priors, tree or graph).
3. **Grow from the prior.** Split off only the few images the plain question gets wrong (untried: count the minimum leaf size on the wrong images). Whether to loosen the flip check from p 0.10 is the owner's call: a split that fixed 5 images and broke 1 missed it at 0.109.
4. **Separate the comparison.** All three judges vote on every image in the KG study. Calling Haiku only to settle disagreements is a different, historical routing experiment.
5. **Better proposals:** the cue bank for the graph arm, and a drafter that reasons (`--drafter-effort high`).
6. **Iterations and cycles as the owner described them:** 10 to 20 iterations of one or two rules each. Chaining runs from the last kept policy is off since 22 December. Still open: credit for each rule in a stack, and the primary driver per step on the site.
7. **Solidify the logic:** the three accounting fixes (benchmark runs recorded as development, system score and gate counting different judges, one judge's failed call letting the other decide alone); a proposal funnel for the tree arms; Luna on the Responses API with cache breakpoints. Add an offline test for each fix.
8. **More data:** approved on 22 December. `scripts/build_large_validation.py` draws 1,000 validation and 1,000 final images per dataset.
9. Review the remaining narrative and figures from PRs 10, 12 and 16 against the integrated code.
10. Keep `test200` locked until the end.

## Notes log

Newest last. One entry per working session: date, who (Claude thread or Codex session, no personal names), branch, what changed, what is left.

- **2026-12-20 to 21, Claude (cloud thread "Write round one handoff and findings"), branch `claude/project-thread-9sqwn2`, docs only.** Wrote this file, the findings and the architecture note, and pointed AGENTS.md and the README here. Made the Google Docs (analysis, story) and kept them current, in place since the Google Docs connector was connected. Lesson: Drive's HTML import turns text between two dollar signs into an equation when the second sign follows a character, so write ", at $x" rather than "($x". No code changed and no paid call.
- **2026-12-21 06:00 UTC, Claude (same thread and branch), docs only.** Added EXPERIMENTS-AND-LEARNINGS.md, rewrote this file shorter with the status after PR 7 merged, merged `main` into the branch, and added 21 December's tests to the findings and the analysis Doc. Merged PR 14 into `main` on the owner's request ("document and push to main"); the site thread merged PR 15 at the same time, not live yet. Left: everything under next steps.
- **2026-12-21, Codex, `codex/decisions-audit` from `fd13840d`, runner revision `c016b1c0`.** Integrated the tree and graph growth code and Decisions clients in `pipeline/`, added runner and offline audit scripts, tests, ignore rules and the linked experiment notes. The Findings UI in `web/` separates datasets, distinguishes routing from tree traversal and shows all eight follow-up records. The report rebuilt byte for byte from private logs. Estimated usage was $1.3100284 across 3,466 calls. No new tree growth in this batch. The selected seed and merged tree were held fixed. Ran the offline Python suite with the two reserved-set checks deselected (1,263 passed, three skipped), nine Node tests, the foundation and sampler validators, and read-only browser checks across both demos and widths 320–1440. The last verified live build before this release was `20261221-0147-f17f`. Verify deployment separately. The hosted launcher and historical one-off imports remain open.
- **2026-12-21, Codex, `codex/public-site-privacy` from PR 20 merge `8654c4b2`.** The Findings chart shows the original four direct baselines with run IDs. The follow-up distinguishes cutoff tuning from policy edits and reports optional Haiku latency. See the exact zero-shot questions in [the audit](docs/decisions-audit.md). Updated web assets and browser checks, the aggregate builder and fixture, README and handoff. Removed personal references from browser comments. No new provider spend. Verified the rebuilt report, 14 targeted Python tests and nine Node tests. The site package passed 84 tests. One mobile graph-path timeout cleared on a full rerun. The published build and remaining launcher work are listed above.

- **2026-12-21, Codex, branch `codex/apo-image-evidence` from `cd1f8c2`.** Graph and tree drivers, experiment helpers and tests cover visual evidence, more representative correct examples, gate feedback and isolated splits. The comparison generator, Findings, iteration details, smoke tests, README, experiment log and two new method notes explain what changed. Visual tree at `a53773f`, single-edit graph at `04aa5d7`, tree with split guidance at `831af0c`, comparison and scheduling at `4ef54fd`. Verified 1,308 Python tests passed, three skipped and two protected-set tests intentionally excluded. Nine Node tests, foundation and sampler checks, matched offline schedules, data regeneration and both dataset previews passed. Remaining work is the matched development study and eventual migration of the launcher.

- **2026-12-21 · `codex/hosted-recall-fpr` from `7ab360f`, implementation `f817625`.** Updated `pipeline/web`, the graph driver, experiment summary, development overlap check, UI and audit coverage, README, experiment log, plan, gate notes, web guide and tests. Release `20261221-1612-ff89` confirmed a two-rate default and matching API settings. 1,392 Python tests passed, three skipped, two protected-split checks excluded, 14 Node tests passed, both foundation checks passed. The release harness passed 90 runtime tests and nine Node tests. Both datasets passed read-only mobile and desktop preview checks. Simulated 20/40 schedules and legacy F1 cost zero. No model run or final evaluation was started. See the opening entry for remaining work.

- **2026-12-21 · Codex, `codex/tree-scroll-axis-controls` from `b38728d`, UI `b693f91`.** Updated the tree viewer and styles, both audit charts, the Run table, rate helpers, asset list, web guide and tests. Read-only Chromium and WebKit checks covered GenAI and MNIST taps, panning, limits, precision, a hidden point warning, changing readers and resetting. Passed 23 Node tests, four public hygiene tests, sampler and foundation validators, layout, smoke, Prompt lab, graph and run switch checks. The public build matched all 69 assets. No paid calls or protected evaluation. Next, make digit confusions easier to inspect alongside the MNIST rates.

- **2026-12-21 · Codex, `codex/mnist-iteration-matrix` from `594cbf0`, UI `a73e4d8`.** Updated `web/digit-matrix.js`, Audit, Run, styles, asset list, guide, data tests and browser checks. Matched the reader and child validation run exactly. The 18 available summaries contained 78 reader matrices. The 24 missing summaries were all from July 6–7. Show an unavailable message for missing data. Verification passed in Chromium and WebKit on both datasets. The browser checks isolate each page to avoid cancelling earlier network reads during WebKit navigation. Passed 28 Node tests, four public hygiene checks, foundation and sampler validation, smoke, layout, Prompt lab, graph and run switch checks. No model call or protected scoring. Review the UI before starting the development study.

- **2026-12-21 · Codex, `codex/three-judge-study` from `69891c7`, implementation `8a241f9`.** Updated the three provider clients and shared response validation, runner, KG worker, web settings, expense audit, controls, experiment notes, tests and study plan. The release candidate passed 546 targeted Python tests, 30 JavaScript tests, four public hygiene checks, both static validators and read-only mobile and desktop previews. The installed worker also passed the provider and launcher tests offline. No new paid batch results. Deployment is tracked separately from the code merge. The preceding verified build was `20261221-1646-8cf5`.

- **2026-12-21 · Codex, `codex/judge-request-pilot` from `1bdf899`, implementation `ea0c31a`.** Added aggregate reconstruction, the five-run ledger, GenAI Findings comparison, cache audit and explicit hosted Luna policy boundary. Updated the README, plan, web guide, illustrated study and provider, report, audit and browser tests. The report rebuilt byte-for-byte from local records. Passed 314 targeted Python tests, 33 Node tests, sampler and foundation validation and read-only previews at 390 and 1440 px. The previous live build at review was `20261221-1755-2287`. The site release record tracks deployment separately. No further paid jobs scheduled. Investigate missing Haiku replies before comparing training schedules.


- **2026-12-21 · Codex, `codex/haiku-structured-kg` from `e5384e1`, provider `ebf5d7e`, results `3c5d42d`.** Changed the Haiku adapter and runner, added the schedule report builder, Findings card, coverage, chart, study notes and tests. Used the worker with the site study settings in an isolated research checkout. Local files are the audit source. Database sync was disabled. The public record contains aggregates and child run IDs. The three new runs cost an estimated $2.97456 combined. Passed 327 targeted Python tests, 40 Node tests, foundation and sampler checks, report regeneration and read-only 390 and 1440 px preview checks. Previous build at review was `20261221-1837-d1a0`. The separate site handoff tracks deployment. No further paid jobs scheduled.

- **2026-12-21 · Codex, `codex/group-preserved-validation` from `a280b65`, implementation `015eefa`.** Compared six matched GenAI draft pairs and repeated three policies in their original groups. See [the study](docs/repeatability.md) and the ledger for 18 complete and one excluded judge pass. Changed the graph writer instructions, custom launcher, worker and audit, added replay and report scripts, web/repeatability assets, aggregate coverage and documentation. The follow-up uses the selected three-judge defaults and updates two stale test expectations. Verified aggregate reproduction, 516 targeted Python checks, 49 JavaScript checks, foundation and sampler, 91 release tests, 279 runtime checks and read-only desktop and mobile previews. The release preview includes the GenAI findings and opt-in rechecks. The public merge and separate hosted rollout follow this entry. No benchmark or promotion. Next add automatic graph checks before comparing smaller sets of anchor images.


- **2026-12-21 · Codex, `codex/validate-focused-drafts` from `a63434f`, worker and audit scripts `aaf58fd`.** Added draft validation, a header-preserving format, feedback on rejected edits, checks at adoption, aggregate study data, documentation, web/anchor-study assets and audit coverage. Verified 1,618 Python tests with three private-data skips, 56 Node checks, foundation and sampler, 91 release checks, 217 runtime tests and read-only phone and desktop previews. This note precedes merge and deployment. The separate release handoff records the actual build. Next repeat with the fixed format across all three conditions before deciding whether to change defaults.

- **2026-12-21 · Codex, `codex/one-rule-steps` from `16f5a44`, implementation `6ee561e`.** Updated the graph worker, example selection, web launch checks, validation plots, Findings, audit ledger, study builders, guides and tests. Verified the isolated checkout with 1,756 Python checks and three fixture skips, 74 JavaScript tests, foundation and sampler validation. Rebuilt the prior study unchanged and reconciled the new 31 judging passes. The read-only site preview passed at 390 and 1440 pixels, including the direct study link and scale controls. Release verification follows separately. No protected evaluation, raw records or images were published.

- **2026-12-21 · Codex, `codex/dashed-iteration-path` from `ea28844`, implementation `dfa4c11`.** Updated the rule study and audit scripts, styles, asset versions, chart tests, smoke checks and web guide. All 74 JavaScript checks passed. Read-only preview covered the direct study link, manual scale and reset at 390 and 1440 pixels. This visualization ships with the preceding change. Release verification is tracked separately.

- **2026-12-21 · Codex, `codex/stable-rule-link` from `c951d48`, implementation `45f6100`.** A delayed report on mobile could displace the destination of `#rule-study`. Updated the Findings route, study placement, asset versions, smoke and unit tests. A delayed-response check held the heading in view at 390 and 1440 pixels. All 74 JavaScript tests passed. Recheck both widths on the public release. No change to scoring or study data.

- **2026-12-21 · Codex, `codex/audit-luna-labels` from `de28e6a`, implementation `615973c`.** Updated provider clients and batch handling, output schema and runner, experiment driver and focused training, development launcher, audit exports, Prompt Lab, graph and tree labels, tests, README, experiment log and study report. The offline builder reproduced all aggregates. Verification passed for 1,883 Python tests with three private fixture skips, 95 web tests, foundation and web sampler, five release checks and read-only browser previews on phone and desktop. The compact worker completed 60 paid requests. No new graph or tree was installed. This entry precedes the separate site rollout. Verify the public assets and both prompt routes after release.

- **2026-12-21 · Codex, `codex/brief-judge-evidence` from `468dd88`, implementation `d8ca32c`.** Changed the experiment worker, provider output schema and token cap, web launcher, v0.0 seeds, offline report builders, Prompt Lab, run inventory, tests, README and study plan. Verified 2,093 Python tests in a clean snapshot with four private fixture skips, 112 JavaScript tests, the foundation and sampler checks, and 16 local checks including the feedback fixture. The two latest reports matched their offline rebuilds byte for byte. Read-only preview checks passed at phone and desktop widths. Next are the separate site release and a matched tree study. No new tree, Decisions or protected evaluation was run.

### 21 December 2026 · Tree sampling and training traces

Branch `codex/cold-tree-comparison`, implementation `de638f1` from `7e10b93`. Updated tree crank and driver, strict role planner and hosted schedule, graph/tree audit builders, private review generator, Prompt Lab, evidence sort, public run inventory, study notes and regression coverage. The 12 tree trials and two training scans plus 46 graph records cost an estimated $4.5993 combined. New reports reproduce from the private ledgers. No benchmark evaluations or promotions.

A clean export passed 2,195 Python tests with four absent private fixtures skipped. The focused checks passed 89 tests. All 125 JavaScript tests, foundation and web sampler checks passed. Read-only preview passed mobile and desktop, including the revised schedule, direct links and per-step difficulty counts. The release is tracked separately from this repository. The previous cold-start release was live at preparation. Verify the hosted build after merging. For follow-up, preserve direct answers and test exceptions against both rates across multiple draws before drawing conclusions.

### 22 December 2026 · Diagram navigation and validation feedback

Branch `codex/visual-first-prompt-lab` from `eff1b48`, implementation `f2ef635`. Updated the web shell, graph, tree, audit and findings views, added study results and training traces, extended the tree and impact builders and refreshed their aggregate reports. Added the read-only route in `pipeline/web/handlers_runs.py` and `training_traces.py`, plus browser, authentication and result tests.

A clean export passed 2,214 Python tests with four private fixture skips. All 136 JavaScript tests, foundation, sampler and both aggregate rebuilds passed. The read-only preview covered both datasets, phone and desktop diagrams, trace filtering and locking, tree taps, axis controls and digit matrices. One optional history file was absent. The hosted release is tracked separately. No model calls or protected benchmark reads were needed. The feedback comparison describes which outcomes were supplied. Its effect still needs a controlled test.

### 22 December 2026 · One-question baseline and data separation

Branch `codex/plain-start-baselines` from `3271b91`, implementation `f4bb386`. Changed the KG, tree and forest scripts, digit seed and replay builder, graph validation and rendering, hosted schedule and dispatch guards, Run controls, comparison card, history, findings, tests, README, experiments sheets and web guide. The original ten digit stubs now live in the offline report fixture. Both earlier MNIST aggregate reports reproduced byte for byte.

A clean export passed 2,285 Python tests with four unavailable private fixtures skipped. All 139 JavaScript tests, foundation and sampler passed. Offline replay checked 8,640 saved votes across 44 passes. Read-only browser checks covered both datasets at 340, 390 and 1440 pixels for the start and comparison, plus phone and desktop navigation. One optional history file was absent. The hosted build ID belongs in the deployment handoff. No validation or benchmark images were sent to a provider during verification.

### 22 December 2026 · Digit choice and learned branches

Branch `codex/mnist-direct-root` from `05f1da7`, implementation `4f7ccff`. Changed the tree model, compiler, answer adapters, growth loop, traces, forest and both tree drivers. Updated the public forest metadata, tree viewer, styling, tests, README, web guide, protocol and experiment sheets. Keep personal data, images and full traces outside the public repository.

A clean export passed 2,348 Python checks with four private-data skips. A follow-up run of 50 tests covered the final CLI output and an additional preflight case. All 143 JavaScript checks, foundation and sampler passed. Offline rehearsal covered five steps on 200 training and 200 validation items, checking zero protected items in the answer log. A separate controlled test learned a refinement under one branch. Read-only preview verified the ten choices, saved binary trees, tap position and direct links at 340, 390 and 1440 pixels. Full navigation passed with one optional history file absent. No live provider calls or new accuracy claims.

### 22 December 2026 · Results report for 20 to 22 December, and technical documentation

Claude thread "Write technical docs and experiment results", branch `claude/project-thread-ik6fle` from `05f1da7`, with `0b159f4` (PR 42) merged in. Two documentation changes that land separately. No paid calls, no benchmark reads, no change to the web app or the worker.

- **Results report, PR 41.** [`docs/RESULTS-2026-12-22.md`](docs/RESULTS-2026-12-22.md) pools the 12 graph runs, the prompt audit, the graph and question controls, the tree study and the smaller tests. `scripts/summarize_december_results.py --write` rebuilds its tables and two figures from the public aggregates in `web/*.json`. `tests/test_december_results.py` fails if they drift. Add a new study as a new dated report, and leave this one as the record of those days.
- **Technical reference, second pull request.** [`docs/TECHNICAL-REFERENCE.md`](docs/TECHNICAL-REFERENCE.md) describes the current system: image sets, policy versions, judges, one step, the gate, trees, records, the site, costs and known limits. It was checked against the code at `c24a594`. `tests/test_technical_reference.py` compares its settings table, questions, sign-test table, prices and links with the code, so a changed default fails the test until the page is updated.
- **Records corrected in the same pull request**, from a read-only review at PR 40. The standard Gemini judge is 3.5 Flash-Lite. Live runs start only from `v0.0` and are not chained. The 20 against 40 comparison did run, as GenAI runs 12 and 13. GenAI run 21, MNIST runs 14 and 15 and the tree studies did not start on the site. The study inventory holds 391 IDs, 68 of them runs or checks. `v0.1` was an AI draft. Notes that exist only on PRs 10, 12 and 16 now link to those branches. The July technical report, the round-one architecture, findings and runbook carry a "historical" notice that points here. Scores and settings in past-run records are unchanged.
- **Checks.** 2,401 Python tests passed with five private-data skips, 143 JavaScript tests passed, and the foundation, sampler and results-table checks passed. Both diagrams were rendered. No paid calls and no benchmark reads. A graph rehearsal could not run on this machine, because the tokenizer download is blocked here, so that command is covered by the tests only.
- **Left.** A few tools still name 3.1 Flash-Lite, for example the default in `scripts/run_kg_subgraph.py` and the usage examples at the top of `scripts/run_experiment.py`. The site thread has those. The next studies are the recommendations in the results report.

A separate Claude thread is checking and polishing the site.

- **2026-12-22, Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`, launch password.** Every `POST` now needs a launch password that the server reads from `RUSH_LAUNCH_CODE` (12 characters or more). It is checked once in `handle_api`, before any route, so a new route is covered without extra code. With no password set, runs and changes are off. The page asks once and keeps the password in memory only. Tests set a test password in `tests/conftest.py`, and `test_every_post_needs_the_launch_code` walks every address. This is live since 17:43 UTC on 22 December, build `20261222-1743-38d4`. **Only the owner sets the password. Never put it in a file, a pull request or a chat.** Left: opening the insights of an unscored run still scores it without a password (no cost), and the site polish continues on this branch.

- **2026-12-22, Claude (cloud thread "Continue policy learning experiments"), branch `claude/project-thread-whtpy4`, agreed studies.** Built the four-experiment plan's first part, on top of PR 44. New: `pipeline/experiment/spend.py`, `scripts/build_large_validation.py`, `scripts/run_study.py`, `scripts/studies.json`, `pipeline/web/studies.py`. The graph worker gained `--k-max 0` (score the start only), `--start-readings` and `--max-cost-usd`. The image script was tried on the real source images without saving anything. Left: the Run page control, the release, then the other three studies.
- **2026-12-22, Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`, site polish and the baseline's audit trail.** On top of the launch password and the agreed studies. The Run page has an "Agreed studies" block with the Start button, one results table per dataset, spending by agent and model, and **What ran**: a link to each run record and its images, the image split and list fingerprints, the code version, and every answer of the direct readings (`GET /api/studies/readings/<id>`, validation images of listed studies only). Every graph and tree record shows its spending (`pipeline/web/run_spend.py` rebuilds it for older ones, `scripts/build_study_runs.py` writes `web/study-runs.json`). The Prompt lab opens on `v0.0`, 3.5 Flash-Lite is the default Gemini judge, protected benchmark images are out of the public Review queue, and layout faults from 320 to 1366 pixels are fixed.
  - **A release is not a checkout.** It carries `policy-graph/<dataset>/v0.0` beside its code, so read versions through `policy_diff._version_dir`. It names its public commit in `RUSH_CODE_COMMIT`, and `pipeline/code_version.py` puts that on each study record. Rehearse the assembled release, not only the repository: that is how the missing `v0.0` was found.
  - **Final claims need fresh images.** 83 GenAI and 22 MNIST benchmark images were readable in the Review queue before this change.
  - **Live** since 18:39 UTC on 22 December, build `20261222-1839-191f`, code `5042feb`. Checked on the public site at 390 and 1440 pixels for both datasets, with read requests only. No launch password is set yet, so nothing can start from the page. A study started on the host goes through the same job registry as the button, so the page shows it as running.
  - Left: the results of the baseline on Findings once it has run, the site side of the other three studies, and a second release for them.
- **2026-12-22, Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`, a small release so the baseline can finish.** It merges the experiments thread's two commits: a judge that refuses one image keeps its other answers, and `run_study.py --resume` goes on with a stopped study. On the site: **Continue** on a stopped study, with the first try and its cost still listed, and what each judge had answered when a step stopped (`GET /api/studies/readings/<id>` now covers graph runs).
  - **Corrected on the way.** The images of the 1,000-image sets load, and final images (`fin1k_…`) stay closed. A panel tie counts as a miss everywhere a run stored its score on all images, so the Run page and the study table agree. A run without steps no longer mentions a drafter, a gate or kept edits. Decisions answers show the model's probability instead of the service's confidence scale. The agreed studies count in the spending since 21 December.
  - **Rehearsed** in the live release's folder layout with stand-ins for all three providers, through the paid code path: the old release stopped at the refused photos, the new one continued the same record to the end.
  - Left: this release's switch, then the photo results. In the release after it: the pages for the other three studies, today's spending against the $60 a day, and the older runs that the run picker lacks (GenAI 12 to 21, MNIST 14 and 15 have published totals only).

### 22 December 2026 · Priors and fundamental rules, updated with the results

Claude thread "Write priors and fundamental rules tech doc", branch `claude/project-thread-753lba` (PR 12), `main` merged in at `33fc19d`. Documentation only. No paid calls, no benchmark reads, no change to code or the site.

- **[docs/DESIGN-priors-and-fundamental-rules.md](docs/DESIGN-priors-and-fundamental-rules.md)** is rewritten around the owner's stove example. It now has working rules for anyone changing RUSH, the owner's three baseline-first questions with the answers so far, and eight hypotheses with the evidence for and against each. H6 to H8 are new and are the owner's: the graph beats the tree, the graph is more natural for people and AI, and labelers, policy teams and Decisions APIs prefer free traversal.
- **Corrected.** `v0.1` is an AI draft, not hand-written. The round-one lead of the graph over the tree did not carry over to the simple question. Runs are not chained.
- **Linked** from AGENTS.md, the README, the technical reference, the research questions and the top of this file.
- **Left.** Tests E0 to E7 in the document are proposals. None is agreed, built or run. The four experiments agreed on 22 December come first. When one finishes, add its result to the hypothesis table. The rule template, the invariance check and the rule level in the audit trail are not built.

### 22 December 2026 · Independent review of the four-experiment plan

Claude Duet reviewed the plan at commit `9258e25`, read only. Its verdict: the baseline can start, and findings 1, 2 and 5 must be settled before the hidden-rule or growth runs. Thread "Continue policy learning experiments" checked each finding against the code. All six hold and all six are taken. Status as of 18:40 UTC.

| Finding | What we do | Status |
| --- | --- | --- |
| 1. The graph learned from three judges and the trees from Decisions models, so a final reading could not separate the method from the reader | One graph and one tree on GenAI with Luna (low) as the only reader, starting from the same answers. The three-judge graph and the Decisions trees still run, as secondary results. MNIST is descriptive | Built. `hidden-rule` and `genai-growth` run the pair |
| 2. Write the verdict rule first | [The rule](docs/graph-vs-tree-rule.md) and `pipeline/experiment/verdict.py`. One change from the proposal: all three tests are two-sided, so a loss is judged as strictly as a win | Done |
| 3. A 40-image batch holds about 1.4 panel mistakes, so a useful graph rule rarely passes its training check | Graph drafts are checked on every training image seen so far, as tree drafts are | Built (`--screen-scope seen`) |
| 4. A tree could win only by flagging more | The simple question is also scored with a cutoff tuned on training images | Built (`scripts/run_final_reading.py --tune-votes`) |
| 5. In the hidden-rule test, the graph writer must name one digit pair and the tree writer may not ask which digit it is | Both get the same instructions without either limit, half of the images are flagged, and a second rule has an exception | Built (area `Flagged_Digits`) |
| 6. Unequal tries | Three drafts of one idea per step for each, with the same evidence, feedback and cap | Built. A test compares the settings of the pair |

Also from the review: judges read the graph as a flat list of rules without links, so a graph win would not credit graph structure or priors. The results must say so.

The review puts the added cost at about $11 on top of about $22. The limit is $60 a day.

### 22 December 2026 · Growth studies ready, and three faults found by rehearsing them

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, PR 45. The three growth studies were run from start to end on the paid path, with stand-ins for the providers. No paid calls except a 2 cent check of the refused photos.

- **Refused photos** ended the live baseline. Fixed on `main`'s code as two small commits, `bce75fb` and `5204329` (`--resume`).
- **One refused digit** would have ended an MNIST tree run. It is now asked once more, then counts as wrong. The run still stops when a router leaves out more than 2% of the images.
- **Unequal checks.** A design review found that graph drafts had to keep recall and FPR within tolerance on the training images, while tree questions only had to split them well. A broad tree question therefore reached the gate, failed there and used up its step. The trees in these studies now pass the same check (`--training-screen on`). This changed [the rule page](docs/graph-vs-tree-rule.md) before any growth run.
- **Saved for the site.** A completed final reading writes every answer to `answers.json`.
- **Left.** The second release, then the hidden-rule study. The two growth studies wait for the rest of the design review. Results go into EXPERIMENTS.md and the hypothesis table in the priors document.

### 22 December 2026 · Baseline done, design review in, graph and tree made equal

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, PR 45. The only paid calls were the baseline's, $3.29.

**The design review** ran in the thread "Review graph and tree growth design" and is a Claude Doc in the project's library, "RUSH design review before the growth runs". It read the code at `e7a7f5a` and recounted the December runs. Its main finding: the December drafts did not overfit. Over 84 checks on training images they fixed 39 and broke 35. Answers move by chance, the training check passes a one-image margin, and the three-judge panel had almost nothing left to learn. We take all its points.

| Point | What we do | Status |
| --- | --- | --- |
| 1. Two controls in the GenAI final reading: a neutral rule, and a tree that repeats the question | Luna reads both five times | Built, see the next entry |
| 2. The tuned cutoff leaves the gate's FPR limit | Tune it within that limit, and test against it in writing | Built, see the next entry |
| 3. A gain in recall with a small rise in FPR ends as "no answer" | The owner chose a middle result, "better, not proven" | Built, see the next entry |
| 4. The rule page said "the same" where the code differed | Same training images in each step, same wording rules, 8 and 8 example images for the yes/no trees, and a tree step stops at its first question that passes | Built |
| 5. Kept rules cannot be compared between the two | Said on the rule page | Done |
| 6. Count a changed answer only when it repeats | Built, then replaced. The reviewer's second pass and our own simulation showed that it misses thin gains. Both arms now add up the right answers of three readings | Built, see [Adding up the readings](#22-december-2026--adding-up-the-readings) |
| 7. Show the drafter confirmed facts | Pictures of the images its draft broke, only mistakes that repeat, and the text of earlier rules with their results | Built, see the next entry |
| 8. The drafter hardly reasons | "medium" reaches the API, but the model spent about 8 reasoning tokens per draft. Both arms now send high effort, with room for 25,000 tokens | Built |

**Also in this change.**

- **Five readings.** Luna reads each policy five times in the final test, because it changes 7% of its answers from one reading to the next. Chance is counted by request of ten images: in the baseline, changes came in clusters. `pipeline/experiment/verdict.py` has the test, and [the rule page](docs/graph-vs-tree-rule.md) what it can detect.
- **The true rule.** In the hidden-rule test Luna also reads the rule behind the labels. That separates "the loop did not find it" from "the reader cannot apply it".
- **The simple question against itself.** Every final reading runs the same test on two readings of the same question. A small p value means that whole readings drift.
- **A study that runs out of money** now says so (`cost_cap`), also when a tree or a final reading was the step that stopped.

**Left.** The second release, then the hidden-rule study.

### 22 December 2026 · Controls, and only changes that repeat

**The counting in this entry was replaced** before any run used it, see [the next entry](#22-december-2026--adding-up-the-readings). The rest stands.

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, PR 45. No paid calls. This finishes the design review's points for the MNIST and GenAI growth studies. The hidden-rule study keeps the earlier way of counting, because it was already packaged for release.

- **Only what repeats counts** (`--only-repeated`, points 6 and 7, both arms). A change counts if the image is wrong in all three readings before the edit and right in all three with it, or the reverse. The drafter sees only mistakes made in all three readings. In a simulation with the baseline's noise (`scripts/simulate_reading_noise.py`), runs whose rules do nothing keep one in 3 of 100 cases instead of 22. A rule that repairs a tenth of the misses is kept in 99 instead of 88. A rule that also breaks 1% of the real photos is kept less often, 30 instead of 48. The numbers are on [the rule page](docs/graph-vs-tree-rule.md#how-both-arms-grow).
- **Failed rules in full,** in every graph run. The graph's drafter used to get only the last failed draft of a step, by title. It now gets each one with its text and result, as the tree's drafter always did.
- **The gate's rates** start from step 0 and move by counted changes only. Comparing first readings would have mixed the noise of two readings into the drift check.
- **Two controls** (`--controls`, point 1). Luna also reads the simple question with a neutral rule, and a tree that only repeats the question on the branches the grown tree split. Each grown policy is tested against its own control.
- **The cutoff** (point 2) is tuned with FPR at most 0.03 above the plain answer, and both grown policies are tested against it.
- **More readings in a study.** A judges' step can ask for `further_readings`, and a tree step names it in `start_again`. Replaced on 23 December by `readings` and `start`.
- **Rejected on the way.** Counting repeats at the gate alone. A useless draft would still pass the training check 44% of the time instead of 17%, and use up its step.
- **A middle result** (point 3, the owner's decision at 20:32 UTC). "Better, not proven" stands for a gain inside the tolerance: one rate is better by its own test, and the other slipped by less than 0.03 in the average reading. It works in both directions and for the controls too (`controls_against_simple`), so a grown policy's result can be set beside what its control reaches alone. It is not a win.
- **Open.** Points 9 and 10 of the review are optional and not built.

**Left.** The release, then the hidden-rule study, then the two growth studies.

### 22 December 2026 · Adding up the readings

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, PR 45. No paid calls. It changes how the MNIST and GenAI growth studies count, before either has run. The hidden-rule study is not affected.

- **What was wrong.** The count "only changes that repeat in all three readings" is nearly blind to a gain that is spread thinly: every missed image caught a little more often, none for certain. The reviewer pointed this out in its second pass. Our simulation agrees: a rule that wins back 10% of the misses in this way was kept in 12 of 100 runs. So "the graph kept nothing" would have said little, after $42 of spending.
- **The count now** (`--sum-readings` in both arms, `exp.summed_comparison`). A changed image is still asked three times on each side. It scores its right answers with the edit minus those without it. The training check needs a total above 0. The gate adds up the scores of each request of ten and asks for p ≤ 0.05 (one-sided, exact), and recall and FPR are averages over the readings. The same thin rule is kept in 73 of 100 runs, and a rule that does nothing in 12 instead of the majority's 22. No reading was added, so the cost stays the same. [All numbers](docs/graph-vs-tree-rule.md#how-both-arms-grow).
- **What stays.** The drafter still sees only mistakes that Luna makes in all three readings, and the gate's rates still go on where the last kept rule left them.
- **Looked at and not used.** Reading all 1,000 validation images three times on both sides sees thin gains better (67 instead of 48 of 100 at the same limit of 0.02) but asks the tree's questions about twice as often. A limit of 0.02 instead of 0.05 halves the chance keeps, and 15 to 20 more of 100 small gains are lost. We prefer the gains, because the final reading on fresh images catches a rule that does nothing.
- **If whole readings drift,** every count that uses averages lets more chance through: in a trial with a made-up drift, a useless rule was kept in about 30 of 100 runs. The final reading tests the simple question against itself for this reason. Each growth run can also be checked for free, by scoring the second reading of the start as if it were a candidate.

**Left.** The release, then the hidden-rule study, then the two growth studies.

### 22 December 2026 · Pages for the growth studies, and the package for the second release

Claude thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`, PR 46. No paid calls.

- **Results on the site.** The Run page, the Overview and Findings read the verdicts, the controls and every other comparison from the study records. A gain says so when a control may explain it: the policy did not beat its control, or the control gets as far alone (`doubts` in `web/study-verdicts.js`). On ten digits a policy counts as better only if every reader shown gained beyond chance.
- **Audit trail.** Each step shows its drafts or questions, what each fixed and broke, what the first reading alone showed, and which broken images the drafter saw next. A final reading opens image by image for every reader. The Prompt lab has an entry for the hidden-rule test (`?demo=mnist&task=flag`) and shows the exact prompt of every version (`render=judge`).
- **Spending** has one place: today against the shared $60, and all time, by agent and model.
- **Final images** stay closed on the server until a completed reading has used them (`pipeline/web/study_images.py`).
- **Rehearsed** on a copy of the live layout, with stand-ins for the providers and made-up images. The hidden-rule and MNIST growth studies ran to the end there, and a stopped one went on. It found two faults that a normal clone does not show: a new area had no folder for its first kept rule, and the `v0.0` files of a new area gave a 404. Both are handled in the package.
- **This release starts only the hidden-rule study.** The two growth studies are shown as waiting, because their trees will grow deeper first.
- **Live** since 21:22 UTC as build `20261222-2122-4241`. The hidden-rule study started at 21:24. The growth studies need another release. The server holds only totals for GenAI runs 8 and 11 to 21 and MNIST runs 14 and 15, because they ran in other checkouts.

### 22 December 2026 · Pages for deeper trees

Claude thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`, PR 46. No paid calls. Not live: it goes out with the deeper growth of the two growth studies.

- **Growth, question by question.** A run may stack several questions between two validation checks. `web/tree-view.js` (`growthFrames`) plays each addition and each check. It reads the working tree of an iteration from `trees/k<k>.json`, next to the kept versions `t<n>.json`. Without those files a run looks as before.
- **What the page expects in the record:** `cycles[].stack_gate` {`cycles`, `outcome`}, `cycles[].gate`, `gate_reask` and `new_version` on the iteration that holds a check, `cycles[].stack` {`outcome`, `gated_at`} on each question's iteration, `splits[].status` with "stacked" and "cut" (`cut_reason`), and `grown_tree` and `growth_stopped` on the run.
- **Study page.** A growth step says how far it is while it runs and links to the run. When it is done it says how deep the kept tree is and how large it had grown (`growth.depth`, `growth.grown`).
- **Deep trees fit.** Eight levels fit on a desktop. On a phone the map scrolls sideways and the chosen question stays in view.
- **Follow an image through the tree.** `web/tree-images.js` shows the validation images at a question or a prediction, and one image's whole path with every answer. It reads `traces/gate-<version>.jsonl` through `GET /api/tree-experiments/<id>/images/<version>`. An image that `pipeline/web/study_images.py` does not open is left out with its label and answers, so final images appear only after their paid reading. A run without these files shows nothing new. Two optional additions on the run side: `reason` in each step of `path`, and `gate-k<k>.jsonl` for the working tree of each check.
- **Left.** Check against real records of the new growth, rehearse both growth studies in a copy of the live layout, release.

### 22 December 2026 · Two experiments, plain names, one archive

Claude thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`, PR 46. No paid calls. A release of its own, ahead of the growth studies. The owner stopped all work at 22:08 UTC because the Prompt lab opened on a July graph called "v5.3".

- **MNIST and GenAI are separate everywhere.** Each has its own question, result, spending and next step. The Overview shows both side by side (`experimentHtml` in `web/standing.js`), and Run, Results and Prompt lab show only the dataset that is open. No page gives a combined verdict or prefers one over the other. The archived findings lost their list "What both areas showed"; the same facts stand under each dataset.
- **Three scopes** (`web/demos.js`): the current experiments (from 22 December, 17:00 UTC), the archive (`?archive=1`, or a link to an older run) and the hidden-rule side test (`?demo=mnist&task=flag`). `data-only="now"` and `data-only="archive"` mark what belongs to one of them. The menu always leads to the current experiments. Nothing was deleted.
- **The hidden-rule test is out** at the owner's word: its question was a bad start. It is linked only from the archive, as a stopped side test, and `scripts/studies.json` keeps all three growth studies from starting (`waits_for`).
- **Prompt lab opens on an experiment** (`web/lab-experiments.js`), not on a run or a version. With nothing learned yet it shows the exact question the judges get, read from the server's own render, and what each judge gets right with it. If the wording of the question changes, its baseline must be read again, or old numbers stand beside a new question.
- **No version numbers or raw labels** on a current page. `versionName` in `web/policy-graph.js` and `policyName` name a version by what it is. Summary and Review say AI, Photo and "Most disagree" in place of field names.
- **Also fixed:** direct links to archived reports opened an empty page, the archived graph could belong to another run than the one picked, and Results was blank while it loaded.
- **Tests.** `tests/two-experiments.test.cjs` and `tests/scope.cjs` are new. The browser suites check the current pages first and open older runs with `?archive=1`.
- **Left.** The growth studies start after the owner's yes to the new plan. README still describes the older pages.

### 22 December 2026 · One loop for every area, and deeper trees

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, PR 45. No paid calls, except $0.43 for the question format check. The branch includes the site thread's pages up to `7c712c5` (PR 46). Neither growth study has run.

**What the owner decided**

- MNIST and GenAI are two separate work streams, and the loop is generic. The hidden-rule test is out. Runs start from the simple question.
- Trees may grow deeper, to at most six levels. Validation sets are large enough to measure false alarms.

**What Claude Duet found, and what we did.** All five points are taken, the owner agrees with them.

1. *The tree's drafter was still told what to look for* (hands, shadows, loops, stems). The lists are gone from its prompt and from the feedback text, in every area. `tests/test_equal_arms.py` checks both drafters' instructions for them.
2. *The digit graph could only write rules about two digits.* It now has the general form that photos always had: one visible rule, its exception, and the label it speaks for, or `several` (`pipeline/experiment/rule_writer.py`). Rules are named `MD.learned.rule_001`. Older `MD.boundary…` nodes stay readable. Both drafters get one shared sentence on label names: say what to look for, the name of a label is no evidence.
3. *The study list had to hold the agreed settings.* `growth_options` in `scripts/studies.json` holds one set for both areas, and tests check it.
4. *Photos waited for digits.* They don't any more. Studies of two areas can run at the same time, on one spending limit.
5. *A learner's own start is not the only bar.* Each result is also compared with the area's best model on the simple question alone, `--best-start` and `against_best_start`: Haiku for photos, Luna for digits.

**What an area may supply:** its question, how its labels are named, its labels, its images and the rates that count. **What still differs:** the final test's controls need a yes/no question, so digits have none. The check that refuses a question which simply asks for the label knows each area's label words. One sentence on false alarms in the feedback is for photos only. Next: controls for digits, and one settings file per area.

**Deeper trees.** Trees stopped at one or two levels because of five short steps, checks on a handful of images and a reader that got one image per request.

- 1,920 training images in 20 steps, 1,730 of them from the first step on. Six levels, any number of leaves, up to three drafts a step.
- A question is written for one branch and asked in every other branch where it corrects answers (`--every-branch`).
- A branch needs repeated mistakes in eight requests of ten images (`--min-mistakes 8`).
- A question that changes no answer by itself may wait in the tree for the one below it (`--waiting-questions`).
- The training check asks for more than chance on images the drafter was not shown, and leaves the limits on recall and FPR to the gate (`--screen-alpha`, both arms).
- A judge reads a tree's questions as it reads a policy, ten images per request (`--question-shape judge`).

**The hidden-rule trees say nothing about trees.** Both runs of `study-20261222T212455-a7f6e9` refused good questions, among them "Is the handwritten digit one of 3, 5, or 8?". Luna misread single digits with a bare question, and the FPR limit applied to a few training images. Do not quote them as a loss for trees.

**Rehearsed three times.** Both studies ran side by side, with 1,920 made-up training images each, twice to the end and once at the real models' pace. The real OpenAI, Anthropic and Gemini clients talked to stand-in servers that checked every request. What the first rehearsal found:

- The digit tree kept nothing in 20 steps, and no question could have passed. The starting question splits digits into ten branches. In the first steps each held about 40 images in four requests, and the chance check counts by request. Haiku's mistakes are also spread: 40 of its 119 lasting mistakes in the baseline are eights, read as seven other digits. Hence `--every-branch`, the larger first step and the new minimum, for both areas. [Details](docs/graph-vs-tree-rule.md#how-both-arms-grow).
- The graph's drafter was told, after a failed rule, to "edit the node the judges cite", although it may only add a rule. It also got the names of images it had never seen. Both are corrected (`exp.rule_redraft_message`).
- The digit tree's drafter did not get the current recall and FPR, and the graph's did. Now both do.

What the third one found, at the real models' pace and with the line cut now and then:

- **Time.** The first stand-ins answered at once and hid it. Luna needs 10 seconds for ten photos. With 8 requests at a time the photo graph alone would have taken six hours. Now it is 24, and the checks of one change run side by side. Expect about four hours for the photos and two for the digits. Ten photos are 1.5 MB, so more than 24 would fill a home connection's upload line.
- **Lost connections.** The clients try again for half a minute. After that a judges' pass counted as failed, a final reading would have scored the lost answers as wrong, and one lost call of a Decisions model or the drafter could end a reading or a step. Now all of them [wait and go on](docs/TECHNICAL-REFERENCE.md#studies).
- **A stop** ends every pass that runs, counts what each has cost, and `--resume` starts the step again.
- **The final test refused a large tree.** Reading a finished digit tree with more than 16 leaves failed on the default growth limits. They now hold for growth only.
- The offline digits study stopped at its tree, because the offline judge left out one digit in 11. It answers all of them now.

**What the site thread's review of `run_study.py` found.** All four are fixed, and canceling, killing and going on were rehearsed in the middle of a step.

- A study whose runner was killed could not go on, although the site offered it. Now it can, and the open step's cost comes from the logs of its runs. A canceled tree run is closed too. Its worker ends at once and used to leave its record open.
- A step got a fixed part of the day's limit when it began, whatever the other study still spent. Now a step may use all that is left, and the runner stops it when the day's total reaches the limit. It looks every minute.
- Two final readings at the same time could take each other's Decisions answers, because both areas name their images alike. The label has to fit now.
- What a run spent after midnight counted for neither day. Calls now count by their own time.

**Left.** The release with this code, then both studies. `python -m scripts.summarize_study <study id>` prints a study as tables. A saving, not built: a draft that gains nothing in its first reading could stop there. In the rehearsals about seven of ten drafts did, and none of them passed later.

### 22 December 2026 · Pages that follow the two growth runs

Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`, on top of the release that opens each page on the newest work (`7c712c5`). It carries the final growth code of `claude/project-thread-whtpy4` (`6aef131`).

- **While a run grows.** `studies.js` asks the server every six seconds and tells the other pages (`rush-studies-changed`). Overview, Results, the Run page and the Prompt lab say the iteration and what was kept, and draw the graph or tree again when something new was kept. `rushStudyFormat.refill` rewrites a page only when it changed and puts open folds and the focus back.
- **Final results.** Each area's page sets the graph and the tree beside the area's best model without any learning. More right answers with more false alarms have words of their own and are no win.
- **One question in several branches** counts once, has one number, and all its places light up when one is selected (`tree-view.js`, `studies._questions`). A tree of 50 places and six levels fits a phone.
- **Faults found on the way.** A running study read as stopped on the site, because the job list did not name the study. The 3,040 new training images could not be opened, because the image routes did not know their folder and names. The Cancel button of a study did nothing. The run list read every record on each request; it now keeps what it read until the file changes. Every page waited up to five seconds for the study list, because each ended study made the server read the manifests of all runs. In the same search a study that died could take over a pass of the other study and close its record. Studies are no longer searched for.
- **While a step grows,** the study's total, its spending by agent and the step itself include what the step has cost so far. The study's own record adds a step once it is done.
- **Judge passes of a final reading** are left out of all lists and files until that reading is complete, like the images (`study_images.is_closed_run`). Stored run files leave the server without the folders of the host.
- **Cancel** gives a study a minute, not five seconds, so that it can wait for its drafter and close its record.
- **Live** since 23 December 2026, 01:02 UTC, code `091c15a`, and on `main` (PR 46). Both studies started two minutes later on that build. Don't restart the site or put another build live before they are done.
- **Live since the release of 04:19 UTC on 23 December (`87472c4`):** every start that spends money asks the day's limit first, a single run as much as a study. The step of a study whose worker was killed reads as stopped, with its cost and its run. The Run page lists the study that ran last first. While an experiment runs, the Prompt lab links to its steps and cost, not to a result. A graph or tree whose run was stopped says so. The live build says "learned nothing" for it, which is wrong. A new baseline at the start of a growth study becomes the number to beat as soon as its own steps are done, not at the end of the study. Every stored text file of a run leaves the server without the folders of the host.
- **In the same release:** the Traces page opens on the iterations of the run, also when it has kept nothing, with one sentence above them in place of the question and its scores. A step that only reads a new baseline says so and names no iteration.
- **In the same release:** the numbers to beat are the two that `docs/graph-vs-tree-rule.md` names, no longer the vote of the three judges: the learning model's own score with the simple question, and the area's best model with it. `GET /api/studies` names each study's `learner` (from `--primary` of its final step), and `rushStudyFormat.toBeat` picks the numbers for Overview, Results and Prompt lab. An area can have several studies that differ in the learner. Then each result stands under its learner's name, and a learner that is also the best model has one number. The vote stays in the tables.
- **Not seen yet:** a finished record of either study. The pages were checked on rehearsal records with made-up answers.

### 23 December 2026 · The whole tree shows first on a phone

Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`. Live since 16:33 UTC on 23 December with release `3182359`.

- On a phone the card of the first question covered most of the tree as the page opened. It now stands below the tree. A card lies over the tree only for what the visitor chose: a question, an answer, an image or a walk (`is-chosen` on `.tv-panel`). It is lower than before, and the page moves so that the chosen question stays above it.
- Nothing changes on a wide screen, where the card stands beside the tree.
- **Traces** lists every draft that an iteration's writers wrote, best first, with what it fixed and broke when it was tried out and why it was dropped (`draftList` in `web/growth-map.js`, from the run's `pool`). An iteration that wrote nothing says which earlier drafts it checked. The third round's fields `improves`, `below` and `from_pool.after` are not shown yet.
- **Findings, digits** (not in release `fea07a0`): `web/other-ways.json` puts the second look and the trained network beside the simple question on the same 4,000 validation digits, one line each. The figures come from `docs/second-look.md` and `docs/digit-network.md` of PR 49. The network's score on the official test digits is still to come.
- **A study that has yet to begin its graph** (not in `fea07a0`): "Newest run" jumped to the experiment before it, with a bare question as the graph. The lab now stays on the new study, says that the graph has not started, and moves the graph and the traces to its run as soon as there is one (`rushFollowRun` in `web/experiment.js`).
- **The map of all tries** (`web/growth-map.js`, not in `fea07a0`): it stays below the graph and the tree when a run is over, headed by how many drafts the run wrote and kept. A run may now make 60 iterations, which left each one a thin line. The circle starts with room for 20 and grows with the run, and the iterations of an ended run fill it (`dial`). The third round's links between drafts are read, too: a rule that rewrites an earlier one (`improves`), a question written to follow another (`below`), and two questions checked as one change (`from_pool.after`). The card says it, and a dotted line ties the picked dot to the draft it came from and to those that came from it.
- **Found on the real records** (not in `fea07a0`): the spending block names calls whose cost a run did not record, as the twelve writers of the second round's trees; the day's count lacks them, too. A growing tree says that it is still growing, and reading it again leaves the open record and the page where they are. The judges' scores under a growing graph say that they come from other images. An iteration whose drafts were only tried out is no longer called "No edit drafted".
- In Prompt lab the line under the picker leads to Findings only when the study has a final reading, and to its steps and cost until then.
- **A study that grows only a tree** (`mnist-tree-5` and `genai-tree-4`): the picker calls it "Learned tree". "Newest run" leads to the newest graph on the Graph tab and to the newest tree on the Tree tab. The Graph and Traces tabs of such a study say that it grew only a tree and lead to a learned graph, and the Judge tab shows the question alone instead of another study's rules. Its final test reads what earlier studies grew, too, so Findings looks those runs up by `final.policies[].record` and prints what they learned. An answer of yes or no alone (`--short-answers`, `mnist-tree-5`) has no probability and no reason, and the pages show neither. Why `mnist-tree-4` was stopped is a remark in `scripts/studies.json`.
- **A tree that starts from a graph** (not in `ecefa05`; `mnist-graph-tree`): its judges step names the graph's run in `policy`. Prompt lab lends the study that graph (`lend` and `borrowed` in `web/lab-experiments.js`), calls the pair "Learned graph and tree together" and says where the graph comes from. The first box of the tree lists the graph's rules (`start_policy` in the tree API). A bare graph still opens with the study that grew it.
- **What a check of the pages against the records found** (not in `ecefa05`). Images with a number of 10,000 and up showed "no image", and a final image with such a number did not count as closed, so a pass over them would have been listed before its reading ended (`pipeline/web/study_images.py`). The map of a tree counts exactly the questions that the tree asks, also one that was refused at another branch, and none when the last check dropped the whole tree. A stopped tree that had kept questions no longer claims that the judges got only the simple question. The Run page counts the mistakes that the twelve writers saw.
- **The digits tree that Prompt lab opens on** is the one of the fourth round, `texp-20261223T095940-f4b462`: one question to start with, 11 learned by the run, six levels deep. (`6ef180e` has the one of the third round, `texp-20261223T060733-3f6e40`, with 8.) On a phone, six levels fit because the nodes stand closer together (`computeGeometry` in `web/tree-view.js`). The five merged trees of December 20 stay in the picker. An example may now be newer than the archive (`scoped` in `web/tree-view.js`).
- **Overview and Findings** count every final test of a dataset, not only the newest one, and give one sentence to each model that learned. Findings lists the studies that were stopped before a final test, folded, with what they grew.
- **What the page check of `93f3a3f` found** (fixed after it). A final test that stopped before the model that learns had read everything as often as agreed decides nothing: its numbers stand in Findings, marked as not finished (`unfinished` in `web/study-verdicts.js`, `readings_due` from the final record). If only other readers are missing, it counts. A tree that starts from a graph shares its gain with that graph in every sentence (`armName`). A final test says when an earlier one had read its images (`read_before`). The run history no longer lists a final test's tree readings as runs of their own, which counted their cost twice (`reads`). The Judge tab, the count of kept questions, the drafter column and two empty evidence cards are corrected, too.
- **What the page check of `dbf3d78` found** (fixed after it). A policy that nobody had read yet no longer shows as `4,703 → 0`: comparisons and score rows need answers (`heard` in `web/study-verdicts.js`). The flip check says "no gain" when a rule fixed its own digit and lost more elsewhere, because its p value covers only the images that changed to or from that digit. "Spending by step" gives a final test its own line. Traces says that mistakes were counted over all readings and, for a pool of drafts, what the evidence is.
- **Round four on the pages**. A rule can come with labeled example pictures. They stand beside it in the drawing of a run, on the graph's cards, in Findings and in the Judge tab (`picturesIn` and `picturesHtml` in `web/study-format.js`). The server adds each picture's address (`with_sources` in `pipeline/web/study_images.py`), and a picture that the site does not show has none. A rule by example has no words for the judges, so the pages say that in place of its sentence on record (`inWords`), and the Judge tab shows the instructions that come with pictures. `GET /api/studies` says how many images a request held (`per_request`). When one model began two studies differently, the Overview compares what it got right with the question alone. A study whose tree starts from an earlier graph is left out of that.
- **Two final tests in one study**. The first final step of a dataset gives the verdict. A later one, such as photos of other generators, stands below it under its own title and with its own table, and no headline counts it (`beside` in `web/study-verdicts.js`).
- **The same graph tested twice** (`genai-readers` after `genai-pairs`). A policy that an earlier study tested on the same images counts there and not again (`tested_before` in `GET /api/studies`). If only the later study held it against the best model without any learning, that comparison also stands beside the first test, marked as a later one (`best_start_later`). A proven gain leads the Overview before a larger one that cost false alarms. The pages say how often the best model really read the images (`best_start_readings`).
- **A growth ended by hand** (`mnist-round-4`'s graph). Such a run has the status `stopped` and the field `growth_stopped`. The Run page calls it finished and says why it ended. The experiment picker names the arm whose number it shows when a study grew both ("with the tree").
- **The network on the official test digits**: one line in `web/other-ways.json`, from `docs/digit-network.md` of PR 49.
- **Example pictures in the graph**. `GET /api/policy/graph` gives each rule its `examples` (label and file), and the drawing puts them in a ring around the rule, open towards the middle (`drawPictures` in `web/policy-graph.js`). The space they need is the node's `halo`, which the layout, the labels and the cards use in place of its radius.
- **A study that ended because nothing grew** (`mnist-graph-tree-4`) says so in place of "Canceled", and "Newest run" passes over it. A final test that the learning model has finished while others still have to read counts, and the pages say that some models have yet to read it. A model that answered nothing is named under the table and has no row with 0 right.
- **`genai-pairs`**. Its learner is Sonnet. When several models learn on one dataset, the Overview names the study behind each result, because they may have read other images. A rule that the program counted (`by_count`) and a question that the first answer settles say so in the drawing.
- **`genai-pairs-2`**. Two final steps that read the same images are one test: `joined` in `web/study-verdicts.js` puts the later one's models and policies into the first, whose verdicts stay, and both share one table. The study grows only a graph, and "Newest run" now leads to such a study too. No writer took part (`writers` is 0), so the pages say that the program made the drafts. The labels in a title that the program gave a rule stand in words (`titled` in `web/study-format.js`); the text of a rule stays as judges read it. In the drawing a photo is larger than a digit, its answer stands beside it and can be clicked, and a name box keeps off the pictures. Findings names the graph that beat the tree of the same test (`duel`), and says in the open which models got worse with a learned policy (`harmed`).
- **Side tests, outside the agreed experiment**. In the agreed experiment only cheap models label. `agreed` in `web/study-format.js` reads that from the model that learned in a record (`CHEAP`), so `genai-pairs`, `genai-second-reader`, `genai-readers` and `genai-pairs-2` stand under their own heading in Findings and on the Run page, last in Prompt lab's picker and in no headline. A new study with a larger labeler lands there by itself. Where a graph could show labeled pictures and the tree could not, every comparison of the two says so (`pictures` on a joined test). The Run page splits what the studies cost into growing graphs, growing trees, labeling and final tests (`partsHtml` in `web/studies.js`).
- **Photos that are shown only blurred**. The training photos of newer generators hold some nudity, and the site is public. `data/covered-images.json` on the host lists those photos by id, `{"covered": ["…"], "files": ["…"]}`, the older ones that no id leads to by path, and never goes into Git. `pipeline/web/covers.py` replaces them where a file leaves the server, so every page and the address of the file itself get a few patches of color under a crossed eye. Judges, answers and scores are not touched. A change of the list counts at once, without a restart. Add to the list before a new set of photos is shown. The folders of source files and of their thumbnails hold every photo that a study was drawn from, final ones among them, so the server now sends only the files there that a published manifest names (`is_published` in `pipeline/web/study_images.py`).
- **Side tests**: `web/side-tests.json` lists 26 paid tests, $75.18.
- **Speed**. The day's spending was counted from all logs once a minute by every open page, about 2 s each on the live machine and 7 s for four at once. `SpendCount` in `pipeline/experiment/spend.py` now remembers how far it has read each log, and all pages share one count. The larger part was the way out: a study fills the line with images while `/api/studies` sent 286 KB. JSON replies, `index.html` and the page's `.js`, `.css` and `.json` files now go out with gzip to browsers that accept it (`packed` in `pipeline/web/handlers_runs.py`), about a tenth of the size for JSON and a quarter to a third for the page.

### 23 December 2026 · A night stage for the graph, the tree and a growing run

Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`, commit `a700451`. Live since 05:25 UTC on 23 December (build `20261223-0525-ee96`), released on the owner's yes while a study ran: the study kept its processes and went on. The owner asked for a livelier graph and left the choice of look to us.

- `web/graph-glow.js` paints on one canvas behind each drawing, and `web/graph-glow.css` holds the stage and its colours, the same in both page themes. `policy-graph.js` and `tree-view.js` call it after each draw. Without the file, or with less motion asked for on the device, the drawings stand still and lose nothing.
- **Graph:** lights travel along the links from the main question outward. A rule that the run added glows, a rule that it reworded has a ring, and the legend counts both. The marks come from the same records as the growth steps (`learnedSoFar` in `policy-graph.js`), so they follow the version on screen.
- **Tree:** each light takes one branch after another down to an answer. Where the run counted its training answers, a branch gets as many lights as its share. The lights are not images. With a path selected, they take only that path.
- **A growing run** (`web/growth-map.js`) reads the second round's `pool`: every draft of the twelve writers is a dot, bigger the better it did when it was tried out (`trial.net` of a rule, `gain` of a question), and the best ones stand next to the question. A kept draft stands at the iteration that kept it. A question that `waits` is in the tree already and counts as kept once a question below it is accepted. Checked against the real records of the two studies of 23 December. While a run grows, this drawing stays above the graph or tree that it has so far. The tree API now passes `pool` on.
- A tree that leans to one side now runs from top to bottom also on a phone, so the photo tree fits. It asks the real width of the tree, not the number of its ends.
- Labels in the graph no longer cover a node, and stay outside a node's ring.
- The Run page lists the small paid side tests that prepared the second round (`web/side-tests.json`, $28.86, by model and agent). They ran outside the site's job registry, so the day's count leaves them out, and the page says so.
- On a phone, the examples in Prompt lab scrolled sideways while a study ran: the link to the newest run stayed on one line. It wraps now. The digit tree's line says 9 questions, because one of its 10 boxes repeats a question.
- Checked in Chromium only. Safari was not available here, so avoid SVG filters and paints named in style sheets, which it handles badly.

### 23 December 2026 · A run is drawn from its first minute

Claude (cloud thread "Check and polish RUSH website"). Built after `87472c4`, goes live with the night stage above.

- `web/growth-map.js` draws a current run that has kept nothing: the question, one direction per iteration, one dot per draft. It reads `cycles[k].draft_screen.screens` for a graph and `cycles[k].splits[].candidates` for a tree. A dot counts as kept only when its iteration or split was accepted. `web/lab-experiments.js` shows it above the question and the scores, and reads the record again when an iteration is done.
- A tree that has not started shows its question alone. A run stopped after it kept rules shows them as solid dots.
- Tested with 24 drafts a step, on a phone and on a desktop.
- `ruleWords` in `web/audit.js` now also words the training check on images the writer was not shown.
- The pages take the learner's name from the study record (`learner`, else the model that answered the training images), no longer from the study's present definition. A study can get another learner later, and its old records then carried the wrong name.

### 23 December 2026 · Prompt lab opens on the full graph and tree again

Claude (cloud thread "Check and polish RUSH website"), branch `claude/project-thread-l1blvu`. Live since 23 December 2026, 04:19 UTC, build `20261223-0419-4efd`, code `87472c4`.

- **The rule.** The graph and the tree are the core of the site and the demo. Never remove, hide or replace a drawing without before and after pictures and the owner's yes. The release of 23 December put a text card in their place while a run had learned nothing. That was a mistake.
- **What it opens on.** `LAB_EXAMPLES` in `web/demos.js` names one graph, run and tree per dataset, picked by hand as the fullest: GenAI `v5.3` and `texp-20261220T043111-6391ea`, MNIST `v7.3` and `fexp-mnist5-20261220T234013`. An address without a run (`?demo=genai#lab`) becomes `&example=1`, which counts as the archive. `&now=1`, `&run=` and `&tree=` open a current run. A newer run takes the place of an example only by an edit here, after the owner has seen both. (The digits tree is `texp-20261223T060733-3f6e40` since the entry above.)
- **The line above the drawing** says what came from an AI draft and what the run learned. Rules were counted from the files of the graph against `v0.1`, questions from the tree's own record. The two `v0.1` graphs were AI drafts. The pages said "written by hand", which was wrong, and now say "from an AI draft".
- **Out of the pickers:** the one-question digit preview (deleted), the one-node graph `v0.0` in the archive, and the trees of the first growth study (at most one question). Results still links to each of those trees, and the exact address still opens it.
- **On a phone** the graph has its Play button beside the versions.
- **Left:** a current run drawn from its first minute, with dropped drafts faded and their reason on tap. A livelier graph. A plan to simplify the pickers and tabs. Each needs pictures and the owner's yes first.

### 23 December 2026 · The tree versus graph story, checked and brought to main

Claude thread "Set up tree versus graph experiment", branch `claude/project-thread-8i5h30`, PR 16. Documents, figures, one start tree, one split plan and two offline scripts. No paid calls, and nothing on the site changes.

- **New on `main` with this change:** [the story](docs/tree-vs-graph-story.md) of round one as one argument, its two figures (`scripts/plot_tree_vs_graph.py`), the table behind them ([`tree-vs-graph.comparison.json`](docs/data/tree-vs-graph.comparison.json)) and 57 [paired tests](docs/data/paired-tests.md) (`scripts/paired_rows.py`, needs the run folders).
- **Checked** against the run records on the RUSH machine. 23 corrections, listed in [HANDOFF-decision-trees.md](docs/ai-handoff/HANDOFF-decision-trees.md). Chapter 5, the models, the methodology and the figures were checked by one session only.
- **Corrected in the older documents too:** the best GenAI tree scored 156 to 157 of 200, not 157 to 158. A Decisions API walks a tree for $0.07 to $0.16 per 1,000 images, not $0.14 to $0.16. The one graph edit that round one kept lowered each reader a little on the benchmark (173 to 170 and 150 to 146). No conclusion changes.
- **Kept from `main`** where both had a version: the plain-question page and its runner, the Decisions client and the report on a tree's cutoff.
- **Left.** The story ends before the growth studies of 22 December. When they are done, their result is its next chapter.

### 22 December 2026 · Both studies started, digits stopped and fixed

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, on top of `main` at `5986c87` (PRs 45 and 46 merged). Both growth studies started at 01:04 UTC on 23 December.

- **Digits stopped after ten minutes.** The drafts broke far more than they fixed. In 19 to 56 of 174 requests, a stretch of Haiku's answers belonged to the picture before. The mix-up starts in the middle of a request, mostly at picture 6 to 8. The simple question alone never showed it, so neither the baseline nor a rehearsal could.
- **Cause.** A 28-pixel digit is one visual token for Haiku, next to a caption of a dozen text tokens. The ontology named 112 pixels, but the image preparation only ever shrank pictures.
- **Fix.** `min_edge` in `image_prep.py` enlarges a tiny picture by the smallest whole factor that reaches it. Only the Claude client asks for it (200 pixels). Luna got 1,867 of 1,920 training digits right at 28 pixels and 1,820 at 224, so every other model keeps the original size, the drafter and the Decisions models too. The captions did not change.
- **The digit study** begins with a new baseline: all three judges (twice) and both Decisions models on the 1,000 validation digits. Luna stays the named best model, because its pictures did not change.
- **The tree's yes or no questions** were tested on Haiku at 224 pixels as well (`scripts/question_shape_check.py`, 600 training digits, $0.09): no shift.
- **Photos are not affected.** Luna's changed answers match the photo before no more often than chance.
- **Lesson for the next area.** Check a new judge with a rule in its prompt, not only with the simple question: compare each answer with the true label of the picture before it.
- **Left.** The digit study from the beginning, and both results. Open: whether Gemini and the Decisions models read larger digits better.

### 23 December 2026 · Picture size for every model, and a second photo study

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **Every model was tested for small digits,** on training digits only: [tokens, results and what to check for a new model](docs/image-size.md). Luna through the Decisions API needs them twice as wide and high (1,690 to 1,847 of 1,920 right), so its client enlarges a picture under 56 pixels, alone and in a tree (`979ceb8`). Haiku needs the 224 pixels it has: at 56 it reads the simple question as well, but mixes up neighbors once a rule is in the prompt.
- **Why Luna's photo rules fail.** [Luna cannot see what they describe](EXPERIMENTS.md#why-lunas-photo-rules-fail--23-december-2026), Haiku and Astra can. So Haiku is to learn on photos as well.
- **Changes for studies that start from now on.** A tree branch needs repeated mistakes in nine requests in place of eight, because six have to be left for the third draft. A question whose branches agree on another label is refused: it renamed the branch, and no check saw that (found by Claude Duet). The study runner no longer dies when it cannot read a record while it watches the day's limit.
- **A hint about sharing rules.** The digit rule that the graph kept for Haiku makes Luna worse on training digits, 1,867 to 1,825 of 1,920. A rule grown for one reader is not automatically good for another.

### 23 December 2026 · The first round stopped, a wider search for the second

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC. The owner stopped both studies at 02:44 and asked for a graph and a tree that really grow, in both areas and fast.

- **Why the first round stayed small.** One writer at a time, shown mistakes of all kinds at once. And a fault of ours: a tree branch's images were asked in requests of their own, so the check, which counts by request, could not pass at a small branch. Fixed in `22c18c5`: a tree question is now asked in the same mixed requests of ten as the first question.
- **The new loop, one for both arms** (`--writers 12`): each writer gets one kind of mistake with right answers next to it, every draft is tried out and stays in a pool, and the best are checked on images that no writer saw. [How it works](docs/graph-vs-tree-rule.md#how-both-arms-grow), [the code](docs/TECHNICAL-REFERENCE.md#many-writers). The checks are as strict as before.
- **The training check looks at the rule's own label.** A second rule flips 2.6% of Haiku's digit answers at random. Counted over all changes, a good rule drowns in that.
- **Larger sets,** `scripts/build_large_validation.py --again`: three times the training images and five times the validation images. The 1,000 final images of each area are the same, still unread.
- **Faster.** Graph and tree run side by side, with 64 (digits) or 96 (photos) open requests each. Photos are uploaded to Anthropic once and named by file id, with the rules after them, so that Claude can keep the photos in its cache (`scripts/upload_photos.py`, `RUSH_ANTHROPIC_FILES`). Uploads last two days and end from 25 December, 02:50 on. The study uploads again what ends too soon.
- **Tests before it,** about $19 on training images: [48 focused rules, and the reason before the label](EXPERIMENTS.md#many-focused-rules-and-the-reason-before-the-label--23-december-2026).
- **Traps.** Photos before the question change Haiku's answers, so the question stays in front. The starting question read against itself also moves answers toward one label or away from it, so changes in both directions have to count. With one label named by a rule, `flips.about` has the numbers.
- **Left.** Credit on both accounts, then the start of both studies, their results, and the page on picture sizes with the last numbers for Luna.

### 23 December 2026 · The second round's faults, and a third round

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **The second round** grew from 04:37 to 05:25 and was stopped before its final reading, because its records showed why so little was kept: [five faults and what changed](docs/graph-vs-tree-rule.md#the-second-loop), [its results](EXPERIMENTS.md#the-second-round--23-december-2026). All final images are unread.
- **Digits at 280 x 280 for every model,** by the owner's decision ([numbers](docs/image-size.md)). One place in the code: `DIGIT_SENT_PX` in `pipeline/labeling/image_prep.py`.
- **More digits:** 20,000 training, 10,000 validation, 5,000 final (`scripts/build_large_validation.py --more-final`). They hold the earlier sets, with every image in the part it had.
- **A tree's question now says that it is for every image** (`kg_label.question_for_each`). A question that fits one photo of ten was answered for that one alone. Missing answers are asked for up to three more times.
- **Short trials** (`--short-trials`, digits only): while drafts are only ranked, the judges name the label alone. [Haiku ranks digits as well that way, in half the time](EXPERIMENTS.md#ranking-drafts-by-the-label-alone--23-december-2026). With photos and a rule it starts to think, so photos keep the full answers.
- **Uploads after a change of preparation.** `scripts/upload_photos.py` makes every photo ready again and keeps the uploads that come out the same, byte for byte. Of 10,760 photos, 12 differ (smaller than 200 pixels, no longer enlarged).
- **Growth started again at 06:07** in both studies, from commit `28b89f2`, after their finished first steps. Refused questions had come back in the tree below idle ones and used up its steps ([what changed](docs/graph-vs-tree-rule.md#changes-to-this-page)). 20 minutes of digit growth are thrown away ([numbers](EXPERIMENTS.md#the-second-round--23-december-2026)).
- **Left.** The growth of both studies, their final readings, and the report.

### 23 December 2026 · Why trees stay small, and one more tree in each area

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **State at 07:40.** `genai-growth-3` is complete, [its result](EXPERIMENTS.md#the-third-round-ai-photos--23-december-2026): the graph's one rule brings no proven gain on the final photos (965 of 1,000 right, 962 without it), and the tree kept nothing. In `mnist-growth-3` the graph has ended (two rules, 9,372 to 9,456 right of 10,000 validation digits) and the tree too (54 steps, six changes, 9,366 to 9,445). Both ended after five rounds of 12 writers without a keeper. Its final reading runs since 07:33.
- **The finding.** Haiku answers a tree's question far better when all ten images of a request come from the same branch: [the tests](EXPERIMENTS.md#asking-a-trees-question-branch-by-branch--23-december-2026). A second look without a learned question does not help.
- **Built:** `--question-shape branch` (`14746ec`), read by the final reading as well, and `scripts/build_large_validation.py --second-final`, because the first 5,000 final digits are read by the third round. [How it works](docs/graph-vs-tree-rule.md#the-tree-that-asks-branch-by-branch). The decision was written down before any final number was known (`5abf348`).
- **New trees,** everything as in the third round but the way a question is asked. Their final readings hold them against the graphs of the third round.
  - `genai-tree-4` ran from commit `14746ec` (`study-20261223T070802-763a72`). It stopped growing at 07:45 after 15 steps, with one change kept in step 3: 4,821 to 4,831 of 5,000, false alarms 5.1% to 4.5%, recall 97.9% to 97.7%. **Complete 08:09, $49.28. On the 1,000 final photos: tree 963, graph 963, simple question 961, all within chance.** [Numbers](EXPERIMENTS.md#the-new-photo-tree--23-december-2026).
  - `mnist-tree-4` had 9,446 of 10,000 right after two steps, as many as the third round's tree after 31, and then kept nothing in eleven steps. Stopped at 07:21 for `$10.54`, its final digits unread. The reason: [a confidence and a reason pull Haiku toward yes](EXPERIMENTS.md#yes-or-no-alone).
  - `mnist-tree-5` replaces it: yes or no alone for every question below the first (`--short-answers`), in the checks and in the final reading too. It grows since 07:28 from commit `2886957` (`study-20261223T072519-6e2467`, tree `texp-20261223T072855-347265`) and kept a question in each of its first four steps (9,362 to 9,443 of 10,000).
  - For photos yes or no alone is no clear gain, so `genai-tree-4` goes on as it is.
- **A tree below the graph** (`c407423`, option `--start-policy`, study `mnist-graph-tree`): the digits' graph and tree correct different mistakes, and [together they do better than each alone](EXPERIMENTS.md#the-tree-below-the-graph). So one more tree grows from the graph's answers. [Its rules](docs/graph-vs-tree-rule.md#the-tree-below-the-graph), written before any final number of digits was known. Its 5,000 final digits are new (`MNIST-20000.third.*`, `--second-final 5000 --final-name third`).
- **Three small faults in how the tree picks its checks** are fixed for later studies (`490490b`), [here](docs/graph-vs-tree-rule.md#found-while-the-third-round-grows). None could keep a question that does not work.
- **For the report:** `python -m scripts.summarize_study STUDY --points` prints the course of growth as JSON, for a plot.
- **Left.** Both trees, all final readings, the report, then PR 48 to `main`.

### 23 December 2026 · One image per request, example pictures, and the fourth round

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **Results.** Digits, third round: graph and tree both beat the simple question on 5,000 fresh digits, and neither beats the other. A second study confirms it on 5,000 more, with a new tree. Photos: nothing proven in the third round, and the second photo tree is as good as the graph. All in [EXPERIMENTS.md](EXPERIMENTS.md#the-two-growth-studies--22-and-23-december-2026).
- **Two findings about how to ask.** [One photo per request](EXPERIMENTS.md#one-image-per-request--23-december-2026) cuts Haiku's false alarms from 5% to 0.7%, without any rule. [Labeled pictures of its own mistakes](EXPERIMENTS.md#example-pictures--23-december-2026) lift Haiku on digits from 9,330 to 9,647 of 10,000, without any written rule.
- **The fourth round** grows a graph and a tree in each area from there: [photos](docs/graph-vs-tree-rule.md#photos-one-per-request), [digits](docs/graph-vs-tree-rule.md#digits-one-per-request). New in the code: `per_request` and `example_uploads` in a study, `--question-shape alone`, `--example-pictures`, `--rules-by-example` and `--trial-part` ([reference](docs/TECHNICAL-REFERENCE.md#many-writers)).
- **On photos nothing grows from there.** With one photo per request Haiku gets 1.7% wrong. The tree tried 120 questions, and none set more than three photos more right than wrong. 16 of the graph's rules were checked in full, and all failed, because they push real photos toward "AI".
- **Google refuses every Gemini request since 09:13,** because the project reached its monthly spend cap. Only the owner can raise it. Three final readings wait for it: the Decisions models in `mnist-growth-3` and `mnist-tree-5`, and all judges in `mnist-graph-tree` (`study-20261223T075525-ee15af`), whose older code reads them together. A stopped final reading goes on from the parts it has (`--go-on-from`, `run_study.py --resume`), at no cost for these.
- **Three faults found after `mnist-round-4` had started, all before it kept anything.** Pictures of an improved rule carried one label for all four (`a062048`). Example pictures were uploaded at 1,024 pixels while a digit request asks for 280, so they would have been sent again with every request (`3bde919`). And nearly every request opened a new connection, because the SDKs keep only 100. The study machine's line dropped out five times between 09:43 and 09:57, and the live site uses the same line (`598ec10`). Growth runs since 09:59 from `598ec10`, with 64 requests at a time for each arm in place of 128.
- **After the fourth round's final readings,** Haiku reads the same final images in the plain forms that the rule page names: photos with the question first, digits ten per request and with random examples. A policy that does not beat them is reported like that.
- **Left.** Growth and final reading of both studies, the open Gemini parts, the report as a Google Doc, the hypothesis table in the [design document](docs/DESIGN-priors-and-fundamental-rules.md), the site's side of example pictures (thread "Check and polish RUSH website"), then PR 48 to `main`.

### 23 December 2026 · Photos of newer generators, and one more photo study

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **Why.** On the photos so far Haiku gets 98% right with one photo per request, and nothing grew from there. On [1,000 photos of five newer generators](EXPERIMENTS.md#photos-of-newer-generators-a-trial--23-december-2026) it gets 87% right.
- **Haiku cannot learn there, Claude Sonnet 5.6 can.** Labeled pictures, 36 written rules and 150 small questions gave Haiku no proven gain, because it does not see enough. Sonnet gets 912 of 1,000 right and is too careful with "AI". One rule about how sure it must be lifts it from 454 to 474 of 500, and with a written rule it gets 480.
- **The study** is `genai-pairs`, with Sonnet as the learner. [Its rules](docs/graph-vs-tree-rule.md#photos-of-newer-generators). New in the code: rules that the program counts (`--rules-by-count`), the same line as a tree question that costs no call (`--split-on-confidence`, `pipeline/tree/first_answer.py`), `--idle-rounds`, and the judges `anthropic/claude-sonnet-5-6-low` and `anthropic/claude-opus-5-6-low` with their prices. [`web/run-trigger.js`](web/run-trigger.js) got the two prices from `python -m scripts.sync_model_prices`.
- **The sets** come from pairs of a real and an AI picture ([`build_photo_pairs.py`](scripts/build_photo_pairs.py)): 1,200 to learn from, 1,500 for validation, 1,500 final and 372 of two generators that nobody learns from. The downloaded collection and the filter's answers stay on the study machine, in a folder that git ignores.
- **Fixed on the way.** A set of example pictures shows twelve mistakes also in an area with two labels (before, it would have shown four). And an example picture may have any file name: a file called `dev_golden_…` made the check of a new graph refuse the rule, because a rule's words may not name images.
- **The third look.** Haiku reads a photo twice, before and after the question, and Claude Opus 5.6 decides where the answers differ: [3,476 of 3,500 final photos right](EXPERIMENTS.md#a-third-look-where-two-readings-disagree--23-december-2026), the best result on the older photos so far. It is not part of the product.
- **Left.** Follow `genai-pairs`. After its verdict, Opus reads the simple question once on its final photos. All points of the entry before this one that are still open.

### 23 December 2026 · The newer photos are done, and a tree may ask a second reader

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **`genai-pairs` is complete,** $73.03. [Growing helps on photos for the first time](EXPERIMENTS.md#the-study-on-newer-photos--23-december-2026), and graph and tree both learned only how sure Sonnet has to be.
- **`genai-readers` is complete,** $7.56 (`study-20261223T121018-3d7560`, from commit `7a134ab`), after `genai-second-reader` had collected Opus's answers for $17.29. [The tree with two readers](EXPERIMENTS.md#two-readers-in-one-tree--23-december-2026) beats Sonnet's own tree and does not beat Opus alone.
- **New in the code** ([reference](docs/TECHNICAL-REFERENCE.md)): `--second-reader-votes` for the tree, `--answers-from` for a final reading, steps that use an earlier study's answers (`study/step`), and `run_study.py --end-growth`, which closes a graph's growth by hand and lets the study go on (`f684985`). `RUSH_ANTHROPIC_ONCE=1` leaves out the hour-long cache for photos that nobody reads again. It is dearer than no cache for a single reading.
- **On the live site.** The release `a700451` shows both photo studies in Prompt lab and in Results without a change. New fields that it does not use yet: `second_reader` and `answers_from` in a final reading, `answers_of` on a step, `growth_ended` on a step and `growth_stopped` on a graph's run.
- **`mnist-graph-tree`,** Haiku's part: [one question below the graph adds 6 of 5,000](EXPERIMENTS.md#a-tree-that-starts-from-the-graph--23-december-2026). It still waits for Gemini.
- **`mnist-round-4`** grew for two hours and a quarter. The tree ended by itself at 11:44. The graph's growth was ended by hand at 12:13, [as written down before](docs/graph-vs-tree-rule.md#changes-to-this-page), after three steps in a row without a kept rule.
- **Left.** The final reading of `mnist-round-4` and three extra readings of the same digits (the usual form, random labeled digits, the third round's graph in its own form). Gemini's part of five studies, once the owner has raised the spend cap. The report as a Google Doc, the site's side of the new fields, then PR 48 to `main`.

### 23 December 2026 · One more tree, below the fourth round's graph

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **`mnist-graph-tree-4`** runs since 12:30 from `2a3255d`. Haiku reads all 30,000 digits with the grown graph, then a tree grows below it, then both are read on the 5,000 final digits of the fourth round. [Its rule](docs/graph-vs-tree-rule.md#digits-a-tree-below-the-fourth-rounds-graph) went to GitHub at 12:21, before any final number of that round was known. MNIST has no unused digits for a fifth final set.
- **New in the code.** The writers of such a tree are told that the first answer also saw labeled pictures, and how many of each digit (`example_pictures` in `notes.start_policy`). The last step may keep 64 requests open (`--concurrency 64`). With the usual 24, a final reading with one digit per request takes over an hour.
- **Money.** The whole push had cost [$846.78 at 12:25](EXPERIMENTS.md#what-the-whole-push-cost--22-and-23-december-2026), less than the $873 noted before, which had counted some side tests twice.
- **Left.** Haiku's verdict of `mnist-round-4`, expected at 13:25, and its extra readings. The result of the new tree, expected before 14:45. Then the points left open in the entry before this one.

### 23 December 2026 · The fourth round is done: on digits the graph wins

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **`mnist-round-4`,** Haiku's verdict at 13:21: [graph 4,866, tree 4,804, simple question 4,673 of 5,000](EXPERIMENTS.md#the-fourth-round-digits--23-december-2026). The graph beats the tree for the first time (p < 0.001). What changed is that its rules may be labeled pictures. 27 random labeled digits already bring half of its gain. The two policies do harm to Luna.
- **`mnist-graph-tree-4`** [kept nothing](EXPERIMENTS.md#a-tree-below-the-new-graph--23-december-2026), and [as settled at 13:10](docs/graph-vs-tree-rule.md#changes-to-this-page) it was not read on the final digits.
- **All final tests in one table** are at the top of [the growth studies](EXPERIMENTS.md#the-two-growth-studies--22-and-23-december-2026). [What they say about each hypothesis](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence) is up to date.
- **Money.** [$891.85 at 13:24](EXPERIMENTS.md#what-the-whole-push-cost--22-and-23-december-2026) of the $1,000 that the owner allowed for this push. After it, $60 a day counts again. The raised limit on the study machine holds for 23 December (Pacific) only.
- **All paid work of this thread has ended,** except for Gemini. We stopped `mnist-round-4` and `genai-round-4` at 13:31, with every reading of Haiku and Luna complete, because the site shows a final result only once its study has ended. Both go on for Gemini with `tools/start_study.py STUDY --continue`, from `prepared-f684985` and `prepared-25e6770`. Gemini Decision 2 stands in their results with 0 right and everything unanswered, which means "not read".
- **Every hosted GPT-6 judge now marks the shared part of a request** for OpenAI's cache, not only Luna (`pipeline/providers/openai_client.py`). It matters when each image comes alone behind many example pictures. Checked with made-up answers, not yet with a real call.
- **OpenAI has had no credit** since some time between 13:21 and 13:37, so Luna, Luna Decisions, Astra and Sol are all refused. The owner has been asked. No study was running. No growth can start before it is back, because Astra writes the rules and questions.
- **Two more questions on newer photos, answered at 13:50 with Claude alone** ($13.79, the push stands at $905.63). [Twelve labeled photos](EXPERIMENTS.md#labeled-photos-for-sonnet--23-december-2026) in front lift Sonnet from 1,372 to 1,440 and 1,447 of 1,500 validation photos, with 1.3% false alarms in place of 0.8%. With a cutoff on both sides the gain misses the limit we had set by one photo. And from stored answers: [asking Opus only where Sonnet is unsure](EXPERIMENTS.md#two-readers-in-one-tree--23-december-2026), one photo in eight, gets as many right as the tree with both readers, with half the false alarms and for 63% of its price.
- **Left.**
  - Gemini's part of five studies, about $30, once the owner has raised Google's spend cap. Digits first.
  - The second look on top of the new graph, from the thread "Reach leading MNIST accuracy". Its one reading of the fourth round's final digits belongs next to the table of that round. The official MNIST test digits stay closed until then.
  - Prompt lab's side of what grew: pictures inside a graph's rule, a tree that starts from a graph, and a study that ended early because nothing grew (thread "Check and polish RUSH website").
  - PR 48 to `main`.

### 23 December 2026 · A second photo graph, grown from labeled photos

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **`genai-pairs-2`** is written, tested and rehearsed with made-up photos and answers. [Its rule](docs/graph-vs-tree-rule.md#photos-of-newer-generators-a-graph-that-may-show-photos) was written at 14:19, before any of its numbers. Claude Sonnet 5.6 grows a second graph on the photos of `genai-pairs`. Its drafts are labeled photos, each missed AI photo with the real one it was made from, and lines about how sure Sonnet must be. Then it reads 2,500 photos that no model has judged, against the simple question and the tree of `genai-pairs`. Opus 5.6 reads them once after that. About $60.
- **It needs no OpenAI model,** so the missing credit does not hold it up. `run_experiment.py` can now grow a graph with `--writers 0`, from drafts by example and by count alone.
- **It pays for no answer twice.** A graph step may take over stored answers to the starting question (`start` in `studies.json`, `--start-answers`, [`pipeline/stored_answers.py`](pipeline/stored_answers.py)). In `genai-pairs` such answers cost the graph $4.14 a second time.
- **Fresh photos.** The collection has 2,762 pairs left that no model has judged and whose two pictures are photographs (553 of Stable Diffusion 3.5, 322 of FLUX.1, 403 of FLUX.2, 695 of Qwen-Image, 789 of Z-Image). `build_photo_pairs.py --second-final 2500` takes 1,250 of them, 250 from each generator. Nano Banana 2 and GPT-Image 2 are used up.
- **Left.** Draw the photos on the study machine, start the study, and add its results here, to [EXPERIMENTS.md](EXPERIMENTS.md) and to the [hypotheses](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence).

### 23 December 2026 · Paused, the second photo graph wins, and what the push could have cost

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **The owner paused all experiments at 14:41.** The last paid call was at 14:37. Nothing runs, and nothing starts by itself when a provider has credit again. Leave the prepared release folders, the stored answers and the shared Python environment in place.
- **`genai-pairs-2` is complete,** `study-20261223T142603-50c22b` from `ba71512`, $55.14. [The graph kept twelve labeled photos and beats the tree](EXPERIMENTS.md#the-second-photo-graph-grown-from-labeled-photos--23-december-2026) on 2,500 photos nobody had read: 2,409 to 2,387, with 1.4% false alarms in place of 3.9%. The simple question gets 2,276. Opus 5.6 on the 5% where Sonnet is unsure makes it 2,442, for $2.45 per 1,000 photos ([`ask_where_unsure.py`](scripts/ask_where_unsure.py)). 1,512 pairs that no model has judged are left.
- **The six nearest labeled digits** lift the finished digit graph [from 9,708 to 9,822 of 10,000 training digits](EXPERIMENTS.md#examples-chosen-for-each-digit). [The final test is designed](docs/graph-vs-tree-rule.md#digits-the-nearest-labeled-digits-join-the-graph) and not built.
- **Money.** [$966.09 in all](EXPERIMENTS.md#what-the-whole-push-cost--22-and-23-december-2026): Anthropic $664.51, OpenAI $244.09 until its credit ran out between 13:21 and 13:37, Google $57.49 until its monthly cap was reached between 08:27 and 09:13.
- **[What the push could have cost](EXPERIMENTS.md#what-the-push-could-have-cost--23-december-2026).** The same two graphs would cost about $50 each today, final test included. `scripts/cost_review.py` counts it from the records and calls no model. That script and the code of the next three points are in [pull request 48](https://github.com/attdobi/RUSH/pull/48) and not on `main` yet.
- **The start that every request shares is now marked for Claude's cache** (`pipeline/providers/anthropic_client.py`). Claude keeps it from 512 tokens on, and Haiku's simple question has about 610, so it should cost half as much. Tested with a stand-in only. The first paid run has to show cached tokens for the simple question in its records.
- **Claude's readings that can wait may go out at half price:** `--half-price` for one judge pass and for a final reading, `half_price` for a judges' step of a study. A run writes its requests down, sends them in batches, waits, and labels as usual with the answers. New: `pipeline/providers/anthropic_batches.py` and its tests, which run Anthropic's own SDK against a stand-in server. The whole Python suite passes.
- **The first paid run at half price** should be small, one judge pass on 50 images. Check in its records that every request was answered, that the cost is half, and how many requests found their shared start in the cache. Photos sent by file id have not been tried in a batch. Their documentation does not mention it, the SDK's types allow it. If a request is refused for that, nothing is billed.
- **Left, without a paid call.** Half price for Luna and Gemini. Final readings and draft checks that stop when the result is clear.
- **Left, only after the owner's go.**
  - The six nearest digits in the graph, about $13. The plan is below.
  - The second look at doubtful digits, about $2.20, and about $3.50 for the official MNIST test digits (thread "Reach leading MNIST accuracy").
  - Gemini's part of five studies, about $30, once the owner has raised Google's spend cap: `mnist-round-4` from `prepared-f684985`, `genai-round-4` from `prepared-25e6770`, then `mnist-growth-3`, `mnist-tree-5` and `mnist-graph-tree`, each with `tools/start_study.py STUDY --continue`. No verdict depends on it.
- **PR 48 to `main`** and the site's releases stay with the thread "Check and polish RUSH website".

**How to build the six nearest digits.** Requests have to look exactly as in the test, or its numbers do not carry over.

- One user message: the line `Examples that people have labeled. Do not return items for them.`, the graph's 27 pictures, each behind its caption (`EXAMPLE, correct label 8:`), the six nearest in the same form with the farthest first, then `Now the images to classify:`, `IMAGE 1 image_id=img001`, the digit, and the question with the graph's written rule. The cache mark stands on the 27th picture only, because the six change with every digit.
- Distance: the 28 x 28 original files as gray values, squared Euclidean, ties to the lower image name, never the image itself. The memory is the 10,000 training digits of `mnist-round-4` that writers may look at.
- In a policy node: a list `nearest_examples` next to `canonical_examples`, with one line for how many, the file of labeled images and its checksum. `_LISTS` in [`draft_validation.py`](pipeline/draft_validation.py), [`policy-node.schema.json`](schemas/policy-node.schema.json) and `name_examples_by_label` in [`kg_label.py`](pipeline/providers/kg_label.py) have to know it. At most one such rule in a policy, and its sentence is never sent to a judge.
- A new module finds the nearest with `numpy`. A `LabelRequest` carries them, `example_pieces` shows both kinds, and [`runner.py`](pipeline/runner.py) picks them for each image and writes them into the vote and the manifest.
- [`run_experiment.py`](scripts/run_experiment.py) gets `--nearest-examples N` and a finished graph to start from. The final reading reads the graph with the six, the graph alone, the tree, the simple question and the six without the graph.
- The digits uploaded to Anthropic for the test expire on 25 December from 14:01 on. Uploading them again is free.

### 23 December 2026 · Side tests leave the headlines, and some photos show only blurred

Claude thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`. Times are UTC.

- **Release `3182359` is live since 16:33 on 23 December,** build `20261223-1633-4005`, after the owner's yes. All pages were checked through the public address. The way back is code `a700451`, but it ignores the list of covered photos. `e9cc772` and `ba0482b` are withdrawn and must never be released: they draw training photos with nudity openly.
- **The owner's rule of today:** only cheap models label in the agreed experiment. The four studies in which Sonnet or Opus labeled are side tests on every page (`agreed` in `web/study-format.js`), and what growing and labeling cost stays visible (Run page, "Growing or labeling").
- **Checked against the real study records:** headlines, the cost table and the side tests. The table's sums equal the records, $376.34 for digits, $252.53 for photos and $153.02 for the side tests.
- **All photos were read twice for nudity and gore.** 1,084 ids and 60 paths are on the host's private list. Files in the folders of source photos and thumbnails open only if a published manifest names them.
- **Left.** The owner's answer to the cleanup idea. The labels of the two older published benchmark sets can be read under `/manifests/`, while the Run page calls the benchmark locked: close them or change the word.

### 23 December 2026 · The experiments have ended, and every labeler labels every image

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **The owner ended the experiments:** no more tests, no more data collection. What the entry "Paused" above lists as open will not run. The last paid calls were one reading each by Luna and Gemini 3.5 Flash-Lite of [271 digits that Haiku had missed](EXPERIMENTS.md#the-second-round--23-december-2026), $0.15, at 16:12 and 16:36.
- **What the runs were:** we fixed one model as the labeler, Claude Haiku 5.5, and tried to improve its decision quality. The next growth study tries that with a group of labelers. Then Haiku, Luna and Gemini 3.5 Flash-Lite label every image, as in the README's standard run, and their majority decides.
- **What the other labels tell us** was counted from the stored final answers, with no new call: each labeler alone, the majority vote, and the images on which the three disagree ([results](EXPERIMENTS.md#what-the-labels-of-luna-and-gemini-taught-us)). In the third test of both studies Gemini's answers are missing.
- **The four runs with Claude Sonnet and Opus** stand [in a section of their own](EXPERIMENTS.md#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026), beside the two studies: other photos, and dearer labelers. The entries above were written before that and count them among the graph's wins.
- **One story everywhere.** The owner's report, the first section of [EXPERIMENTS.md](EXPERIMENTS.md#the-answer--22-and-23-december-2026), the README and the [rule page](docs/graph-vs-tree-rule.md) tell the same story with the same numbers: what we tested, what we learned, the next steps. If one changes, change the others too.
- **Corrected at 18:15, after a review of the report:** Gemini 3.5 Flash-Lite got better in two of seven comparisons, not three. The photo tree of test 2 changed none of its answers. A tree starts from a labeler's second reading of the simple question, so the +9 against the mean of both readings was only the difference between those two. Every tree is now also [counted against its own start](EXPERIMENTS.md#exact-counts-for-each-labeler), and no other verdict changes. Compare a tree that way first when a labeler has read it once.
- **Stored answers as a file:** [hard-digits-339.csv](docs/data/hard-digits-339.csv) has what all three labelers said about each of the 339 digits that Haiku missed, with confidence, reason, picture size and run.
- **Exact costs.** The two studies cost $625.60 of the $966.09. The split published before had counted the runs with Sonnet and Opus as growth, and broken-off tries as first answers.
- **Left:** [the list at the top of this page](#what-is-left).

### 23 December 2026 · The Decisions APIs walked the grown digit tree, the last run

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4` (PR 48). Times are UTC.

- **The owner's word,** 23 December, 18:15: run the Decisions APIs of OpenAI and Google on the grown digit tree, one time, for no more than $10. After a first try that broke off he allowed one more at 19:08. With this the experiments are over.
- **The result.** The tree of digit test 3 helps neither. OpenAI's API gets 4,636 of 5,000 right with the simple question and 3,916 with the tree, Google's 4,758 and 4,742 (p 0.14). [Table and what it means](EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree).
- **Records.** Study `mnist-decisions`, `study-20261223T183339-6744b8`, completed at 19:17. Its reading is `final-20261223T190837-ac4bdb`, $2.33. The first try is `final-20261223T183343-e6a858`, $0.70.
- **Why the first try broke off.** Google's safety filter refused one harmless digit. That comes back as an error without a token count, and the script took it for a lost call and ended the whole reading. Since commit `297962d` such an image stays unanswered and counts as wrong, lost calls are asked once more, and each API reads on its own, so one cannot stop the other. The second try took over what OpenAI's API had already answered.
- **Photos.** Nothing was read again. The scores come from the stored answers of photo tests 1 and 2.
- **Also new in PR 48:** a paid study asks all three labelers or gives the owner's reason, a study can have a spending limit of its own, a photo tree starts with the simple question's own request, and Claude's half-price readings take over the answers of a run that broke off.
- **Checks.** 2,971 Python tests pass and 5 are skipped, 272 JavaScript tests pass. The study was rehearsed for free against stand-ins, also with refused digits.
- **Left.** The step with [a group of labelers](#what-is-left), which needs the owner's word.

### 23 December 2026 · Prompt lab with three tabs and one bar

Claude thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`. **Live since 23 December 2026, 20:34 UTC**, release `30a0a2c`, build `20261223-2034-9258` (way back: `37b9f93` in the host's site repository). The owner approved the pictures of the idea (16:49 UTC) and the release (20:33 UTC). The same release brings the [clear switch between the two datasets](#23-december-2026--a-clear-switch-between-the-two-datasets).

- **Three tabs:** Graph, Tree and Details. Details has a second row with everything else: Traces, Rules, Drafter, Judge, Sandbox and Other runs (`#labParts` in `web/index.html`, `VIEW` and `setMode` in `web/lab.js`). Nothing was deleted, and every old address still opens its part. New addresses are `#lab-runs` and, for the list of rules, `#lab-records`.
- **One bar** under the graph and the tree, `web/grow-bar.js` and `web/grow-bar.css`: "Watch it grow", a track to drag, the full screen. It replaces the stepper, the chips, the size switch and the layout switch. The hidden `#policyGraphVersion` stays the source of the graph's version, and only the Archive shows it.
- **One line** below it says which step is on show and what it changed. For a run that judges several questions together it names what validation kept by comparing the trees, because the record's `stack_gate` can say "rejected" for an iteration whose own question was kept.
- **The tree always fits as a whole** (`fitStage` in `web/tree-view.js`). The stage has the height of the last version, so the bar does not move while the tree grows. Larger working trees are drawn smaller.
- **Steps without a run.** The older graphs of the photo example have no run record, so the line compares each with the one before it (`sinceTheStepBefore` in `web/policy-graph.js`). The first use of the bar fetches all steps, three at a time, so that the drawing keeps up.
- **On a phone** a card opens only on a tap, or on a walk, and the page moves so that the chosen rule or question stays above it (`barEnd` in `web/grow-bar.js` measures the part of the top bar that stays). Search, zoom and the list of rules are in the full screen and under Details.
- **Another run's tree,** chosen under Details, is named in the line at the top with a way back to the example.
- **Tests.** `tests/grow-bar.test.cjs` is new. `tests/smoke.cjs`, `layout.cjs` and `prompt-lab.cjs` use the new tabs. In a clone without the private images `smoke.cjs` ends on their missing files, after all its page checks passed, and `tree-and-axes.cjs` needs the recorded digit runs.
- **Left.** The idea for Results (Findings, All runs, Review), with pictures of its own first.

### 23 December 2026 · A clear switch between the two datasets

Same thread, branch and release, live since 20:34 UTC. The owner (17:27 UTC): the dropdown with MNIST and GenAI is hidden, the home page has to say that there are two datasets to explore, and the switch between them has to be clearer.

- **On every page** both datasets stand side by side in the top bar, and the one on show is filled (`#demoSelector` in `web/index.html`, `.demo-menu` in `web/system.css`). The dropdown is gone. On a phone the buttons say GenAI and MNIST.
- **On the Overview** "Two datasets to explore" stands under the title: one card per dataset with drawn samples and its question (`DATASETS` in `web/about.js`, `.data-card` in `web/overview.css`). The samples are drawings, not images from the sets.
- **Any element with `data-demo-id`** switches the dataset (`bindDemoSelector` in `web/app.js`), and `applyDemoChrome` marks the open one with `aria-pressed`. In the archived side test neither is marked.
- **Tests.** `tests/dataset-switch.test.cjs` is new. `tests/smoke.cjs` switches with the card.

### 23 December 2026 · A link to the results report, and no gain where asking again gets as far

Same thread, branch and release, live since 20:34 UTC. The owner allowed a request (17:53 UTC) to link the site to the results report and to carry one correction into it: Gemini with the tree of the second photo test is no clear change.

- **Links.** "Results report ↗" stands at the top of Findings (`.results-report` in `web/index.html` and `web/study-results.css`) and in the footer. Anyone with the link can open the document.
- **The correction.** The site never gave a count of Gemini's gains. Its table "Other readers and policies" showed 846 → 864 with p 0.026 and no word on the second reading of the simple question, which also got 864. The table now names both readings per model and marks such a row "No clear change". The same rule keeps a loss inside that range out of "It did not help every model" (`askedAgain`, `between` and `bothReadings` in `web/study-verdicts.js`).
- **"Not read by every model"** replaces "some models have yet to read it", because the experiments have ended.
- **Tests.** Two more in `tests/standing.test.cjs`.

### 23 December 2026 · Used images named, readers that did not learn, and faults from the last check

Same thread, branch and release, live since 20:34 UTC. A data record went live a minute later: GPT-6 Luna's and Gemini's answers to the 271 hard digits, on the Run page (`study-20261223T161204-339271`).

- **A corrected sentence.** The final images of round four on digits were not all new: 410 of the 5,000 had been in an earlier plan. Findings said "that no earlier step had used". It now says "5,000 final images, 4,590 of them never used before". The owner asked for exactly this (18:26 UTC). The number stands in `scripts/studies.json` under `used_before`, by plan, and `pipeline/web/studies.py` adds it to the step. No run was needed.
- **Readers that did not learn.** A study can test a grown policy with models that took no part in the learning, such as today's reading by the Decisions APIs (`study-20261223T183339-6744b8`: the grown digit tree made OpenAI's worse and left Google's as it was). Its step keeps the comparisons as `readers_final`, not `final`. `carried` in `web/study-verdicts.js` shows them on the Run page, and Findings has a part for them below the newest result. They never lead a page and never count as learning. No verdict was planned for them, so p alone decides, shared by all comparisons of the study.
- **Faults the last check found on a phone.** In the full screen, and on the page of a short phone (390 × 664), the card of a rule covered the rule itself (`clearTheCard` in `web/policy-graph.js`). While the growth plays, the page now stays where the reader scrolled it. After a scroll, 3 px of the dataset switch stood above the menu (`web/system.css`).
- **Smaller ones.** The first jump on the slider marks what is new in that step. The line below the graph names a rule that got a new name, and a rule that a run left out because it started from an earlier graph. A step without a known run no longer claims that nothing was reworded, because the page can't tell. The digit tree keeps one direction in low windows too (`state.across` in `web/tree-view.js`). The play button has its words while a tree loads. High contrast shows which dataset is open.
- **A reading that broke off.** The first try of the Decisions APIs stopped after 572 of 5,000 digits for one of them. The table on the Run page would have shown 546 of 5,000 right. Now such a reading has no row: a line says how many images it answered. Findings leaves the study out until the policy was read (`tables` in `web/study-verdicts.js`, `web/standing.js`). Its button for the answers is gone too, because the server opens final images only once their reading is complete. The answers of a finished reading without a learner open on its first reader, not on an empty table (`final` in `web/study-readings.js`).
- **Known and left.** A tree in the full screen of a phone held sideways has very small letters. A choice made in the first moment after the graph appears can be lost, and Back after a switch can keep the second dataset if the first address named none. Both are on the live site too.
- **Tests.** Added to `tests/standing.test.cjs`, `tests/studies.test.cjs`, `tests/grow-bar.test.cjs` and `tests/test_web_studies.py`.
- **Left.**
  - The Summary page of the AI photos usually opens on a side test with Claude Sonnet as labeler. Repaired in the last entry.
  - The owner (20:43 and 20:48 UTC) wants the digits graph of 23 December in front in place of July's, and with more nodes. Built in the last entry.

### 23 December 2026 · Why the graphs stayed small

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`. No model was asked: everything is counted from the stored records of the four graphs that grew in the agreed studies, and their trees.

- **The owner's question:** could the graph grow more nodes, and what in the algorithm prevented it, on digits and on AI photos? [The full count](EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026), and a short part in the owner's report under "What we learned".
- **Digits, test 3** (3 changes, the tree 12). At most one change per step, and every kept change means reading all training digits again. 19 drafts with a good score were never checked. The graph was then stopped by hand, by a limit on time and money.
- **Digits, test 1** (2 rules). 30 of 34 checked rules were refused on unseen training digits. 21 of them helped their own digit, and 29 harmed the sum over all ten.
- **AI photos** (1 rule and none, from 144). Little was left to learn. In test 3 the first trial also counted only the photos that a rule turned to its own label. So 16 rules went on to the check, and 15 did more harm than good there.
- **Not tested:** the owner's explanation that thin growth held the results back. It is H9 in the [table of hypotheses](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence), with what speaks for and against it.
- **Script.** `scripts/growth_funnel.py` on the branch prints for any graph or tree run at which check each draft fell. `--both-ways` also counts what a rule turned away from its label, from the stored answers. It only reads files.
- **Left.** The setting for faster growth ([what is left](#what-is-left), point 3).

### 23 December 2026 · The digits graph of 23 December in front, with every labeled digit as a node

Thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`. **Live since 23 December 2026, 21:52 UTC**, release `8e09be0`, build `20261223-2152-0440` (way back: `bd6bc37` in the host's site repository). The owner saw it before and after ("Love it! Yes") and named the release at 21:51 UTC. The owner (20:43 UTC) had asked why the graph is still July's when the tree is from 23 December, and (20:48 UTC), on a picture of the December graph with its three branches, whether it could have more nodes.

- **In front.** Digits open on `v25.4` of `exp-20261223T095940-d490fb`, the graph of round four, grown in the same study as the tree beside it (`LAB_EXAMPLES` in `web/demos.js`). July's graph is one tap away at `&example=earlier`, drawn as before (`EARLIER_EXAMPLES`), and the Archive still opens on it. The photos keep their graph.
- **Every labeled digit is a node** (`web/digit-web.js`, `web/digit-web.css`). The run learned one rule in words and 27 different labeled digits in three steps, which the old drawing showed as three nodes. Now the ten answers stand in a ring, each digit stands beside its right answer, and a dashed link leads to the answer the model had given. It is drawn for any digit graph with at least 12 labeled digits. The places are planned for the last step, so nothing moves while it grows.
- **Only what is on record.** The rule files name the pictures, and the run record holds the answer and its confidence (`read_before` in `pipeline/web/policy_origins.py`, added to `examples` in `GET /api/policy/graph`). Where several judges disagreed there is no wrong answer to draw, so none is drawn.
- **Could it grow more?** Not without a new paid run: this one was ended by hand in iteration 8 of at most 60. [Why the graphs stayed small](EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026) has the count.
- **Repaired.** Summary waits for the experiment that Prompt lab and Run open on, so it no longer opens on a side test when the list of runs arrives before the studies (`loadRuns` in `web/summary.js`). Leaving the full screen of the graph or the tree puts the page back where it was. It used to scroll down, which hid the dataset switch on a phone.
- **Tests.** New: `tests/digit-web.test.cjs` and the browser check `tests/first-run-opened.cjs`, which fails on the release before. Added to `tests/two-experiments.test.cjs`, `tests/test_policy_origins.py` and `tests/test_handlers_policy_graph.py`.
- **Left.** Nothing. The Summary of the digits took about 10 seconds to fill over the public address, because its answers come as one large file. Repaired on 26 December, see "Lighter pages" under [How the graph differs from the tree](#25-december-2026--how-the-graph-differs-from-the-tree-in-the-readme-on-the-site-and-in-the-analysis-note).

### 23 December 2026 · A graph that can grow in several places at once

Claude thread "Continue policy learning experiments", branch `claude/project-thread-whtpy4`, from `main` at `f1ab7b8`, [pull request 56](https://github.com/attdobi/RUSH/pull/56). The owner (20:50 UTC): a setting that lets the graph grow faster with more clusters, built but not run.

- **The setting.** `--clusters 8` on a graph run with many writers. The mistakes of a step are sorted into up to eight clusters, one kind of mistake each. Every cluster gets drafts and a node of its own. Up to eight drafts that set different mistakes right are checked side by side, and those that pass go to validation together. [How it works and what it trades away](docs/TECHNICAL-REFERENCE.md#clusters). Off by default: without it a run does what it did before.
- **Files.** `pipeline/experiment/rule_clusters.py` is new. `scripts/run_experiment.py` has the loop, `rule_pool.py` the choice of rules for different mistakes and the count both ways, `question_pool.py` one draft for each cluster first. `kg_label.py`, `draft_validation.py` and `start_empty.py` allow the nodes of clusters, which no judge reads.
- **A fault fixed on the way.** The record of a run did not say that a rule had failed its check if that happened in the last step. It does now, with or without the setting.
- **Tests.** `tests/test_rule_clusters.py`, with scripted judges and writers. `python -m pytest -q` at `04813a0`: 3,039 passed, 5 skipped, because they need files that are not in the repository. Then a look at the stored mistakes of the four graphs of 23 December changed two things: the smaller kinds of mistakes take turns, and words that only judge ("overly", "synthetic") no longer divide a cluster. Nothing in `web/` changed, so its tests were not run. No paid call.
- **A last look at 22:10 UTC,** the whole change read once more, on the owner's word ("Look over it, then let's call this task wrapped up"). Three small faults, all of them only in runs with the setting, are repaired:
  - `scripts/summarize_study.py` would have called every rule kept that passed its own check, and counted one kept rule for a step that kept several.
  - With fewer drafts than clusters the largest clusters got a draft in every step and the smallest never did. They take turns now.
  - The next writers were told that nobody had checked a rule yet, although validation had refused it in a group.
- **Off means off.** Nine scripted growth runs without the setting, on `main` as it was and on this branch, left the same records to the letter: states, prompts, requests and policies. The whole test suite at `13d16ba`: 3,042 passed, 5 skipped.
- **The site** draws the new nodes like rules. Four details are open there, for the day a run uses the setting:
  - The card of a cluster's node calls it a rule (`web/policy-graph.js`).
  - The drawing with every labeled digit as a node (`web/digit-web.js`) takes every node but the question for one step of the run. It would count a cluster as a step, and two rules of one step as two.
  - The pictures of a kept rule are looked up by step, as if a step could keep only one (`_kept_words` in `pipeline/web/studies.py`).
  - The download of a single step leaves the setting out (`web/audit.js`).
- **Left.** A run with it, on the owner's word. Exceptions below a rule and headings for the judges came on 29 December, [as a setting of its own](#themes-and-links). Not built: a judge that reads only the rules of the clusters that fit an image.

### 23 December 2026 · A new README, and its older sections in docs/RUN-HISTORY.md

Claude thread "Continue policy learning experiments", text files only, straight to `main`. The owner had Claude Duet write a new top part for the README, which explains the project from the start: the idea, the question, the method, the results, the models and a glossary.

- **README.** The new part stands above "Website and demos". "Quickstart" moved up, unchanged. Everything from "Website and demos" down is as it was.
- **[docs/RUN-HISTORY.md](docs/RUN-HISTORY.md)** holds the older sections word for word, only their links are new: the core idea, what the name RUSH stands for, where trees start, which prompt the judges use, clearer policies, images for the drafter, the Decisions follow-up of 21 December, and round one.
- **The standard run stays in the README,** as a paragraph of its own under [the standard method](README.md#the-standard-method-every-run-starts-cold): all three labelers label every image, their majority is scored, and the drafter gets its mistakes and the split votes. It used to be spread over the sections that moved.
- **Checked.** Every number against [the answer](EXPERIMENTS.md#the-answer--22-and-23-december-2026), and every link and anchor in the files that changed. No other file linked into a section that moved. One correction to the method: in the studies of 23 December, too, recall and the false positive rate could each slip by at most 0.03 on validation. It read as if only the Run page had that limit.
- **Left.** Nothing.

### 23 December 2026 · The images behind each kept change

Thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`, from `main` at `835e0af`, [pull request 57](https://github.com/attdobi/RUSH/pull/57). **Live since 24 December 2026, 04:25 UTC**, release `4f7be8b`, build `20261224-0425-5679` (way back: `1e4777e` in the host's site repository). The owner saw it before and after and named the release at 04:24 UTC ("then push to main"). The first build, `0b94cbf`, was never live and is not to be released: the digits' first question showed no images there. The owner (21:41 UTC): "How it learned, step by step" should be open from the start, "I'd like to see exactly which anchor points - images - drove the improvements", and images beside the tree and the graph for the AI photos as for the digits, "Only if it's practical".

- **Step by step.** The view is open from the start, on the last change that the run kept (`renderKgCycles` in `web/experiment.js`). Below its cards, under the graph as well as in Traces, stands every kept change with two groups of images (`web/change-images.js`): the training images it was written from, and the validation images whose answer it turned right or wrong. They are kept apart, because no record says which image of the first group led to which of the second. The gallery behind the download login moved below it, unchanged.
- **Graph.** The card of a rule shows the images its last change was written from, and validation images for whose answer a judge named it as the reason. Without a selection each rule that the run added or reworded has a few.
- **Tree.** Five images for each side of the chosen question or prediction, at once, in place of a button. **Show all** has the rest. The digits' first question has a line for each of its ten answers. A learned question also shows what its writer saw and what it turned (`behind` in `web/tree-images.js`). A question can wait in the pool of the run, so its writer's images are looked up in the step that wrote it, and the card says when that was for another branch. The photo tree of 20 December had stored the way of its validation images, but the page did not show it.
- **Server.** `pipeline/web/change_images.py` and `tree_images.py`, read only: `GET /api/experiments/<id>/images`, `/images/<iteration>/<image>`, `GET /api/tree-experiments/<id>/images`, `/images/<version>?some=1`, and `GET /api/policy/images?area=&version=`. An answer is read only where the site already serves the file of its pass, and an image is named only where the site already shows it. Covered photos stay blurred, final images stay closed, and nothing behind the login opens.
- **Numbers.** A run with several readings counted its turned answers itself (`gate.flips`), and that count is shown. The images come from the stored first reading. Older runs are counted from their stored passes, by the majority of the judges that the check counted. Images are taken at even distances, so nobody picked them.
- **Less to download.** A tap on an image asks for that image's answers. Before, the page loaded the whole pass, up to 16 MB for a large study.
- **Where nothing is on record.** The site holds no validation answers of the digits run of 7 July, so its changes show only what they were written from. The photo tree of 20 December kept the ways of its first and last version, not of the one between, and did not note which validation images its two questions turned. The page says so there.
- **Also.** A card of an iteration says "kept · 4 rules edited". It said "4 changes" beside "1 change", which counts the changes kept so far. The README's part about the website and the [guide](docs/web-app-guide.md#prompt-lab) follow the site of today.
- **Tests.** New: `tests/change-images.test.cjs` and `tests/test_change_images.py`. Rewritten: `tests/tree-images.test.cjs`. Added to `tests/test_web_tree_api.py`. The browser checks know that the step by step view is open.
- **Left.** The four details for `--clusters` in the entry "A graph that can grow in several places at once" are still open.

### 24 December 2026 · A smooth film of the tree

Thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`. The owner (15:12 UTC) on "Watch it grow" of the tree: "The screen flashes, the transitions are not smooth. The graph video "Watch it grow" is fine". **Live since 24 December 2026, 16:40 UTC**, release `4ae68ab`, build `20261224-1640-0125` (way back: `e83857f` in the host's site repository), [pull request 61](https://github.com/attdobi/RUSH/pull/61). The owner named the release at 16:22 UTC.

- **What was wrong** (`drawDiagram` in `web/tree-view.js`). Every step faded in all parts of the tree, also those that already stood there. They have no `opacity` attribute, so d3 began at 0 and the whole tree went dark. The size of the drawing changed at once while the parts still moved, so the tree also jumped, and what the check left out vanished at once.
- **Now.** Only new parts fade in. The size, the places and the labels of the branches change together, in one movement that ends before the next step begins. What the check left out goes back into the question it came from (`.is-leaving`, not to be counted or clicked). While the film plays, a tree that has become smaller to fit stays so until the last step. Going back to the first step is part of the film.
- **Measured** on every drawn frame of the digit tree of 23 December, 39 steps, at 390 px: 39 flashes before, none now. The same at 1366 px, in the full screen, on the photo tree and with the processor slowed down four times. With reduced motion nothing moves, as before. The graph's film is untouched.
- **Release `b90f234`** was not put live, although the owner had named it (15:58 UTC). The last check on the host found a small blink that was left: when the browser drew a few frames late, a step began while the fade of the step before still ran, and its end took away the light of parts that had only just appeared. Now each step stops what still moves and goes on from there. With every frame 100 to 400 ms late, no part goes dark.
- **Test.** `tests/tree-film.cjs` reads the film frame by frame, also with late frames and with the track moved by hand, and fails on the old code and on `b90f234`. `tests/smoke.cjs` counts only the nodes that stay.
- **Checked on the public address:** both trees at 390 and 1366 px, no part goes dark and each film ends on the whole tree. Every web file matches the release.
- **Left, for the next release.** (1) If the full screen is opened while the tree's film plays, the tree stays small until the last step: `held` in `fitStage` should not apply after that change. (2) After the film up to 23 px of empty space can stay below the text under the tree until the next step is chosen: `stopPlay` should clear the `min-height` of `#tvVersions`.

### 24 December 2026 · What the name stands for

Thread "Check and polish RUSH website", branch `claude/project-thread-l1blvu`. The owner (04:44 UTC) asked for what RUSH stands for in the README and on the site, there "In tiny letters above AI Judge Optimization. But don't take up any more space". At 05:13 UTC they settled a new, shorter meaning: "RUSH: Rules Updated by Studying Hard cases. A self-correcting harness for AI judges. Let's do this". The name RUSH stays.

- **README.** The new meaning and the short description at the top, a sentence in "The idea", "Harness" in the glossary.
- **Older documents.** The run history, the technical report of July, the demo review of July and the old handoff keep the former meaning, "Reinforcement learning Using SME feedback and High-reasoning models", and say that it is the former one. The Word files of July are unchanged.
- **Site.** The new meaning stands in tiny letters above the chip on the Overview (`.intro-name` in `web/overview.css`, markup in `web/about.js`), in the technical reference on the same page and in the footer. The line above the chip lies in the space that was empty there, outside the flow, so nothing on the page moves from 320 to 1920 px wide. **Live since 24 December 2026, 06:14 UTC**, release `e87d9d9`, build `20261224-0614-78ea` (way back: `aa54f1e` in the host's site repository), [pull request 60](https://github.com/attdobi/RUSH/pull/60). The owner named the release at 06:13 UTC.
- **Also.** The sentence above the images of the kept changes said "Left" and "Right". On a phone the two groups stand below each other, so it now says "First" and "then".
- **Left.** The repository's one-line description on GitHub still has the former meaning. Only the owner's own settings page can change it.
- **Release `6da5ae3`** had the former meaning above the chip. It was never live and is not to be released.

### 25 December 2026 · How the graph differs from the tree, in the README, on the site and in the analysis note

Thread "Explain how graph differs from tree", branch `claude/project-thread-9jpzxo`, from `main` at `2d03eb3`, [PR 63](https://github.com/attdobi/RUSH/pull/63), [PR 64](https://github.com/attdobi/RUSH/pull/64), [PR 66](https://github.com/attdobi/RUSH/pull/66), [PR 67](https://github.com/attdobi/RUSH/pull/67), [PR 68](https://github.com/attdobi/RUSH/pull/68), [PR 69](https://github.com/attdobi/RUSH/pull/69), [PR 70](https://github.com/attdobi/RUSH/pull/70) and [PR 71](https://github.com/attdobi/RUSH/pull/71). The owner wants all three places to explain clearly how the knowledge graph differs from the decision tree: what each looks like, how a model uses it, and where to see it. The analysis note is changed in place, under its old address. **On the site, the first version is live since 25 December, 02:56 UTC:** the release with the photo citations (`0060998`, then `924bde7`) took it along. The owner asked for a clearer part on the Overview (04:41 UTC). **That one is live since 25 December, 15:33 UTC,** after the owner's word.

- **The same words everywhere.** "The graph is a cheat sheet. The tree plays 20 questions." The graph goes to the model whole, in one request with the image, and comes back with one answer. The tree asks one question per request, and each answer picks the next.
- **The same example everywhere,** taken from the records of the digit study of 23 December (`study-20261223T094113-3a4e0b`): validation digit `val1k_9679`, an 8. With the simple question alone Haiku read it as a 2 in all seven readings. With the finished graph it said 8 (`20261223T123751-dd8c4337`, whose reason is quoted). With the finished tree it said 2, yes, yes, and that branch ends at 8 (`texp-20261223T095940-f4b462`, `gate-t12`).
- **README.** [A section of its own](README.md#how-the-graph-differs-from-the-tree) with the example as a moving picture, a table and links to both drawings, and sharper words in the glossary. The picture is the clearer part of the site, filmed frame by frame with its clock set by hand: `docs/figures/graph-or-tree.webp`, and `graph-or-tree-phone.webp` for narrow screens. It begins and ends with the finished picture and stops after six rounds. Readers with reduced motion get the finished picture, `graph-or-tree.png`. The first figure, `graph-or-tree-one-digit.*`, has the exact words and is linked below it.
- **Analysis note.** The same part, with the exact words behind one tap and the short table below it, live since 25 December, 05:26 UTC.
- **Overview.** A new part after the core idea, `#about-graph-tree`: `web/graph-or-tree.js`, `web/graph-or-tree.css` and the pictures in `web/graph-or-tree/`. Both sides play together once when they come into view and again on one button. After that the finished pictures stay, and only the lights go round, while someone can see them. With reduced motion the finished pictures stand there from the start, without lights.
- **The clearer version of that part.** The first one had long texts, the full prompt and four big panels, several screens on a phone. Now two small pictures show the shape of each way: one message with the whole cheat sheet and one answer, or a zigzag of three questions and answers. They stand side by side on a phone too, with one sentence and one link below each. The whole part is about one phone screen high. The pictures shorten the questions and say so, and the rule is drawn as grey lines. The exact words of the question, the rule and all answers, the 27 labels in readable size and the link to the whole prompt stand behind one tap (`.gt-words`). Keep it short: the tests fail when more than 100 words stand there without a tap.
- **Its film.** The owner wants pizzazz. What Haiku reads lights up: on the left the whole sheet in the same moment, and it all streams into the one answer. On the right one question at a time, and the 8 flies from each answer to the next question. CSS brings the parts in, and one canvas over each picture paints the lights (`lights` in `web/graph-or-tree.js`), in the look of Prompt lab. Both keep the times named at the top of that file, and a test holds them together. Painting took at most 7 ms a frame with the processor slowed down six times. An older browser without `roundRect` plays the film without the lights.
- **The 8 lands without a blink.** The digit on its way was painted layer by layer, so its black ground dimmed the white of the picture below for a few frames when it faded there (to 63% of the light on a phone). It is one picture now, with its frame and its glow (`traveler` in `web/graph-or-tree.js`), and fades as a whole. The films in the README and the note are fixed as well.
- **The reader's place on the Overview holds.** Where the experiments stand comes in up to two seconds after the page and pushes everything below it down, 620 pixels on a computer and 1,216 on a phone. Three things keep the place now, and `tests/overview-place.cjs` checks them. The part that an address names stays put until the reader moves the page (`keepPlace` in `web/about.js`; only a wheel, a touch, a key or the mouse counts as the reader, because the page also moves by itself while its fonts come in). A browser tab that has shown the list before keeps its height free, so that the browser's Back from "See the graph" comes out exactly where the reader was. And what comes in above the reader's place no longer moves it (`fill` in `web/standing.js`). The request for that list also breaks off when the reader leaves early, for the second drawing for example. So the page waits a second before it says that nothing came (`show`, there), and a page that is being left stays as it is (PR 71).
- **The Run form after Back.** The browser put back an old choice of drafter, or none, and then the set-up of the form ended early (`describeRoles` in `web/experiment.js`). It happened on the live site too. The lists for the drafter, its input and the gate now start from their defaults, as the others there already do (`autocomplete="off"`).
- **Prompt lab.** One line beside the tabs says how a model uses the drawing below it (`WAYS` in `web/lab.js`). It fills space that was empty, so on a computer no drawing moves. On a phone the drawings start two lines lower. A tree whose questions all went out in one request, as a Decisions API allows (`ask_scope: tree`), leaves out the words about one question at a time.
- **A second version, made at the same time.** Another agent wrote its own walkthrough on the host in the same hour. It is in two local repositories there, was never pushed and was never live (`3f90ad1` in a clone of this repository, `ab167f2` in the site's own). **`main` has the current explanation. Do not release the other version over it.** Taken from there, in shorter words so that the card is no taller on a phone: what the card of a labeled digit and the legend of the digits graph say about the lines, the link under that graph to an 8 once read as 2 (`exampleLink` in `web/digit-web.js`), the count of written rules and labeled examples above the prompt (`promptGuidance` in `web/study-format.js`) and their tests. A chosen digit now also stays chosen when the bar moves to another step that has it. Left out: its own part on the Overview and its lines beside the tabs, because this page says the same already, and its new wording of the results in `README.md` and `EXPERIMENTS.md`. That puts a side test with Sonnet next to the main results, so it is the owner's decision.
- **What none of them says.** That a graph is better because of its shape. In words alone the two came out about even, and only the third digit test could show labeled digits. The part on the site carries no score.
- **Checked in code and records.** The prompt of the December graphs is the labeled digits, the image, the question and the flat list of rules. The links between nodes are not in it. The graph of July for the AI photos went out as one text whose headers name parent and linked rules, also in one request per image. The tree's next question is a request of its own (`pipeline/tree/trace.py`).
- **If another graph or tree becomes the final one,** the example, its two drawings and the figure in the README have to be made again. They are pictures of the drawings in Prompt lab, saved once.
- **Tests.** New: `tests/graph-or-tree.test.cjs`. Added to `tests/smoke.cjs`, `tests/digit-web.test.cjs` and `tests/two-experiments.test.cjs`. The first version passed 3,010 Python tests (5 skipped, because they need files that are not in the repository) and 314 page tests, the foundation and sampler checks, `prompt-lab.cjs`, `tree-film.cjs` and `first-run-opened.cjs`. The clearer version, together with `924bde7` and pull request 65, passed 3,018 Python tests, 318 page tests, the same browser tests and a new one for the film, `graph-or-tree-film.cjs`. On a server without the image sets `smoke.cjs` and `layout.cjs` stop at the Run form, on `main` as well. Without that form the rest of `smoke.cjs` passed, and `layout.cjs` passed at all ten widths for both datasets. PR 66 only shortens words on the site. After it the page tests, that `smoke.cjs` and the Python tests that read the site's files passed again. On the host, on the package for the release, `smoke.cjs` with its Run form and `layout.cjs` ran whole and passed, and so did all other browser tests. All 14 pages of both datasets were compared with the live site: nothing is missing, and the two drawings are the same. After PR 70 the page tests, all browser tests here and the Python tests that read the site's files passed again. Both checks for its fixes fail on the code before. So does the one for PR 71, after which the page tests, `overview-place.cjs` and that `smoke.cjs` passed. After the switch the parts named here, the Run form, the covered photos, the museum photos and the drawings in Prompt lab were checked on the public address, on a phone and on a computer. No paid call.
- **The release.** Code `4aceb88`, build `20261225-1533-cca1`, on top of `924bde7`, so the photo citations stayed. It brought pull request 65 to the host. The way back is code `924bde7`. The packages for `1cb04b0`, `a6a5d67`, `74a53f4` and `bdeadfb` on the host are out of date, do not switch to them.
- **Many visitors at once.** The check of that release found an old fault. When several people open the site at the same moment, data and pictures can be missing, and right after a release whole pages can stay broken. The host drops every connection beyond 128 that wait, and the server was too slow to take them: one thread took them all, in turns with those that answer, and a page asks for some lists up to seven times, each worked out again for every visitor. The repair ([PR 75](https://github.com/attdobi/RUSH/pull/75)) is **live since 26 December, 15:47 UTC,** after the owner's word, with the release `c3b8095`, which also holds all of `757523c` and pull request 73.
  - 512 threads wait for a connection themselves, so the system hands them out however busy Python is (`RushHTTPServer` in `pipeline/web/server.py`). The server also makes room for 4,096 open files when it starts (`_allow_open_files`), because macOS gives a service room for 256. A visitor who connects and says nothing is let go after 30 seconds, because each one holds a thread (`timeout` of the request handler).
  - An answer of the API is worked out once for everyone who asks the same within a second (`SharedAnswers`, same file). Every `POST` clears these answers, one that needed a password is never shared, and files are read fresh each time.
  - The edge of the network may keep the page's own scripts and styles for a day, because their address names the build, and digit pictures too. Photos are never kept. The page asks for the small study pictures by their own address (`pictureUrl` in `web/study-format.js`), without the detour over `/api/thumbnail`. **Never change a file of a live release in place:** the edge may go on showing the old one for a day. A new start of the server gives all of them new addresses.
  - The page asks again, up to three times, for data and pictures that got lost on their way (`web/requests.js`). When it was one of its own scripts or styles, the page loads again, also up to three times (a few lines at the top of `web/index.html`).
  - **A fault of that release.** Those lines counted every script. The network adds one for its statistics to the public page, many visitors block it, and for them every page loaded four times within ten seconds and then stayed. The check of the live site found it. No preview could, because none has that script. Now only the page's own files count, and a tab stops trying after three turns until a page comes in whole. `tests/lost-requests.cjs` blocks such a script now. Repaired with [PR 76](https://github.com/attdobi/RUSH/pull/76), **live since 26 December, 16:14 UTC,** after the owner's word (release `6ffdee4`, build `20261226-1614-6c09`). Never go back to `c3b8095`. The public address was checked again on a phone and on a computer, with that script loaded and blocked: every page opens once, and nothing is missing.
- **What that brings,** measured with a copy of the site's data and a stand-in for the tunnel. Eight pages at once: before, up to 191 requests were lost and the last answer came after 13 seconds. Now none is lost, and it takes 4. Four visitors in four cities right after a release, when no edge has the files yet: before, 157 to 208 requests were lost and not one page was whole. Now none is lost, and all are whole after 2.5 seconds. Twenty visitors within half a second, replayed from a real page: before, 2,044 of 2,460 requests were never answered. Now all are, within 2 seconds. One visitor alone waits 1.3 seconds instead of 2.1. Too few threads do not help: in the case of the four cities, 64 lost 39 to 67 requests, 256 up to 7 and 512 none, and 64 behind one that takes the connections lost 84 to 172.
- **Lighter pages, live since 26 December, 18:48 UTC,** after the owner's word (release `f0ad94e`, build `20261226-1848-b31e`, way back `6ffdee4`). The answers that a run has stored are one file, 11.7 MB for 10,000 digits. Every page of the digits asked for two of them, whatever it showed, and they went out uncompressed. Summary loaded its table as soon as the list of runs came in, before anyone opened it. The Traces loaded the whole training pass of the last iteration, which names no image. Now Summary asks when it is opened, and only once (`answersOf` in `web/summary.js`), the Traces ask only for an iteration that names images (`fetchAnchors` in `web/experiment.js`), and the server packs a run's stored files (`send_head` in `pipeline/web/server.py`). Measured on the host with the real data: the front page loads 3.8 MB instead of 33.1 with digits and 2.9 instead of 11.9 with photos, and Summary 5.2 instead of 45.1 and 13.0 instead of 27.4. At the host's upload speed the last answer comes after 4.9 seconds instead of 39.7 for four visitors at once, and after 8.3 instead of 71.8 for eight. The change is [PR 78](https://github.com/attdobi/RUSH/pull/78). Its package passed every check on the host: 84 views of all pages, 88 of Summary and 230 of the Traces read and look as on the live site, all 1,144 covered photos come only blurred, and 371 stored files name no folder of the host, packed or not.
  - **Checked on the public address after the switch.** Every page of both datasets opened once and whole, 390 and 1440 pixels wide, with the network's script loaded and blocked (120 of 120). So did 88 views of Summary and 156 of the Traces. The server gave 67,884 answers without an error of its own. The table on Summary is there after 2.4 seconds with digits and after 2.0 with photos, in the middle of 57 openings. Before, it took 6.9 to 9.9 and 4.4 to 5.0. A part of that gain is the line, which was faster this time. 17 of the 57 still took 3.5 to 5.9 seconds: the server answers at once, but the host's line pauses for about half a second every 10 to 11 seconds. Safari itself, an iPhone and Firefox are not tested.
  - **On `main` since then, not live yet ([PR 79](https://github.com/attdobi/RUSH/pull/79)).** The list of runs comes in several times while a page loads, and each time Summary drew its table anew: a row that a reader had opened closed again, and the 40 photos came a second time. Now a table that is on show stays (`loadRecords` in `web/summary.js`), and its pictures move along when a reader opens a row (`draw`). In Traces, a tap on a picture of iteration 5 of the digits run asked for `/images/undefined/…`, because its images came without their iteration (`fetchAnchors`).
  - **The first visitors after a start,** in the same pull request. Four at once waited 30 seconds on the host, because every form of the list of runs read all manifests for itself, all at the same time. Now one request reads them for all (`list_runs` in `pipeline/web/run_registry.py`), and the server reads them once when it starts (`scripts/rush_web_server.py`). With 1,200 stand-in runs, visitors right after the start wait 2 seconds instead of 5.6, and those who come 3 seconds later half a second. The host starts the server through the same script, so it needs nothing more. Until this is live, ask once for `/api/runs?demo=mnist`, `/api/runs?demo=genai` and `/api/runs` right after a switch.
- **Back and Reload come out exactly.** The browser went by an element that the reader had in view, wherever it was at that moment. While the page still slid in, that left it 10 pixels off. At the end of Findings on a slow machine it was 23, because the browser remembers a text but finds only the item around it. Now it goes by the plain height until a second after the page has loaded (`overflow-anchor` in `web/theme.js`). Parts that come in late have to keep their heights free for that (`keepHeights` in `web/study-format.js`), and the footer has its last line at once (`web/shell.js`), so a reader at the end of a page is back there at once, too. With a slide made to take a minute, 23 of 126 returns came out 10 pixels off before, and none of 156 now.
- **The address names the dataset.** Opened without `?demo=`, the site shows the dataset that was opened last. So whoever came by the plain address, tapped "See the graph" and went Back found the digits in place of the photos, and could stand up to 48 pixels off. Now the page writes the dataset that it shows into its own address when it opens (`web/demos.js`), and Back and Reload show the same one again.
- **Two late answers in Prompt lab.** Opened by its address or by Reload, the table under Details, Rules (`#lab-records`) left three columns empty for good: since when a rule is there, its edits and its length. The picked run arrives after the graph, its versions take the place of the area's, and nobody asked for their history. Now whoever needs that history asks for it (`historyFor` and `renderRecords` in `web/graph-explorer.js`). It is an old fault, on the live site as well. And in Traces the photos of a change get the names of their rules also when these arrive after the photos (`web/audit.js`).
- **Tests for that.** New: `tests/requests.test.cjs`, `tests/lost-requests.cjs` (a browser, while the first try of everything but the page itself gets lost) and more in `tests/overview-place.cjs`, `tests/graph-follows-run.cjs`, `tests/test_web_server.py` and `tests/test_web_cache_buster.py`. 3,046 Python tests (5 skipped) and 328 page tests pass, and so do the browser tests, except that `layout.cjs` (after its ten widths) and `tree-and-axes.cjs` stop where a copy of the site lacks the host's data, before this change as well. On the host, on the package for the release, all of them ran whole and passed. Four and eight visitors at once lost nothing there, the last answer came after 2.7 to 4.0 seconds, 880 returns came out within a pixel, and every covered photo came only blurred, by both of its addresses. The 14 pages next to those of `757523c`, by word, control and picture: nothing is missing.
- **Left.** (1) All browser tests ran in Chromium. In the engine of Safari, without Safari itself, the pages came up whole and Back was exact, but Reload on Findings does not keep the place, before this change as well. Safari itself, a real phone and Firefox are not tested. (2) On screens 320 pixels wide the cards of four labeled digits are one line longer than before. They scroll inside the card, as 27 cards there already do. (3) In the Archive, "Settings" in the row of a study closes again when a reader opens it before the list of runs has arrived. (4) Ideas, not done: the page consists of 64 scripts and 41 style sheets, and one file of each would take away most of such a burst. A page also asks for the record of the run that it shows, 0.3 MB, two to six times.

### 25 December 2026 · Is the logic sound? A check against the stored answers

Claude thread "Check RUSH experiment logic", branch `claude/project-thread-r2hiny`, from `main` at `2d03eb3`. The owner asked for a check of the logic for soundness. No model was called, and no record or published number was changed. The counts come from throwaway scripts that share no code with the repository. Points 2 and 3 are [repaired](#repaired-the-same-day) since then.

**The final results hold.** What they show is narrower than "a graph beats a tree", and two checks inside the growth loop have a fault. The notes had named both as possible, and the stored answers now show how large they are. Neither can improve a final result, because the final tests read other images, all of them, with both policies.

**What holds**

- **Images.** In the real plan files, no image is in two of the training, validation and final sets of a study, by id, file hash, source number or path. A real photo and the AI photo made from it are always in the same set. The labeled examples in the grown graphs are all training images.
- **Labels.** All 53,100 digits in the plans have the label of the official MNIST files.
- **Final readings.** The right answers of 18 final readings, counted again from the raw answers: 205 of 206 scores are the same. The other is Gemini with the photo tree of test 2, 865 here and 864 in the record, which counts an image with an unanswered question as wrong. The p values of the three digit tests come out the same.
- **Costs.** The six studies add up to $625.58 with the tries that broke off ($625.60 published).
- **Tests.** 3,010 Python tests pass and 5 are skipped, 305 JavaScript tests pass.

**What to fix, or to say with care, most important first**

1. **The 59% is the best of three digit tests, and only there the graph could show labeled digits.** The log says so, a headline should too. 27 random labeled digits without any rule bring 53% of the graph's gain in that test, and that is one draw. About three quarters of its gain on validation came with the first kept change, a written rule with four labeled digits, which was never tested without its digits. On the newer photos no final test has random pairs. A fair test of the shape gives both forms the same labeled examples.

   | Mistakes cut against the simple question | Graph | Tree | Which is better |
   | --- | ---: | ---: | --- |
   | Digits, tests 1 and 2: rules in words | 17%, 16% | 15%, 13% | no difference, p 0.49 and 0.47 |
   | Digits, test 3: only the graph can show labeled digits | 59% | 40% | the graph, p < 0.001 |
   | Newer photos, Sonnet, first test: rules in words | 38% | 48% | the tree, p 0.010 |
   | Newer photos, Sonnet, second test: the graph is six pairs of labeled photos | 59% | 50% | the graph, p 0.031 |

2. **Fault: the validation gate sees less change than there is.** `summed_comparison` in `pipeline/experiment/__init__.py` reads only those images again that changed in the first reading, and takes the mean of three readings. A change that hits the same images every time counts in full. One that hits other images each time counts down to a third. The log calls this way of counting "a little low" for the digit graph of test 3. It holds for every change, good or bad: compared with full readings of the same validation images, the gate saw 5% to 25% too little.

   | Kept change | The gate saw | Full readings |
   | --- | ---: | ---: |
   | Digit graph of test 3, right answers of 10,000 | +368 | +388 |
   | Digit graph of test 1, right answers of 10,000 | +84 | +109 |
   | Photo tree with a cutoff at 70%, false alarms | +1.3 points | +1.7 points |
   | Photo tree with two readers, false alarms | +2.9 points | +3.4 points |

   The limit is 3 points, so the last tree should not have passed (`texp-20261223T121021-ce08d0`, a side test). On the three final sets its false alarms rose by 3.2 to 3.8 points, and the final verdict did not call it better. In a simulation with the repository's own functions the gate passed a rise of 6 points in 32 of 40 tries when other photos were hit each time, and in none when the same photos were.
3. **Fault: a graph's later rules are compared with a lucky reading.** `scripts/run_experiment.py` (line 3515 at `2d03eb3`) keeps the reading that got a rule accepted, and it is the "before" of every later check on training images. It was picked because it was high. In digit test 1 it had 9,504 of 10,000 right, and the same graph on the same digits then got 9,479, 9,469 and 9,484. Compared with it, the 30 rules refused later lost 662 right answers in the first reading. In the two fresh readings they gained 46, 147 more on their own digits and 101 fewer on the others, and 18 of the 30 were ahead.
   - It slows down a graph that reads ten images per request. Three or four small rules more might have passed this check, with about five more right answers of 10,000 each. A tree is not touched, because both sides share every answer except the new question's. With one digit per request it did not happen (9,714, then 9,708, 9,720 and 9,717), and the 16 rules refused in photo test 3 did real harm in the fresh readings too.
   - Point 4 of [why the graphs stayed small](EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026) says that 29 of the 30 made the sum worse, and the log adds that part of this can be luck. Nearly all of it was. Most of these rules changed next to nothing. The log says so now, and the owner's report since 25 December, 04:45 UTC.
4. **With rules in words the whole gain is the 8.** The log has the table by digit. Added up, in digit tests 1 and 2 the graph reads 74 and 68 more eights right, and 22 fewer of the other nine digits both times, which is no chance (p < 0.001). The tree: 54 and 49 more, 9 and 10 fewer (p 0.02 and 0.008). The gate looks at the mean over ten digits, so it accepts such a trade. In test 3 the graph gains on the other digits too, 142 and 50.
5. **The graph costs less than the simple question only if both read one digit per request,** $0.096 against $0.108 per 1,000. With ten per request the simple question is as good (93.6%, p 0.41) and costs $0.040. The graph then cuts the mistakes by 58% for 2.4 times the price.
6. **Smaller points.** `requirements.txt` lacks `numpy`, so the tests don't run in a fresh install. No code stops a final set that shares images with validation: `load_policy` in `scripts/run_final_reading.py` only refuses two identical sets. The first trial of a graph's rule still counts one side only, unless `--clusters` is on. Up to three drafts of a step are tried at 0.05, 0.025 and 0.017, so a useless draft passes the training check in up to 9% of the steps, not 5%. Validation comes after it.

<a id="repaired-the-same-day"></a>**Repaired the same day, in [pull request 65](https://github.com/attdobi/RUSH/pull/65) from the same branch.** No paid call. The finished studies, their records and their results stay as they are.

- **Point 2, graph and tree.** With `--sum-readings` the gate also holds the first reading to its limits, against the policy before and against the start (`first` in `recall_fpr_rule`). It costs nothing, because that reading is made anyway. All 84 decisions that this gate made on 23 December were put through the new rule from their stored answers, and 83 stay as they were. The other one is the second question of the two-reader photo tree above, which would now be refused. In the [simulation](docs/graph-vs-tree-rule.md#the-first-loop) a rule that repairs 30% of the AI photos and breaks 6% of the real ones is kept in 9 of 100 runs, in place of 76. One that breaks 2% or less is kept as often as before, give or take one run in 100. Close to the limit of 3% the gate has become stricter: with 20% repaired and 3% broken it is 69 in place of 76.
- **Point 3, graph only.** After a kept rule the stored training answers are dropped, and the next step reads all training images again. Letting the two further readings decide alone would be free, but the stored runs speak against it: in the stopped digit run `exp-20261223T054731-0c8fbc` it would have refused a rule that then gained 25 right answers on the 10,000 validation digits, and 24 more in the two further readings of those that changed. One more reading of the checking half per kept rule costs about $0.40 for 10,000 digits with ten per request, $0.70 to $0.95 with one, under $0.20 for 2,880 photos with Haiku and $0.70 to $1.13 for 600 photos with Sonnet. That is 1% to 5% of what those runs cost.
- **Also:** the site says in plain words when a first reading was the reason, `numpy` is in `requirements.txt`, and the experiment log has [the correction](EXPERIMENTS.md#graph-harm-corrected) to point 4 of why the graphs stayed small.
- **Checked.** 3,018 Python tests pass (5 skipped, because they need files that are not in the repository), 316 page tests, and the foundation and sampler checks. Six tests are new, and five of them fail on the code before the repair. `scripts/run_experiment.py` was run with stand-ins only. No paid run has used either change.
- **Merged on the owner's word,** 25 December, 04:35 UTC.
- **Left.** The site and its host have the repair since the release of 25 December, 15:33 UTC. The default runs of the site count by majority and have the fault of point 2 still, named in the [known limits](docs/TECHNICAL-REFERENCE.md#12-known-limits). A check in code that a final set shares no image with validation.

### 25 December 2026 UTC · Secondary citations in the photo graph

On main, based on `1cb04b0`. The Prompt lab now shows when a judge cited the medical conditions and prosthetics exception while choosing another rule as its main reason. In the example run, four saved citations cover three distinct photos. One training photo and two validation photos appear separately. The baseline link opens an earlier answer for the same photo. A skipped candidate stays labeled. These are judgments about image origin. The final validation pass still has zero primary decisions for this rule.

The change covers `pipeline/web/change_images.py`, `web/change-images.js`, `web/change-images.css`, `web/policy-graph.js`, `web/justifications.js` and both change-images test files. Tests cover the version boundary, split, repeat readings and excluded sources. The browser preview verified the three thumbnails and all four answers on narrow and wide screens. Model inputs, saved judgments and benchmark data are unchanged. Deployment is tracked separately.

### 25 December 2026 UTC · Device references and judge citations

Main on base `0060998`. The photo exception now opens on two credited Science Museum reference images. A separate fold contains the recorded judge citations. These illustrations stay out of the policy, training and evaluation data. Files include `web/change-images.js`, `web/change-images.css`, `web/policy-graph.js`, the two reference JPEGs and `tests/change-images.test.cjs`. The tests check that reference images stay separate from the saved answers even when the run is unavailable.

### 25 December 2026 UTC · Learning and Graduation & Escalation

Codex session on `main`, starting at `4aceb88b`. The [coordination page](docs/COORDINATION.md) tracks assignments. Record verified results in this log and link back to the active comparison. The next step is to compare Haiku with each Decisions model on the same photos. This review used saved answers only.

#### Decisions models on 400 photos

Both Decisions models used the plain question selected during validation. The sample contained 200 real photos and 200 generated images. An unanswered image counted as an error.

| Measure | OpenAI GPT-6 Luna | Google Gemini Decision 2 |
| --- | ---: | ---: |
| Correct out of 400 | 324 (81.0%) | 262 (65.5%) |
| AI images found out of 200 | 149 (74.5%) | 71 (35.5%) |
| Real photos falsely flagged out of 200 | 25 (12.5%) | 8 (4.0%) |
| Unanswered | 0 | 2 |
| Estimated API cost per 1,000 images | $0.043 | $0.118 |

Luna detected 78 more AI images and flagged 17 more real photos. Luna processed 20 questions per request. Gemini processed one. The estimate prices Gemini’s two unpriced refusals at the highest observed request price for that prompt. Grouping and caching affect costs.

With labeled photo examples, Gemini made 99 errors and Luna made 111. Both example prompts failed the validation check for false alarms. Keep the plain and example results separate.

**Where agreement failed**

| Outcome | Images | Recorded answers |
| --- | ---: | --- |
| Both said real | 211 | 167 correct and 44 missed AI images |
| Both said AI | 65 | 64 correct and one false alarm |
| Different answers | 122 | Luna correct on 91 and Gemini correct on 31 |
| Missing second answer | 2 | Luna correct on both |

The judges agreed on **276 of 400 photos**. They were both wrong on **45 of those 276** (16.3%). Only 31 of Luna’s 76 mistakes would reach review. Even a perfect reviewer deciding the 124 remaining cases would miss the 44 AI images both judges accepted as real. That limits recall to 78% on this sample.

Audit agreements on “real” and “AI” separately, along with the reviewed cases. A balanced sample cannot establish the rate of errors in production.

**Separate digit benchmark.** On 8,500 official MNIST test digits not used before by RUSH language-model judges, Gemini made 169 errors and Luna made 359 with their own digit examples. Luna with selective Gemini review made 173 errors. The digit result does not establish savings on photos.

### 25 December 2026 · Graduation & Escalation: the second opinion result in README, EXPERIMENTS, on Findings and in the analysis note

Thread "Add second opinion results to RUSH", branch `claude/project-thread-ztb9l4`, from `main` at `4aceb88`, [PR 72](https://github.com/attdobi/RUSH/pull/72). Another agent tested on 24 December when a second opinion is worth paying for, outside this repository. The owner wants a summary of the findings and the link to its write-up in the README, on Findings and in the analysis note, under a topic of its own.

- **The result.** GPT-6 Luna read 8,500 official MNIST test digits, and Gemini Decision 2 decided the 2,909 on which Luna was less than 90% sure. 173 mistakes for $3.87, against 169 for $10.44 with Gemini alone and 294 with as many digits picked at random. The numbers come from the write-up and its tables, and they add up. The single answers were not shared. Do not set these figures beside those of the Decisions API test: Luna and Gemini each got ten labeled example pictures here, which makes Gemini about ten times as expensive ($1.23 against $0.13 per 1,000 digits). All three places say so.
- **README** and **EXPERIMENTS.** [The section](README.md#graduation--escalation-know-when-to-pay-for-a-second-opinion) and [all numbers, with how it was done](EXPERIMENTS.md#graduation--escalation-know-when-to-pay-for-a-second-opinion--24-december-2026). The top of the README names both pillars, and so does the glossary.
- **Findings, digits only.** `web/escalation.json` holds the figures and the words, `web/escalation.js` draws them, and two lines at the top of the page lead there. The address is `?demo=mnist#escalation` (`route` in `web/experiment.js`). To add a test for the photos, give the file an area `Generative_AI` in the same form. The bars grow when they are first seen, and stand still for readers with reduced motion.
- **Reload and Back on Findings, repaired.** The studies come in after the browser has put the page back to where the reader was, and pushed that place away: a reload at 600 pixels ended at 8,258, the end of the page. It was so on the live site too, until the release of this part. A tab that has shown the page before now keeps the heights of its parts free, the way the Overview does since PR 70. Both use `keepHeights` in `web/study-format.js`.
- **Found when the release package was checked, and repaired ([PR 74](https://github.com/attdobi/RUSH/pull/74)).** The archived side test (`&task=flag`) is the same dataset with a Findings page of its own, and it took over the heights kept for the digits: it showed the two lines and two empty gaps, and Back from it missed the reader's place. The heights now go by area, not by dataset. When a file such as `escalation.json` cannot be loaded, the room kept free for its part goes away again (`beside` in `web/study-format.js`). None of this was ever on the site.
- **Analysis note.** The public note "RUSH results and next steps" has the same section, a line in its short summary, an entry in its navigation and both pillars among its terms. Updated in place on 25 December, 16:09 UTC, so this part is live.
- **How far it reaches.** One test, on digits. Nothing is said about other images, and nothing is promised about quality in real use.
- **Tests.** All pass: the 324 page tests, the 3,018 Python tests (5 skipped) and `tests/overview-place.cjs`, which now also reloads Findings, goes back to it, also from the side test, and opens its last part by address, at 320, 390 and 1440 pixels. `tests/escalation.test.cjs` fails when a figure in the README, in EXPERIMENTS or on the page differs from the others. No paid call.
- **Live** since 26 December, 15:47 UTC, with release `c3b8095`, which also holds the repair for many visitors (PR 75) and PR 73. Release `6ffdee4` replaced it at 16:14 UTC (build `20261226-1614-6c09`) and has the same part. Checked on the public address at 390 and 1440 pixels: the part, its figures, its link, the two lines at the top, the photos and the side test without them. The README links to [the part](https://rush.attiladobi.com/?demo=mnist#escalation).
- **Left.** The owner may want a new version of the analysis note as a new file later. Another agent will write it.

### 25 December 2026 · Graduation & Escalation: which cheap models to pair on AI photos

Thread "Design cheap model escalation for photos", branch `claude/escalation-photos`, from `main` at `ed68e5a`, docs only, brought to `main` at the owner's word. The owner prefers the degree of agreement between two or three inexpensive models over two readings by Haiku, at the best price. This is arithmetic on stored answers. No model was called and nothing was spent. Every photo had been scored before, so this picks a design and proves nothing.

#### Haiku pairings on AI photos

**Correction, the same day.** Haiku, then Sonnet, then Opus was first reported as 64% cheaper than Opus on newer photos. The price is right, but the design raises 2.9 points more false alarms than Opus (95% range 1.8 to 3.9), and the limit is 0.5 points. Designs that keep the limit cost about $3.00 per 1,000 photos instead of $4.04, so the saving there is **about 25%**. The result for older photos stands.

**The target for a local model on photos.** It has to beat Haiku alone, which gets 98% of the older and 87% of the newer photos right, and may be wrong on at most about 1% of the half it is surest about. To take the place of Opus on newer photos it may raise at most 1.9% false alarms and has to find at least 92.6% of the AI photos.

- **Older photos** (3,500 from Midjourney, Stable Diffusion 1.4 and WFIR). Haiku with Luna Decisions is the cheapest pair. With the least certain 2.5% sent to Opus it costs $0.46 per 1,000 photos and makes about 7.5 mistakes per 1,000. Haiku twice needs $0.57 for the same (difference 0.1 mistakes, 95% range -1.8 to 2.1).
- **Gemini Decision 2 is the weaker partner.** On the 2,000 photos it has read, Haiku with it costs $1.05 per 1,000 right answers at 99% recall and at most 1% false alarms. With Luna Decisions it is $0.55.
- **Newer photos** (2,872 from seven generators, and a pilot of 1,000) need a middle step. Haiku first, Sonnet for the least certain half and Opus for the last 5% costs $1.44 per 1,000 photos and gets 94.7% and 96.0% right. Opus for every photo costs $4.04 and gets 96.1% and 96.0%. **This design raises 2 to 3 points more false alarms than Opus, so it does not keep the limit of 0.5 points** ([below](#the-limits-of-05-points-on-newer-photos)).
- **Without Anthropic models** the cheap judges stay below Haiku alone, on older and on newer photos ([below](#cheap-judges-without-anthropic-on-ai-photos)).
- **One gap.** No stored set of newer photos was read by both Haiku and a Decisions model. Haiku with Luna chat was, and it does not beat Haiku alone at the same price there.

**Readers.** Haiku 5.5, GPT-6 Luna (chat), Sonnet 5.6 and Opus 5.6 at low effort, one photo per request, the simple question without rules. Haiku in two orders, with the photo or the question first. GPT-6 Luna and Gemini Decision 2 as Decisions models, one photo per request, "Is this image AI-generated (made by a generative image model) rather than a real photograph?" A photo counts as AI from a probability of 0.5. Prices are list prices of 25 December for single readings that find nothing in the cache.

**The same older photos, two readers.** Half are AI. Nobody left a photo unanswered.

| Set | Pair | Same answer | Both said real (missed AI) | Both said AI (false alarms) | Different: first right, second right | Two readings, per 1,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| final 1,000 | Haiku, question first + Luna Decisions | 840 | 482 (1) | 358 (1) | 142, 18 | $0.29 |
| | Haiku, photo first + Luna Decisions | 852 | 501 (8) | 351 (1) | 135, 13 | $0.30 |
| | Haiku, question first + Gemini Decision 2 | 867 | 464 (1) | 403 (10) | 124, 9 | $0.31 |
| | Luna Decisions + Gemini Decision 2 | 835 | 526 (56) | 309 (1) | 78, 87 | $0.22 |
| | Haiku in both orders | 974 | 484 (2) | 490 (6) | 12, 14 | $0.39 |
| | Haiku, question first + Luna chat | 908 | 472 (0) | 436 (3) | 75, 17 | $0.38 |
| validation 1,000 | Haiku, question first + Luna Decisions | 836 | 481 (1) | 355 (1) | 144, 20 | $0.29 |
| | Haiku, question first + Gemini Decision 2 | 869 | 463 (2) | 406 (4) | 115, 16 | $0.31 |
| | Luna Decisions + Gemini Decision 2 | 831 | 523 (49) | 308 (0) | 72, 97 | $0.22 |
| | Haiku in both orders | 971 | 483 (3) | 488 (6) | 13, 16 | $0.39 |

**The degree of agreement decides, not the vote.** Sending every difference up would send 14 to 16% of the older photos to Opus, and Haiku was already right on about nine in ten of them. So each reader's probability is turned into log-odds, a logistic regression adds them up (fitted on four fifths, applied to the other fifth), and the photos closest to 50% go up.

**Price of 1,000 right answers, older photos, at least 99% recall, Opus as the judge** (share sent up)

| First readers, 3,500 photos | False alarms 1% or less | False alarms 0.5% or less |
| --- | ---: | ---: |
| **Haiku + Luna Decisions** | **$0.37** (1%) | **$0.59** (5%) |
| Haiku twice | $0.53 (2%) | $1.53 (20%) |
| Haiku + Luna chat | $0.55 (2.5%) | $0.83 (7.5%) |
| Haiku + Luna chat + Luna Decisions | $0.59 (1.5%) | $0.72 (4%) |
| Haiku alone | $0.98 (15%) | not reached |

At the same $0.46 per 1,000 photos Haiku twice makes 3.3 more mistakes per 1,000 than the pair (0.8 to 6.0). The lead is clear on the final thousand (6.8, 1.6 to 12.7) and not on the 2,500 validation photos alone (1.9, -0.9 to 4.8). Opus has read only the 204 older photos on which Haiku's two orders differed, and got 192 right. For the others these figures assume its hit rates there. If Opus were always right on them, the pair would still lead.

**Newer photos, every difference between Haiku and Luna chat sent to Opus** (stored answers of both judges, paired 95% ranges)

| Set | First reader | Same answer | Wrong of those | Right with Opus on the differences | More than Opus on as many random photos | Less than Opus alone |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1,500 photos, five generators | photo first | 1,140 | 113 | 90.5% | 2.1 points (1.1 to 3.1) | 5.3 points (4.0 to 6.5) |
| 372 photos, two unseen generators | photo first | 279 | 32 | 89.8% | 2.6 points (0.8 to 4.6) | 6.5 points (3.8 to 9.4) |
| pilot, 1,000 photos | question first | 741 | 60 | 92.6% | 2.6 points (1.4 to 3.9) | 3.3 points (1.7 to 4.9) |

**Price of 1,000 right answers, newer photos**

| Recall, false alarms | Haiku, Sonnet, Opus, photo first (2,872) | The same, question first (1,000) | Sonnet for all | Opus for all |
| --- | ---: | ---: | ---: | ---: |
| 90% or more, 10% or less | $0.76 | $0.39 | $2.29 | $4.19 |
| 90% or more, 5% or less | $1.10 | $0.83 | $2.29 | $4.19 |
| 95% or more, 5% or less | $1.74 | $1.34 | $2.29 | $4.19 |
| 95% or more, 4% or less | $2.07 | $1.50 | $2.29 | $4.19 |

- **Sonnet needs its own cutoff.** Calling a photo AI from 0.25 instead of 0.5 lifts it from about 91% right to between 95.2 and 96.5% on six sets of newer photos.
- **Luna Decisions reads newer photos better in groups.** On the same 999 photos it got 78.7% right with 25 per request and 72.4% with one (6.3 points, 3.9 to 8.7), at the same price. The older photos were read one at a time.
- **Older and newer photos under one rule.** With one newer photo in five and $0.75 per 1,000 photos, Haiku alone makes 20.7 mistakes per 1,000, Haiku twice 19.7 (no clear change) and Haiku with Luna chat 15.3 (3.0 to 7.9 fewer).

#### The limits of 0.5 points on newer photos

Against Opus on every photo: at most 0.5 points more false alarms and at most 0.5 points less recall, both at the unfavorable end of the paired 95% range, whole pairs resampled. Opus answers for itself here, without a fitted cutoff. The rows are scored on the 2,872 newer photos unless they say otherwise.

| Design | Per 1,000 photos | Right | False alarms against Opus | Recall against Opus | Keeps both |
| --- | ---: | ---: | ---: | ---: | --- |
| Haiku, Sonnet for the least certain half, Opus 5% | $1.44 | 94.7% | +2.9 (1.8 to 3.9) | +0.6 (-0.7 to 2.0) | no |
| Sonnet for all, Opus 5% | $2.39 | 96.5% | +1.4 (0.6 to 2.2) | +2.8 (1.7 to 3.9) | no |
| Sonnet for all, Opus 5%, stricter cutoff | $2.39 | 95.7% | +0.4 (-0.4 to 1.1) | +0.1 (-0.9 to 1.2) | not proven |
| **Sonnet for all, Opus 20%, stricter cutoff** | **$3.00** | 96.1% | -0.1 (-0.7 to 0.4) | +0.5 (-0.4 to 1.3) | **yes** |
| Fresh test of 23 December, 2,500 other photos: Sonnet with twelve labeled photos, Opus where it is unsure | $2.45 | 97.7% | +0.6 (-0.1 to 1.4) | +4.0 (2.9 to 5.2) | no |
| Opus for all | $4.04 | 95.9% | | | |

- **A cheap first judge saves almost nothing under these limits.** With Haiku in front and separate cutoffs for its sure "real" and sure "AI" answers, the cheapest design that keeps both costs $2.90, with Haiku and Luna chat $2.99. The limits leave room for about 1% mistakes in the half of the photos a first judge keeps. Haiku gets 4 to 5% of its surest half wrong, Sonnet 1.1%.
- **The labeled photos miss the first limit by about a tenth of a point,** although that design gets 1.7 points more photos right than Opus.
- **These cutoffs were picked on the photos they are scored on.** Picked by the measured difference on one half and scored on the other, the cheapest designs add 0.5 to 0.8 points of false alarms.
- **The 1,515 pairs that are left are too few.** The most careful design would pass both limits on them about one time in four, if it is as good as it looks. Nine in ten would take about 6,000 pairs.
- On older photos the limits cannot be checked, because Opus has read only 204 of them.

#### Cheap judges without Anthropic on AI photos

| Photos | First judges | Right | Per 1,000 photos | Haiku alone |
| --- | --- | ---: | ---: | --- |
| Older, 3,500 | Luna chat + Luna Decisions | 95.4% | $0.29 | 98.1 to 98.3% for $0.20 |
| Older, 2,000 | Luna Decisions + Gemini Decision 2 | 95.2% | $0.22 | 97.6 to 97.9% for $0.20 |
| Newer, pilot 1,000 | Luna chat + GPT-6.1 Terra | 83.0% | $1.06 | 86.7 to 87.9% for $0.14 |
| Newer, 998 others | Luna Decisions, 20 per request | 80.1% | $0.04 | not read |
| Newer, 998 others | Luna Decisions + Gemini Decision 2 | 80.6% | $0.16 | not read |

- **A judge cannot make up for it cheaply.** One who is always right would have to read 10% of the older photos to reach 98.5% and half of the newer ones to reach 96%.
- **Asking Luna Decisions more often does not help.** Fourteen readings of the same 999 newer photos, with different example photos, get 79.1% right together, one plain reading 79.4%.
- **No strong judge outside Anthropic is known.** On 65 hard older training photos GPT-6.3 Astra got 53 right for $14.87 per 1,000 and Opus 61 for $7.33.

**Left.** (1) **The paid test proposed here first ($25 cap) was not run.** On 25 December the owner decided against more paid tests with Anthropic models, unless they matter for the original work or are very cheap. (2) The limits stay at 0.5 points unless the owner decides otherwise. An earlier version of this entry said they would take about 3,700 pairs. That counted right answers only and is replaced by the figures above. (3) An option for later, not approved: Luna Decisions and Gemini Decision 2 read the 2,872 newer photos that Haiku, Sonnet and Opus have already read. That would close the gap for about $0.46. (4) Codex checks the matched sets, shared mistakes, baselines and costs. (5) The analysis note and the site come later. Scripts, stored answers and the list of unread pairs stay private, in the folder of side tests next to the site.

### 25 December 2026 · A rule that does nothing has to score zero

Thread "Summarize score centering paper for RUSH", branch `claude/project-thread-57bzr7`, from `main` at `ed68e5a`, [PR 73](https://github.com/attdobi/RUSH/pull/73). The owner asked what RUSH can use of a paper on [score centering](https://arxiv.org/abs/2609.20807), and has a summary of it in Google Docs. Its principle is that nothing may seem to change where nothing can be learned. For RUSH that means: a rule that does nothing has to score zero in every check. This is a test now, and on 25 December, 17:24 UTC, the owner chose to repair the one check that failed it. No paid call, and no result changes.

- **The test,** `tests/test_nothing_rule.py`. It runs the real graph loop with a stand-in judge. The judge gets one image in every ten wrong, another one each time, except in the lucky readings that the first rule is kept for. The rules after it do nothing on the images of the check. It covers two loops: one draft at a time with one reading, and the growth studies' pool of rules with three.
- **The training check passed.** Every later rule scores exactly 0. On the loop from before [pull request 65](https://github.com/attdobi/RUSH/pull/65) the same rules score -10 and -20, so the test would have found that fault.
- **Validation did not.** It went on from the reading that the last rule was kept for. The logic check had named this as a known limit. A rule that does nothing scored -50 on 500 images here, because in this test the lucky reading has no chance mistake at all. On average the fault made the gate stricter, not easier. The final tests read other images with both policies, so no published result changes.
- **The repair.** After a kept rule, the next rule that gets to the gate first has all validation images read again under the policy in force (`picked` in `scripts/run_experiment.py`). If no rule gets that far, nothing is read. All four cases of the test come out at exactly 0 now.
- **The rates.** With `--sum-readings` the gate's rates go on from one kept rule to the next, so a third of the lucky reading would have stayed in them for good. They now move by a third of the difference between the two readings (`exp.read_again`). In made-up runs of twelve steps the rates said 2 to 9 right answers of 1,000 too much before the repair, 3 to 11 with the new reading alone, and -1 to 6 now.
- **What it costs.** One more validation reading for each kept rule, in future runs only: $0.57 per 1,000 digits and $0.67 per 1,000 photos with all three labelers, $0.04 to $0.05 with Haiku alone. The free way out was to count only the two further readings. In a throwaway simulation that helped firm rules a little and made it harder still for thin ones.
- **What it brings.** `scripts/simulate_reading_noise.py` now goes on after the first kept rule (`next_rule`). These are made-up answers with Luna's noise on 1,000 photos, 2,000 runs per row: the right answers that the next rule seems to gain, and how often it passes. *Firm* and *thin* are [the two kinds of rules](docs/graph-vs-tree-rule.md#the-first-loop), each repairing 10% of what the judge misses.

  | Kept rule | Next rule | Before the repair | Now |
  | --- | --- | ---: | ---: |
  | Firm | Does nothing | -0.9, 3% | -0.2, 4% |
  | Firm | Firm | +6.3, 37% | +7.1, 43% |
  | Firm | Thin | +4.0, 22% | +5.0, 31% |
  | Thin | Does nothing | -1.7, 2% | +0.2, 5% |
  | Thin | Firm | +5.2, 25% | +7.2, 41% |
  | Thin | Thin | +3.6, 16% | +5.6, 30% |

- **On the site.** The images that a kept rule changed are found by the newest reading before it (`pipeline/web/change_images.py`). The score of a policy stays the reading it was kept for, as before.
- **A smaller effect of the same kind stays, in both checks.** The "before" is used until the next rule is kept. If it came out high by chance, useful rules are refused more often, so it stays longer than a low one. In a throwaway simulation of whole runs that comes to less than one right answer in 1,000. Only new readings before every step would remove it.
- **Trees** need none of this. Both sides of their checks share every answer except those to the new question.
- **Tests.** 3,028 Python tests pass, ten of them new. 5 are skipped because they need files that are not in the repository. 322 page tests pass, and so do the foundation and sampler checks. The simulation's older tables come out the same, seed by seed. We also took each behavior of the repair out once, and a test failed every time.
- **Left.** No run has used the repair. The host gets it with the next site release. Start no growth run from a version without it.

### 26 December 2026 · The knowledge graph comes first: a plan, and a review of the Decisions test

Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`, from `main` at `2b77562f`. The owner asked for a plan for the next phase, and then for more weight on the knowledge graph. **No model was called and nothing was paid for.** Only this entry and [the coordination page](docs/COORDINATION.md#knowledge-graph-the-next-steps) changed.

- **The plan** has four steps and is on the coordination page. Only the first is approved: the Codex session's test with GPT-6 Luna Decisions, for at most $5.
- **That test, reviewed before its final reading.** The design and the code hold. All arms get the same question, each version of the graph has a random control with as many examples, and the images for learning, choosing and the final reading are separate.
- **Changed after the review, before any final image was read.** The final photos go out whole: the first version cut the real ones to squares, against the owner's rule of 20 December. The claim that the graph's choice of examples helps now needs a clear lead over random ones too, not only over the plain question.
- **Two proposals are with the owner.** Read all four versions and four random sets on the final digits, for about $1 more. Only the chosen one is read there so far, and 1,300 development digits cannot show what one step adds. And leave the final photos unread if no version passes on the development photos. Without the owner's word the test goes on as it is, and it is valid that way.
- **How large a difference has to be.** If 25 to 40 of 1,000 digits get another answer from one version to the next, chance alone moves the difference between them by up to 9 to 11 mistakes per 1,000 on 1,300 digits, and by up to 4.5 to 5.5 on 5,000 (95% range).
- **Where Luna Decisions goes wrong on digits.** 15,000 stored answers to the plain question, one digit per request, on three older final sets: 1,107 mistakes, 74 per 1,000. Six confusions make up almost half of them: 0 read as 6 (136 times), 8 as 6 (101), 9 as 7 (87), 3 as 2 (81), 7 as 2 (70) and 8 as 9 (58). In a random sample of 800 digits, as many as the test learns from, the most frequent confusion of a digit has only about three mistakes. A graph's examples are better chosen from more answers.

<a id="unread-images"></a>**Images that no model has read,** counted from the manifests and from 10,180 stored files with answers:

| Images | Unread | What to know |
| --- | ---: | --- |
| MNIST training digits | 7,533 of 60,000 | From 0 to 9: 702, 1,522, 743, 763, 631, **189**, 708, 1,045, 498 and 732. A balanced set can have 1,890 at most |
| [QMNIST](https://github.com/facebookresearch/qmnist), the 50,000 test digits that MNIST left out | 50,000 | 5,000 are the final digits of the test above. After its final reading, never tune on them |
| Older photos of Stable Diffusion 1.4 | 5,860 of 12,000 | 2,948 real, 2,912 AI. 5,000 are set aside for the test above. Every AI photo is square and only 117 of the real ones are, so the shape alone tells most of them apart |
| Newer photos | 1,515 pairs | Reserved. They need the owner's word. GPT-6 Luna saw them once, only to sort out paintings and drawings |

**After the final reading of the same day** ([its result](#example-pictures-against-a-simpler-choice)) 45,000 QMNIST digits and 860 older photos are left. The other two rows are unchanged. 5,000 of the QMNIST digits are set aside for a final reading with open models on the 3090s, on the owner's word. *Counted on 28 December:* the same 488 people wrote these 5,000 and the 40,000 that are free, so a split by people has to come before any new use of either.

The official MNIST test digits are used and stay closed.

- **Two ideas for the graph, checked against the code.**
  - *`--clusters`* is built, tested without a model and has never been used. A Decisions model cannot grow a graph with it, or without it: `scripts/run_experiment.py` hands its judges to `build_client`, which knows chat models only.
  - *The same rules read freely ([H8, test E6](docs/DESIGN-priors-and-fundamental-rules.md#experiments))* is half built. `--ask-scope tree` in `scripts/run_tree_experiment.py` already sends all questions of a tree in one request, and then follows its path. What is missing is a way to turn a graph's rules into questions and to weigh the answers.
- **Left.** (1) Check the finished test from its stored answers. (2) Let a decision model learn in the growth loop. That is code and tests only, and both the RTX 3090s and the Decisions APIs need it for a graph that grows from their own mistakes. (3) The 3090s wait for access to that computer and for the owner's go. The review and the list of the unread MNIST digits are in the private folder of side tests next to the site.

### 26 December 2026 · A graph of example pictures against a simpler choice

<a id="example-pictures-against-a-simpler-choice"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`, from `main` at `8692b653`. This is the result of step 1 of the plan, [the test reviewed above](#26-december-2026--the-knowledge-graph-comes-first-a-plan-and-a-review-of-the-decisions-test). The Codex session ran it with GPT-6 Luna in OpenAI's Decisions API, for $3.03 of the $5 that the owner had allowed. This thread worked out the numbers again from the stored counts and found no difference. It has not read the single answers, called no model and paid nothing. Only this file, [the coordination page](docs/COORDINATION.md#knowledge-graph-the-next-steps) and [the table of hypotheses](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence) changed.

**The graph did not pass, neither on digits nor on photos.** Labeled example pictures help Luna a lot on digits. But the graph chose them no better than a simple rule that needs no graph.

**What came with the question:**

- **Simple choice,** RUSH's method of December, called "Confidence" in the test: for each digit, the training digit that Luna had got wrong while it was surest.
- **Graph 1:** for each digit, an example of its most frequent confusion. That changes four of the ten pictures. **Graph 2:** two pictures more, another 0 read as a 6 and a 6 read correctly. **Graph 3:** a written rule as well. **Graph 4:** an exception to that rule as well.
- **Random:** as many labeled training pictures with the same labels, drawn by chance.

All of it comes from Luna's answers to 800 training digits and 200 pairs of training photos. For photos the simple choice and graph 1 hold eight pictures.

**Digits,** 25 in each request:

| With the question | Mistakes on 1,300 practice digits, read before | Mistakes on 4,975 fresh digits, read once |
| --- | ---: | ---: |
| Nothing | 101 | 410 |
| Random, 10 pictures | 73, the mean of eight sets (60 to 88) | |
| Random, 12 pictures | 72, the mean of eight sets (64 to 82) | 298, one set |
| **Simple choice, 10 pictures** | 60 | **250** |
| Graph 1, 10 pictures | 66 | |
| **Graph 2, 12 pictures** | 57, so chosen for the final reading | **265** |
| Graph 3, 12 pictures and a rule | 58 | |
| Graph 4, 12 pictures, the rule and its exception | 92 | |

- **The pictures are what helps.** With the question alone Luna makes 82 mistakes per 1,000 fresh digits, with 12 random labeled digits 60, with the simple choice 50.
- **The graph had to beat the simple choice to pass, and did not.** It makes 3.0 mistakes per 1,000 more, with two pictures more (95% range: 1.6 fewer to 7.6 more). It misses 21 fewer eights and 26 more twos.
- **Against random pictures the result is open.** Graph 2 makes 6.6 fewer mistakes per 1,000 than the one random set (1.0 to 12.3 fewer). But one of its requests broke off, and by the rules of the test it was not sent again, so 25 digits have no answer. The other three got all 25 right. Counted as wrong, they shrink the lead to 1.6 per 1,000 (10.9 fewer to 11.5 more).
- **Written lines did not help.** The rule changed nothing, and its exception did harm: 19 of 130 zeros were then read as a 6, in place of 7.

**Photos.** The practice photos are 300 AI pictures of newer generators and the 300 real photos that they were made after:

| With the question | False alarms, of 300 real photos | AI pictures found, of 300 |
| --- | ---: | ---: |
| Nothing | 48 | 217 |
| Simple choice | 99 | 238 |
| Graph 1, 2, 3 and 4 | 88, 110, 116 and 121 | 223, 246, 221 and 241 |

- **No version could pass.** Every one raised false alarms by 13 points or more, and the limit is 0.5.
- **Graph 1 was then read on 5,000 older photos only to learn more.** It found 99 more AI pictures than the question alone and flagged 33 more real photos, 49 of 2,500 in place of 16. Eight random labeled photos did better than the graph, 228 mistakes against 383. They too raised false alarms by more than the limit.
- **That collection says little about seeing.** All 2,500 AI pictures are square and only 104 of the 2,500 real photos are, so the shape alone gives the right answer for 97.9% of them.

**What we conclude:**

1. **Show labeled examples before writing rules.** On digits [Haiku did the same in December](EXPERIMENTS.md#example-pictures--23-december-2026).
2. **The bar for every later graph:** fewer mistakes than the simple choice with as many pictures, and fewer than several random sets of that size, on images that nobody has read. Digits come first.
3. **A graph that grows from a Decisions model's own mistakes is still untested.** This one was written in four fixed steps, and no check could refuse any of them.

**Used up.** The 5,000 digits and the 5,000 photos. Never tune on them, and call a later reading of them a repeat on known images. [What is left](#unread-images).

**Left.** (1) A graph that grows from a decision model's own mistakes. [The code for it](#growth-with-other-models) is built and has called no model yet. (2) The same comparison with an open model on the 3090s, by the Codex session and the thread "Set up local judges on 3090s". (3) A photo set whose shape gives nothing away: [the plan](docs/COORDINATION.md#the-next-photo-set).

### 26 December 2026 · Qwen 4 on two RTX 3090s: setup and first speeds

<a id="qwen-4-on-two-3090s"></a>Thread "Set up local judges on 3090s", branch `claude/qwen4-on-3090s`, from `main` at `0a19c1e9`. The study owner set up Qwen 4 35B on a workstation with two RTX 3090s, and the Codex session tests it there. This thread reviewed the plan and the code and counted the speeds from the stored answers. It has called no model and paid nothing. Only this file and [the coordination page](docs/COORDINATION.md#qwen-4-on-decembers-path) changed.

**The test ended on 26 December at 21:23 UTC, within the owner's limit.** This thread has checked the result from the stored answers. It is with the study owner and follows in this log once the owner agrees. The speeds below were counted while the test was running.

**The setup.**

- **Model:** Qwen 4 35B A3B with 4-bit weights (Q4_K_M) in LM Studio, spread over both cards. By LM Studio's estimate it takes about 23 of their 48 GB. Nobody has measured the memory in use or how it is split between the cards.
- **Requests:** four at once, one image to judge in each. Example pictures with their labels come first in the same request. Digits go out at 280 x 280.
- **Settings:** low reasoning, which is the owner's choice, temperature 0, at most 1,024 tokens per answer and 32,768 tokens of context.

**The speeds,** with low reasoning:

| Task | Images | Requests at once | Seconds per image | Tokens per second | Time to first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digit, question alone | 400 | 4 | 2.0 | 98 | 0.5 s |
| Digit with 12 examples | 60 | 4 | 3.0 | 80 | 1.9 s |
| Photo, question alone | 8 | 4 | 1.3 | 86 | 1.2 s |
| Photo with 12 examples | 8 | 4 | 3.8 | 40 | 6.1 s |
| Describing one photo | 5 | 1 | 2.9 | 107 | 0.3 s |

- **Seconds per image** is the time of a whole block of images, divided by their number. A single request takes longer when four run side by side, about 5 seconds for a digit and 8 to 9 with examples.
- **Tokens per second** in the first four rows is every token of the answers, the thinking included, against the clock. So it also holds the time for the pictures and the connection. The last row is LM Studio's own rate for writing alone, the middle of five requests, and cannot be compared with the others. A digit takes 194 tokens on average.
- **Time to first token** is the middle value. It holds the work on the pictures, so it grows with the examples.
- The rows with 8 or fewer images are rough.

**The test.**

1. Qwen 4 has read 400 training digits with the question alone.
2. From its mistakes come 12 examples by the graph and 12 by [the simple choice](#example-pictures-against-a-simpler-choice). Twelve random ones are the control.
3. The question alone and the three sets read the same practice digits, up to 300. Judges have read these before, so this can guide the next step but prove nothing. Photos wait.

Both choices look for the mistakes that Qwen 4 was surest of. The test takes the length of its thinking as the measure, and a short one counts as sure. That is a stand-in, and the result will say how well it works.

**The owner's limit:** 2 to 3 GPU hours before anybody commits to a run of 12 hours or more. Both cards count, so this test has about 90 minutes.

**Who does what.** The Codex session ran the model, and this thread has checked the result and writes it up here. The cards are idle, and the next run needs the owner's word. The thread "Plan knowledge graph growth for Decisions API" has the growth code.

**Left.** (1) The result of this test. (2) The owner's decision whether a longer run is worth it. (3) The same comparison with two small open decision models, Jev-Style 2B and Valen 1.5 9B. The program is written and rehearsed with a stand-in for the model. It waits for access to that computer and for about 23 GB of downloads, which the owner has not approved yet.

### 26 December 2026 · Growth code for decision models and for models on our own cards

<a id="growth-with-other-models"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`, from `main` at `79a68322`. The last test left one question open: does a graph that grows from a model's own mistakes beat [the simple choice](#example-pictures-against-a-simpler-choice)? This is the code to find out. **It has called no model and cost nothing, and no real model has used it yet.** No record, score or verdict changes.

**What is new:**

- **Other models can be the one that learns.** Until now only chat models of the three providers could. Now it can also be a Decisions API (`decisions/gpt-6-luna`, `decisions/gemini-decision-2`), an open decision model on a server of our own (`decisions/local/<name>`) or a chat model there, such as Qwen 4 with low reasoning (`local/qwen4-35b-a3b-low`). The reference explains [decision models](docs/TECHNICAL-REFERENCE.md#decision-judges), with a study to copy, and [chat models on our own cards](docs/TECHNICAL-REFERENCE.md#own-card).
- **The simple choice is one of the drafts** with `--surest-mistakes`. The graph can start from it and has to improve on it.
- **The number of pictures stays fixed** with `--max-pictures 12`, however many rules the graph keeps. So more rules are not mixed up with more pictures.
- **The final reading compares like with like.** With `--picture-controls 8` the same model also reads the final images with as many other pictures: once with its surest mistakes, and with eight sets drawn by chance. The study's page shows these results and the pictures.
- **Chance is counted by the request during growth as well,** whatever its size. The code used to know requests of one and of ten images only.

**The loop would have stopped the last test's graph at the right place.** [A test](tests/test_stored_growth.py) puts the counts of its four versions through the loop's own checks:

| Step | Answers set right | Answers broken | The loop |
| --- | ---: | ---: | --- |
| Question alone, then graph 1 | 49 | 14 | keeps it |
| Graph 1, then graph 2 with two more pictures | 17 | 8 | keeps it, narrowly |
| Graph 2, then graph 3 with a written rule | 12 | 13 | refuses |
| Graph 3, then graph 4 with an exception | 7 | 41 | refuses |
| Simple choice, then graph 1 | 13 | 19 | refuses |

The exception costs 2.6 points of recall, and the limit is 3. So only the comparison of changed answers stops it. Every version for photos is refused for its false alarms.

**Two older faults with models on our own server, repaired:**

- **No temperature was sent,** though the records name 0.1. A setting on the server decided. Now it gets the 0.1.
- **A server that was off held up every image for half a minute.** Now only the first requests wait. The others fail at once, and the reading starts again after a pause.

**How it was tested.** The Python suite ran once: 3,118 tests passed, 5 were skipped, and 3 failed because of a slip in the tests' own stand-in judge. After the repair those 3 pass, and 67 related ones with them. All 333 page tests pass. Two whole studies ran against a stand-in server from the first reading to the page on the site, one with a decision model and one under Qwen 4's name.

**What a run would take on the 3090s.** The second of these studies was tiny: 300 training digits, 200 for validation and 400 fresh ones. It asked for 7,966 answers. At [the speeds measured there](#qwen-4-on-two-3090s) that is about six hours, or twelve GPU hours, because both cards count. The owner's limit for a first look is 2 to 3. The final reading with its eight random sets has 60% of the answers, so a first run needs fewer sets and the owner's word.

**Limits.** An open decision model cannot read a tree yet. `--surest-mistakes` does not go together with `--clusters`. LM Studio takes at most eight pictures in a request to a decision model. A graph gets one final reading on the same images, so every model that should read it belongs in that one.

**Left.**

1. The result of the running test with Qwen 4. If example pictures do not help it, no graph of pictures will.
2. Then a small first run on digits, if the owner agrees. It needs a split of fresh digits. The QMNIST digits have none for a study yet.
3. How sure a model is. The growth code takes the confidence that Qwen 4 states. The running test takes the length of its thinking. Since 27 December [that can be chosen](#own-card-limits).

### 27 December 2026 · The growth code is on `main`, and a smaller change follows

<a id="growth-code-on-main"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`. [Pull request 84](https://github.com/attdobi/RUSH/pull/84) went to `main` at 18:59 UTC, on the owner's word. No model has run with it, nothing was paid, and the live site is unchanged.

**What it brings.** Three more kinds of model can grow a knowledge graph from their own mistakes: a Decisions API, an open decision model on a server of our own, and a chat model there, such as Qwen 4. The graph is then compared with as many example pictures that were chosen more simply, and with as many drawn by chance. [What is new and how it was tested](#growth-with-other-models).

**What followed as its own pull request.** [The next entry](#own-card-limits) has the details. Both parts are for a model that thinks, on our own cards:

- **How long an answer may get is a setting.** An answer that reaches the limit is cut off. Before, it counted as missing, and a growth run ended when more than 2% of a reading were.
- **The example pictures can be chosen by how long the model thought.** Before, the confidence that it states decided.

**Please grow nothing with Qwen 4 from a version without it.**

**The two RTX 3090s are taken.** The Codex session tests a tree with Qwen 4 there, for 3 GPU hours, on the owner's word. Nobody else loads or calls a model on these cards until it has ended ([who does what](docs/COORDINATION.md#current-work)).

**Left.** (1) The result of the tree test. (2) Then a small first run in which Qwen 4 grows its own graph, if the owner agrees. It needs digits that are set aside for training, validation and the final reading, and that split does not exist yet.

### 27 December 2026 · The longest answer and the length of the thinking, for models on our own cards

<a id="own-card-limits"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`, from `main` at `b965d2e5`. It follows [the growth code](#growth-with-other-models), has called no model and cost nothing. No record, score or verdict changes, and hosted models are asked and counted as before.

**Why.** Qwen 4 thinks before it answers, and the thinking counts toward the length of the answer. If the limit comes first, there is no answer. The growth code allowed 6,000 tokens. A thought that never ends would have held one of the four places on the cards for about five minutes. [The first test](#qwen-4-on-two-3090s) allowed 1,024. With a limit that low the growth loop would hardly have worked: it ended as soon as more than 2% of a reading had no answer.

**What is new:**

- **The limit is a setting:** `max_tokens` in a study, or `RUSH_LOCAL_MAX_TOKENS` on the machine. The records name it. Answers given under another limit are not taken over, and a stopped study does not go on with another one. Without a setting Qwen 4 with low reasoning now gets 2,048 tokens. A digit takes it about 200.
- **LM Studio gets the limit under a name that it lists.** RUSH called it `max_completion_tokens`, as OpenAI wants it. [LM Studio's list](https://lmstudio.ai/docs/developer/openai-compat/chat-completions) has only `max_tokens`, so a server of our own now gets that. Nobody has tried whether it would have kept to the other name.
- **A digit whose answer was cut off is wrong, and the run goes on.** There is no second try. Otherwise the pictures that make the model think longest would get the most tries. So a graph with such pictures loses against the one before. If more than half of a whole reading is cut off, the run ends and says that the limit is too low.
- **The simple choice can go by the length of the thinking.** With `--surest-mistakes --sure-by thinking` the mistake with the shortest thought counts as the surest, in growth and in the final reading. The usual measure stays the confidence that the model states. Each vote now holds the length as `reasoning_tokens`, if the server reports it.

The reference explains [all of it](docs/TECHNICAL-REFERENCE.md#own-card).

**Photos keep the old rule.** On a yes/no question the gate takes a missing answer for a no. A real photo without an answer would cost nothing there, although the final reading counts it as a false alarm. So cut answers fall under the 2% that may be missing there, for these models as for any other. Digits do not have this gap: with the usual gate, a digit without an answer is wrong everywhere.

**How it was tested.** The Python suite ran once: 3,186 tests passed and 5 were skipped. After that one check was tightened, and the usual limit and its name changed. The 1,633 tests of all files that use them pass. So do all 333 page tests. One whole study ran against a stand-in server under Qwen 4's name, with 300 training digits, 200 for validation, 400 fresh ones and a limit of 1,500 tokens. The server let about 5% of the answers run into the limit, and the study went through. It chose the mistakes with the shortest thoughts, and its page says so. Stopped in its final reading, it refused to go on with another limit. With the old one it went on and asked only for the two readings that were missing. After the change of the name 62 more requests went to that server. An answer with a limit of 20 tokens was noted as cut off.

**Limits.** A tree still ends when more than 2% of its first answers are missing ([changed later that day](#own-card-tree)). The length of the thinking is for one judge that thinks on a card of our own, not for hosted models.

**Left.**

1. Which measure the first real run goes by, the stated confidence or the length of the thinking. That has to be fixed before it starts, and it needs the owner's word.
2. Before that run, let Qwen 4 read one digit through RUSH twice. With the usual limit the vote has to hold `reasoning_tokens`. The tests on these cards take their replies as a stream, and RUSH takes them whole, so this has not been seen yet. Without that number a run with `--sure-by thinking` ends in its first round and says why. With `RUSH_LOCAL_MAX_TOKENS=20` the run's `errors.jsonl` has to say `max_tokens`. Then the server keeps to the limit.

### 27 December 2026 · Qwen 4 can grow a tree like December's, and its first part on the same path is ready

<a id="own-card-tree"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`, from `main` at `713e24ed`. It has called no model and cost nothing. No record, score or verdict changes, and hosted models are asked and counted as before.

**Why.** The study owner wants Qwen 4 to take [the path of December](docs/COORDINATION.md#qwen-4-on-decembers-path): the simple question alone, then a graph and a tree from its own mistakes, then the final digits. Only the model changes. A rehearsal of that whole path against a stand-in server showed that the graph works and the tree did not.

**What was wrong, and is repaired:**

- **One digit without a starting answer ended the run of a tree.** Such an image stays at the root, and the code looked for it among the branches (`group_by_leaf` in [`growth.py`](pipeline/tree/growth.py)). This had not come up with Haiku. A model that thinks reaches its limit now and then.
- **`--question-shape alone` was ignored for a model on a card of our own,** and so was `--short-answers`. It got the older request, with the bare question and a probability. Now it gets the request that Haiku got in the last digit round: the image, then the question, yes or no alone in reply. If that answer is cut off, it is not asked for again. A hosted judge gets up to three more tries there, and then the question that makes the model think longest would get the most.
- **More than 2% of starting answers cut off at the limit ended the tree, but not the graph.** For digits both now count them as wrong and go on. On photos the 2% stay.

**The first part is ready to start,** as the study `mnist-qwen4-first`. The owner agreed to it at 20:34 UTC.

- **What it reads:** 2,500 of December's training and validation digits once with the simple question, without thinking. 500 of them it reads twice more, then once with low thinking and once with the graph that Haiku grew. Qwen 4 has read none of them before: the digits of its pilot tests are left out. No paid call, about 75 minutes on the two cards.
- **[`build_plan_part.py`](scripts/build_plan_part.py)** cuts such parts from December's private plans ([how](docs/TECHNICAL-REFERENCE.md#plan-part)). It has also fixed the final digits, before Qwen 4 reads anything. [Their two SHA-256 numbers and the rules for the decision](docs/COORDINATION.md#qwen-4-final-digits) are on the coordination page. The Codex session supports the plan and had asked for rules that are fixed beforehand.
- **The words of a reply without an answer are kept now,** for models on our own cards. Until now a run only said that the answer was missing.
- **On the site** the study stands under "Side tests, outside the agreed experiment", because a study is one of the agreed ones only if a cheap hosted model learns in it. Its results are public there as soon as it runs. The release that is live, `f0ad94e`, already shows it properly.

**How it was tested.** The new tests fail without the change. The 2,207 Python tests of all files that use the changed code or check these pages pass, and so do all 333 page tests.

- *Growth.* Two rehearsals went from the simple question to the final reading against a stand-in server, each with 500 training, 500 validation and 400 final digits, one with low thinking and one without. With low thinking the server cut off 4% of the images. That tree kept 4 of 6 questions, the other one 3 of 8.
- *The first part.* The whole study ran against the stand-in, with the real plans, the real digits and December's graph. Every answer had the limit of 2,048 tokens, and the pages of the live release and of this branch showed the same.

The stand-in answers from a list, so this shows that the code works and says nothing about Qwen 4.

**The plan** is on [the coordination page](docs/COORDINATION.md#qwen-4-on-decembers-path): what matches December and what differs, the first part, the rules for the decision, the cost, and why December's full size needs a faster server than LM Studio.

**Left.**

1. The first part. The two RTX 3090s are free since the Codex session's test ended. Once it has ended, its entry in `studies.json` gets a `waits_for` again, so that nobody starts it twice.
2. Before it starts, the checks by hand: the two short tests from [the entry above](#own-card-limits), one without thinking whose vote has to hold 0 `reasoning_tokens`, and December's tree on 250 of the digits (`run_tree_experiment.py --init-tree … --k-max 0`). They run in a clone of their own, so that they don't show on the site.
3. Then the rules say how many digits the run takes. Its study and its plans for growth are still to be written. The digits of the final reading only need the training images of that plan (`--grown-on`).
4. Before that final reading, one sentence of the site has to change. `web/study-verdicts.js` says of final images "that no earlier step had used", also if other studies have used all of them. With `used_before` it only knows sets that were used in part. That needs a release.
5. An open decision model cannot read a tree yet. That matters once one of them takes the same path.

### 27 December 2026 · A clear answer of our own model counts, also when its form is off

<a id="own-card-form"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`, from `main` at `67f73005`. Nothing was paid. No earlier record or score changes, and hosted models are read as strictly as before.

**Why.** Before [the first part](#own-card-tree) Qwen 4 read 250 digits by hand, and that check said stop. Without thinking it wrote one of five replies in another form than the one asked for. After the second try one digit in ten still had no answer. Yet nearly all of these replies name a digit clearly: mostly the item is there and only the frame `{"items": [...]}` around it is missing. The study would have counted them as misread digits. It had not been started.

**What changed.** With one image per request there is no doubt what an answer is about. So it counts without the frame, with another name for the image, and with its confidence in quotes. A missing brace or comma does no harm either: each field is then looked up by its name. A question of a tree may be answered with the bare word (`only_item` in [`openai_client.py`](pipeline/providers/openai_client.py), [the rules](docs/TECHNICAL-REFERENCE.md#own-card-form)). A reply with two answers, or one that lacks a part, still counts as none. Every answer that was put in order keeps the model's own words in the run's record. What Qwen is asked stays the same to the letter.

The owner wants this patched generally. So it holds for every chat model on our own cards, for digits and photos, and for the simple question, a graph and a tree. The older way to ask a tree's question takes the bare word as well (`ask` in [`answers.py`](pipeline/tree/answers.py)). The first part runs with the code of `efc13e76`. That one does not look up single fields yet, and none of the 25 replies that had stopped the check needed it. The second try stays as it was in December: only when no answer can be read, never because it is wrong.

**One retry, by the owner's decision of 27 December.** First the reply is put in order. If no answer can be read in it even then, the same request goes out once more, and after that the answer counts as wrong. So every digit and every question gets two requests at most, with the simple question, a graph and a tree, and in every reading of a study ([the rule](docs/TECHNICAL-REFERENCE.md#own-card-tries), `given_up` in [`stored_answers.py`](pipeline/stored_answers.py)). Until now a study asked four times and in rare cases six, and a tree's question eight times. A request that never reached the server is no try. Hosted models keep what they had. The first part runs with the older rule, so its count also says how many digits had their answer only at the third request or later.

**Two made-up replies that the reader took for a 5.** The Codex session found them: `"label": 5 or 6`, and a 6 beside the list of items with a 5 in it. Both give two answers and count as none now, and tests hold that. The running code of `efc13e76` refuses the first kind already. The second kind it reads as the digit in the list, and it does not keep the words of such a reply if the list itself was in order. Neither kind has been seen in a real reply. From now on the words are kept whenever a reply is more than the JSON that was asked for.

**A scan for trouble.** `python -m scripts.scan_answers <study>` counts all this for every reading of a study, for any model, and never says how many answers were right ([what it shows](docs/TECHNICAL-REFERENCE.md#scan-answers)). The owner asked for it, and it runs on the first part before anyone opens a score.

These three came after pull request 89, on the same branch.

**Why not a fixed form in the request.** Haiku had one from Anthropic in December, and LM Studio offers one too (`json_schema`). With Qwen models there are open reports that the answer then ends up in the field for the thoughts and the reply is empty ([with thinking](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1773), [without](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1971)). It would also change the request. It is worth a test before the full run, above all on another server.

**The first part** started on 27 December, 21:13 UTC, after the check by hand had passed. It runs from a prepared folder of `efc13e76`, as December's studies did, so the site itself was not released.

### 27 December 2026 · Qwen 4's first part is done, and where its mistakes sit

<a id="qwen-4-first-part-done"></a>Thread "Plan knowledge graph growth for Decisions API", branch `claude/project-thread-wr0z11`. Study `mnist-qwen4-first`, run `study-20261227T211340-49dd37`, 21:13 to 22:30 UTC, no paid call.

- **The counts** are on the [experiments page](EXPERIMENTS.md#qwen-4-first-part): 2,399 of 2,500 digits right with the simple question alone, no gain from thinking, no proven gain from Haiku's graph. Two scripts counted them from the stored answers and agree.
- **What they decide** by the rules fixed beforehand: no thinking, one reading to learn from, the 4,000 final digits, all of December's validation digits. It is on the [coordination page](docs/COORDINATION.md#qwen-4-first-part-result).
- **Seen afterwards:** where [the most similar labeled digit](EXPERIMENTS.md#only-in-doubt) has the same label as Qwen 4's answer, that answer is nearly always right. The other 7% of the digits hold 94 of the 101 mistakes. Haiku's stored answers of 23 December show the same on 10,000 other digits. No model was asked for this.
- **[`count_answers.py`](scripts/count_answers.py)** counts any study that has ended, for any model: right answers with their range, kinds of mistakes, mistakes that last, what another way repaired and spoiled, and what the model's own confidence says ([how](docs/TECHNICAL-REFERENCE.md#count-answers)).

### 27 December 2026 · A second look at the digits in doubt, built and not run

<a id="second-look-built"></a>Same thread, same branch. No model was asked, and no study may start with it before the owner's word.

**Why.** In December every rule of the graph, with its pictures, went along with every digit. Each new piece had to be read with all digits again, so the graph got four checks in the time in which the tree got 109. On our own cards that is worse: 27 pictures take five times as long as none. So a graph can only become large if each image sees just its own part, and only where it needs one. The method is in the [coordination notes](docs/COORDINATION.md#branch-growth).

**What there is now.** A judges' step can ask a second time about the images whose first answer is in doubt, each behind labeled pictures of both labels in question, picked in one of four ways, with or without words about the two labels, or with a line that only names them ([how](docs/TECHNICAL-REFERENCE.md#look-again), [`look_again.py`](pipeline/experiment/look_again.py)). A run can give each image pictures and lines of its own (`--parts`). Answers given that way are never taken for answers to the question alone. [`build_practice_plan.py`](scripts/build_practice_plan.py) draws the two halves of training images for it, and [`compare_looks.py`](scripts/compare_looks.py) counts. The study `mnist-qwen4-look-again` puts these together, with 4,600 training digits. It costs nothing but electricity, about 80 minutes on both cards.

**A first version was replaced before it ran.** There the first answer alone picked the pictures, and every digit got a second request. The change followed from the first part's answers.

**Made stricter the same evening, also before it ran.** On the first part's 2,500 digits the lookup alone, without a model, gets 2,393 right, nearly as many as Qwen 4. So a gain over the simple question proves nothing about a graph or a tree. The plan now has [level 0](docs/COORDINATION.md#level-0): graph and tree start from the same second request, with the six most similar digits, and what they add to it is what counts. The lookup alone is counted beside everything else. Haiku's stored answers say that a graph helps [on top of the similar digits and not in their place](EXPERIMENTS.md#only-in-doubt), so the test shows the hard cases on top now, beside as many similar ones. It also tells Qwen 4 in words what the two digits look like. If that does nothing, no one should be paid to write lines for it. On photos [the lookup has to be another one](docs/COORDINATION.md#look-again-on-photos).

**Added on 28 December, before any run.** A line or a question about two labels can repair a mistake only if the right label is one of them. In the first part 14 of the 94 mistakes in doubt are out of reach like that, and their share grows when the others are repaired. How many are left in reach decides how many digits the bigger run needs. So the test counts them (`in_reach` in [`look_results.py`](pipeline/experiment/look_results.py)), and [the plan](docs/COORDINATION.md#in-reach) says beforehand what follows. Each second look also adds a row to the study's results. So the site shows how many of all digits are right that way as soon as a step has ended. The plan now also has three rounds of texts, of which a refused one does not end the growth, one label each for yes and no, and one more comparison without any words.

**Checked** with tests, and by running the whole study on a copy of the site against a stand-in that is no model. On the first part's stored answers the code finds the same 180 doubts as the count by hand.

**It ran on 28 December,** 04:02 to 05:23 UTC, after the owner had asked at 03:55 to keep the tests going, also past a day's time limit. Beside six similar labeled digits Qwen 4 gets 4,546 of 4,600 right instead of 4,432. Words on top of them made it worse ([result](docs/COORDINATION.md#small-test-result)). Its entry in `studies.json` has a `waits_for` again, so that nobody starts it twice.

**Left.** The code that grows a graph and a tree this way [is built since 28 December](#pair-growth-built), so please don't build it a second time.

### 28 December 2026 · Graph and tree can grow for all pairs of digits at once, built and not run

<a id="pair-growth-built"></a>Same thread, branch `claude/project-thread-wr0z11` after pull request 90. No real model was asked, and nothing was paid. The two parts of [the bigger run](docs/COORDINATION.md#two-parts) are in `studies.json` as `mnist-qwen4-looks` (free) and `mnist-qwen4-growth` (at most $10). **The owner agreed to both on 28 December, 04:01 UTC, each only if what comes before it passes.** The words of the small test [did not pass](docs/COORDINATION.md#small-test-result), so the second one has a `waits_for`.

**What there is.** The code for steps 4 to 7 of [the plan](docs/COORDINATION.md#branch-growth) and for the final reading: [`pair_growth.py`](pipeline/experiment/pair_growth.py) (the rounds, without a model or a file), [`pair_writer.py`](pipeline/experiment/pair_writer.py), [`pair_judge.py`](pipeline/experiment/pair_judge.py), [`pair_records.py`](pipeline/experiment/pair_records.py), [`run_pair_growth.py`](scripts/run_pair_growth.py) and [`run_pair_final.py`](scripts/run_pair_final.py). A study starts them with `grows_on` ([how it works](docs/TECHNICAL-REFERENCE.md#pair-growth)). [`build_more_digits.py`](scripts/build_more_digits.py) adds unread digits of QMNIST to a plan, if the run [needs more](docs/COORDINATION.md#in-reach) ([how](docs/TECHNICAL-REFERENCE.md#more-digits)). It was tried with made-up files of the real size only. The Codex session has not reviewed any of this.

**Decided while building it,** each because a simulation or a rehearsal showed the need:

- **A refused round does not end the growth.** One round of good texts often fails by chance, so all three count, each with texts written from the other half ([how often at least one is kept](docs/COORDINATION.md#in-reach)). Useless texts still get through less than once in 1,000.
- **The writer sees only mistakes that words can repair,** those whose right label is one of the two, and only these make a place worth a text.
- **Yes and no stand for one label each.** Before that, a question could be kept whose two answers led to the same label, and it won because the branch was mostly wrong anyway.
- **So there is one more comparison:** the second look turned around where it was mostly wrong in training, without any words. A graph or a tree that does not beat it has learned nothing from its words.
- **The words can also start right after the six similar digits** (`"grows_on": "nearest"`), if the hard cases [leave too little to learn from](docs/COORDINATION.md#in-reach). The final reading then shows the hard cases beside them.
- **The writer cannot pass its limit,** $5 for the graph and $5 for the tree. Every request first sets aside what it could cost at most ([how](docs/TECHNICAL-REFERENCE.md#pair-growth)). The Codex session asked for that.
- **The free vote is one more thing to beat** (`against_vote`), also a request of the Codex session: it costs nothing and got 2,443 of the first part's 2,500 digits right.
- **A field may come under another name.** Qwen 4 sometimes puts its digit under `predicted_label`. In the small test the retry did the same for two of the first 1,220 digits, so two clear answers count as none there. From the bigger run on they [are read](docs/TECHNICAL-REFERENCE.md#own-card-form).
- **The small test's first answers count.** `mnist-qwen4-looks` reads only the other 21,678 digits (`MNIST-qwen4-growth-rest`), and its second looks take both.
- **The writer sees the reasons of the judge** and gives the cause of each text, so that it [learns the rule and not the example](docs/DESIGN-priors-and-fundamental-rules.md). *The reasons are out since [the handover](#one-method-handover), because not every model gives one.*

**On the site, with the next release:** a drawing of its own for such a graph (`web/pair-web.js`), names for the doubts in the tree, "What the words add to the second look" on Findings, and the two labels before each line or question ([the guide](docs/web-app-guide.md#graph-of-pairs)). A step without a writer says so. The small test gets "What a second look changes" under its table. And a step whose judges read two sets of images has a button for each: until then the second one is called "What was asked again", which is wrong.

**Rehearsed** on a copy of the site, started the way a real study starts, with stand-ins for Qwen 4 and for the writer: six times with 4,500 real digits, one of them with 1,200 made-up ones added and one split into two studies, and once in the size of the bigger run, 30,278 digits. All steps completed. The scores mean nothing. The counts of requests do: for 2,200 digits in doubt the graph asked 6,500 times and the tree 3,700 times, about 4.5 hours for both on our two cards. With the 1,900 doubts that the first part lets us expect it would be 4.

**Left.** In the small test the similar digits [passed and the words did not](docs/COORDINATION.md#small-test-result). `mnist-qwen4-looks` follows on 28 December, about 5 hours, free. What comes after it is in [the handover to the Codex session](#one-method-handover). Photos need [another lookup](docs/COORDINATION.md#look-again-on-photos).

### 28 December 2026 · How others grow and accept rules, an industry review

<a id="industry-review"></a>Thread "Review papers on rule growth methods", branch `claude/project-thread-qrky8l`, from `main` after pull request 92. Reading only: no run, no model asked, $0. The owner asked how other groups and companies do it, before one way to grow is settled for every model.

**The page:** [docs/INDUSTRY-REVIEW.md](docs/INDUSTRY-REVIEW.md), about 55 papers and reports, most of them from May to December 2026. It says how each method grows, what lets a change in, how chance is kept out, how something is taken away again, and what it costs. It ends with what does not fit RUSH, and says for every source how much of it was read.

**What weighs most for the new method:**

- **One change at a time.** The closest methods judge a single node, skill or rule and can remove it again. RUSH judges all texts of a round together.
- **A stricter level for every further try** on the same validation digits ([REUSE](https://arxiv.org/abs/2609.33180)). One change then needs 8 to 13 clean repairs instead of 5, and more once another one has been kept.
- **A question has to beat its branch turned around,** at the decision and not only at the end. In the first run no question passes that with a strict check.
- **A line that says nothing in particular as a control.** In two small studies other texts helped as much as the right ones. In one on pictures the right one did best.

**The counts in it** ("our own arithmetic") are worked out from the numbers on the page about today's algorithm, which comes with pull request 93. If they change there, they change here too.

**Left.** The Codex session keeps its remarks on this in private notes. It drafts the method, and the owner settles it. The page and [the one on today's algorithm](docs/GROWTH-ALGORITHM.md) link to each other since pull request 93.

### 28 December 2026 · Handover: the Codex session leads, with one method for every model

<a id="one-method-handover"></a>Same thread, branch `claude/project-thread-wr0z11` after pull request 91. No real model was asked for this, and nothing was paid.

**The question.** Does a model improve by growing a knowledge graph and a decision tree from its own mistakes, beyond what similar labeled digits bring by themselves?

**Who does what.** Since 28 December, 06:12 UTC, the Codex session leads and decides with the owner. It alone starts the growth. The Claude session answers questions and checks counts. It starts nothing more on the two cards and nothing paid.

**The owner's rules** now stand [at the top of the coordination page](docs/COORDINATION.md#experiment-rules), with [the mistake they come from](docs/DESIGN-priors-and-fundamental-rules.md#hand-written-hints). The free test of other words by hand is dropped.

**What ran.** The free first half, `mnist-qwen4-looks`, record `study-20261228T053355-8de559`, on both cards until 10:25 UTC ([its result](#first-half-done)). Its answers lie where those of every study lie, in the data folder of the machine that serves the site. The growth takes all of them over and asks nobody again.

**The method** is [frozen at commit `71c205c1`](docs/COORDINATION.md#frozen-method), before anything has grown. The Codex session may still change it before the first start. New in it since pull request 91:

- **The words start right on top of the six similar digits,** without hard cases. So a graph and a tree differ from similar digits alone in their words only.
- **The writer sees the same of every model:** the picture, the right label and the answer. A decision model gives no reason, so nobody's reason goes along.
- **An open decision model can answer a tree's questions** too, behind the same labeled pictures. Haiku gets the same request as Qwen 4.
- **Two guards.** A growth on a second look with words written by hand does not start. And a test makes sure that every study that grows this way has the same steps, down to the limits.

**How it starts.** The code of commit `71c205c1` has no lock, and the machine has a folder with it. On `main` the study `mnist-qwen4-growth` has a `waits_for`, so that nobody else starts it. The writer is GPT-6.3 Astra at high effort, with at most $5 for the graph and $5 for the tree, repeated requests included. After a stop the same record has to go on (`--resume`), because a new one would count from zero again.

**Not December's method.** There the whole graph went along with every digit, and one change was checked at a time. Haiku's scores of December on the same 4,000 final digits (question 93.5%, graph 97.4%, tree 96.1%) are a reference. The model and the method both differ.

**Checked.** 1,382 Python tests and all page tests. One rehearsal in full size on a copy of the site, started the way a real study starts, with stand-ins for Qwen 4 and the writer: the graph, the tree and the final reading completed. The scores mean nothing. For 2,190 digits in doubt the graph asked 6,504 times and the tree 4,136 times, 3 to 5 hours on our cards.

**Left.**

- Done: the count after the first half. [December's digits are enough](docs/COORDINATION.md#first-half-result), for every model alike.
- The growth, by the Codex session. Its pages need a site release. Until then it shows under Run as a side test.
- A suggestion that nobody has approved: one more control, the same writer without a single mistake on its sheet. It would show whether a gain comes from the model's mistakes or from what the writer knows about digits anyway. Haiku with the same method stood here as well. [The owner has dropped it](#own-cards-only).

### 28 December 2026 · The one method for every model gets a place of its own on the site

<a id="one-method-on-the-site"></a>Branch `claude/project-thread-wr0z11`, from `main` after pull request 92. Page code only. **Not live:** it needs a site release, and each release needs the owner's yes.

**Why.** Qwen 4 is not one of December's cheap models, so its studies stood under "Side tests, outside the agreed experiment", with the line that they do not count for the question. [The growth](#one-method-handover) would have stood there too, although it is the main experiment now. And its title would have named the win over the simple question first, while a graph or a tree [counts only for what it adds to similar labeled digits alone](docs/COORDINATION.md#experiment-rules).

**What changed.**

- **A study can name the experiment it is part of:** `"experiment": "one method"` in `scripts/studies.json`, for the four studies of Qwen 4. The next model's studies need the same line. The server also adds it to any record that grew on a second look (`_part_of` in `pipeline/web/studies.py`). In the pages `oneMethod`, `agreed` and `aside` (`web/study-format.js`) tell the three kinds apart.
- **Findings opens with "One method for every model",** one part for each model, above "The earlier experiment". The title says whether the graph or the tree beat similar digits alone. The first table holds [the four ways to ask](docs/web-app-guide.md#findings) on the same digits. All other comparisons wait behind one title. Before the final test the table shows how far things are.
- **Run, the cost table, Prompt lab and the list of runs** follow the same order. Prompt lab counts a run of this method from what similar digits alone get, and a growth step says that number too (`second_look`). The drawings stay as they are. The line above them names the newest run with its model, and the final test of the graph on show stays beside it.
- **The Overview** says it in one sentence on the card of the digits.
- Studies with Sonnet and Opus stay side tests. The pages of the photos do not change.

**Checked** on made-up records of a rehearsal, at desktop and phone width: a finished growth, one that is running, one in its final test, one that broke off, one whose tree kept nothing, and the first half alone. New page tests cover each title and each state.

**Left.** The owner's yes for a release, best before the growth starts, so that it is followed in the right place. When a second model has a final reading, one table with a row for each model would be the next step.

### 28 December 2026 · The free first half has ended, and December's digits are enough

<a id="first-half-done"></a>Same thread and branch. Study `mnist-qwen4-looks`, record `study-20261228T053355-8de559`, 05:33 to 10:25 UTC, all three steps complete, $0.

- **Result:** on 26,278 digits the simple question gets 25,210 right, and with a second look beside six similar labeled digits it is 25,900. 378 mistakes are left, 225 of them in reach of a line or a question. [All numbers](EXPERIMENTS.md#qwen-4-decembers-digits).
- **Size:** that is 12.3% of the digits in doubt, and [the rule](docs/COORDINATION.md#first-half-result) asks for more digits only below 11%. So the growth takes December's 18,068 training and 8,210 validation digits, for every model alike.
- **Counted three times:** with `python -m scripts.compare_looks`, on the machine from the stored answers, and once more in this thread from the raw answers with a lookup of its own. All agree.
- **The growth ran from 10:34 UTC** ([it has ended](#both-forms-count)), started by the Codex session, one time: `mnist-qwen4-growth`, record `study-20261228T103436-96e028`, at most $10. Both cards are its own until it has ended. This thread has read what differs from commit `71c205c1`: [only what happens when something fails](docs/COORDINATION.md#guards-before-the-start). The comparison stays fair, and this thread touches nothing.

**Left.**

- The growth and its final reading, by the Codex session. After it, this thread counts the final digits once more from the raw answers.
- The guards have to come to `main`, because the next model runs with the same ones.
- The [page fix](#one-method-on-the-site) waits for the owner's yes, and for the end of the growth, because the Codex session asked for no release while it runs.

### 28 December 2026 · Labels come from models on our own cards

<a id="own-cards-only"></a>Same thread and branch, docs only. A Claude session had suggested to run Haiku with the one method too, as a link to December. The owner said no on 28 December, 11:24 UTC: Haiku has had its run, and the goal is no more API spend for now, above all none for labels.

- **A new [rule 8](docs/COORDINATION.md#experiment-rules)** for every experiment: labels come from models on our own cards. Any other paid request needs the owner's own word first.
- **Dropped:** Haiku with the one method. **Waiting:** a group of paid labelers and half-price readings ([what is left](#what-is-left)), and any paid test of escalation on photos.
- **Not affected:** the growth with Qwen 4 that runs. Its writer stays within the $10 that the owner had approved before.
- **The plan for Jev** now names [two ways](docs/COORDINATION.md#cheaper-writer): the paid writer as before, or a free one on our own cards with one more run as its control. The owner decides, nothing of it is approved.

**Left.** As in [the entry above](#first-half-done).

### 28 December 2026 · How the graph and the tree grow, on one page

<a id="growth-algorithm"></a>Same thread and branch. Docs and one small test, no run.

**The owner's word, 28 December, 11:39 and 11:43 UTC.** The way to grow is settled before the next model. It has to be one standard algorithm. Every learned rule is one change of the graph: a node, an edge, or a split into a new node. A validation set that is big enough has to judge it, for the graph and for the tree. And the technical details of the algorithm belong in a file of their own.

- **The file is [docs/GROWTH-ALGORITHM.md](docs/GROWTH-ALGORITHM.md).** It describes the method exactly as it ran on 28 December: the steps, what creates a node, an edge and a split, how texts are written, chosen and accepted, the sizes, limits and stops, and where the graph and the tree differ. It lists thirteen weak points and has [an open place for the new method](docs/GROWTH-ALGORITHM.md#new-method). `tests/test_growth_algorithm.py` compares its numbers with the code.
- **Correction: December's validation digits were not enough.** [The size check](docs/COORDINATION.md#first-half-result) had asked how often a whole round is kept, and never whether one line or one question can be judged by itself. The Codex session found this. Counted from the free first half, one good line needs about 8,300 validation digits for 0 and 6, 19,000 for 2 and 7, and 30,000 to 57,000 for the next four pairs. With the free digits, single questions can be judged for four pairs of digits and single lines for two or three. The same people wrote the free digits and those set aside for a final reading, so the people have to be divided first ([the table](docs/GROWTH-ALGORITHM.md#validation-size)).
- **Good to know:** the nodes and edges of the graph have no effect on any answer. Only the words of a kept line would reach the model, and none was kept.
- **Who does what.** The Codex session drafts the new method and counts the graph's eight lines one by one. This thread checks that count against the raw answers and reads the draft for fairness. An industry review, how others grow and accept rules, is being written in `docs/INDUSTRY-REVIEW.md` on a branch of its own.

**Left.**

- Both counts are done, and [the next steps](#both-forms-count) stand below.

### 28 December 2026 · The first growth has ended, and the pages count both forms

<a id="both-forms-count"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Page and counting code, no run. **Not live:** it needs a site release, and each release needs the owner's yes.

**Where the experiment stands.** The growth with Qwen 4 (`study-20261228T103436-96e028`) and its final reading have ended, for $1.09 of $10. The graph kept no line, the tree kept three questions ([the rounds](docs/GROWTH-ALGORITHM.md#first-run)). Both sessions have counted the final answers from the raw records. **The scores on the final digits stay out of the repository until the owner has reviewed them.**

**What was wrong on the pages,** found when the graph came back empty:

- **The tree's p was half of what it should be.** The graph and the tree are tested together, so both comparisons count in the correction. A form that had kept nothing was not read and was left out. Now it counts with p = 1, in new readings (`scripts/run_pair_final.py`) and in the ones on record (`_count_both_forms` in `pipeline/web/studies.py`).
- **An empty graph was shown as one kept rule.** What it had kept is the second look it grew on, and that is no rule. The pages say now that it kept no rule and answers like similar labeled digits alone, with that score in its row.
- **"Beat" and "did not beat" were too short.** Without proof the headline says "did not surely beat similar digits alone".

**Checked:** page tests for a study in which one form or both kept nothing, Python tests for the correction, and the owner's record on a copy of the site.

**What comes next.** The owner has said more about [the next way to grow](docs/GROWTH-ALGORITHM.md#new-method), and allowed the code and a one-page plan for the next test on 28 December, 13:36 UTC. The Codex session writes the core of the method. This thread builds what connects it to RUSH: asking the models, the record, the start from the Run page and the pages, first with stand-ins only. That goes into a pull request of its own.

**Left.**

- The owner's review of the final result. Then it goes into [EXPERIMENTS.md](EXPERIMENTS.md) and [the table of hypotheses](docs/DESIGN-priors-and-fundamental-rules.md#hypotheses-next-to-the-evidence).
- The owner's yes for a release of these pages. The build that was prepared before (`07da536`) is replaced and must not go live.
- The guards for failed requests have to come to `main`. They are the Codex session's work.

### 28 December 2026 · The limits are set, and a small rehearsal of the new method has run

<a id="small-rehearsal"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only, no run by this thread.

**The owner's word, 28 December.**

- **The limits,** 14:19 UTC: in 1,000 images of any digit, one change may cost at most 5 more misses, and the whole graph or tree at most 10. False alarms are held to a matching limit ([the list](docs/GROWTH-ALGORITHM.md#new-method)).
- **One small rehearsal,** 14:20 UTC: training digits only, no paid labels, at most $1 for the model that writes. This is no yes to the test itself, to other spending, or to the next model.

**The rehearsal ran at 14:28 UTC,** started by the Codex session, one time. The whole chain worked with the real models and stopped by itself, far below its limit. Both sessions have counted it from the raw answers, with the same numbers. It was one try for the graph and one for the tree, so it says nothing about growth. The result is with the owner and stays out of the repository until then.

**What it means for the test.**

- **The start is read again first.** A change is compared with similar digits alone in exactly the same form of the question, read at the same time. An older answer in another form is no control: the form by itself can move answers.
- **Then the mistakes that are left are counted,** before the writer costs anything. The better the start, the fewer digits a graph or a tree can repair, and with too few left no test can show a gain.

**Built, not in this pull request.** A step for a study in which a growth method decides and RUSH does the asking: each paid request goes out one time only, limits for money and time are hard, every answer is kept, and a stopped run goes on where it was. It has 30 tests with stand-ins and has never asked a model. It waits on a local branch until both sessions have agreed whose connection the test uses, so nothing is built twice.

**The repaired results page is ready and not live.** The package is built from commit `129f9fbe` and checked against the owner's record. It waits for the owner's yes. The one before it (`07da536`) must not go live.

**Left.**

- The Codex session's answers on the test: the start, the smallest number of mistakes worth a run, the limits for money and time, and who writes which part.
- Three small things on the pages, for the release after this one: a table on Findings says 8,209 validation images, because one digit never got an answer. On a phone the block for the one method stands 14 pixels further in than the rest. The Prompt lab names the newest run after its rules, also when it kept questions only.
- The rehearsal is not on the site yet.
- Everything under [the entry above](#both-forms-count) that waits for the owner.

### 28 December 2026 · Why a control has to be read twice, and what runs next

<a id="read-the-control-twice"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only, no run by this thread.

**The owner's word, 28 December.**

- 14:47 UTC: find out why the new form of the question moved answers, read the digits in doubt again for free, and finish the code for the test. Experiments and what we learn from them come first, a site release and work on the pages wait.
- 14:50 UTC: $5 is a lot for growing one graph, so it has to be worth it.
- 14:52 UTC: GPT-6.2 Sol at high effort is [the next writer to compare](docs/COORDINATION.md#cheaper-writer). This approves no run.

**What was found.** A reading that chooses where a change applies cannot also be the one that the change is compared with. At such a place stand the digits with one particular answer, many of them mistakes, and some mistakes come right when the model is simply asked again.

- **How often Qwen 4 changes its answer by itself:** the small test and the free first half read the same 297 digits in doubt, with the same question beside the same six pictures in another order. 25 answers differ: 8 repaired, 13 spoiled, and 4 went from one wrong digit to another. With exactly the same request and the simple question, about 3 in 100 answers differ.
- **At the two branches with the most mistakes** 6 of 34 mistakes came right in the other reading, and none of 16 right answers broke. So a change that says nothing would repair more than it spoils there most of the time.
- **What follows:** a second, separate reading of the start is the control. It costs time on our own cards and no money. The Codex session has taken this over for the new method.
- **The first growth had the same fault** in its tree ([weak point 15](docs/GROWTH-ALGORITHM.md#same-reading)). What its three questions add beyond asking twice is open. Its graph is hardly affected, because a line goes to all digits in doubt of its pair, whatever the model had said.

**Also new:** [the industry review](docs/INDUSTRY-REVIEW.md) is on `main` since 14:50 UTC (pull request 94), and this branch holds it too.

**Left.**

- **Both steps have run since.** The free reading ended at 15:03 UTC, the small growth at 15:08 UTC, far below its limit. This thread has counted both from the raw answers, with the same numbers as the Codex session. The results are with the owner, and what they change in the method is under discussion. A second small growth needs the owner's own yes.
- Everything under [the entry above](#small-rehearsal).

### 28 December 2026 · What the first growth's stored answers say, and a free test of its findings comes next

<a id="findings-worth"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only. No model was asked, nothing was paid, and no final digit was looked at.

**What was found,** counted afterwards from the stored answers to training digits, so these are hints and no results:

- **Nearly all the harm of the graph's lines comes from one direction.** They repaired 59 digits and spoiled 5 where Qwen 4 had given the answer that is often wrong, and repaired none and spoiled 85 where it had given the other one ([weak point 16](docs/GROWTH-ALGORITHM.md#one-direction)).
- **All 35 questions of the tree together know hardly more than turning the answers of a branch:** 108 against 106 of 139 digits right ([weak point 18](docs/GROWTH-ALGORITHM.md#all-questions)).
- **The graph and the tree get their turn late.** Similar digits have repaired about two thirds of the mistakes by then ([weak point 17](docs/GROWTH-ALGORITHM.md#late-turn)).

**What comes next:** a free test of the 40 yes/no questions the writer has produced so far, on our own cards and on training digits only. The owner chose it on 28 December, after a small check by the Codex session, which has run. The Codex session starts the test, and it takes two to three hours. It has three steps, and what counts as a result is fixed before it starts:

1. *Is the finding true?* Does Qwen 4 see the sign clearly more often in the one digit than in the other, on digits that look much alike? This step also picks the questions that go on. If hardly any is true, the test ends here.
2. *Does it help beside six similar digits?* Each true finding is used in two ways, read as a line and asked as a question. Reading has to beat a second reading without it and a line that names no sign. Asking has to beat turning the answers.
3. *Does it help on the simple question alone,* without any labeled digit, for every digit with that first answer? That is how December's rules helped Claude Haiku.

**Left.**

- The result of that test. It decides how the graph uses a finding, and whether more of them are worth paying for.
- Everything under [the entry above](#read-the-control-twice).

### 28 December 2026 · The free test has run, and a small decision model reads next

<a id="decision-model-next"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only. This thread asked no model and paid nothing.

**The free test of the 40 questions has run,** in the three steps of [the entry above](#findings-worth), from 16:29 to 17:31 UTC on our own cards. Both sessions have counted it from the raw answers, with the same numbers. The result is with the owner, and it stays out of Git until the owner has looked at it.

**Three rules for the next version, the same for every model.** This thread broke the first two in its own plan for that test:

1. *Choose a finding by what it brings at its place:* the mistakes it would repair there minus the right answers it would break. The difference it shows between two digits is no measure for that, because there can be many right answers for each mistake.
2. *Measure a finding in exactly the form in which it is used.* A model can answer the same question differently when labeled pictures stand beside the image.
3. *Read every chat model's replies with one reader.* A reply counts if it holds exactly one allowed answer, whatever stands around it.

**Built, not in this pull request:** our own reader keeps to the third rule. It now also takes an answer in a list of one, in braces, as in `{"6"}`, and under a name of its own, as in `{"digit": "6"}`. Two different answers stay unclear. Both commits wait on a local branch for the next release, because the one that is ready was built and checked without them.

**What reads next,** chosen by the owner: [a small open decision model](docs/COORDINATION.md#decision-model), on our own cards and for $0. It gives a probability for each answer and no words. The method stays as it is, and only the model changes. The Codex session starts everything.

**Left.**

- Compare the frozen version of that run with our notes, look for lost answers in the first few hundred, and count it again when it ends.
- Give the labels in [`decisions_labeler.py`](pipeline/providers/decisions_labeler.py) the number of their picture, in the form that the run has shown to work.
- Everything under [the entry above](#findings-worth), apart from the test itself.

### 28 December 2026 · The small decision model has read the training digits

<a id="decision-model-read"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only. This thread asked no model and paid nothing.

**The run of [the entry above](#decision-model-next) is done,** on our own cards and for $0. The Codex session ran it, and it stopped before any growth. No answer was lost. Both sessions have counted it from the raw answers, with the same numbers. The result is with the owner, and it stays out of Git until the owner has looked at it.

**Three checks for every model that gets several labeled pictures in one request.** They are free, and they come before anything is grown on such a request:

1. *Read the same pictures in another order,* on a few hundred training digits. What counts is what the order costs in recall and FPR, and not only how many answers change.
2. *Count the second look by the place of the pictures.* How often does the model name the label of the first one, and of the last one? A total can look normal while the order decides many answers.
3. *Store the probability of every answer,* if the model gives one. Count the mistakes by it, and compare it with the doubt sign that we already use, a most similar digit with another label.

**Left.**

- The next step. Each session has made suggestions, and they become one plan. Nothing starts without the owner's own word.
- The labels in [`decisions_labeler.py`](pipeline/providers/decisions_labeler.py) carry the number of their picture on a local branch. That commit waits for the next release, like the two for the reader.
- Everything else under [the entry above](#decision-model-next).

### 28 December 2026 · The small decision model has grown a graph and a tree, on digits and on AI photos

<a id="decision-model-grown"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only. This thread asked no model and paid nothing.

**Both runs are done.** The Codex session ran them on our own cards, each with the owner's own yes for the paid writer: first on digits, then on [AI photos](docs/COORDINATION.md#the-next-photo-set). [The model](docs/COORDINATION.md#decision-model) read one picture in each request. From its mistakes GPT-6.2 Sol wrote signs, each in two forms: a sentence under the simple question for the graph, and a yes/no question for the tree. Both sessions counted the answers, with the same numbers. The results are with the owner, and they stay out of Git until the owner has looked at them.

**What the next growth needs before it starts,** the same for every model:

1. *The free control uses everything the first answer holds.* A decision model gives a probability for every class. A small formula over all of them, learned on the images that the writer may see, is the reference that words have to beat.
2. *A second look without learned words stands beside every sign.* It must not repeat the first question word for word, because such a model answers the same request with the same numbers.
3. *Every class has a limit for misses and one for false alarms,* and the plan says what they are counted against.
4. *Made-up signs go through all rules of the plan first,* for $0. If even a very good sign can't win, the plan changes before the first paid request.
5. *With two classes, a cutoff is one point on a curve.* Moving it trades misses for false alarms. A gain means that both rates get better, or more recall at the same false alarm rate.
6. *Every ending has a name and a next step.* It wins, it helps but doesn't win, it doesn't help, or there are too few mistakes to tell.
7. *A filter that throws out signs reports each one.* A search for single words can also hit a harmless sentence, and a sign that was never tried isn't a sign that failed.
8. *Signs are added up.* In made-up growths on photos, a sign that has to win alone hardly ever wins, however good it is, because it changes only its few surest answers. So every sentence of the graph becomes a piece of evidence with a learned weight. Looser limits hardly help, so the owner's limits stay. They hold the working point back and never throw a sign out. Many weak signs can do what a few good ones can, and their number is fixed before the growth.
9. *The structure gets a control of its own.* The graph's sentences are also asked as a flat list, without edges. The edges earn credit only if the graph does better than the list, or as well with fewer requests. An edge asks what is in the picture, such as lettering, hands or light, or which digits are in question. It never goes by the side of the cutoff on which the first answer lies, because that takes half of the evidence away. One tree stays one tree, and many small trees added up are a second row with their own name.

10. *Graph, list and tree use the same answers.* Every sentence is asked once and in one form. The three differ only in how they put the answers together, so a difference can only come from the structure.
11. *A check comes before any new picture.* The growth is learned on the images that the writer may see, frozen, and used once on practice images that the writer never saw. New images are opened only if a gain is shown there. The plan names three outcomes: shown, ruled out, and not shown. The last one closes nothing.
12. *The number of questions follows from how the model reads them.* Some decision models decide all questions of a request in one pass, others take a pass for each question ([vLLM's list](https://docs.vllm.ai/en/latest/models/structured_decisions_models/)). LM Studio reused nothing when our models were asked about the same picture again.
13. *The free steps come before the writer.* The simple question alone shows how much a model sees, whether its doubt points at its mistakes, and how many mistakes a free correction leaves. A gain also has to be visible: a growth that fixes three mistakes for each right answer it breaks needs about 30 changed answers in the final test to show it in 8 of 10 cases. If too few mistakes are left for that, no growth starts with this model. The number that decides is fixed before the first answer.
14. *What is left is looked at before anything grows.* After the free correction four counts say whether a sign has a place at all: how many mistakes sit in the same mix-up, how many every model makes with the same wrong answer, in how many the right class is the second guess, and how often a close second guess is wrong. Images that every model gets wrong in the same way may be hard to read or labeled wrong, so a person looks at them first. A cutoff may also be "no change" where none brings a gain.
15. *Routing gets a number of its own, from the same answers.* A small model can finish an image alone only if it is nearly always right when it is sure. So every model is also counted on the half of the images it is surest about. If it makes many mistakes there, a stronger model behind it never sees them.
16. *A model that thinks before it answers needs two more rules.* Often only one of the two words still gets a probability. Then the image goes to that end of the ranking and isn't thrown out. And many images can share the same top value, so the plan says which cutoff counts if none gives exactly the agreed number of false alarms.
17. *"Proven" is defined before the run.* The range of a lead looks up the cutoff again in every draw of images. With the cutoff held fixed the range is too narrow, because it leaves out the chance in picking the cutoff.
18. *Only models that fit on our two cards as a whole are run.* One that lay partly in the PC's memory was far too slow.
19. *The pass mark is tried before the run.* Saved answers of a better reader stand in for the signs and go through the rules as they are written. If even those don't pass, the mark is wrong, because a "no" would then say nothing about growing.
20. *A sign has to fit many images.* A writer who sees single images easily describes one scene. So the request asks for a kind of evidence, never for the scene, the clothes or the objects of one picture. What a sign needs must be there in at least 30 of 600 practice images, counted from the picture descriptions before the first image is read.

Points 8 to 11 are a proposal of both sessions, and points 13 to 17, 19 and 20 are of this session. They count once the owner approves a growth that uses them. Point 18 is the owner's own rule. **On 29 December the owner decided against points 8 to 10:** [the whole graph is the prompt, and nothing is added up](#agreed-loop).

**Photos on our own cards.** LM Studio can't open progressive JPEGs with this model loaded, although the files are intact. They are saved again as baseline JPEGs, every decoded pixel is compared with the original, and an interrupted step starts again from zero. The [table of photo sets](docs/COORDINATION.md#the-next-photo-set) now says which pairs are for practice and which are closed for learning.

**Left.**

- Three larger open decision models have read the simple question on the same training photos, for $0, with the owner's yes of 28 December. The Codex session ran them, and both sessions counted the answers with the same numbers. The results are with the owner.
- **Photos are open again, and digits are closed,** both on the owner's word later on 28 December. Two more free models got the same simple question on the same training photos, for $0, and the Codex session ran them. What each result would mean was written down before the first answer was scored. Both are closed: one is counted by both sessions with the same numbers, the other gave no result, because it thought too long on its test photos. The results are with the owner. The Codex session has started a small growth on the training photos, and its notes record the owner's approval and a cost limit for the paid writer. This session has reviewed the plan (points 19 and 20 come from that) and counts the answers again once the run is closed.
- The saved answers also went into a count of routing: can a small model finish part of the photos alone, so that only the doubtful ones go to a stronger one? It asked no model and cost nothing. The marks were fixed before the count, and the results are with the owner.
- Two of these models have also read the practice digits with the simple question, for $0, on the owner's word to the Codex session. The run asked whether a better reader is worth more than a grown structure on digits too, and whether enough mistakes are left there to learn from. The numbers that decide were written down before this session had seen an answer. Both sessions counted the answers with the same numbers, and the results are with the owner.
- What comes after these two models is the owner's choice.
- The commits under [the entry above](#decision-model-read) still wait for the next release.

### 29 December 2026 · Back to the agreed loop with small batches

<a id="agreed-loop"></a>Branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only. This thread asked no model and paid nothing.

**The mistake.** The growths since the afternoon of 22 December had left the agreed loop with small batches, and none of them said so beforehand. The README describes that loop as the [standard run](README.md#the-standard-method-every-run-starts-cold). The owner noticed it on 29 December. Three things had changed one after the other:

- *All or nearly all images were labeled first.* The graph or the tree was written afterwards, so no batch was labeled with what the batch before had taught.
- *One judge learned alone.* With one judge there is no majority vote.
- *Since 28 December the whole graph was no longer the prompt.* First a judge got only the lines for one pair of digits. Later it got each finding in a request of its own, and a program decided from the answers. December's graphs still went along whole.

**What the owner decided on 29 December,** now [rules 9 to 13 for every experiment](docs/COORDINATION.md#agreed-loop). Later the same day the owner made point 3 more precise and chose who labels: [the graph is a policy document](#policy-document).

1. *Growth goes back to the loop with small batches,* for the graph and for the tree, on digits and on photos, each as a study of its own.
2. *Before that, one growth that writes everything in one go after the labeling is finished once.* The owner calls it post-labeling bulk growth. It is a design of its own, and its result is never mixed with one of the loop.
3. *The whole graph is the prompt, and the judge decides itself.* Only to save cost may a router first pick a part of the graph. *A tree is walked,* question by question, and the end of the path is the label.
4. *"Majority vote"* is said only of several judges on the same image.
5. *Every plan opens with what differs from the agreed design.* A departure waits for the owner's yes, also a free one.

**What this replaces.** Points 8 to 10 of [the entry before this one](#decision-model-grown), on signs that a program adds up, no longer hold. [The page on the first algorithm](docs/GROWTH-ALGORITHM.md) is a record now, with a table of [where that run had left the loop](docs/GROWTH-ALGORITHM.md#new-method), and there won't be a second version of it. The README, the [growth protocol](docs/standard-growth.md) and the [table of December's differences](EXPERIMENTS.md#the-standard-run-and-these-runs) now say that the loop works with small batches and that December's studies did not.

**Where growth stands.** The small growth on photos named above has ended, and its result is with the owner. After it a first graph was written in one go. The owner stopped its reading, because the run had left the loop without saying so. The bulk growth of point 2 has a graph and a tree, and its prompts wait for the owner's look. Neither has a result. The Codex session runs it.

**Left.**

- The owner's look at the prompts of the bulk growth. No photo is read before that.
- The plan for the loop, for digits and for photos apart. The owner chooses who labels: one judge on our own cards, or several with a majority vote. The plan has to say how many validation images are enough to judge a single rule. 200 were too few.
- The drivers of the loop are in the repository: `scripts/run_experiment.py` for the graph and `scripts/run_tree_experiment.py` for the tree, with `--batch-n` for the images of a round and `--k-max` for the rounds. Whether they run with a judge on our own cards and small batches as they are has to be rehearsed first, without a model call.
- Everything else under [the entry before this one](#decision-model-grown).

### 29 December 2026 · The graph can grow themes and links, and the loop is rehearsed with small batches

<a id="themes-and-links"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). No model was asked and nothing was paid. Nothing is live, and no real run has used it.

**Why.** The agreed design describes the graph as themes, the findings under them, and the links between them, such as exceptions. Each change has to be a node, a link, or the split of a node in two. The program hung every rule right under the question, without links.

**What is built.** `--themes` for `scripts/run_experiment.py`, off by default. A step makes one change, and the writer says which: a finding under a theme, an exception to a finding, or a split. The judges read the simple question and then the whole graph, theme by theme, with no other sentence, so an empty graph is exactly the baseline. [How it works](docs/TECHNICAL-REFERENCE.md#themes). It is also in the [growth protocol](docs/standard-growth.md#themes). Without the setting a run asks, checks and stores what it did before.

- `pipeline/experiment/graph_themes.py` is new: the writer's instructions, the check of a reply, and the files of a change.
- `kg_label.py` sorts the judges' text, `draft_validation.py` and `start_empty.py` allow the nodes, `rule_clusters.py` lends its form of a file, and `rule_writer.py` has its instructions in two parts, word for word as before.
- `learned_from_edit` in `pipeline/experiment/__init__.py` leaves the headings out, so the site counts rules. `_kept_words` in `pipeline/web/studies.py` lists a rule once, with the text that it has now.
- `web/policy-graph.js`, `policy.css` and `graph-glow.css`: a theme is a grey node with its name, also on a phone. An exception hangs from the rule that it limits. The list "What the judges read" has the order of their text. The 11 stored graphs are drawn exactly as before, on a wide screen and on a phone.

**Rehearsed with small batches,** both programs, one judge under a name from the registry and made-up answers: ten rounds with 20 photos each, and for the graph also with 100 digits each. Both run as they are. So the point under [the entry before this one](#agreed-loop) is done. Two things came out that the plan has to settle:

- *The tree's check is much stricter than the graph's.* Before validation a question has to beat chance on the training images. With small batches that stops most good questions: of 100 made-up ones that set 2% of all images right and spoil 0.4%, 42 got through after 100 photos. The graph's rule only has to set more right than it spoils there, and 90 got through. With `--examples-per-class 10 --chance-alpha 0 --min-leaf 1 --min-gain 0` the tree gets the graph's check. That is a departure from the agreed design, so it needs the owner's yes.
- *200 validation images are too few to judge one rule.* The same good rule is kept in 35 of 100 cases with 200 images, in 78 with 600 and in 90 with 1,000. A rule that does nothing passes in 1 to 7 of 100 at every size.

**Tests.** `tests/test_graph_themes.py` (44) and `tests/graph-themes.test.cjs` (4) are new. The whole suite passes: 3,467 Python tests and 360 page tests.

**Left.**

- The owner's yes to the plan for the loop. A draft is with the owner, for digits and for photos apart. It opens with what differs from the agreed design.
- After that yes, a study with these steps in `scripts/studies.json`, so that the run starts from the site and is on record there.
- The release that waits for the owner's yes was built before this change and does not contain it. The pages change only for a graph with themes, and there is none yet.
- Whether a real writer uses all three kinds of change, and whether the judges read exceptions as meant, only a real run can show. With 20 photos a round a batch holds few real photos that a rule flags by mistake, so expect more findings than exceptions.


### 29 December 2026 · The graph is a policy document, and one judge labels in the next loop

<a id="policy-document"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Docs only. No model was asked and nothing was paid.

**What a knowledge graph is, in the owner's words:** "a knowledge graph is just a policy document and that serves as a prompt for the AI or human brains. The rules and relationships needed for high decision quality."

**What follows from it,** now in [rules 11 and 13 for every experiment](docs/COORDINATION.md#policy-document):

1. *With the graph there is one request and one decision,* with the full graph as the prompt. Nothing is asked first, and the prompt doesn't tell the judge to answer and then to check itself with the graph.
2. *The tree is walked with simple questions,* each a request of its own with few input tokens, until a decision is made.
3. *No router for now.* Picking a part of the graph to save input tokens is a later step.
4. *Like is compared with like:* the simple question, the graph and the tree, with the same judge, the same images and the same settings.

**Who labels in the next loop:** one judge in each of the two studies, without a majority vote. The agreed design has two to five judges, so this is a departure. The owner chose it before any run, and the count behind it is with the owner.

**What changed in the documents.** The definition opens the parts on the graph in the [README](README.md#the-research-question-what-is-the-best-way-to-write-the-rules) and its [glossary](README.md#glossary), the [growth protocol](docs/standard-growth.md) and the rules.

**Where growth stands.** The owner has seen the prompts of the bulk growth and said yes to its comparison. The Codex session runs it. It has no result yet.

**Left.**

- The owner's yes to the rest of the plan for the loop.
- ~~The loop's tree program doesn't take an open decision model as its judge yet, while the graph program does.~~ Done, see [the next entry](#loop-on-own-cards).

### 29 December 2026 · The small-batch loop runs with a model on a card of your own, rehearsed from the first batch to the final comparison

<a id="loop-on-own-cards"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). No model was asked and nothing was paid. Nothing is live, and no study was added to the list.

**Why.** The next growth has one judge on our own cards: an open decision model for the digits and a chat model for the photos. The tree program didn't take the first one, and the registry doesn't have the second.

**What is built.**

- *A tree grows with an open decision model,* `decisions/local/<name>`, with `--question-shape alone`: one image and one question in each request, and a probability of one half or more means yes. The writer of the next question sees its probabilities in place of a reason. The final reading takes such a tree too. [How it works](docs/TECHNICAL-REFERENCE.md#decision-tree).
- *A private file can name more chat models,* `local-notes/models.json`, which Git ignores. An entry can hold a line for the front of every system prompt, because some models turn their thinking down only there. The records keep the settings, and a fingerprint in place of the model's name on the server. [How it works](docs/TECHNICAL-REFERENCE.md#own-models).
- *A study can have `growth_options` of its own,* so that a loop with small batches doesn't inherit the settings of December's studies.

**Rehearsed as whole studies** with `scripts/run_study.py`, against stand-ins for the two judges and for the writer on the same computer: first answers, the graph with `--themes`, the tree, and the comparison on fresh images. The digits had three rounds of 100 with 600 for validation, the photos three rounds of 20 with 300. Both studies ended without an error. All 9,395 requests of the judges were looked at:

- With an empty graph a request holds the simple question and nothing of a graph. With a graph it holds every finding, and one answer comes back.
- In the tree each request is one image and one short question.
- The line of the private file comes first in every request to the chat model, and never in one to the writer.
- The judges cost nothing on record, and no record holds the private model's name on the server.

**Not tried.** No real model has answered in this form. Before a run with the chat model, a handful of photos has to show two things: that it still thinks little when the usual instructions follow the line, and how long an answer with a confidence and a short reason takes it. That is a reading, so it waits for the owner's yes, like the plan.

**Left.**

- The owner's yes to the plan for the loop. It stays as it is until the bulk growth has its result.
- After that yes, one entry for each of the two studies in `scripts/studies.json`, so that the site shows every round.
- For the page: after every round, recall and FPR on images that never decide about a change, beside the one rule, link or question that was added.

### 29 December 2026 · A tree's growth as a path: missed images against false positives, question by question

<a id="tree-path"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Built and tested with made-up answers. Not live.

**Why.** The owner wants to watch a graph and a tree grow batch by batch: what each batch did to recall and to the false positive rate, and the rule, link or question behind it. The Run page has that plot for a graph. A tree had the same numbers only as a list in a fold.

**What is built.** Under the tree in the Prompt lab, [How it learned, step by step](docs/web-app-guide.md#tree-steps). `web/tree-steps.js` puts a tree run into the shape of a graph run and hands it to the plot in `web/audit.js` (`mountTrade`), which now takes the run, the words and the story of a step from outside. The graph's own plot and its words are as before.

**Checked** with the records of [both rehearsals](#loop-on-own-cards), in the light and the dark theme, on a wide screen and on a phone: every point, the way from step to step, the tree in the drawing above, and the row in the list below. A run with two checks in one iteration and a run judged on F1 don't get the plot. New tests: `tests/tree-steps.test.cjs`.

**Left.**

- Pictures before and after with the site's own trees, then the owner's yes, as for every release.
- For both plots: the same path on images that never decide about a change. The plan for the loop has to say which images those are.

### 29 December 2026 · Every model runs on every golden set

<a id="every-model-every-set"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Documents only. No model was asked.

**What was wrong.** The plan for the loop with small batches had one model for each golden set, the better or the faster one. Both sessions had planned it like that. The owner stopped it before any run: without the other model on the same images there is no control. The model and the images would have changed together, so nobody could have said where a difference comes from.

**The rule,** now [rule 14 for every experiment](docs/COORDINATION.md#every-model-every-set): every model runs on every golden set. Within a set only the model changes. The images, the batches and their order, the writer, the limits and the number of rounds stay the same. Each model is compared with its own simple question, and gains are compared after the same batch.

"One judge labels", as an [earlier entry](#policy-document) says, means that a run takes no vote. It doesn't mean one model for each set.

**Where growth stands.** The growth that wrote everything in one go is finished, and its result is with the owner. The loop with small batches runs since 29 December, in a program of the Codex session and not in RUSH's own.

**Left.**

- Count each run of the loop again when it closes.
- For RUSH's own programs: after every round, recall and FPR on images that never decide about a change, beside the rule, link or question that was added. They can't read such images yet.

### 29 December 2026 · Ten checks before the rules of a growth are frozen

<a id="checks-before-a-freeze"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Documents only. No model was asked.

**Why.** A growth can end empty because its sizes and rules leave no room for a change. That says nothing about graphs or trees, and it shows only after the run.

**What is new.** The growth protocol lists ten checks: [before the rules of a growth are frozen](docs/standard-growth.md#before-the-freeze). They use stored answers and made-up rules. The loop itself stays as it was agreed.

**Good to know.** `--drafter-feedback` tells the writer how a change is judged and what became of the earlier ones. It is on by default for the graph and off for a single tree, so a plan that follows the standard has to switch it on for the tree.

**Left.** The same as in the [entry before](#every-model-every-set).

### 29 December 2026 · Recall goes up and false positives go right, so the top left is best

<a id="top-left-is-best"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Built and tested with made-up answers. Not live.

**Why.** The plots drew missed images upward, with the best corner at the bottom left. The owner read such a picture as recall going down. From now on every 2D picture has recall on the vertical axis and the false positive rate (FPR) on the horizontal one. This replaces the owner's wish of 20 December.

**What changed on the site.**

- The path of a graph on the Run page and in Traces, and the path of a tree in the Prompt lab. All three are drawn by `web/audit.js`. The manual limits of the vertical axis are limits for recall now.
- The shaded area in these plots shows where the gate could keep a change. One rate has to get better before the other may slip by its tolerance, so the corner where both get worse is no longer shaded.
- The cards of the iterations say Recall instead of Missed. The table under the plot keeps all three columns, with Recall first.
- The chart of the six rule proposals in the archive (`web/rule-study.js`) and the explanation on the About page.

**Found on the way.** On screens up to 1,250 pixels wide the tables of the older studies in the archive had lost their column heads, and their titles ran down the page in single letters. The cards for the table of runs in `web/results.css` had reached them as well. They now apply to that table only.

**Checked** with the records of [both rehearsals](#loop-on-own-cards): graph and tree, digits and photos, the light and the dark theme, a wide screen and a phone. No page error, and nothing runs off the side. All 47 tables of the archive were measured on a phone and a tablet. Summary, the review queue and the table of runs look the same as before, pixel by pixel.

**Left.** A release with pictures before and after, and the owner's yes to it.

### 30 December 2026 · Before a growth is frozen: a control that is known to help

<a id="control-known-to-help"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Documents only. No model was asked.

**Why.** A graph can stay empty because its rules are bad, or because the judge can't use a rule's text. Without a graph that is known to help, nobody can tell the two apart.

**What is new** in [the checks before a freeze](docs/standard-growth.md#before-the-freeze):

- An eleventh check: a judge that has never read a helpful graph reads one first. For digits it is the graph of the third round of 23 December. AI photos have none yet.
- Check 6 asks for more: a rule that has worked before has to get through the writer's answer form. The digit rules that stayed in December say when to choose the one digit and when to keep the other.

**Good to know.** RUSH's own writer has room for both sides of a rule (`pipeline/experiment/rule_writer.py`). A program written for one study may not.

**Left.** The same as in the [entry before](#top-left-is-best).

### 30 December 2026 · Before a growth is frozen: ask where a rule applies

<a id="where-a-rule-applies"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Documents only. No model was asked.

**Why.** The judge reads the whole graph with every image, so it also reads a rule beside images that the rule has nothing to say about. The two digit rules of 23 December cost a few right answers at almost every digit they are not about.

**What is new** in [the checks before a freeze](docs/standard-growth.md#before-the-freeze): a twelfth check. A rule has to say which images it is for, and what holds for all others. Answers broken outside its own classes are counted by themselves.

**Good to know.** The judges on our own cards have read the [control](#control-known-to-help) by now, on digits. The counts are in the private experiment log and come here once the owner has reviewed them, so nobody has to read it again.

**Left.** The same as in the entry on [recall and false positives](#top-left-is-best), and those counts.

### 31 December 2026 · One request for a single image, at every provider

<a id="one-request-for-a-single-image"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). No model was asked.

**Why.** The baseline is one request for every model. With one image per request Google's models got the same words in another order: the fixed instruction stood after the image, in one text with the question.

**What is new:**

- Google's client sends the fixed instruction as the system text when a request holds one image (`batch_label` in `pipeline/providers/gemini_client.py`). Requests with several images are unchanged.
- A test compares the one-image request of seven models from three providers with the text in `pipeline/providers/kg_label.py`, for digits and for AI photos (`tests/test_example_pictures.py`).
- The record of such a run says `google_system_text`. Older answers of Google's models to single images are not taken over as [stored answers](docs/TECHNICAL-REFERENCE.md#studies), because they belong to the older form.
- Three new entries in the registry, at the lowest level of thinking: `anthropic/claude-fable-5-2-low`, `openai/gpt-6.3-astra-low` and `google/gemini-4-carbon-low`. They are there to read single images beside the cheap and the local judges, and they are [not in the pickers](docs/model-check.md#what-changed-in-the-catalog).

**Good to know.** Older one-image readings by Google's models had the same words and keep their numbers. Name the form beside them.

**Left.** A first real call with each of the three new entries. Otherwise the same as in the entry on [recall and false positives](#top-left-is-best): a release with pictures before and after, and the owner's yes to it.

### 1 January 2027 · The baseline: one request for every model, and thinking off

<a id="thinking-off"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Documents only. No model was asked.

**Why.** Two readings can be compared only if the models were asked the same thing. The rules named the question, but not the request around it, and nothing said how much a model may think.

**What is new** in [rule 2 for every experiment](docs/COORDINATION.md#baseline-request), all of it decided by the owner:

- The whole request belongs to the baseline: one image, a digit at 280 x 280 pixels, and JSON back with the label, a confidence and one brief reason. Models that only pick from a list give no reason.
- Thinking is off. A model that can't switch it off runs at its lowest level.
- A reading with any other request is no baseline. The difference is repaired before the run.

**Good to know.** Readings from before the rule keep the level they had, and the level stands beside them. Inkling 2 Mini has a setting "none", but it still thinks with it, and [even more than on low](docs/runbook-tree-vs-graph.md). So it runs on low.

**Left.** The same as in the [entry before](#one-request-for-a-single-image).

### 1 January 2027 · Half price at Google too, and Haiku with thinking off

<a id="half-price-at-google"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Tested with a made-up server. No model was asked.

**Why.** A reading that can wait should cost half at every provider that offers it. And a [baseline](docs/COORDINATION.md#baseline-request) asks without thinking, but Haiku 5.5 had no entry for that.

**What is new:**

- `run_bulk_labeling.py --half-price` also takes a run of Google's models alone. They answer on Google's flex tier ([how it works](docs/TECHNICAL-REFERENCE.md#half-price-google)). The request is the same, with one more field for the tier. Only an answer that Google itself marks as flex is booked at half price.
- `anthropic/claude-haiku-5-5-none` in the registry: Haiku with thinking off, otherwise like the low entry. `openai/gpt-6-luna-none` was there already. Both get the same one-image request as the other models (`tests/test_example_pictures.py`).
- Added in the afternoon: RUSH finds the name of the tier in two places, the header `x-gemini-service-tier` and the field `serviceTier` beside the token counts. Google describes the header for its priority tier, and its library knows the field only from version 3.8 on. Ours is older and drops it, so `_tier_into_header` in `gemini_client.py` reads it first.

**Good to know.** RUSH asks a paid model once more when its reply was cut off at the limit, but not a model on our own cards. So a comparison of the two counts [only the first reply](docs/COORDINATION.md#baseline-request). OpenAI offers GPT-6.3 Astra at half price only in batches, not on a flex tier. That isn't built. A time from a flex run holds the waiting, so it says nothing about a model's speed.

**Left.** The first real run on the flex tier should be small. Check in its manifest that every answer came from `flex`, and then on Google's bill that it cost half. If Google names it in neither place, every answer is booked at the usual price and the run stops after about 20. Otherwise the same as in the [entry of 31 December](#one-request-for-a-single-image).

### 1 January 2027 · Every model out of the box, in the Run history

<a id="baseline-runs"></a>Claude thread, branch `claude/project-thread-wr0z11`, [pull request 93](https://github.com/attdobi/RUSH/pull/93). Tried on a local copy of the site. Not live before the owner's yes to a release.

**Why.** The owner wants every run on the site, with the simple baseline prompt stated clearly and the form of the answer as always: label, confidence score, a reason of at most 25 tokens.

**What is new:**

- **Run, Baseline runs** (`#baselineRuns`) at the top of the Run history, for both datasets ([guide](docs/web-app-guide.md#agreed-studies)). `web/baseline-runs.js` and its style sheet draw it from `web/baseline-runs.json`. Nothing that was on the page is gone.
- **Every run** lists the baseline too: one line for our own cards, and one with its bill for each time that paid models were asked. A program of its own sent these requests, so the site has no record of them. `GET /api/spending` adds their $17.43 from the file.
- **Overview, Baselines** (`#about-baselines`): two cards, one for each dataset, with the best of all 20 models and the best on our own cards ([guide](docs/web-app-guide.md#baseline-comparison)). `web/baseline-summary.js` draws them from the same file, so they follow when a model is added.
- **All models side by side** is the page of the Codex session, `web/zero-shot.html` with its script and style sheet. Findings and the two cards lead to it. Its files are taken over as they are, with one row each added for Claude Sonnet 5.6 and GPT-6.2 Sol. When a model is added, its row goes into `web/zero-shot.js`, and the number of models into that page and into the two links in `web/index.html`.
- **The count is the stricter one everywhere:** one more try, then wrong ([rule 2](docs/COORDINATION.md#baseline-request)). It gives other numbers than the first replies alone only for Qwen 4, for Inkling 2 Mini on photos and for Gemini Decision 2 on photos. Their entries name both.
- An address into the Run history stays where it points while the rest of the page loads. Before, `#run-history` landed one to two screens off.
- A link to one run opens it, also when the visitor is already on that page. The list clips its corners with `overflow:clip`. With `hidden` the browser treats the list as a part that scrolls by itself, and a link to its first run stopped behind the bar at the top.
- A model with thinking off reads "no thinking" in the spending tables, not "none".
- Models with the same count share their place. On the cards they read "tied for best", and in the chart their names stand in one row. The chart tries several orders for its names, because 20 models lie close together.
- The [results page](EXPERIMENTS.md#out-of-the-box) has the outcome in short.
- Found on the way: for a moment after someone had changed something on the site, the next visitor could still get the answer from before. The server now drops these answers before its reply goes out (`send_response` in `pipeline/web/server.py`).
- Three more small faults, found when the release was checked. The link to a study's code version led to "page not found" when a release had put its own mark behind the number of the commit (`version` in `web/studies.js`). And on phones "One method for every model" stood 14 pixels further in than the rest of the page. A cost of nothing could read "$-0.00" in the table of what growing and labeling cost, because of rounding.
- **A run that grew for pairs of labels speaks of pairs** ([guide](docs/web-app-guide.md#graph-of-pairs)). With the new order of the runs, Qwen 4’s run of 28 December is the first one that a visitor meets, and the site called its 43 pairs of digits “43 rules”, although it kept no rule in words. Graph, Traces, Run and Summary now say that the program itself added the pairs, without a model, and that no rule was kept. The line beside the graph says that the model is asked again only in doubt, next to the labeled digits that look most like the new one. [The pair’s own digits don’t go along](docs/GROWTH-ALGORITHM.md#nodes). The tree counts steps, because its first one is the program’s own and no question. The Judge part showed an error for such a graph, because no request holds all of it. Now it shows the files.

**Tests.** `tests/test_baseline_runs.py` compares the prompt on the page with the one that the code sends, and works out every rate and cost again from the counts. `tests/baseline-runs.test.cjs` checks what the page draws. `tests/baseline-summary.test.cjs` does so for the two cards, and compares every row of `web/zero-shot.js` with the file. `tests/pair-growth-words.test.cjs` reads what the pages say about a run that grew for pairs.

**Good to know.** The file is written from the saved answers, which stay private with the images, and it names no image. Both pictures on the page are in the public sample. The digit was part of the run, so each entry shows what its model really answered. The photo was not, and its answer is an example of the form. The [public research page](https://rush-research-lab.adobi.chatgpt.site/#runs/mnist) of the Codex session lists the same runs.

**Left.** A release with pictures before and after, and the owner's yes to it. After that, a baseline run that starts from the Run page, because the owner wants everything run through the site. Three things are missing there: a fixed list of images as a local plan, sending the image file as it is, and booking every request at its highest price before it goes out.

### 2 January 2027 · "Out of the box" in the menu, and why the photo results are no ranking of companies

<a id="out-of-the-box-menu"></a>Claude thread, branch `claude/project-thread-wr0z11`. Tried on a local copy of the site. No model was asked. Not live before the owner's yes to a release.

**Why.** The owner wants the comparison of all models to have a tab of its own. And the owner asked whether that comparison is fair to every company. On the AI photos it isn't.

**What is live:** public commit `ceb37cb` with all 20 models, since 2 January 2027, 14:12 UTC. [Pull request 93](https://github.com/attdobi/RUSH/pull/93) is merged.

**Two faults in the photo comparison,** both from choices of the Claude session on 23 December. [The whole story with its counts](EXPERIMENTS.md#no-ranking-of-companies).

1. GPT-6 Luna alone had decided which pictures count as photographs. AI pictures that don't look like photographs to an OpenAI model are missing, so the ones that are left may be the hardest for OpenAI's models.
2. Every model got the image before the question. That was set from Claude Haiku's answers alone. Anthropic recommends this order, Google the opposite.

**What was checked.** All 400 saved photo requests of GPT-6.3 Astra were rebuilt from the saved pictures and words, by the Claude session and by the Codex session. Each one has the fingerprint that was saved when it was sent. No reply was refused, cut off or unreadable. So its 81 of 200 is counted right. The saved requests, replies and pictures of all paid runs are private. The notes that both sessions share say where they are and how to count them again.

**What is new:**

- **Out of the box** is the fifth entry of the menu. It opens `web/zero-shot.html` for the dataset on show. That page has the same menu now, in the place of its link back to Results ([guide](docs/web-app-guide.md#baseline-comparison)). The menu stands in two files, `web/index.html` and `web/zero-shot.html`, so a new entry goes into both.
- **A caution beside the AI photos** in the four places where models stand side by side. Its words are `caution` in `web/baseline-runs.json`.
- **No winner on the AI photos.** The site's sentences there give the range of all 20 models. None of them names a best company or sets two companies' models against each other.
- **From the Codex session:** a tap in the chart of the Run history picks the nearest point, also on a phone, where the touch areas of two points overlap. A model with the same result stands beside it as a button. Every model on the comparison page leads to its own run.
- [Rule 2 for every experiment](docs/COORDINATION.md#baseline-request) names the order of image and question, and asks of [every choice whose models it can help](docs/COORDINATION.md#whom-it-helps).

**Tests.** `tests/baseline-summary.test.cjs` compares the two menus, and the caution in all its places with the file and with the results page. `tests/baseline-runs.test.cjs` reads it in the Run history.

**Good to know.** The verdicts of [graph against tree](docs/graph-vs-tree-rule.md) don't change, because each of them holds a model against itself.

**Left.** A release with pictures before and after, and the owner's yes to it. By the owner's word of 2 January the Codex session leads the experiments, so a fair comparison is its plan and the owner's decision. The Claude session starts no run. A baseline run that starts from the Run page is built and tested on a local branch and not pushed. If the order or the photos change, it has to follow.

# RUSH research coordination

**Updated 27 December 2026.** Use this page to divide current work. The [shared handoff](../HANDOFF.md#notes-log) records completed work, checks and decisions.

The goal is to get the most accurate decisions per dollar at a tested quality threshold. We measure recall, false alarms and coverage before comparing cost.

- **Learning** improves a judge with rules and labeled examples drawn from earlier mistakes.
- **Graduation & Escalation** tests which cases inexpensive judges can decide and when to ask a stronger judge.

## Current work

| Work | Owner | Status | Next action |
| --- | --- | --- | --- |
| **Knowledge graph test** | Codex session | Done on 26 December with GPT-6 Luna Decisions, $3.03 of $5. The graph did not pass | None. Its final images are used up. See [the result](#1-done-example-pictures-help-a-decisions-api-and-a-graph-chose-them-no-better) below. |
| **A graph that grows by itself** | Claude session | [The growth code](../HANDOFF.md#growth-with-other-models) is on `main` since 27 December. It takes decision models and Qwen 4, and it has called no model yet | [A smaller change](../HANDOFF.md#growth-code-on-main) comes as its own pull request. After the tree test a small first run on digits, if the study owner agrees. No paid run. See [the next steps](#knowledge-graph-the-next-steps) below. |
| **A tree with Qwen 4 on the two RTX 3090s** | Codex session | Under way since 27 December, approved by the study owner for 3 GPU hours, both cards counted | **Nobody else loads or calls a model on these cards** until it has ended. See [setup and speeds](../HANDOFF.md#qwen-4-on-two-3090s). |
| Qwen 4 on the two RTX 3090s | Claude session "Set up local judges on 3090s" | The first tests, with example pictures, have ended. Their results are checked from the stored answers and are with the study owner | Check the tree test from the stored answers. Put the results in the handoff once the owner agrees. No model calls. |
| Escalation on photos | Claude session | Photo comparison done from stored answers, corrected on 25 December | No paid test is planned. See [AI photos](#ai-photos-what-the-stored-answers-show) below. |
| Escalation on photos | Codex session | Decisions comparison checked | After the Haiku comparison, independently check the image sets, shared errors, baselines and cost estimates. |
| Escalation on photos | Study owner | Pending review | Choose one candidate and approve its quality limits and spending cap before any new paid test. Review any publication separately. |

## Knowledge graph: the next steps

The study owner put the knowledge graph first on 26 December. The decision tree is its comparison. **Step 1 is done.** Every paid run needs the owner's word.

### 1. Done: example pictures help a Decisions API, and a graph chose them no better

GPT-6 Luna read the same images with the question alone, with four versions of a graph, with random labeled examples and with RUSH's simple choice of December. The simple choice needs no graph: for each digit it takes the training digit that Luna had got wrong while it was surest. [All numbers and how they were checked](../HANDOFF.md#example-pictures-against-a-simpler-choice).

| With the question | Mistakes on 4,975 fresh digits |
| --- | ---: |
| Nothing | 410 |
| 12 random labeled digits | 298 |
| 12 labeled digits chosen by the graph | 265 |
| **10 labeled digits of the simple choice** | **250** |

- **The pictures are what helps.** The gap between the graph and the simple choice is small enough to be chance.
- **Written lines did not help.** The graph with 12 pictures made 57 mistakes on 1,300 practice digits, with a rule 58, and with an exception to that rule 92.
- **On photos no version could pass.** Each raised false alarms on newer photos by 13 points or more, and the limit is 0.5.
- **The bar for every later graph:** fewer mistakes than the simple choice with as many pictures, and fewer than several random sets of that size, on images that nobody has read. Digits come first.

This graph was written in four fixed steps, and no check could refuse any of them. So a graph that grows is the next test.

### 2. Next: a graph that really grows, on the two RTX 3090s

- **Qwen 4 35B goes first.** It is a chat model that reads images, and the study owner has set it up. With low reasoning, the owner's choice, it reads a digit in 2 seconds and a digit with 12 example pictures in 3 ([setup and speeds](../HANDOFF.md#qwen-4-on-two-3090s)). Its first run asked whether example pictures help it at all. It ended on 26 December, and the result is with the study owner. On 27 December the owner chose [a tree](#4-the-tree-as-the-comparison) as the next test on these cards.
- **Short runs come first.** The owner allows 2 to 3 GPU hours of learning before anybody commits to a run of 12 hours or more.
- **Open decision models come second:** Jev-Style 2B, then Valen 1.5 9B, with the same images and the same comparison. They need access to that computer and about 23 GB of downloads, which the owner has not approved yet.
- **Then one of these models grows its own graph** with [`--clusters 8`](TECHNICAL-REFERENCE.md#clusters), which keeps up to eight rules in one step, each for another kind of mistake. The setting is built, and no run has used it. On our own cards the answers cost electricity and time. In the last digit round a step took 75,000 to 87,000 of them, which is two to three days with Qwen 4, and `--clusters 8` needs about 1.8 times as many. So this has to start with far fewer images.
- **Digits first.** Haiku's mistakes on them fell into [14 or 15 clusters, those on the older photos into 3 to 5](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026).
- **The code for it is on `main` since 27 December, and no real model has used it.** [Decision models](TECHNICAL-REFERENCE.md#decision-judges) can learn, on our cards or at OpenAI and Google, and so can [Qwen 4](TECHNICAL-REFERENCE.md#own-card). The number of example pictures can be held constant, and the final reading sets the simple choice and several random sets of that size beside the graph. [What is new, how it was tested and what is left](../HANDOFF.md#growth-with-other-models). Before Qwen 4 grows a graph with it, [a smaller change](../HANDOFF.md#growth-code-on-main) has to follow.
- **What a small run takes.** With 300 training, 200 validation and 400 fresh digits, a whole study asked a stand-in server for 7,966 answers. Qwen 4 would need about six hours, or twelve GPU hours. Fewer random sets in the final reading save the most.
- 45,000 QMNIST digits are unread, enough for several final readings. 5,000 of them are set aside for one with the models on the 3090s.

### 3. Later: each image gets only its part of the graph

Until now the whole graph goes along with every image. So [every new rule makes all answers dearer and can spoil answers that were right](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026), which limits how large a graph can get. The links could change that. The first answer, for example a 6, selects the confusions linked to it, and only their examples go along when the question is asked again.

The nearest result: Haiku got [9,822 instead of 9,708 of 10,000 training digits right](../EXPERIMENTS.md#examples-chosen-for-each-digit) when its graph came with the six labeled digits most like the one to read. The test needs two controls: as many random examples, and the plain question asked twice.

### 4. The tree as the comparison

The same rules, once as a graph with all questions in one request, and once as a fixed path ([H8, test E6](DESIGN-priors-and-fundamental-rules.md#experiments)). A few dollars. This comparison can wait, because on digits [a tree helped neither Decisions API](../EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree).

**A small test of a tree with Qwen 4 comes first.** The study owner chose it on 27 December. The Codex session runs it on the two RTX 3090s, so it costs no money, and compares the tree with the question alone and with Qwen 4's first graph.

### The next photo set

In the older photos the shape gives the label away: every AI picture is square, and in the last test only 104 of the 2,500 real photos were. We don't crop, so the next set has to be free of this from the start. **A plan, nothing of it has begun.**

| For | Photos | Shape | Before they are used |
| --- | --- | --- | --- |
| Practice | 3,536 pairs of newer photos that judges have read | Safe, all are 512 x 512 | Ready |
| A small final test | 1,515 pairs of the same collection | Safe, the same | Reserved, they need the owner's word |
| A final test that can prove the limit on false alarms | Several thousand new pairs, made on the 3090s | Safe by how they are made | The four steps below. They cost electricity only |

1. Take real photographs that are older than image generators, each in its own shape. No paintings, drawings or renderings.
2. A model describes each photo, and an open generator makes a picture from the description in exactly the same shape. Use two or three generators, so that no graph learns the habits of one.
3. The new picture is first saved with the JPEG quality of the real one, so that both have been compressed alike. Then [`build_photo_pairs.py`](../scripts/build_photo_pairs.py) scales and saves both in the same way and keeps a pair in one set. [Size and compression are known traps](https://arxiv.org/abs/2403.17608) in such collections.
4. Before any judge reads them, guess the labels from width, height and file type alone. That guess must be right about half of the time.

**How many.** The limit on false alarms is 0.5 points. If a graph changes the answer on 2% of the real photos, chance alone moves the rate by that much with 3,000 of them (95% range). If it changes 5%, that takes 7,700.

## Escalation on photos

The [Decisions comparison](../HANDOFF.md#decisions-models-on-400-photos) is the baseline. The next question is whether a different pair catches more mistakes at a lower cost while meeting the same quality limits.

## AI photos: what the stored answers show

No model was called for this. [All tables and ranges](../HANDOFF.md#haiku-pairings-on-ai-photos).

**Correction of 25 December.** Haiku, then Sonnet, then Opus was first reported as 64% cheaper than Opus on newer photos. It is, but it raises 2.9 points more false alarms than Opus. The limit stays at 0.5 points. Designs that keep it cost about $3.00 per 1,000 photos instead of $4.04, so the saving there is **about 25%**. The result for older photos stands: Haiku with Luna Decisions is the cheapest pair.

| Photos | Best without Anthropic models | Haiku alone |
| --- | --- | --- |
| Older | 95.4% right, $0.29 per 1,000 | 98% right, $0.20 per 1,000 |
| Newer | 83% right, $1.06 per 1,000 | 87% right, $0.14 per 1,000 |

- **Escalation between cheap judges works on digits, but not on photos yet.**
- **Target for a local model:** beat Haiku alone on photos, and be wrong on at most about 1% of the half it is surest about.
- **The $25 test with Sonnet and Opus was not run.** The owner wants no more paid tests with Anthropic models, unless they matter for the original work or are very cheap.
- **Still open:** no newer photos were read by both Haiku and a Decisions model.

## Haiku pairings

Use the [handoff notes log](../HANDOFF.md#notes-log) for verified results. Compare only matched photos. Report the model versions, prompt and request format, shared image count, agreement by answer, shared misses and false alarms, unanswered cases, referral volume and estimated cost. The earlier three-judge comparison used different photos and Gemini Flash-Lite. Keep it separate from Gemini Decision 2.

## Next comparison

1. Use previously scored development photos to compare Haiku with each Decisions model. Include two readings by Haiku as a control where available. Report older and newer photo sets separately.
2. Compare each judge alone, Opus on disagreements or missing answers, Opus on the same number of randomly chosen cases and Opus alone. Keep the same first judge on unreviewed cases. Replay the options from the same saved answers.
3. Compare cost per 1,000 correct decisions at fixed recall and false alarm limits. Include both initial judges, escalations and unanswered cases. Keep challenge cases separate from protected evaluation.
4. Before a paid confirmation, check the source pairs and image hashes for prior use. Freeze the candidate, prompts, cutoffs, pass rules, sample and budget. Report paired 95% intervals by dataset. Keep the Sonnet and Opus replay as a separate reference.

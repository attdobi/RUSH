# RUSH research coordination

**Updated 27 December 2026.** Use this page to divide current work. The [shared handoff](../HANDOFF.md#notes-log) records completed work, checks and decisions.

The goal is to get the most accurate decisions per dollar at a tested quality threshold. We measure recall, false alarms and coverage before comparing cost.

- **Learning** improves a judge with rules and labeled examples drawn from earlier mistakes.
- **Graduation & Escalation** tests which cases inexpensive judges can decide and when to ask a stronger judge.

## Current work

| Work | Owner | Status | Next action |
| --- | --- | --- | --- |
| **Knowledge graph test** | Codex session | Done on 26 December with GPT-6 Luna Decisions, $3.03 of $5. The graph did not pass | None. Its final images are used up. See [the result](#1-done-example-pictures-help-a-decisions-api-and-a-graph-chose-them-no-better) below. |
| **Qwen 4 on the path of December:** the question alone, its own graph, its own tree | Claude session | Planned, as the study owner asked on 27 December. The Codex session has reviewed the plan and supports it. The study owner agreed to the first part at 20:34 UTC that day, and it starts as soon as the code is merged | The first part, 2,500 digits in at most 3 GPU hours. **Nobody else loads or calls a model on the two cards** until it has ended. See [the plan](#qwen-4-on-decembers-path) below. |
| **A tree with Qwen 4 on the two RTX 3090s** | Codex session | Ended on 27 December. The result is with the study owner, and its 150 final digits are used up. [Setup and speeds](../HANDOFF.md#qwen-4-on-two-3090s) | None. |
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

### 2. Next: Qwen 4 on December's path

<a id="qwen-4-on-decembers-path"></a>**The study owner asked for this on 27 December: the standard experiment of [December](../EXPERIMENTS.md#the-answer--22-and-23-december-2026), with one change, the model.** The simple question alone is the baseline. From its own mistakes Qwen 4 then grows a graph and a tree, both with the same steps and the same checks. When both are finished, it reads the final digits with each of them, and the comparison is with its own simple question on the same digits. **The owner agreed to the first part on 27 December. The run itself needs the owner's word again.** All of it goes through the website, which the owner has made the official place for these tests. So each run shows there from its start. The tests on these cards so far are pilots: their example pictures and their tree came out of fixed steps, not out of this growth.

| | December, round four of the digits | Qwen 4 |
| --- | --- | --- |
| Who learns | Haiku 5.5 | Qwen 4 35B in 4 bits, on two RTX 3090s |
| Starting question, size of the image, digits per request | "Review the image and return the digit in the image (0–9)." 280 x 280, one digit | The same |
| Who writes the rules and questions | GPT-6.3 Astra, high effort | The same |
| What is kept | What corrects more training digits than it spoils, and then more validation digits. Either recall or false alarms may slip by up to 0.03 | The same |
| Thinking | Set to low, but no thinking on record. 67 tokens per digit, the answer included | Without thinking, which is closest to that. Low thinking takes about 200 tokens, and the first part measures it too |
| An answer that gets too long | Asked once more | [Wrong, with one try](TECHNICAL-REFERENCE.md#cut-off) |
| Form of the answer | Anthropic held Haiku to it | LM Studio leaves it to the model. [A clear answer counts](TECHNICAL-REFERENCE.md#own-card-form), also when its form is off. If none can be read, [one retry](TECHNICAL-REFERENCE.md#own-card-tries), then it is wrong. The first part still asked up to four times, in rare cases six |
| Digits for training, validation and the final reading | 20,000, 10,000 and 5,000 | As many as the first part shows to be needed |
| Final digits | Fresh | 1,500 or 4,000 of the same 5,000, [fixed already](#qwen-4-final-digits). Qwen 4 has read none of them, but others have. So this repeats a comparison on a known set, and it is no fresh test |
| Other models | GPT-6 Luna read the final digits with Haiku's graph and tree, both Decisions APIs with the tree | None. Their stored answers and Haiku's stand beside Qwen 4's |

**Speed decides the size.** December's round took about 974,000 answers from Haiku. In LM Studio Qwen 4 writes about 95 tokens per second in all, and four requests at once don't write more than one. So the same size would take about 11 days without thinking and about a month with low thinking.

**First part, at most 3 GPU hours, no paid call.** It is the study [`mnist-qwen4-first`](TECHNICAL-REFERENCE.md#studies). Its 2,500 digits come from December's training and validation digits, 1,250 from each, with every digit equally often. Haiku has read them all with the same question. Qwen 4 has read none of them: the digits of its pilot tests are left out, and so are the example pictures in Haiku's graph.

The owner asked for as many digits as fit. Reading a digit again makes no new digit of it, so most are read once, and 500 of them three times.

| What Qwen 4 reads | Digits | Time, about |
| --- | ---: | ---: |
| By hand, before the study starts. Does it keep to the limit? Does it stop thinking when told to? Does it answer the yes/no questions of the tree that Haiku grew? | 250 | 7 minutes |
| The question alone, without thinking | 2,500 | 33 minutes |
| The same, twice more | 500 of them | 13 minutes |
| The question alone, with low thinking | The same 500 | 17 minutes |
| Without thinking, with the graph that Haiku grew and its 27 example pictures | The same 500 | 10 minutes |

If the check by hand shows that this would take more than 3 GPU hours, the study takes 1,500 of the 2,500 digits, drawn beforehand. Only the speed decides this.

**What it decides, fixed on 27 December, before any of this has run:**

1. **One limit for both ways to ask.** 2,048 tokens and one try. An answer that was cut off is wrong.
2. **With or without thinking.** Without, if that gets at least 90% of the digits right. Otherwise with low thinking. Each way is compared with its own simple question only.
3. **How many digits.** What counts are mistakes that last, made in at least two of three readings. All digits together show how many mistakes there are, and the 500 that are read three times show which share of them lasts. The validation digits need about 50 of them for a first step. With about 250, all three rules of December's graph would still have passed, and four of the twelve questions of its tree. So 250 is the aim, as far as December's 10,000 validation digits go. Training takes twice as many digits, because one half is for writing and the other for checking. Low thinking is read only once here. If it is chosen, the run counts after its own three readings and stops there if fewer than 50 validation mistakes last.
4. **Kinds of mistakes.** The least that can pass on the validation digits is five repaired and none spoiled. So we count how often each kind of mistake comes up there, for example a 9 read as a 4. A question speaks to one kind, so a tree needs a few kinds that come up more often than that.
5. **Final digits.** 1,500 if the question alone leaves 5% mistakes or more, and all 4,000 if it leaves fewer. A graph or a tree that kept nothing does not read them.
6. **Time.** If all this takes more than about 12 hours, a faster server comes first.
7. **Nobody adds or drops digits because of the answers.** The study ends early only if it would pass 3 GPU hours.

The 500 digits also show whether the run needs three readings of each digit, as December had. If the answers hardly move, one reading leaves room for three times as many digits. That would be a change to December's steps, so it is for the owner to decide.

One night in LM Studio is enough for about 2,000 digits, training and validation together. So it can show a first step at best.

<a id="qwen-4-final-digits"></a>**The final digits are fixed already,** so that nobody can choose them by their answers. They are December's 5,000 without the 1,000 that served as practice digits on 26 December. That leaves 400 of each digit. The smaller set has 150 of each, drawn from these. The record of the final reading names its digits by their SHA-256 (`gate_ids_sha256`), and it has to be one of the two:

- 1,500 digits: `59ae3d19978261057f4832377c42c215945b0db3bc5126722f169b1e44494d8a`
- 4,000 digits: `e74a1a496294a07225fc7a8e28eb8c6c3b164ee43af93add3011b8916a02140b`

For these digits December's stored answers are complete, except for three of Gemini Decision 2. On the 4,000 Haiku got 93.5% right with the question alone, 97.4% with its graph and 96.1% with its tree, about as on all 5,000. The prompts differ in small ways, and so do the limits for an answer. So a difference between two models on these digits is not down to the model alone.

**A faster server.** [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) reads many requests side by side, and one report has [763 tokens per second on two RTX 3090s](https://www.contextstudios.ai/local-ai/lulakien--qwen4-35b-w4a16-vllm-mtp-2x-rtx-3090.md), eight times as many as here. At that speed December's full size takes about a day without thinking. We have not tried it. It has to be set up on that computer by hand.

**Cost.** Electricity at 14 cents per kWh and 250 watts for both cards, the owner's estimate until an average is measured: about 2 cents per 1,000 digits with the question alone and 3 with twelve example pictures, with low thinking. Haiku took 11 cents with the question, 10 with its graph and 26 with its tree. So a night costs about 45 cents. The model that writes the rules is paid: $11 in December, and between $5 and $11 here, depending on the number of rounds. The price of the computer is not included.

**After that, another model takes the same path.** Open decision models come next: Jev-Style 2B, then Valen 1.5 9B. They need access to that computer and about 23 GB of downloads, which the owner has not approved yet. Such a model can grow a graph with this code, but it [cannot read a tree yet](TECHNICAL-REFERENCE.md#decision-judges).

**The code** is ready since 27 December, and no real model has grown anything with it. It grows a graph with [decision models](TECHNICAL-REFERENCE.md#decision-judges), and with [Qwen 4](TECHNICAL-REFERENCE.md#own-card) both a graph and [a tree](TECHNICAL-REFERENCE.md#own-card-tree). The number of example pictures can be held constant, and the final reading sets the simple choice and several random sets of that size beside the graph. [What is new in the graph](../HANDOFF.md#growth-with-other-models), [in the limits](../HANDOFF.md#own-card-limits) and [in the tree](../HANDOFF.md#own-card-tree).

**Not part of this run:**

- [`--clusters 8`](TECHNICAL-REFERENCE.md#clusters), which keeps up to eight rules in one step, each for another kind of mistake. It is built, and no run has used it. It needs about 1.8 times as many answers. Haiku's mistakes on digits fell into [14 or 15 clusters, those on the older photos into 3 to 5](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026).
- 45,000 QMNIST digits that nobody has read, enough for several fresh final readings. 5,000 of them are set aside for one with the models on the 3090s, on the owner's own word.

### 3. Proposed: every branch grows at once

<a id="branch-growth"></a>**Both sessions propose this one method for the bigger run, for the graph and the tree alike, first with Qwen 4 and then with Jev.** It is a new method. So December's graph and tree stay history beside it, and models are compared only with this method on the same digits. **Nothing of it has run. It needs the study owner's word, first for a small test and then for the run itself.**

**What held the graph back until now**

- **Reading.** The whole graph goes along with every image. So each new rule has to be read with all digits again, and it [can spoil answers that were right](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026). December's graph got 4 checks in 132 minutes. The tree got 109 in 105 minutes, because a question concerns one branch only. On our own cards it is worse: with 27 example pictures a digit takes more than four times as long as without any.
- **One change at a time.** Good drafts waited for a check that never came, and most of them would have repaired the same few mistakes.
- **The pictures helped, but not the way they were chosen.** As many labeled digits drawn by chance brought about half of the gain.
- **The best result was never followed up.** Haiku got [9,822 instead of 9,708 of 10,000 training digits right](../EXPERIMENTS.md#examples-chosen-for-each-digit) when its graph came with the six labeled digits most like the one to read.

**How it grows**

1. **The first answer picks the branch.** Every digit gets the simple question once. If the answer is a 9, the digit is in branch 9. The graph and the tree start from the same stored answers.
2. **Each branch gets a part of its own.** For the graph that is up to seven labeled pictures and a few short lines on how to tell a 9 from what is mistaken for one. For the tree it is one yes/no question. Seven, because LM Studio takes eight pictures in a request to a decision model such as Jev.
3. **All ten branches grow at once.** No digit is in two branches, so one pass over the digits tests ten new parts. That is a level. GPT-6.3 Astra writes the lines and the questions from the mistakes in one half of the training digits. The other half picks the best of three drafts for each branch.
4. **The validation digits decide on the whole level,** once: it has to repair more than it spoils by more than chance (one-sided, 0.05), and recall or false alarms may get worse by at most 0.03. No branch is dropped because of its validation digits. What each branch repaired and spoiled is shown.
5. **The next level starts from the new answers,** as in boosted trees. Growth ends when a level does not pass, or when no branch has enough mistakes left.

**So the graph can become large.** It has four kinds of nodes (digits, kinds of mistakes, lines, labeled pictures) and four kinds of links (is mistaken for, speaks to, shows, looks like). A request carries only what belongs to its first answer, so it stays short however many nodes there are.

**What it is compared with,** on the same digits and from the same first answers: the simple question, a second look with nothing new, as many labeled pictures drawn by chance (several draws), and the labeled digits that look most alike. The last one is no rule and works for digits only. If it wins, the graph has learned examples and not a rule.

**What stays the same for every model:** the question, the size of the image, one digit per request, the digits and their halves, who writes and how many drafts, the limits, the end, the number of pictures. Only the model and its own mistakes differ.

**First a small test,** the study [`mnist-qwen4-look-again`](TECHNICAL-REFERENCE.md#look-again): does a second look behind seven pictures repair more than it spoils, and which pictures does it take? It uses training digits only, most of them hard for Haiku, calls nobody that costs money and takes about 82 minutes on the two cards. It is built and has not run.

### 4. The tree as the comparison

[Step 2](#qwen-4-on-decembers-path) grows a tree beside the graph, from the same starting answers. On 27 December the Codex session has tested a small tree with Qwen 4, against the question alone and Qwen 4's first graph. The study owner had chosen that test and has its result.

**Later:** the same rules, once as a graph with all questions in one request, and once as a fixed path ([H8, test E6](DESIGN-priors-and-fundamental-rules.md#experiments)). A few dollars. This can wait, because on digits [a tree helped neither Decisions API](../EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree).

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

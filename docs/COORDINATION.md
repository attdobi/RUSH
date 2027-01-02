# RUSH research coordination

**Updated 2 January 2027.** Use this page to divide current work. The [shared handoff](../HANDOFF.md#notes-log) records completed work, checks and decisions.

The goal is to get the most accurate decisions per dollar at a tested quality threshold. We measure recall, false alarms and coverage before comparing cost.

- **Learning** improves a judge with rules and labeled examples drawn from earlier mistakes.
- **Graduation & Escalation** tests which cases inexpensive judges can decide and when to ask a stronger judge.

## Rules for every experiment

<a id="experiment-rules"></a>The study owner's rules since 28 December 2026 (UTC). Read them before you design, change, start or report an experiment, with any model and for any use case.

1. **One question:** does a model improve by growing a knowledge graph and a decision tree from its own mistakes? Every step has to serve it.
2. **The baseline and the cold start are the simple, generic question of the use case, the same for every model:** "What number is in the image, 0 to 9?" or "Is this image AI-generated?" For digits RUSH asks as in December: "Review the image and return the digit in the image (0–9)." No hints, and no rules or descriptions written by hand.
    - <a id="baseline-request"></a>**The request around the question is the same too** (31 December): one image, a digit at 280 x 280 pixels, and JSON back with the label, a confidence from 0 to 1 and one brief reason of at most 25 tokens. A model that only picks from a list gives no reason. The site shows the whole request word for word, with [every model's run](web-app-guide.md#agreed-studies), at **Run**, **Baseline runs**. The words are in [`kg_label.py`](../pipeline/providers/kg_label.py) and [`decisions.py`](../pipeline/providers/decisions.py), and [the technical reference](TECHNICAL-REFERENCE.md#4-judges) explains them.
    - **The image stands before the question** in every baseline so far, photos and digits alike. Anthropic recommends that, Google the opposite for a single image, and only Claude Haiku 5.5 has been tried both ways ([what it can do](../EXPERIMENTS.md#no-ranking-of-companies)). Another order makes another baseline, so the owner decides about it.
    - <a id="whom-it-helps"></a>**Ask of every choice whose models it can help** (2 January 2027, after the owner asked for fair results): the images and who picked them, their size, the words, the order, the form of the answer, thinking. No model that is compared picks the test images, and no other model of its company does. A setting that comes from the answers of one model is named wherever companies stand side by side.
    - **Thinking is off** (1 January 2027). A model that can't switch it off runs at its lowest level. The level stands beside every reading, and two levels are never shown as one. Readings from before this rule keep the level they had.
    - **One more try, then wrong** (1 January 2027). A reply counts when it is complete, can be read and keeps its reason to 25 tokens. If it doesn't, the same request goes out once more, whatever the model and whoever hosts it. What is still missing then counts as wrong, a refused image too. The site counts its baseline runs this way, and so does the page with [every model side by side](web-app-guide.md#baseline-comparison). Where the first replies alone give another number, it stands beside. So does the count without the refused images. RUSH's own programs don't keep to this yet: they cut a longer reason and take its label, and after a [cut-off](TECHNICAL-REFERENCE.md#cut-off) they ask a paid model again, but not one on our own cards. So a baseline that they read is compared by its first replies.
    - **A reading with any other request is no baseline.** Compare the text of the request before the run and repair it then. It is not enough to write the difference down.
3. **Why:** the model already has strong priors, its base knowledge. A graph and a tree do not teach it the basics. They add only what it still gets wrong, and its mistakes show where that is ([the core idea](DESIGN-priors-and-fundamental-rules.md)).
4. **One method for every model.** The start, the examples, the writer, the checks, the limits and the final images are fixed before any result is known. After that only the model changes, or only the writer, never both. Nothing is tuned for a single model.
5. **The same comparison every time, on the same images:** the simple question, the grown graph, the grown tree. One image per request, and no labeled example images beside it. The growths with Qwen 4, until 28 December, had similar labeled digits beside each digit in doubt. There the graph and the tree get credit only for what they repair beyond these.
6. **No side test without asking the owner first,** not even a free one. A weak stand-in never decides whether the real experiment runs.
7. **Say what differs from earlier runs before a run starts,** not after.
8. **Labels come from models on our own cards.** The owner wants no more API spend for now, so nobody starts or proposes paid labels, by any model. Any other paid request, also those of the model that writes, needs the owner's own word first.
9. <a id="agreed-loop"></a>**The agreed way to grow is the loop with small batches,** the same for the graph and the tree: the [standard run](../README.md#the-standard-method-every-run-starts-cold), with its details in the [growth protocol](standard-growth.md). The judges label a small batch of new images with the policy that was kept last. The writer gets mistakes and right answers of that batch and the whole current policy, and writes one or two rules. A change stays only if it holds on validation images that the writer never sees. The next batch is labeled with what was kept. At the end the simple question, the graph and the tree are compared once, on images that nobody has used.
10. **Every departure from the loop is written down with its reason, and needs the owner's yes before the run,** also when it costs nothing. So each plan opens with "What differs from the agreed design". A number that somebody picked is marked as a choice, with the reason for it.
11. <a id="policy-document"></a>**The knowledge graph is a policy document that serves as the prompt, for an AI or for a person.** It holds the rules and relationships needed for high decision quality.
    - **With the graph there is one request and one decision.** The judge gets the image, the simple question and the whole graph. Nothing is asked first: the prompt doesn't tell the judge to answer and then to check itself with the graph. No program counts the findings or adds them up.
    - **A tree is walked.** Each simple yes/no question is a request of its own, with few input tokens, until the end of the path gives the label.
    - **A router** that first picks the part of the graph that fits an image would save input tokens. It is a later step, and no plan uses it now.
12. **"Majority vote" means that several judges read the same image,** and nothing else.
13. **Like is compared with like.** The simple question, the graph and the tree are read by the same judge, on the same images, with the same settings. None of them alone gets an extra, such as a second look, a router or a vote.
14. <a id="every-model-every-set"></a>**A controlled test runs every model on every golden set.** Within a set only the model changes: the same images, the same batches in the same order, the same writer, limits and number of rounds. Each model is compared with its own simple question, and what two models gain is compared after the same batch. One model for each set would change the model and the images together, so nobody could say where a difference comes from.

Rules 1 to 8 come from [this mistake](DESIGN-priors-and-fundamental-rules.md#hand-written-hints), rules 9 to 13 from [this one](../HANDOFF.md#agreed-loop), and rule 14 from [this one](../HANDOFF.md#every-model-every-set).

## Current work

| Work | Owner | Status | Next action |
| --- | --- | --- | --- |
| **A fair comparison of all models on AI photos** | Codex session, **the study owner decides** | Open since 2 January 2027. The counts of 1 January are [no ranking of companies](../EXPERIMENTS.md#no-ranking-of-companies) | It takes photos that no compared model has picked, and no other model of its company, each read in both orders. No run without the owner's word. The Claude session starts none. |
| **Knowledge graph test** | Codex session | Done on 26 December with GPT-6 Luna Decisions, $3.03 of $5. The graph did not pass | None. Its final images are used up. See [the result](#1-done-example-pictures-help-a-decisions-api-and-a-graph-chose-them-no-better) below. |
| **A graph and a tree from a model's own mistakes, one method for every model.** Qwen 4 goes first, then Jev | **Codex session,** since 28 December, 06:12 UTC. The Claude session checks counts and answers questions | [The method is frozen](#frozen-method), and [a page of its own](GROWTH-ALGORITHM.md) says step by step how it works. Qwen 4 gets [95.9% of 26,278 digits right](../EXPERIMENTS.md#qwen-4-decembers-digits) with the simple question, and 98.6% with a second look beside six similar labeled digits. [The growth](#two-parts) and its final reading ended on 28 December: `mnist-qwen4-growth`, GPT-6.3 Astra as the writer, $1.09 of $10. Both sessions have counted the answers | The study owner reviews the result. After that it goes into [EXPERIMENTS.md](../EXPERIMENTS.md). |
| **The next way to grow a graph and a tree** | Codex session runs, the Claude session checks the plan and counts again, **the study owner decides** | **Settled in its outline on 29 December: back to the loop with small batches** ([rules 9 to 13](#agreed-loop)). The growths since the afternoon of 22 December had left it, and none of them said so beforehand: [what was different in December](../EXPERIMENTS.md#the-standard-run-and-these-runs), [in the first run with Qwen 4](GROWTH-ALGORITHM.md#new-method), [and after it](../HANDOFF.md#agreed-loop) | The growth that writes everything in one go after the labeling is finished, and its result is with the owner. It is a design of its own, never mixed with a result of the loop. **The loop runs since 29 December,** in a program of the Codex session, for digits and for photos apart: two judges on our own cards, each alone and without a majority vote, and [both of them on both sets](#every-model-every-set). The Claude session counts each run again when it closes. RUSH's own programs can run the loop too: the graph can grow [themes and links](TECHNICAL-REFERENCE.md#themes), and both programs are [rehearsed with small batches](../HANDOFF.md#themes-and-links), without a model. |
| **A tree with Qwen 4 on the two RTX 3090s** | Codex session | Ended on 27 December. The result is with the study owner, and its 150 final digits are used up. [Setup and speeds](../HANDOFF.md#qwen-4-on-two-3090s) | None. |
| Qwen 4 on the two RTX 3090s | Claude session "Set up local judges on 3090s" | The first tests, with example pictures, have ended. Their results are checked from the stored answers and are with the study owner | Check the tree test from the stored answers. Put the results in the handoff once the owner agrees. No model calls. |
| Escalation on photos | Claude session | Photo comparison done from stored answers, corrected on 25 December | No paid test is planned. See [AI photos](#ai-photos-what-the-stored-answers-show) below. |
| Escalation on photos | Codex session | Decisions comparison checked | After the Haiku comparison, independently check the image sets, shared errors, baselines and cost estimates. |
| Escalation on photos | Study owner | Pending review | Waits, because there are [no paid labels for now](#experiment-rules). Later: choose one candidate and approve its quality limits and spending cap before any new paid test. Review any publication separately. |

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

### 2. Qwen 4 on December's path: the first part is done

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

<a id="qwen-4-first-part-result"></a>**What came out, 27 December.** [All numbers](../EXPERIMENTS.md#qwen-4-first-part). The rules below, fixed before the start, decide:

- **Without thinking.** It gets 96.0% right that way, and 90% was asked. Low thinking lost 44 of 500 answers to the limit and takes almost five times as long.
- **The final set is the 4,000 digits,** because the question alone leaves 4.0% mistakes, and the line was 5%.
- **One reading is enough to learn from.** 94% of the mistakes of one reading came back in at least two of three.
- **All of December's validation digits are needed.** 3.8% of the digits are wrong in a way that lasts. 250 such mistakes take about 6,600 validation digits, and 8,210 are still unread by Qwen 4.

**Speed decides the size.** December's round took about 974,000 answers from Haiku. Qwen 4 took 0.54 seconds per digit in the first part. So the same number would take six days even if each answer were as quick as one to the question alone, and four weeks with low thinking.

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

<a id="own-card-speed"></a>December's own method takes every rule and every picture along with every digit. For the bigger run that would take about 73 hours or more at this speed. So it needs [another method](#branch-growth).

<a id="qwen-4-final-digits"></a>**The final digits are fixed already,** so that nobody can choose them by their answers. They are December's 5,000 without the 1,000 that served as practice digits on 26 December. That leaves 400 of each digit. The smaller set has 150 of each, drawn from these. The record of the final reading names its digits by their SHA-256 (`gate_ids_sha256`), and it has to be one of the two:

- 1,500 digits: `59ae3d19978261057f4832377c42c215945b0db3bc5126722f169b1e44494d8a`
- 4,000 digits: `e74a1a496294a07225fc7a8e28eb8c6c3b164ee43af93add3011b8916a02140b`

For these digits December's stored answers are complete, except for three of Gemini Decision 2. On the 4,000 Haiku got 93.5% right with the question alone, 97.4% with its graph and 96.1% with its tree, about as on all 5,000. The prompts differ in small ways, and so do the limits for an answer. So a difference between two models on these digits is not down to the model alone.

**A faster server.** [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) reads many requests side by side, and one report has [763 tokens per second on two RTX 3090s](https://www.contextstudios.ai/local-ai/lulakien--qwen4-35b-w4a16-vllm-mtp-2x-rtx-3090.md), about four times as many as Qwen 4 writes here for RUSH (180 to 200). That counts only the writing. Reading the pictures takes most of the time, and the report says nothing about it. We have not tried it. It has to be set up on that computer by hand.

**Cost.** Electricity at 14 cents per kWh and 250 watts for both cards, the owner's estimate until an average is measured: about 2 cents per 1,000 digits with the question alone and 3 with twelve example pictures, with low thinking. Haiku took 11 cents with the question, 10 with its graph and 26 with its tree. So a night costs about 45 cents. The model that writes the rules is paid: $11 in December, and between $5 and $11 here, depending on the number of rounds. The price of the computer is not included.

**After that, another model takes the same path,** an open decision model. [Three steps, agreed with the Codex session](#jev-steps). None is on that computer yet. The code can grow a graph and a tree [with such a model](TECHNICAL-REFERENCE.md#decision-judges).

**The code** is ready since 27 December, and no real model has grown anything with it. It grows a graph with [decision models](TECHNICAL-REFERENCE.md#decision-judges), and with [Qwen 4](TECHNICAL-REFERENCE.md#own-card) both a graph and [a tree](TECHNICAL-REFERENCE.md#own-card-tree). The number of example pictures can be held constant, and the final reading sets the simple choice and several random sets of that size beside the graph. [What is new in the graph](../HANDOFF.md#growth-with-other-models), [in the limits](../HANDOFF.md#own-card-limits) and [in the tree](../HANDOFF.md#own-card-tree).

**Not part of this run:**

- [`--clusters 8`](TECHNICAL-REFERENCE.md#clusters), which keeps up to eight rules in one step, each for another kind of mistake. It is built, and no run has used it. It needs about 1.8 times as many answers. Haiku's mistakes on digits fell into [14 or 15 clusters, those on the older photos into 3 to 5](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026).
- 45,000 QMNIST digits that nobody has read, enough for several fresh final readings. 5,000 of them are set aside for one with the models on the 3090s, on the owner's own word.

### 3. Proposed: ask again only in doubt, and let every pair of labels grow at once

<a id="branch-growth"></a>**One method for every model, and for the graph and the tree alike.** Qwen 4 goes first, then Jev. It is not December's method, in which the whole graph went along with every digit and one change was checked at a time. On our cards that would [take 73 hours or more](#own-card-speed). So December's graph and tree are a reference beside it and no controlled comparison, and models are compared only with this method on the same digits. The Codex session agreed to its first version and asked for two things that are in: a [limit that cannot be passed](#writer-limit) and the free vote as one more thing to beat. The code is [built](TECHNICAL-REFERENCE.md#pair-growth) and has gone through all steps on a copy of the site, with 30,000 real digits and stand-ins for Qwen 4 and for the model that writes.

<a id="frozen-method"></a>**Frozen on 28 December 2026, before any model has grown anything this way** (commit `71c205c1`), after the owner's [rule of one method for every model](#experiment-rules). The Codex session leads and may still change it before the first start. After that nothing in it changes because of a score. If a fault has to be repaired, it is written down here, and every model runs again. [The algorithm step by step, with its weak points](GROWTH-ALGORITHM.md), has a page of its own.

1. **The simple question** about every digit, one per request, at 280 x 280 pixels.
2. **Similar digits alone.** Only a digit in doubt is asked again, beside the six labeled ones that look most like it, three of each of the two labels. Nothing is learned here. This is what the graph and the tree have to beat.
3. **The graph and the tree,** both empty at the start and on top of step 2. The same writer sees the same kind of mistakes and writes as many texts for each. Every text is chosen on other digits than it was written from, and the validation digits decide on each round. Up to three rounds, at most $5 for each form.
4. **The final digits:** the same [4,000](#qwen-4-final-digits) for every model, read in these four ways.

<a id="guards-before-the-start"></a>**Added by the Codex session before the first start** on 28 December, 10:34 UTC: only what happens when something fails, in the same way for the graph and the tree.

- The writer gets one request after the other.
- A refused request counts with the most it could have cost, and it is sent once more after 30 seconds. A request still gets two tries at most.
- A request that runs out of time, or an answer without a readable bill, stops the study until somebody has looked at it.
- A round in which no text can be used stays empty and does not end the study.
- When our own server is away, a worker waits 30 seconds before the digit gets its second try.

The prompts, the digits, the checks and the limits are those of commit `71c205c1`. The next model has to run with the same guards. They are not on `main` yet.

Some of it was chosen with Qwen 4 in view. This is whether it can be the same for Jev, the next model on our cards:

| What | Why it is so | Jev |
| --- | --- | --- |
| Ask again only in doubt | Qwen 4's first part. [Haiku's stored answers](../EXPERIMENTS.md#only-in-doubt) say the same | The same |
| Six similar digits, no hard cases | Hard cases [brought Qwen 4 nothing in the small test](#small-test-result), and LM Studio takes eight pictures in a request to a decision model. On all of December's digits they [helped a little](../EXPERIMENTS.md#qwen-4-decembers-digits). That was seen after the method was frozen, so it stays without them | The same |
| The writer sees the picture, the right label and the model's answer, and no reason | A decision model gives no reason | The same |
| One retry for an answer that cannot be read | Qwen 4 missed the form in one of five answers | Not needed, it answers in fields |
| No thinking | With a little of it Qwen 4 got [fewer right](../EXPERIMENTS.md#qwen-4-first-part), because many answers ran into the limit | The same, it has none |
| Temperature 0.1 | RUSH's setting for a model on our own cards | **Differs:** there is no such setting |
| Answers with a confidence and a short reason | December's form | **Differs:** a probability for each digit |
| 18,068 training and 8,210 validation digits | Those of December that Qwen 4 had not read | The same lists |

**What held the graph back until now**

- **Reading.** The whole graph goes along with every image. So each new rule has to be read with all digits again, and it [can spoil answers that were right](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026). December's graph got 4 checks in 132 minutes. The tree got 109 in 105 minutes, because a question concerns one branch only. On our own cards it is worse: with 27 example pictures a digit takes more than five times as long as without any.
- **One change at a time.** Good drafts waited for a check that never came, and most of them would have repaired the same few mistakes.
- **The pictures helped, but not the way they were chosen.** As many labeled digits drawn by chance brought about half of the gain.
- **The best result was never followed up.** Haiku got [9,822 instead of 9,708 of 10,000 training digits right](../EXPERIMENTS.md#examples-chosen-for-each-digit) when its graph came with the six labeled digits most like the one to read.

**How it works**

1. **Every digit gets the simple question once.** Then comes a lookup: which labeled digit looks most like it? If both have the same label, the answer stands. In [the first part](../EXPERIMENTS.md#only-in-doubt) this left 7% of the digits in doubt, with 94 of the 101 mistakes. For Haiku's answers of December it was 9.5% with 615 of 668.
2. **A digit in doubt stands between two labels,** say 2 and 7. It is asked again, behind the three labeled digits of each of the two that look most like it. <a id="level-0"></a>**This is level 0, the same for the graph and the tree.** Nothing has been learned in it.
3. **Level 1 is not in the method any more: hard cases.** On top of these six came up to six more, digits that were in doubt between the same two labels in training. [They brought nothing in the small test](#small-test-result), so since 28 December the words start right on top of level 0.
4. **Then words, and here the two forms part.** GPT-6.3 Astra looks at the mistakes that are left in one half of the training digits and writes three texts for each place. In the graph a place is a pair of labels and a text is a line on how to tell them apart. All lines of a pair go along together. In the tree a place is a branch, that is a pair and the answers so far, and a text is a yes/no question. Its answer leads to the next branch. The other half of the training digits picks the best of the three, or none. <a id="yes-and-no"></a>For a question it also settles which of the two labels yes and no stand for. So the answer always matters, and a question cannot be kept for repeating what the branch says anyway.
5. **All places grow at once.** Each digit in doubt belongs to one of them. So one pass over the doubts tries out one text everywhere.
6. **The validation digits decide on the whole level,** once: it has to repair more than it spoils by more than chance (one-sided, 0.05), and recall or false alarms may get worse by at most 0.03. No place is dropped because of its validation digits. What each one repaired and spoiled is shown.
7. **The next level starts from the new answers,** as in boosted trees. <a id="three-rounds"></a>There are up to three rounds of texts, and the two halves change their parts after each. If a level does not pass, all its texts are dropped, and the next round writes others from the other half. Growth ends early only when no place has enough mistakes left, three in the half that is written from.

**On top, not in place.** [Haiku's stored answers](../EXPERIMENTS.md#only-in-doubt) show why nothing is taken away again. Its finished graph in place of the six most similar digits did no better than these alone (76 better, 93 worse of 10,000). On top of them it did (90 better, 22 worse).

**So the graph can become large.** Picture a policy document with ten sections, one for each digit, all of them empty at the start. What is learned are the links between them. All 20,000 labeled training digits are in the graph, each linked to the ones it looks like. Beside them stand the ten digits, up to 45 pairs of digits that get mixed up, and the lines of each pair. That makes four kinds of nodes (digit, pair, line, labeled picture) and four kinds of links (mistaken for, tells apart, shows, looks like). A request carries only the part of its pair, so it stays short however many nodes there are. More labels help twice: fewer digits are in doubt, and there are more cases to learn from. The labeled digits are the graph's memory. What it learns are the lines.

**A gain counts for the graph or the tree only if they have learned it.** Finding the most similar of so many labeled digits reads MNIST well by itself. In the first part this lookup got 2,393 of the 2,500 digits right without any model, and Qwen 4 got 2,399. So a second look can help because of the lookup, or because the model is asked twice. In [a study of picture examples](https://arxiv.org/abs/2404.15736), showing a model the most similar labeled ones was no better than a vote among them. So these stand side by side, from the same first answers and with the same doubts:

| What is compared | What it shows | Where |
| --- | --- | --- |
| **The simple question alone** | Where the model starts | Final digits |
| The lookup alone: the label of the most similar digit, without a model | How far likeness gets by itself | Final digits |
| The free vote: where the seven most similar digits all have another label than the answer, take theirs | What the lookup adds without a second request | Final digits |
| A second request that only names the two labels | What asking again adds | [Small test](#small-test-result) |
| A second request with six labeled digits of the two labels, drawn by chance for every digit | What any labeled pictures add | Small test |
| **Level 0:** a second request with the six most similar ones | What similar labeled digits add. Here the graph and the tree start | Final digits |
| Level 0, turned around: where it was wrong more often than right for a pair and an answer in training, the other label counts | What these counts add without any words. A question can win by them alone, because its yes and no get their labels from the same counts | Final digits |
| **The graph and the tree** | What their lines and questions add, and which form does more with them | Final digits |

The result names the gain over level 0 and over the free vote next to the gain over the simple question. A graph that only beats the simple question has a good memory and has learned nothing. The graph and the tree show the same pictures. So what differs between them is the form of the words.

**What the final digits can show.** About 280 of the 4,000 will be in doubt. If it is as in [the first half](#first-half-result), 34 of these are wrong after level 0 and in reach of words, and that is 0.9 points at most. If the graph repairs 45% of them and spoils one in 200 of the others, we would see the gain nearly always. If it spoils one in 100, in nine of ten cases. If it repairs only 30%, in three of four cases and in one of two. The [5,000 unread digits set aside for our own cards](../HANDOFF.md#unread-images) would show even the second one nearly always. They take about 1.5 hours more and need the owner's own word.

**What stays the same for every model** is [in the table above](#frozen-method), with the two things that cannot be the same.

**How many digits, how long, what it costs**

| Step | Digits | Hours, both cards |
| --- | --- | ---: |
| **The small test,** nothing paid | 4,600 training digits, about 330 of them in doubt | 1.3 |
| First answers for the bigger run | 13,500 more training digits, 8,200 validation digits | 3.3 |
| Levels 0 and 1 | About 650 doubts in each half of training, 590 in validation | 1.4 |
| Three rounds of lines and three of questions, about 9,000 requests | The same doubts, fewer in each round | 4 |
| The final digits, read in four ways | [4,000](#qwen-4-final-digits), about 260 in doubt | 0.9 |

So the bigger run takes about 10 hours, one night. Electricity costs about 35 cents, and the model that writes at most $10. The number of labeled digits in the memory matters too: with 1,000 of them 15% of the digits would be in doubt, with all of December's 7%.

<a id="in-reach"></a>**More digits help the words most, and how many it takes hangs on one number.** A line or a question about two labels can repair a mistake only if the right label is one of the two. In the first part it was for 166 of the 180 digits in doubt. The other 14 are out of reach, and they become a larger part of what is left with every level that repairs the rest. [Haiku's stored answers](../EXPERIMENTS.md#only-in-doubt) show how little that may be. After the graph's pictures and the six nearest, 124 of its 953 digits in doubt were still wrong, and only 57 to 124 of these are in reach, 6 to 13%. After the six nearest alone it was 13 to 20%.

A simulation of the three rounds says how often at least one of them is kept. With good texts one in three repairs 45% of what is in reach in its place, with weak ones only 25%. Useless texts get through less than once in 1,000.

| Digits in doubt that are wrong and in reach when the words begin | Good texts, December's digits | 1.4 times as many | 2.5 times as many | Weak texts, December's digits | 1.4 times as many | 2.5 times as many |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13% | 96% | nearly always | always | 51% | 77% | 98% |
| 10% | 75% | 95% | always | 22% | 42% | 78% |
| 8% | 43% | 75% | 99% | 6% | 18% | 47% |
| 6% | 16% | 38% | 81% | 2% | 5% | 15% |

A single round is kept less often, at 13% and with December's digits 72% of the good ones. That is why a refused round does not end the growth.

**The small test measures this number, and the size of the bigger run follows from it.** Good texts should be kept four times out of five. For that December's digits will do from 11% on, 1.4 times as many from 9% and 2.5 times as many from 6%. After level 0, where the words start, the small test found 9.8% (95% range 6.9 to 13.7). So by this rule the run would have taken 1.4 times as many. The first half measured the number again, on six times as many digits in doubt.

<a id="first-half-result"></a>**The first half says 12.3%, so December's digits are enough for a whole round** (225 of 1,831 digits in doubt, 95% range 10.8 to 13.9). **They are not enough to judge a single line or question.** This check never asked for that, as the Codex session found on 28 December after the growth. [What one change needs](GROWTH-ALGORITHM.md#validation-size). The rule was fixed before the run, and it holds for every model alike. At this number the simulation keeps at least one of the three rounds in 94% of the cases with good texts, and in 43% with weak ones. [All numbers](../EXPERIMENTS.md#qwen-4-decembers-digits).

<a id="two-parts"></a>**That is why the bigger run goes in two parts.** The small test had 297 digits in doubt and knew the number only to within 3 to 4 points. The first part of the bigger run cost nothing and measured it again: the first answers and levels 0 and 1 on December's digits, from 05:33 to 10:25 UTC on 28 December. That gave 1,831 digits in doubt, and the number is good to within 1.5 points. So the rule could say whether more digits are needed before anybody writes a word. It counts the mistakes that are left and never looks at a text, so it favors neither the graph nor the tree. The second part is the writing, the checks and the final digits, about 5 hours more and at most $10. Since 28 December, 06:12 UTC, the Codex session leads it, with the owner's word for the $10. These are the studies `mnist-qwen4-looks` and `mnist-qwen4-growth`.

<a id="writer-limit"></a>**The writer cannot pass its limit.** GPT-6.3 Astra writes at high effort, as in December. Its $10 are split in halves, one for the graph and one for the tree, so that neither form can use up what the other needs. Before every request, also a repeated one, it sets aside what this one could cost at most, about $1.10. If that is more than what is left, the growth ends with what it has kept, and the final digits are read as planned. A request in December cost 7 to 9 cents, and the run needs about 50, so the limit should stay out of reach.

**More digits would come from QMNIST,** which holds [50,000 that MNIST left out](../HANDOFF.md#unread-images). 40,000 of them are neither used nor set aside, enough for the last column. MNIST itself has little left without December's final digits, which stay closed for learning. [A script](TECHNICAL-REFERENCE.md#more-digits) adds as many as are wanted, and all new digits of one writer get the same role. The 20,000 labeled digits that the lookup searches stay the same. So what the small test says about the doubts still holds, and a larger memory would be a test of its own. 1.4 times as many digits take about 14 hours and 2.5 times as many about 24, or about half of that with a copy of Qwen 4 on each card. After the first half none are needed.

**First came the small test,** the study [`mnist-qwen4-look-again`](TECHNICAL-REFERENCE.md#look-again), 80 minutes and less than 3 GPU hours. On 28 December, 03:55 UTC, the study owner asked to keep the tests going, also past a day's time limit, and it ran from 04:02 to 05:23 UTC. It read training digits only, 4,600 that Qwen 4 had not read, in two halves that learn from each other. The bigger run needs these answers anyway. The digits in doubt were then asked again in six ways:

1. behind the six most similar digits (level 0),
2. with the two labels only named,
3. behind the same six, and told in words what the two digits look like, one sentence or two for each of the ten digits, written beforehand,
4. behind the same six and up to six hard cases (level 1),
5. behind twelve similar digits,
6. behind six digits of the two labels drawn by chance.

The lookup alone and the free vote need no request. For each way it also counts the mistakes left that are [in reach](#in-reach) of words. **Fixed before it started:**

- The bigger run uses this method only if level 0 repairs more than it spoils (two-sided, 0.05) and leaves fewer mistakes than the lookup alone and the free vote.
- If only naming the two labels leaves as few mistakes as the best pictures, pictures are not what helps, and the method has to change.
- Level 0 gets twelve similar digits only if they leave fewer mistakes than six by more than chance (two-sided, 0.05). Otherwise it stays at six, which Jev can take too.
- Hard cases stay level 1 unless they leave more mistakes than the six similar digits alone. The twelve similar ones show whether they do better than as many other pictures.
- If words on top of the six digits do not leave fewer mistakes than the six alone, lines have little chance with Qwen 4. Then nobody is paid to write any before we know why.
- If the doubts hold fewer than 80% of the mistakes on these new digits, the rule for a doubt has not held up, and it has to change first.

<a id="small-test-result"></a>**The result: similar digits help a great deal, words on top of them do not** (`study-20261228T040256-7b3e2d`, no paid call, two counts from the raw answers agree). Of the 4,600 digits 297 are in doubt, and they hold 161 of the 168 mistakes.

| What Qwen 4 got on the second look | Right of 4,600 | Repaired / spoiled | Mistakes in reach of words, of 297 in doubt |
| --- | ---: | ---: | ---: |
| **The simple question alone** | 4,432, 96.3% |  | 139, 47% |
| *No model:* the label of the most similar digit | 4,435, 96.4% | 139 / 136 | 136, 46% |
| *No model:* seven similar digits that all agree outvote Qwen 4 | 4,509, 98.0% | 92 / 15 | 62, 21% |
| Only told which two labels are in question | 4,500, 97.8% | 72 / 4 | 71, 24% |
| Six digits of the two labels, drawn by chance | 4,528, 98.4% | 98 / 2 | 46, 15% |
| **Level 0:** the six of the two labels that look most like it | 4,546, 98.8% | 114 / 0 | 29, 10% |
| The same six, and words about the two digits | 4,535, 98.6% | 105 / 2 | 37, 12% |
| **Level 1:** the same six and six hard cases | 4,547, 98.8% | 118 / 3 | 28, 9% |
| Twelve similar digits | 4,543, 98.8% | 113 / 2 | 31, 10% |

- **Passed:** level 0 repairs 114 and spoils none. It leaves 54 mistakes, against 165 with the lookup alone, 91 with the free vote and 100 when the two labels are only named. The doubts hold 96% of the mistakes.
- **It stays at six.** Twelve similar digits repair 6 more mistakes and spoil 9 (p 0.61).
- **Hard cases brought no gain:** they repair 10 and spoil 9 (p 1.0). By the rule they would have stayed. They are left out since, because [one method for every model](#frozen-method) cannot have them: an open decision model has no room for so many pictures.
- **Not passed: the words,** a graph with one level that we had written by hand. On top of the six digits they repair 1 and spoil 12 (p 0.003). The owner has [rejected this test since](DESIGN-priors-and-fundamental-rules.md#hand-written-hints): nothing was learned in these words, so they say little about words that are. They do not hold up the growth.
- **The likely reason, from the stored answers.** For 10 of the 12 digits that the words spoiled, Qwen 4 went back to its first answer, and its reasons repeat our sentences. Each sentence described one digit, and a badly drawn 7 fits the one for a 2 as well. None said what tells the two apart. That is what [a line of the graph and a question of the tree](#branch-growth) are there for.
- **In reach of words** are 29 mistakes after level 0, 9.8% of the digits in doubt. 16 of them sit in two pairs: zeros called 6 and sevens called 2.

**What follows.** The free first half ends on 28 December at about 10:20 UTC. The free test of other words by hand that was announced here is dropped. The Codex session leads from here. It starts the growth once the cards are free, from [the frozen method](#frozen-method).

<a id="look-again-on-photos"></a>**Photos need another lookup.** Pixels can be compared because digits are centered, of one size and have no background. Between two photos the distance of the pixels says next to nothing about the label. So two parts of the method have to change there, and neither is built:

- **The sign of a doubt.** A small open image model can find the most similar labeled photo by what is in the picture. For AI photos such a lookup is [a good detector by itself, also for generators it has not seen](https://arxiv.org/abs/2302.10174). If it finds no doubts, two readings, two models or the model's own confidence may.
- **What grows at once.** Photos have one pair of labels, real and AI. Kinds of photos that get mixed up would take the place of the pairs of digits.

First comes a free check on stored answers, as for the digits: do the doubts hold most of the mistakes? The lookup alone stands beside the graph and the tree there too. Until then a result on digits says nothing about photos.

### 4. The tree as the comparison

[Step 2](#qwen-4-on-decembers-path) grows a tree beside the graph, from the same starting answers. On 27 December the Codex session has tested a small tree with Qwen 4, against the question alone and Qwen 4's first graph. The study owner had chosen that test and has its result.

**Later:** the same rules, once as a graph with all questions in one request, and once as a fixed path ([H8, test E6](DESIGN-priors-and-fundamental-rules.md#experiments)). A few dollars. This can wait, because on digits [a tree helped neither Decisions API](../EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree).

### 5. Jev, and then a cheaper writer

<a id="jev-steps"></a>**A plan for after the run with Qwen 4, the same in both sessions. Nothing of it is approved.** On 28 December the owner asked for Jev with today's writer first, as the control, and then for Jev with a cheaper one. All of them take [the frozen method](#frozen-method).

1. **Jev alone** reads the digits with the simple question.
2. **Jev and GPT-6.3 Astra at high effort** grow a graph and a tree.
3. **Jev and a cheaper writer** grow a graph and a tree of their own from the same start. [Which writer](#cheaper-writer) is open.

**What all of them share:** the digits and their halves, the lookup, the seeds and limits, and Jev's stored answers to the simple question and to every second look without words. None of these depends on the writer. **What each writer does anew:** everything from its first text on, so the checks, the levels that are kept and the number of rounds. No writer sees the texts of another. The final digits are read once, when all graphs and trees are finished. How much worse a cheaper writer may be is fixed before that.

<a id="cheaper-writer"></a>**Which cheaper writer?** For a run of about 50 requests, with as many tokens each as in December ([prices](https://developers.openai.com/api/docs/pricing), read on 28 December):

| Writer | Price of a token | One run |
| --- | --- | ---: |
| GPT-6.3 Astra at high effort, today's writer | $8 per million in, $40 out | $4 |
| The same at medium effort | The same. It thinks less, but more than four fifths of December's cost were what it was sent | At least $3.20 |
| The same in batches | Half. Each round waits for its batch, up to a day, and the code for it is not there | $2 |
| GPT-6.2 Sol at high effort | A quarter | $1 |
| GPT-6.1 Terra | An eighth | $0.50 |
| Qwen 4 on our own cards | Electricity | $0 |

**The next writer to compare is GPT-6.2 Sol at high effort.** The owner chose it from this table on 28 December, 14:52 UTC, after saying that $5 is a lot for growing one graph. It means the same method on the same digits, from the same answers of Qwen 4, with only the writer changed. The writer sees none of the other one's texts. No run and no money is approved yet.

**What comes after the run with Qwen 4 is for the owner to decide,** because there is [no more API spend for now](#experiment-rules):

- *Jev with GPT-6.3 Astra as the writer,* the order above. It costs about $4 and needs the owner's own word.
- *A free writer, such as Qwen 4 on our own cards.* Then no run needs a paid call. It takes one more run with Qwen 4 first, reading and writing, next to the run in which GPT-6.3 Astra writes for it. So only the writer differs there, and only the model when Jev follows with the same free writer.

**What is there:** the code for a decision model. It answers with probabilities and gives no reason. The second look, the lines and the tree's questions can be asked that way. All of it has gone through with a stand-in for the model.

**What is missing:**

- <a id="decision-model"></a>*A Jev that reads pictures.* "Jev" stands here for the open decision model that takes part. On 28 December the owner chose [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b-gguf) (5 GB with its part for pictures, Apache 2.0), and the Codex session starts with it on our own cards, for $0. First comes a short check on training digits, then the simple question, then the second look beside similar digits. Then it stops, because growing needs a paid writer and the owner's own word. That run is done, and its result is with the owner ([notes](../HANDOFF.md#decision-model-read)). Since then it has also grown a graph and a tree, on digits and on AI photos ([notes](../HANDOFF.md#decision-model-grown)). LM Studio takes eight pictures in a request, and the second look needs seven. The server may put all pictures in front of the text, so each label has to name its picture by number, in the same way for every decision model. Our own [`decisions_labeler.py`](../pipeline/providers/decisions_labeler.py) does not do that yet, and a commit for it waits for the next release. Larger open decision models read the AI photos next, Clef 2 among them. OpenJev 27B, named here before, is not planned any more.
- *The owner's word* on every start, and on the cost of a paid writer. The $10 of 28 December are for the run with Qwen 4 only.

### The next photo set

In the older photos the shape gives the label away: every AI picture is square, and in the last test only 104 of the 2,500 real photos were. We don't crop, so the next set has to be free of this from the start. **The practice photos are in use since 28 December. The rest is a plan.**

| For | Photos | Shape | Before they are used |
| --- | --- | --- | --- |
| Practice | 1,350 pairs of newer photos: 600 for training, 750 for validation | Safe, all are 512 x 512 | In use since 28 December |
| Closed for learning | 2,186 pairs of the same collection, the final sets of December | Safe, the same | Judges have read them, so they are no fresh test |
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

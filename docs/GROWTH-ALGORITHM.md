# How a graph and a tree grow: the algorithm

**Version 1, as it ran for the first time on 28 December 2026,** with Qwen 4 on digits: the code of commit `71c205c1`, plus [the guards](COORDINATION.md#guards-before-the-start) for failed requests. This page describes it step by step, for the graph and the tree together. It says what the code does today and proposes nothing. Where the method is known to be weak, that is marked, and [all weak points](#weak-points) stand in one list.

**This page is a record now, not the method for the next growth.** On 29 December the owner went back to the agreed loop with small batches, the [standard run](../README.md#the-standard-method-every-run-starts-cold). [Where version 1 had left that loop](#new-method) stands at the end of this page. How other groups grow and accept rules is in [an industry review of its own](INDUSTRY-REVIEW.md).

[In short](#in-short) · [What goes in](#inputs) · [Before anything is learned](#before) · [One round](#round) · [Nodes, edges and splits](#nodes) · [Where the two differ](#differences) · [When growth stops](#stopping) · [The final digits](#final) · [The first run](#first-run) · [Weak points](#weak-points) · [How many validation digits one change needs](#validation-size) · [The next growth](#new-method) · [In the code](#code)

<a id="in-short"></a>
## In short

A model answers the simple question about every digit. A lookup without a model finds the answers that may be wrong. The model looks at those digits again, beside six similar labeled ones. What it still gets wrong is what the graph and the tree learn from. A second model, the writer, sees such mistakes from one half of the training digits. For every two digits that get mixed up it writes three texts: lines for the graph, yes/no questions for the tree. The other half of the training digits picks the best text for each two digits, or none. Then the validation digits decide once, on all the picked texts together.

**What grows are the texts that stay, and nothing else.** The code also writes nodes and edges for all pairs that were ever in doubt. That is an index, made by the program itself. The model never reads it, nobody checks it, and it is not growth. In the first run no line stayed, so **the learned graph has no node and no edge,** and the tree has three learned questions.

**Recall and false alarms do not steer it.** They are the owner's two goals, for the graph and for the tree. But a text is picked and kept because it repairs more than it spoils. The two rates are only a limit on the side, as averages over the ten digits, and [the limit is too wide to matter](#rates).

```mermaid
flowchart TD
    A[Every digit gets the simple question once] --> B[Lookup: does the most similar labeled digit have the same label?]
    B -->|Yes| C[The answer stands]
    B -->|No, in doubt between two labels| D[Second look, beside the three most similar labeled digits of each of the two]
    D --> E[One training half: the writer sees mistakes and writes three texts for each place]
    E --> F[Other training half: the best text of each place is picked, or none]
    F --> G[Validation digits, all picked texts together: more repaired than spoiled, by more than chance?]
    G -->|Yes| H[All of them stay]
    G -->|No| I[All of them are dropped]
    H --> J[The two halves change their parts, up to three rounds]
    I --> J
    J --> E
```

**Four words that this page uses:**

- **In doubt.** The model's answer and the label of the most similar labeled digit differ. The two labels are the digit's *pair*, such as 2 and 7.
- **In reach.** A wrong answer whose right label is one of the pair. A text about the two is not made for any other mistake. With a line in the graph the model may still name any digit, so it could repair one by luck. In the first run that happened in none of 66 such readings.
- **Repaired and spoiled.** Wrong answers that turn right, and right ones that turn wrong. A wrong answer that turns into another wrong one counts as neither.
- **Place.** Where a text applies. In the graph it is a pair, in the tree a branch.

Later design notes say *drafter* for the writer, *rule* for a text that stays, and *swap* for turning the answers of a branch around.

<a id="inputs"></a>
## What goes in

| Digits | What for | How many |
| --- | --- | ---: |
| Labeled digits to look things up in | The most similar ones are found here. All of December's training digits | 20,000 |
| Training | Mistakes to learn from, in two halves of 9,034 each. They are part of the 20,000 | 18,068 |
| Validation | They decide on every round | 8,210 |
| Final | Every model reads them once, after its graph and its tree have both finished growing | 4,000 |

- **The model that learns** reads one digit in each request, at 280 x 280 pixels. In the first run it is Qwen 4 35B A3B on our own cards, without thinking, at temperature 0.1 and with at most 2,048 tokens for an answer. A reply in which no answer can be read is asked for once more, one that was cut off at the limit is not. Then it counts as wrong. Nobody asks again because an answer is wrong.
- **The writer** is GPT-6.3 Astra at high effort. It writes and never labels.
- **The final digits are known.** Haiku read these 4,000 in December. That is why models can be compared on them, and why they are not a fresh test.
- **For the next model only the model changes.** The digits, their halves, the lookup, the writer and its instructions, the checks, the limits and the seed (42) stay. The texts are new: each model gets those that were written from its own mistakes.

<a id="before"></a>
## Before anything is learned

1. **The simple question.** "Review the image and return the digit in the image (0–9)." Every digit gets it once, with nothing else.
2. **The lookup.** For every answered digit the most similar labeled digit is found: the smallest sum of squared differences between the 28 x 28 pixels. Of two that are equally near, the one with the lower id counts. A digit never finds itself or a copy of its file. If the labels agree, the answer stands and this digit is never asked about again. If not, it is in doubt, and its pair is fixed from here on.
3. **The second look.** A digit in doubt gets the same question again, behind six labeled digits: the three most similar ones of each of the two labels. Their order is drawn for each digit. The model may still answer any digit, and the new answer counts. This is what *similar digits alone* bring, the bar for the graph and the tree.
4. **It has to pass** [the same check as a round](#deciding). If it does not, nothing grows.

The graph and the tree both start from here, empty, with the same answers. For Qwen 4 the second look left [378 mistakes in 26,278 digits](../EXPERIMENTS.md#qwen-4-decembers-digits). 225 of them are in reach. Another 93 are in doubt between two wrong labels, and 60 were never in doubt, so no line and no question can repair those.

<a id="round"></a>
## One round

There are up to three. The code is the same for both forms, [`grow`](../pipeline/experiment/pair_growth.py):

```text
for round in 1, 2, 3:
    writing, choosing = the two training halves      # they swap after every round
    places = those with 3 or more mistakes in reach in writing and 1 or more in choosing
    if there are none: stop

    for each place: the writer gives up to 3 texts
    for n in 1, 2, 3:
        the model reads the digits in doubt of choosing once,
        each with the n-th text of its place
    for each place: picked = the text with the most (repaired - spoiled), if above 0
    if nothing is picked: go on with the next round

    the model reads the validation digits of these places once,
    each with the picked text of its place
    if the check says yes to all picked texts together:
        keep all of them, and read the digits of writing with them too
    else:
        drop all of them
```

<a id="writing"></a>
### Writing

**A place gets texts** if the half that is written from holds at least three mistakes in reach there and the other half at least one. The place with the most mistakes comes first.

**What the writer gets** for one place:

- the task of the model, word for word, and that it looks at such digits again beside labeled examples
- the two labels, and how many mistakes in reach there are
- what the model is told there already: the kept lines of the pair, or the questions on the way with their answers and the label so far
- the texts of earlier rounds that were not kept there, each with how many answers it repaired and spoiled in training
- up to eight of the mistakes and up to four right answers for each of the two labels, as pictures, with the right label and the model's answer. The right ones come from the whole pair, for a branch of the tree too, so that the writer sees both labels

It never gets a reason, a confidence, a file name or the six similar digits that the model saw. Some models give a reason and some a probability, and the writer has to learn from the same evidence with every model.

**What it gives:** three texts, each about another visible difference, and for each one sentence on its cause. The cause goes on record and no model reads it.

**What is refused:** a text of more than 60 words or more than one line, one that names a single image, a file, a size or a format, and one that was told or tried there before. A line has to name at least one of the two digits. A question ends with a question mark, has at most 300 characters and may not ask for the label itself ("Is this a 7?"). If none of the three can be used, the writer hears why and tries once more. With [the guards](COORDINATION.md#guards-before-the-start) that is the last try, and a failed connection uses up one of the two. A round without any usable text then passes without one. On `main`, where the guards are still missing, such a round is tried two more times, and then the run stops.

<a id="choosing"></a>
### Choosing, on the other training half

The model reads the digits in doubt of the other half once with every text. The best text of a place is the one with the highest number of repaired minus spoiled answers. That number has to be above zero. Recall and false alarms are not looked at here. Of two equal texts the one that spoils less wins, then the first. There is no test for chance here.

**For a question this also settles what yes and no stand for:** one label of the pair each, whichever way around gets more of these digits right. If both ways are equal, no keeps the label that the branch had.

<a id="deciding"></a>
### Deciding, on the validation digits

The validation digits are read once, with all picked texts of the round at the same time. Each digit in doubt belongs to one place, so it gets the text of its own place only. All picked texts stay if all of this holds, and otherwise none does:

1. **More than chance.** They repair more than they spoil, with p of 0.05 or less in the exact sign test, one-sided.
2. **Against the step before,** over all 8,210 digits: recall and the rate of false alarms, each as the average over the ten digits, may get worse by at most 0.03, or by one digit if that is more. At least one of the two has to get better.
3. **Against the simple question** the same tolerance holds, and not both may be worse.

In practice only the first point decides on digits ([why](#rates)). This is the least that passes it:

| Spoiled | Repaired, at least | p |
| ---: | ---: | ---: |
| 0 | 5 | 0.031 |
| 1 | 7 | 0.035 |
| 2 | 9 | 0.033 |
| 3 | 10 | 0.046 |
| 4 | 12 | 0.038 |
| 5 | 13 | 0.048 |

What every single text repaired and spoiled is on record. It has no say in the decision.

<a id="rates"></a>
### Recall and false alarms, digit by digit

**The two rates never decided anything, for the graph or for the tree.**

- **0.03 is far too wide for digits.** It is 246 missed digits, or 2,217 false alarms. After the second look only 129 validation digits were still wrong, and only the 597 in doubt could change at all.
- **The limit from the start is measured from the wrong place.** It compares with the simple question, 236 right answers below the point where growth begins.
- **Only the averages count.** Nobody looks at a single digit, and nothing is recorded for one.

For most changes the averages say the same as repaired minus spoiled. A repaired digit is one miss less for its own label and one false alarm less for the label it had been given. With as many digits of each kind, both averages move together. For one digit they part, and on photos, where one label is far more common, the averages part as well.

Counted from the stored answers to the 8,210 validation digits, 821 of each. *Turned* means that the answers of four branches are turned around without a question ([weak point 11](#weak-points)):

| Digit | Missed: simple question | Second look | Tree | Turned | False alarms: simple question | Second look | Tree | Turned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 51 | 25 | 11 | 7 | 9 | 0 | 0 | 7 |
| 1 | 24 | 4 | 4 | 4 | 7 | 5 | 5 | 5 |
| 2 | 17 | 8 | 9 | 14 | 134 | 22 | 17 | 17 |
| 3 | 8 | 7 | 7 | 7 | 35 | 10 | 10 | 10 |
| 4 | 10 | 3 | 3 | 3 | 30 | 16 | 16 | 16 |
| 5 | 30 | 14 | 10 | 9 | 8 | 8 | 10 | 10 |
| 6 | 19 | 3 | 4 | 12 | 85 | 40 | 21 | 12 |
| 7 | 99 | 9 | 4 | 4 | 21 | 7 | 8 | 13 |
| 8 | 77 | 35 | 35 | 32 | 8 | 8 | 8 | 10 |
| 9 | 30 | 21 | 21 | 21 | 27 | 12 | 12 | 12 |
| Average rate | 4.45% | 1.57% | 1.32% | 1.38% | 0.493% | 0.173% | 0.145% | 0.152% |

The graph kept no line, so it stands at the second look. Turning the answers around shows what the averages hide: both get better, and still the 6 is missed 12 times instead of 3, and the 2 14 times instead of 8.

<a id="next-round"></a>
### What the next round starts from

If the texts stay, the new answers count from now on, on validation and on both training halves. If not, all answers stay as they were. Either way the halves change their parts, and every text that was not kept goes on the list that the writer sees for this place. A refused round does not end the growth.

<a id="nodes"></a>
## Nodes, edges and splits

**What the code calls nodes and edges is mostly not learned.** Only a kept line or a kept question is. The rest is an index that the program writes down by itself:

| When | Graph | Tree |
| --- | --- | --- |
| At the start | One node for the question. Nothing learned | One question with ten answers: 11 nodes, 10 edges. Nothing learned |
| The second look has passed | Ten nodes for the digits, each with one edge to the question. **One node for every pair** in which a training digit is in doubt and has one of the two labels, with an edge to each of its two digits. All of them come at once, and no single pair is checked. A pair's node lists these training digits | Nothing |
| A text is kept | **One node** with the line and **one edge** from it to the node of its pair | **One split.** The branch gets two new ones, for yes and for no, each with a label. Above the first question of a branch stands "Is it in doubt between 2 and 7?", which the lookup answers without a model |
| Another text is kept there | One more node and one more edge. All lines of a pair go along together | One more split, further down. A digit gets one question after the other |
| A node is split | Never. There is no such step | Every kept question is a split |
| Something is changed or taken away | Never | Never |

**No node and no edge of the index changes an answer.** The pair of a digit comes from its answer and the lookup. The six labeled digits beside it come from the lookup too, and the training digits that a pair's node lists are not the ones the model sees. Only the words of a kept line would reach the model. So the size of the index says which pairs were ever in doubt, also where the model's answer had been right, and nothing about what it has learned.

**After the first run the learned graph is empty: no node and no edge.** The index has 54 nodes and 96 edges: the question, ten digits, 43 of the 45 pairs. The site still shows it as the graph. The tree has 23 nodes and 22 edges, and three of its splits are learned questions. The others only say which two digits are in doubt.

<a id="differences"></a>
## Where the two differ

| | Graph | Tree |
| --- | --- | --- |
| A place is | A pair | A pair, what the second look said, and the answers to the questions so far |
| A text is | A line that tells the two apart | A yes/no question |
| The model gets | The six similar digits, the simple question and all lines of the pair | The six similar digits and one question. Neither the simple question nor the questions before go along. If the question does not apply, the answer is no |
| Who names the digit | The model, and it may name any | The branch. What yes and no stand for was counted on training digits |
| It reaches | Every digit in doubt between the two, also the many that are right | Only one branch: those for which the second look gave one particular answer. That can also be a third digit, as it was for 27 of the 1,831 in doubt |
| It can win without words | No | Yes. Where the model is mostly wrong, turning its answer around helps without any question. That is why the final digits have [a control](#final) for it |
| No answer can be read | Wrong. The next kept line asks again | Wrong, and lost for all questions below |

An example from the first run. In doubt between 0 and 6 are 50 validation digits, 31 of them right after the second look and 19 wrong and in reach. A line reaches all 50. A question for those that the model calls 6 reaches 25, and 18 of these are wrong. So the two were not asked the same thing: the line has 31 right answers to leave alone, the question seven.

**A line moved the model less than a question did.** On the validation digits of all rounds:

| | Mistakes in reach, repaired | Right answers, spoiled |
| --- | ---: | ---: |
| The eight picked lines | 10 of 38 (26%) | 11 of 352 (3%) |
| The four picked questions | 26 of 31 (84%) | 3 of 15 (20%) |

The answer to a question decides the label. A line is one more sentence beside six pictures, and the model still names the digit itself.

<a id="stopping"></a>
## When growth stops

- After three rounds, or earlier if no place has enough mistakes left.
- When the second look has not passed. Then it does not start.
- **At the writer's limit,** $5 for the graph and $5 for the tree. Before every request, also a repeated one, the writer sets aside what it could cost at most. If that is more than what is left, no more texts are written ([how](COORDINATION.md#writer-limit)). The round goes on with those it has, validation included, and is the last one.
- **When something is broken:** more than 2% of a reading's answers got lost, and more than three, or no answer can be read for more than half of the digits. Then the run stops, and somebody has to look at it.

Only digits in doubt are read, and only where a place has a text. A round reads those of one training half three times and those of validation once. If it is kept, it also reads those of the other half once.

<a id="final"></a>
## The final digits

They are read once, when the graph and the tree have both ended. The model answers the simple question, and all of the following start from these same answers and differ only for the digits in doubt:

| What is read | It asks the model again | What it shows |
| --- | --- | --- |
| The simple question | | Where the model starts |
| The label of the most similar digit | No | How far the lookup gets by itself |
| The vote: where the seven most similar digits all have the same label, and it is not the answer, theirs counts | No | What the lookup adds for free |
| **Similar digits alone,** the second look | Yes | **The bar for the graph and the tree** |
| The same, turned around: if in training, for the same pair and the same answer, the other label was right more often than the answer, and at least three times, the other label counts | No | What a tree gains by counting alone, without its questions |
| The graph and the tree | Yes | What their words add |

The two main comparisons are the graph and the tree, each against similar digits alone, digit by digit with the exact two-sided test. A form that has kept no text is not read. Its answers are those of similar digits alone.

**They are always corrected for two comparisons (Holm), also when one form has kept no text.** That one then counts with p = 1, so the p of the other doubles. This was fixed before the start. The final reading and the site count both forms since 28 December. Until then an empty graph was left out, and the tree showed half of its p.

<a id="first-run"></a>
## The first run

Qwen 4, 28 December 2026, `study-20261228T103436-96e028`. These are the rounds of growth. The final digits are not in here. The study has ended and has been counted twice, and its result goes into [EXPERIMENTS.md](../EXPERIMENTS.md) after the owner's review.

| Round | Places with texts | Texts | Picked in training | Validation digits asked | Repaired / spoiled | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Graph 1 | 5 | 15 | 3 | 131 | 5 / 4 | Dropped |
| Graph 2 | 7 | 21 | 3 | 154 | 3 / 5 | Dropped |
| Graph 3 | 5 | 15 | 2 | 114 | 2 / 2 | Dropped |
| Tree 1 | 5 | 15 | 3 | 43 | 23 / 2 | **Kept** |
| Tree 2 | 3 | 8 | 1 | 5 | 3 / 1 | Dropped |
| Tree 3 | 4 | 12 | 0 | | | Nothing picked |

The second look had brought the validation digits from 7,845 to 8,081 right of 8,210. The graph stays there, and the tree gets 8,102. Turning the answers around at the same places and at one more, without any question, would get 8,097.

<a id="weak-points"></a>
## Weak points

Known on 28 December, from the code, from the first run, from its stored answers and from digits that were read twice.

1. **All picked texts of a round stand or fall together.** A good line can be dropped because of bad ones beside it, and a useless question can stay because of good ones. Of the tree's three kept questions, repaired and spoiled 14 / 0, 5 / 1 and 4 / 1, only the first would pass the same check alone. The other two are not proven, which does not mean that they are useless.
2. **A single text changes too few validation digits to be judged.** The eight picked lines of the graph turned 21 answers in all, ten to right and eleven to wrong. [What it would take](#validation-size).
3. **The index looks like a graph and is none.** Its nodes and edges come without a check, no answer depends on them, and the model never reads them. The 43 pairs were added at once. Three validation digits are in doubt between two labels that have no node, and they got their second look like all others.
4. **The graph knows one kind of learned change, a line.** It cannot split a node, and an edge cannot carry anything learned.
5. **Nothing is ever taken away again.** A text that turns out to do harm later stays.
6. **The same digits decide again and again.** Each form may be tested up to four times on the same 8,210 validation digits, for the second look and three rounds, each time at 0.05 and without a correction. In training the writer sees how its refused texts did, and in round 3 the half that chose in round 1 chooses again. Within a round writing and choosing are strictly apart. Over three rounds they are not.
7. **Picking the best of three has no test for chance.** With a handful of mistakes in a place, the best of three useless texts often looks helpful.
8. **Each digit is read once with a text.** Some answers change from one reading to the next without a reason, and that counts as the text's doing.
9. **The same few digits come back.** Over its three rounds the graph's ten repaired answers were seven different digits, and its eleven spoiled ones six.
10. **Most pairs never get a text.** Only five to seven of the 45 had enough mistakes in a round of the graph, and three to five branches in a round of the tree.
11. **A question can win without being a good question.** Its yes and no get their labels from counts. So in a branch that is mostly wrong, even a question that means nothing can win, by turning the answer around. Counted on all training digits and without any question, that repairs 31 validation digits and spoils 15, at four branches. Repaired minus spoiled, the question against turning alone: 14 against 11 at 0 and 6, 4 against -1 at 2 and 7, 3 against 4 at 5 and 6, 2 against 2 at 6 and 8. So two of the four picked questions added nothing. The information gain says the same: how many bits less uncertain the right label is once the answers to a question are known, for all digits of its branch together. It is 11.0 at 0 and 6, 7.0 at 2 and 7, 0.5 at 5 and 6 and 0.0 at 6 and 8. For the graph's eight picked lines, counted the same way from the model's answer without and with the line, it is -2.2 in all. Turning a whole branch around always gains zero.
12. **A question that does not apply still decides.** The model is told to answer no then, and for two of the four picked questions no stands for the other label, not for the one the branch had. So such a digit does not keep its answer.
13. **It works for digits only.** The lookup compares pixels, and [photos need another one](COORDINATION.md#look-again-on-photos).
14. **It does not aim at the two goals.** More recall and fewer false alarms are only a limit on two averages, too wide to matter, and never looked at for a single digit ([the figures](#rates)).
15. <a id="same-reading"></a>**The reading that makes a branch is also the one that its question is compared with.** A branch of the tree holds the digits for which the second look gave one particular answer. Some of these answers are mistakes that come right when Qwen 4 is simply asked again. So a question can seem to help there without telling the model anything. Two studies have read the same 297 digits in doubt beside the same six pictures. At the two branches with the most mistakes 6 of 34 mistakes came right in the other reading, and none of 16 right answers broke. How much of the tree's gain this explains is open. A second, separate reading of the second look would show it. A line of the graph goes to all digits in doubt of its pair, whatever the model had said, so there it evens out.
16. <a id="one-direction"></a>**A line goes to both kinds of answers of its pair, and nearly all its harm comes from one of them.** Take a line on 0 and 6. Qwen 4 calls many zeros a 6 and hardly any six a 0. The line goes along in both cases. Counted from the stored answers to the training digits, all 51 lines together: where the model had given the answer that is often wrong they repaired 59 digits and spoiled 5 in 936 readings. Where it had given the other answer they repaired none and spoiled 85 in 1,278. Two more spoiled digits had a third label. December had shown the same with Claude Haiku: [the right place matters for rules as well](../EXPERIMENTS.md#one-image-per-request--23-december-2026).
17. <a id="late-turn"></a>**The graph and the tree get their turn only after most of the work is done.** The simple question leaves 1,068 mistakes in the 26,278 digits. After the second look beside similar digits it is 378, and a line or a question can reach 225 of these. Lines and questions from Qwen 4's own mistakes were never tried on top of the simple question alone, so nobody knows what they would bring there.
18. <a id="all-questions"></a>**All 35 questions together know hardly more than turning the answers.** Counted afterwards on the 139 training digits at ten branches that no writer had seen. The answers as they were are right for 81. Turning or keeping the answers of a whole branch, whichever is right more often there, is right for 106. The best single question, chosen on one half and counted on the other, gets 97. All questions of a branch added up, each by how often it gets a yes for either label, get 108. These are few digits, and the count was thought of after the run, so it is a hint and no result.

<a id="validation-size"></a>
## How many validation digits one change needs

**The size check before the run asked the wrong question.** It said that December's 8,210 validation digits are enough ([the rule](COORDINATION.md#in-reach)). But it estimated how often a whole round would be kept, and never whether one line, one question or one branch has enough digits to be judged by itself. The Codex session found this on 28 December, after the growth. Three more of its assumptions did not hold:

- *Mistakes are spread evenly over the pairs.* In fact 0 and 6, and 2 and 7, hold 89 of the 225 that are in reach. 37 of the 45 pairs have five or fewer in all 26,278 digits, and 13 of them none.
- *One text in three is good: it repairs 45% of what is in reach and spoils 1% of the right answers.* Over the three rounds, the eight lines that training had picked repaired 10 of 38 (26%) and spoiled 11 of 352 (3%). Taken together, no number of digits would have made them pass.
- *Answers stand still* unless a text changes them.

**What it takes for a good text to stay by itself,** in four of five cases, with today's test. This is counted from the mistakes that the free first half left in 26,278 digits, as if new digits had the same share of them:

| In doubt between | Wrong and in reach, of 10,000 digits | Right, so at risk, of 10,000 | Digits for one good line | Digits for one good question |
| --- | ---: | ---: | ---: | ---: |
| 0 and 6 | 21 | 39 | 8,300 | 5,700 |
| 2 and 7 | 13 | 102 | 19,000 | 10,000 |
| 5 and 6 | 6 | 10 | 30,000 | 19,000 |
| 6 and 8 | 6 | 24 | 35,000 | 17,000 |
| 5 and 9 | 4 | 13 | 50,000 | 53,000 |
| 4 and 9 | 5 | 45 | 57,000 | Out of reach |
| Each of the other 39 | 2 or fewer | | More than 100,000 | More than 80,000 |

A good line repairs 45% and spoils 1%. A good question, at the largest branch of its pair, repairs 75% and spoils 10%, about as good as the three that the tree has kept (23 of 28 and 2 of 14). For 4 and 9 so many right answers are at risk that such a question does as much harm as good.

**So 8,210 digits were enough for one line on 0 and 6 and for one question on 0 and 6, and for hardly anything else.** The better the model starts, the fewer mistakes are left to judge a change by, and that is what makes the numbers so large.

**What the free digits allow.** [40,000 digits of QMNIST](../HANDOFF.md#unread-images) are free, and 5,000 more are set aside for a final reading. The same 488 people wrote both, and each of them is in both. If the final digits are to come from other people than those that judge the changes, the people have to be divided first. Another 10,000 of MNIST's training digits were in none of December's plans, and Qwen 4 has read none of them. Other people wrote those, but there are only about 400 fives among them. This is what could be judged one at a time, if these digits are as hard as December's:

| Of QMNIST's people, kept for the final digits | Left to judge by | With MNIST's 10,000 | Enough for one line on | Enough for one question on |
| --- | ---: | ---: | --- | --- |
| Half | 20,000 | 30,000 | 0 and 6, 2 and 7 | 0 and 6, 2 and 7, 5 and 6, 6 and 8 |
| One in five | 32,000 | 42,000 | 0 and 6, 2 and 7, 5 and 6, 6 and 8 | 0 and 6, 2 and 7, 5 and 6, 6 and 8 |

These four pairs hold 119 of the 225 mistakes in reach. For the other 41 we have no set that is large enough. If eight changes are tested at the same time and the test is corrected for that, each needs about 1.6 times as many digits. Reading 40,000 digits takes about seven hours on both cards and costs nothing.

**Judging one at a time needs no extra request.** Each digit in doubt gets the text of its own place only. So a round can be read in one pass and still be counted text by text.

**A looser test lets chance in, and more digits do not help against that.** A useless text repairs as many as it spoils, on average:

| A text stays if | Fewest repairs, none spoiled | A useless text stays: 8,210 digits | The same, five times as many digits | A good line on 2 and 7 stays: 8,210 digits | The same, 40,000 digits |
| --- | ---: | ---: | ---: | ---: | ---: |
| p is 0.05 or less | 5 | 0.3% | 3% | 33% | 99% |
| p is 0.10 or less | 4 | 1% | 6% | 48% | 99% |
| p is 0.20 or less | 3 | 6% | 14% | 70% | 100% |
| It repairs more than it spoils | 1 | 37% | 44% | 94% | 100% |

The useless text changes 2.6 answers on 8,210 digits here, as many as a line of the graph did on average.

<a id="new-method"></a>
## The next growth: back to the agreed loop

> **Settled on 29 December 2026: there is no version 2 of this algorithm.** The next growth is the loop with small batches, under the [rules for every experiment](COORDINATION.md#agreed-loop), points 9 to 12. Its plan comes first and waits for the owner's yes.

**Where version 1 had left the loop.** It was presented as a new method, and nobody called it a departure. That was a mistake.

| | The agreed loop | Version 1, 28 December |
| --- | --- | --- |
| Labeling | A small batch of new images in each round, with the policy that was kept last | All 18,068 training digits first, with the simple question |
| Who labels | Several judges on every image, by majority vote | One model on our own cards |
| What the writer sees | Mistakes and right answers of this batch, and the whole current policy | Mistakes and right answers from one half of the training digits, and only what was kept for that pair of digits |
| What the judge gets | The image, the simple question and the whole graph. Or the questions of the tree, one at a time | Six similar labeled digits beside each digit in doubt, and only the lines of its pair. The tree in the same way |
| What decides | Each change by itself, on validation images | All picked texts of a round together |

**What the owner had asked for by 28 December 2026.** It counts for the loop as well:

- More recall and fewer false alarms, both at once and said openly, for the graph and for the tree. That was the goal from the beginning.
- One standard algorithm, the same for every model and every use case.
- The nodes and the relationships of the graph are its rules. What the program adds by itself is not part of the graph.
- Every learned rule is one change of the graph: a node, an edge, or a split into a new node.
- The tree learns simple yes/no questions that lead to a fixed outcome. The document has to cover both, with pros and cons, and with the information gain of each.
- Terms with one clear meaning, and a review of the whole design before anything runs.
- The graph is more than repairs. It also learns what tells two labels apart where the model is right already. It builds on the simple question and has to help.
- The natural groups of a task are its headings. For digits these are the ten digits and what lies between them, for AI photos themes such as medical exceptions.
- What a change may cost is a fixed number of images in 1,000, not a share. In 1,000 images of any digit, one change may cost at most 5 more misses, and the whole graph or tree at most 10. False alarms are held to a matching limit.
- An agent plans the changes. It proposes and never approves. A fixed program does that.
- What each change repairs and what it spoils is looked at by itself.
- A validation set that is big enough for that, for the graph and for the tree.

**Questions for the plan of the loop.** Three of them have been answered since 29 December. A graph changes what the judge reads, because the whole graph is its prompt (question 1). It goes along with every image (question 9). Graph and tree start from the simple question alone (question 10).

1. What does a new node, a new edge or a split change in what the model reads?
2. Which digits accept a change, how many does it take, and what happens to a change with too few?
3. How often may the same digits decide, and what keeps chance out over all tries?
4. What takes a change away again?
5. What is a split compared with? The same split without its question can win too.
6. When does growth stop?
7. Which fresh digits prove the result in the end, and who wrote them?
8. What is a change compared with? Not with the reading that has chosen its place ([weak point 15](#same-reading)). It takes a second, separate reading of the start, in exactly the same form of the question.
9. For which answers does a line go along? Not for both kinds of its pair ([weak point 16](#one-direction)).
10. Where do the graph and the tree start? On top of the simple question, beside similar digits, or both, each with its own comparison ([weak point 17](#late-turn)).

When the owner has said yes to the plan, the steps of the loop go here. Version 1 stays above as the record of the first run.

<a id="code"></a>
## In the code

| What | Where |
| --- | --- |
| The rounds, places, choice and yes/no labels, without a model or a file | [`pair_growth.py`](../pipeline/experiment/pair_growth.py) |
| The lookup, the doubts and the six similar digits | [`look_again.py`](../pipeline/experiment/look_again.py) |
| What the writer is told and may say, and its limit | [`pair_writer.py`](../pipeline/experiment/pair_writer.py) |
| One request to the model, with a line or a question | [`pair_judge.py`](../pipeline/experiment/pair_judge.py) |
| The check on the validation digits, the files of nodes and edges, the records | [`pair_records.py`](../pipeline/experiment/pair_records.py), with `recall_fpr_rule` in [`pipeline/experiment`](../pipeline/experiment/__init__.py) |
| A whole growth, and the final digits | [`run_pair_growth.py`](../scripts/run_pair_growth.py), [`run_pair_final.py`](../scripts/run_pair_final.py) |
| The studies | `mnist-qwen4-looks` and `mnist-qwen4-growth` in [`studies.json`](../scripts/studies.json) |

The records and options are in the [technical reference](TECHNICAL-REFERENCE.md#pair-growth), the reasons for the method in the [plan](COORDINATION.md#branch-growth). A [test](../tests/test_growth_algorithm.py) compares the numbers in "One round" with the code. Whoever changes the method changes this page with it.

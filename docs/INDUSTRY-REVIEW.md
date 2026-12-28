# How others grow rules from mistakes: an industry review

**28 December 2026, for discussion.** RUSH grows a graph and a tree from a model's own mistakes. The owner wants one standard way to do that, the same for every model and every use case, before the next model starts. This page shows how other groups and companies do it, in about 55 papers and reports, most of them from May to December 2026.

It is input for the new growth method and not a method of its own: the Codex session drafts that, and the owner settles it. How RUSH grows today is described in [docs/GROWTH-ALGORITHM.md](https://github.com/attdobi/RUSH/blob/claude/project-thread-wr0z11/docs/GROWTH-ALGORITHM.md), which comes with [pull request 93](https://github.com/attdobi/RUSH/pull/93). "The first run" is the one on that page: Qwen 4 on handwritten digits, 28 December 2026, record `study-20261228T103436-96e028`. Only its training and validation counts are used here, not its final digits. Nothing was run for this page, nothing was spent, and the frozen method stays as it is.

[In short](#in-short) · [How they grow](#methods) · [How they accept a change](#tests) · [Can the same digits decide again?](#reuse) · [Does the text matter?](#neutral) · [When the start is already strong](#strong-start) · [The seven open questions](#questions) · [What does not fit RUSH](#misfit) · [The sources one by one](#sources) · [How this was read](#reading)

<a id="in-short"></a>
## In short

1. **The methods closest to ours change one named thing at a time and can take it away again.** GraphSkillAA, GRASP and RACE add, change or remove a single node, skill or rule, or a few that belong together, and look at what that repairs and spoils. That is what the owner asks for: each learned rule is a node, an edge or a split. RUSH judges all texts of a round together and never takes one away. Of the three questions that the tree kept that way, only one would have passed alone.
2. **"Keep it if the score goes up" is still the most common check, and it lets chance in.** GEPA, VISTA and SkillOpt work this way, and ERGO keeps the best score at the end. In the tests of PACE, 30 to 42% of the changes kept like that were no real gain, and 72 to 100% where there was nothing to gain.
3. **One paper fits our problem almost exactly: REUSE, from Purdue, September 2026.** One fixed set decides over many rounds, the writer hears only "kept" or "refused", and the test is the one RUSH already uses. What RUSH lacks is a stricter level for every further try. By our own arithmetic one change then needs 8 to 13 clean repairs instead of 5, and more once another change has been kept.
4. **A new branch has to beat the old leaf without the question,** and that leaf goes on learning from its counts. J.P. Morgan grows trees this way. RUSH makes this comparison only at the very end. In the first run, turning the branches around without any question explains 16 of the 21 right answers that the tree added in validation.
5. **Nobody starts where we start.** Beside six similar digits Qwen 4 is already right on 98.4% of the validation digits. GRASP started at 41%, GraphSkillAA with its main model at 28 to 68%. Of the studies that started at 93% or more, most gained about two points or less, and some lost. So a small gain is what one should expect.
6. **Similar labeled examples are hard to beat.** The rules that ERGO learned and 20 plain examples both end at 85.6% on average. On Jev, the most similar examples brought 6 to 11 points in one study, while the best of six optimizers brought 5.3 in another. "Similar digits alone" is the right bar for the graph and the tree, and a high one.
7. **A gain alone does not show that the content of a text helped.** In a study by AWS and HSBC, rule files drawn at random helped a code agent as much as well-chosen ones. In a study on pictures the right note did best. Two lines of our graph said different things and changed the same four digits. A line that says nothing in particular, read beside the others, would show the difference.
8. **Too few cases means "not settled", not "useless".** The eight lines that our graph tried changed 21 answers in all, fewer than three each on average. No careful test could have accepted one of them. What helps is more cases that a change can reach, and fewer changes at once. That would not have saved these eight, though: together they repaired 10 answers and spoiled 11.

**Words on this page.** A *change* is one line in the graph or one question in the tree, or what stands for it elsewhere. It *repairs* an answer that was wrong without it and *spoils* one that was right. *Clean* repairs are repairs with nothing spoiled. A branch is *turned around* when it gets the other label because the model was mostly wrong there in training, which takes no question. What was measured and what we suggest are kept apart throughout.

<a id="methods"></a>
## How they grow

| Method | What grows | Where a change comes from | What lets it in | Taken away again | Cost |
| --- | --- | --- | --- | --- | --- |
| **RUSH today** | A graph of pairs, a tree of questions | Up to eight mistakes and eight right answers of one pair | Best of three on the other training half, then all texts of a round together on 8,210 digits | No | One request to the writer for each pair or branch |
| **[GraphSkillAA](https://arxiv.org/abs/2609.20455)**, Nanjing University, September 2026 | A graph of skills | A failure beside similar successes, traced to a node, an edge or a missing node. "No change" is an answer too | Each group of changes alone on the cases it touches, then the merged graph on all cases | Refused groups are rolled back. Deleting is optional | 2.1 to 3.9 times SkillOpt |
| **[GRASP](https://arxiv.org/abs/2605.29668)**, TU Munich and Microsoft, May 2026 | At most ten skills, none at the start | Failures grouped by cause, four proposals for each 48 cases | One change alone on 36 earlier cases, half of them wrong before: a net gain, and no more broken than now | Yes. Add, modify and remove are the three moves | 411 calls to check each batch |
| **[RACE](https://arxiv.org/abs/2612.03366)**, Shanghai Jiao Tong University, December 2026 | A playbook of rules | Runs of the same case that part ways | One change alone, if this one case then goes better | Yes. Each rule gets its value by leaving it out | 25 to 38% longer than ACE |
| **[SkillGraph](https://arxiv.org/abs/2605.12039)**, Alibaba and two universities, May 2026 | A graph of skills, and the model itself | Failed runs, and how often each node was used and helped | No check. Fixed limits on these counts decide | Yes. A node that rarely helps is retired, an unused edge fades | $3.30 for two graphs |
| **[Procedural Graphs](https://arxiv.org/abs/2609.09153)**, Google and two universities, September 2026 | A graph of steps, from nothing or from an expert's draft | Failed runs beside good ones | The whole new graph, if as good or better on 20 to 1,000 validation cases | Yes. Nodes and edges are added or deleted | No sum given |
| **[SkillOpt](https://arxiv.org/abs/2605.23904)**, Microsoft and others, May 2026 | One skill document | Batches of runs, up to four small edits at a time | The edits of a step together, if the score on 18 to 200 cases rises | An edit may delete | 0.6 to 46 million tokens for each point |
| **[GEPA](https://arxiv.org/abs/2507.19457)**, UC Berkeley, Stanford, Databricks and others, ICLR 2026 | A pool of whole prompts | Three cases, with all that the model did on them | The whole prompt, if better on these three. The best average on validation wins at the end | Whole prompts only | 1,839 to 7,051 calls |
| **[VISTA](https://aclanthology.org/2026.acl-srw.8/)**, UC Berkeley, Huazhong University and others, July 2026 | A tree of prompt versions | Three guesses at the cause, one rewrite for each | The whole prompt: best of three on eight cases, then validation | No | $0.20 to $6 for a run |
| **[ERGO](https://arxiv.org/abs/2607.20497)**, AWS, July 2026 | Rules inside one prompt | 20 training cases at a time, with the confused pairs of labels named | The whole prompt. The best of ten on 100 validation cases wins at the end | No | Best after 3 to 5 rounds |
| **[Confusion-aware rules](https://arxiv.org/abs/2609.01564)**, Amazon, September 2026 | One rule for each confused pair of labels | The fewest pairs that hold 75% of the training mistakes | No check. A rule is shown only when its pair is in question | No | One text for each pair |
| **[APO-Pair](https://www.amazon.science/publications/agentic-prompt-optimization-with-visual-contrastive-reasoning-for-fine-grained-classification)**, Amazon, 2026 | One prompt for telling pictures apart | Two wrong and two right pairs of pictures | One patch alone, if as good or better on validation | A patch may delete a line | Ends after ten rounds without a gain |
| **[ClinEvolve](https://arxiv.org/abs/2612.41292)**, University of Chicago and others, December 2026 | The program of a hospital agent | Failures of 512 patients | One version on about 380 other patients: the goal at least one point better, nothing else much worse, few patients newly wrong | Goes back to an older version | No sum given |
| **[Split test](https://proceedings.mlr.press/v306/i-amoukou26a.html)**, J.P. Morgan, ICML 2026 | Decision trees on tables | Up to ten possible splits at a time | One split alone, against the leaf without it, on new cases | No | One pass over the data |
| **[SemTree](https://arxiv.org/abs/2610.13999)**, HKUST Guangzhou and Xiamen University, October 2026 | A tree of yes/no questions | New questions written for the mistakes | The question that separates the labels best, without a test | The tree is built again each time | Each question reads all cases once |

**What the table shows.** The first four after RUSH look after single objects. The five that follow judge a graph or a text as a whole, so nobody can say which part helped. ERGO and both methods from Amazon look at pairs that get mixed up, as RUSH does. Only the split test has a check that holds over the whole search.

<a id="tests"></a>
## How they accept a change

| Check | How it decides | What it promises | What was measured |
| --- | --- | --- | --- |
| **Keep if better**: GEPA, VISTA, SkillOpt | The score on the same set goes up | Nothing | In the tests of REUSE 75 of 390 kept changes were false |
| **RUSH today** | More repaired than spoiled, exact sign test at 5%, all texts of a round together | At most 5% for each decision, with up to four decisions on the same digits | It kept one round of the five that it judged |
| **[REUSE](https://arxiv.org/abs/2609.33180)**, Purdue, September 2026 | The same sign test. The level gets stricter with each round, each candidate and each change kept before | With 95%, every change kept in the whole run is a real gain | 200 rounds with up to eight candidates each on 2,000 cases, 30 runs: none of 97 kept changes was false. With 5% for each round it was 4 of 193. The gain in the end: 7.0 points, as with "keep if better" |
| **[SAGE](https://arxiv.org/abs/2609.36043)**, Peking University and others, September 2026 | The same sign test, where spoiled answers can count more. A limit on cases that break. Too few changed answers: no decision | For one decision only | In place of SkillOpt's own check: the best final score in all 20 settings, 8.7 points more on average |
| **[PACE](https://arxiv.org/abs/2606.08106)**, independent, June 2026 | A running bet on the answers that change. At 20 to 1 the change is in | For one change, also when one stops early | Hardly any false changes, with about 18% lower costs for checking |
| **[Split test](https://proceedings.mlr.press/v306/i-amoukou26a.html)**, J.P. Morgan, ICML 2026 | A running bet on each new case: the split against the leaf without it | For all splits ever tried, together | Better than the usual test on most of 12 data streams, with clearly smaller trees |
| **[TRUST](https://arxiv.org/abs/2611.10787)**, Zhejiang and George Washington University, November 2026 | A bet with a tolerance, and one budget for all rounds | Few bad changes over the whole run, if one assumes how much reuse flatters | Kept updates without a gain fell from 45.6 to 2.8%, with a tolerance of ten points. Without a tolerance nothing was kept |
| **[TAME](https://arxiv.org/abs/2611.40416)**, Tulane University, November 2026 | A margin on the average, and a limit for every category, measured from the start | The average does not fall, and no category falls far below its start | Without the margin 54 of 120 kept edits brought nothing and 7 of 10 runs fell on the way. With it no run fell |

<a id="arithmetic"></a>
### What these checks ask of one change

**This is our own arithmetic. No model was asked.** So many clean repairs does one change need before it may stay, if nothing has been kept before it:

| Check | Clean repairs |
| --- | ---: |
| RUSH today, 5% for each try | 5 |
| REUSE, one change in a round: rounds 1, 2, 3 | 8, 9, 10 |
| REUSE, three changes in a round | 9, 11, 12 |
| REUSE, eight changes in a round | 11, 12, 13 |
| PACE | 8 |
| SAGE at 5%, if a spoiled answer counts double | 8 |
| Split test, first branch of a tree: 1, 3 or 10 candidates | 9, 11, 13 |
| Split test, tenth branch on the level below | 18, 20, 22 |

- **REUSE is counted as published.** Half of its level decides. The other half pays for a lower limit on the gain of the whole run. Without that limit each of its numbers here is one lower.
- **Every kept change makes the next one dearer in REUSE.** After a first one it asks for 11 and 13 clean repairs in rounds 2 and 3 with one change a round, and for 17 and 19 with eight.
- **Spoiled answers cost extra.** At 5% a change with one spoiled answer needs 7 repairs and one with two needs 9. In the first round of REUSE with eight changes it is 14 and 16.
- **In digits:** `docs/GROWTH-ALGORITHM.md` counts how many validation digits a good line needs at 5%. Judged alone in the first round of REUSE it needs 1.5 to 1.7 times as many, beside seven others 2.1 to 2.2 times, and in round 3 beside seven others 2.6 to 2.9 times. That page counts 30,000 free digits to judge by, if half of QMNIST's writers are kept for the final test. That is enough for 0 and 6 in all of these cases. For 2 and 7 it is not, even with a single change in the first round, which takes about 32,000. The 42,000 that are left if only one writer in five is kept would do for that.
- **The first run by these rules:** against the old answers the tree's first question, on 0 and 6, repaired 14 and spoiled none. That passes every check in this table as a first change. Its other two, 5 to 1 and 4 to 1, pass none, and neither does any line of the graph.
- **The same questions against their branch turned around,** which is how the split test would compare them: on 0 and 6 turning repairs 18 answers without any question and spoils 7. Where the two differ, the question is right 7 times and turning 4 times, and that passes no check. The question on 2 and 7 does better with 5 to 0, which is enough for today's check only. The one on 5 and 6 does no better than turning, with 0 to 1.

<a id="reuse"></a>
## Can the same digits decide again?

**Not with an ordinary test. With the right bookkeeping, yes.**

- **A test is honest for one change, on digits that had no part in writing or picking it.** For the next change on the same digits it is not, because by then their answers have shaped what is tried next. PACE counts for one change only, and the split test needs new cases for every step.
- **TRUST lets cases come back, under an assumption:** a limit on how much the reuse flatters a change. Its authors don't say how one would measure that limit. Assume just one point, allow no tolerance, and a change has to gain more than two points. Counted over all validation digits RUSH has 1.6 points left. Counted over the digits in doubt there is more room, but nobody knows the limit there either.
- **REUSE needs no such guess.** If the writer hears nothing but "kept" or "refused", only so many histories are possible, and the level is divided among all of them. RUSH nearly meets the condition already: the writer sees training mistakes, never validation digits. TAME builds on the same result.
- **But our 8,210 validation digits are partly used up.** People have looked at them rule by rule, and what they saw goes into the new method. That is more than "kept" or "refused".

**Reading one digit twice is a second problem.** A model changes some answers by itself: Qwen 4 read the same 500 digits three times and got [477, 478 and 475 right](../EXPERIMENTS.md#qwen-4-first-part). A change that was kept because of a lucky reading leaves that lucky reading as the bar for the next one. GRASP therefore reads both sides again, with and without the change. ClinEvolve ran its unchanged agent once more and found 9.7% of the patients newly wrong, against 10.1% after all its repairs. Without that second run the repairs would have looked harmful.

<a id="neutral"></a>
## Does the text matter, or only that there is one?

Two lines of the first run, both on 2 and 7, said different things and changed exactly the same four digits. That may be chance. But others have seen something like it, with a control that RUSH doesn't have: another text in place of the right one.

| Study | No text | Another text | The right text |
| --- | ---: | ---: | ---: |
| [FieldGuideRAG](https://arxiv.org/abs/2610.40971), birds in pictures, Qwen3-VL | 62.9% | 63.6% with a general sentence about the same look-alikes, 59.5% with a note on another species | 65.1% |
| [Rule files for a code agent](https://arxiv.org/abs/2604.11088), AWS and HSBC, May 2026, 58 tasks | 50.0% | 63.8% with files drawn at random | 63.8% |
| [Hints for repairing code](https://arxiv.org/abs/2607.12962), Yıldız Technical University, July 2026, small models, 40 tasks | 7 solved | 12 solved with a hint of the same form without content | 10 solved |

- **On pictures the content did count in this study.** The right note did best, and a note on another species did harm. Each was tested against no note at all. The 1.5 points between the right note and the general sentence were not tested, and a second model gained nothing from the right note.
- **But a gain on pictures can have little to do with the picture.** In [VisionSI](https://arxiv.org/abs/2611.39061), University of British Columbia and others, November 2026, GEPA gained 7.3 points on average with three vision models. With blurred pictures 3.8 of them were still there. One of its prompts gave "metal" as an example answer, and the model kept saying that.
- **The other two are small,** and no single difference in them is beyond chance. But all seven kinds of rule files did better than none, also shuffled ones and ones for another field. Of 18 rules tested one by one, the three that helped all said what *not* to do, and the four that did harm all said what to do.
- **A loose check lets empty texts in.** In [a study of decision models](https://arxiv.org/abs/2611.39712), Jev among them, a check without a smallest gain passed 12 of 53 changes that had no content. Its author advises to compare every change with a text of the same length that says nothing.
- **Whoever has to say yes or no sees gains where there are none.** Models were shown lucky runs of a code change that does nothing. All nine setups claimed a gain more often when they were told to improve the score and had to decide than when they could leave it open: Claude Opus 4.5 in 96 instead of 16% of the cases, Claude Opus 5 in 21 instead of 0% ([source](https://arxiv.org/abs/2612.02507)).
- *Suggestion.* Read one line that says nothing in particular beside the picked ones, on the same digits. As long as a picked line is not clearly better than that, nobody can say that its content helped. For a question, the branch turned around is this control. And counts accept a change, never a model's opinion.

<a id="strong-start"></a>
## When the start is already strong

| Study | Start | Result |
| --- | ---: | --- |
| RUSH, Qwen 4 beside six similar digits, 8,210 validation digits | 98.43% | Graph: nothing kept. Tree: 98.68%, on the same digits that decided. Turned around without a question: 98.62% |
| [Headroom study](https://arxiv.org/abs/2611.01135), reading contracts | 97.7% | 97.7%. A freer search ruined one run of three |
| [GEPA, checked by authors at Meta and Microsoft](https://arxiv.org/abs/2610.09239), school math | 95% | 6.2 points more by its own 16 cases, 0.9 points less in truth |
| [GEPA's tool for code agents](https://gepa.dev/blog/2026/02/18/automatically-learning-skills-for-coding-agents/), Claude Sonnet 4.5 on about 60 tasks in each of two code bases | 94.8%, 100% | 100%, 98.5% |
| [MYOPIA](https://arxiv.org/abs/2610.21573), Qwen-VL on MNIST | 94.4% | 89.2% with descriptions of the digits, 29.3% through a tree of questions |
| [Six optimizers on Jev](https://arxiv.org/abs/2612.23206), CLINC150 | 93.3% | 94.9% at best, on fresh cases |
| [ERGO](https://arxiv.org/abs/2607.20497), against 20 plain examples, on CLINC150 and film reviews | 93.0%, 93.2% | 94.4%, 92.8% |
| [GraphSkillAA](https://arxiv.org/abs/2609.20455), reading documents with Gemini 3.5 Flash and Qwen3.8 Flash | 92.8%, 93.5% | 95.0%, 95.0% |

- **Most changes do harm from there.** From an already good prompt only 5% of the rewrites helped on one task, and on another only 5% helped by more than two points ([source](https://arxiv.org/abs/2610.09239)).
- **Four kinds of optimizers on eight tasks** brought no significant gain on strong reasoning models ([source](https://arxiv.org/abs/2611.01135)). Its authors ask first *what* is missing. Words can repair a misread task. They cannot repair what the model does not see or know.
- **A cheap look comes first.** Authors at AWS and HSBC try 10 to 20 candidates. If the best gains less than two points, they stop ([source](https://arxiv.org/abs/2604.14585)). In 72 runs 49% ended below the prompt that nobody had tuned.
- **A strict check costs something too.** Simply taking the best validation score won 47 of 77 comparisons in the headroom study, the strict check 37. In the study by authors at Meta and Microsoft no check beat "keep if better" over whole runs. A careful check makes what is kept believable. It doesn't find better rules.

**What others do when mistakes are rare:**

- **They test a change only where it can matter.** GRASP takes 36 cases, half of them wrong before. GraphSkillAA takes the cases that used the node. For RUSH this means that more digits help only through those in doubt, and the lookup finds them without asking a model twice.
- **They let one rule cover more.** One of ERGO's rules repaired 25 test questions or more. Amazon writes rules only for the few pairs that hold 75% of the mistakes.
- **They try fewer things.** Every further candidate makes an honest level stricter: with eight in a round instead of one, a change needs 11 clean repairs instead of 8 by REUSE's rule.
- **They leave it open.** SAGE and GraphSkillAA change nothing when the evidence is thin. PACE goes on reading until it is clear.

<a id="questions"></a>
## The seven open questions

These are the questions that `docs/GROWTH-ALGORITHM.md` leaves open for the new method. "Suggestion" is what we bring to the draft, and nothing of it is decided.

**1. What does a node, an edge or a split change in what the model reads?**

- *Measured.* In the graphs that helped, the model reads the chosen nodes, and edges decide what comes along. GraphSkillAA lost 9.4 points on average when its nodes no longer said when they apply and what to avoid. In Google's Procedural Graphs the edge itself holds that text. Without edges its main model lost 1 to 5 points and a small one next to nothing. In [FieldGuideRAG](https://arxiv.org/abs/2610.40971), edges learned from the lookup's own mistakes choose which four species are compared, and the right one was among them in 83.0% of the cases instead of 80.6%. In [ReCoG](https://arxiv.org/abs/2610.31282) an edge holds what tells two things apart. With such edges the model found the right one in 86.3% of the cases on one set, with a description of each thing by itself in 41.8%.
- *Suggestion.* Each kind of change gets an effect of its own. A node is a text with the condition for it. An edge decides which labels are compared or which labeled digits go along. A split sends a digit on. What changes no answer may be drawn, but it doesn't count as learned.

**2. Which digits accept a change, how many does it take, and what happens to a change with too few?**

- *Measured.* The answers that change count, not the size of the set. GRASP ended at 82.3% with 16 cases in its check, at 88.8% with 36 and at 86.5% with 72. With only wrong cases in it, the check brought 80.2%. SAGE and GraphSkillAA leave everything as it is when the evidence is thin.
- *One study disagrees.* In [rule files for a code agent](https://arxiv.org/abs/2604.11088) two of five pairs of rules acted differently together than alone, and its authors warn against judging single rules. In RUSH a digit gets the text of one place only, so texts of different places can't get in each other's way. Several lines on the same pair can, so a new one has to be read together with those already kept.
- *Suggestion.* Count every text by itself, which costs RUSH no extra request, because each digit gets the text of its own place only. Allow a third outcome, "not settled". If more digits are to be added until it is clear, the test has to be made for that, like the running bets. A sign test that is repeated with more digits is not. And before the writer is asked, count whether a place could pass at all if every mistake in reach were repaired.

**3. How often may the same digits decide, and what keeps chance out over all tries?**

- *Measured.* See [above](#reuse). REUSE kept no false change in 30 runs and ended as high as "keep if better".
- *Suggestion.* One budget of 5% for the whole run, divided over rounds and texts before the start. Fewer texts, each with more cases, are worth more than many small ones. And the digits that decide should be ones that nobody has looked at.
- *Open.* REUSE lets in at most one change a round. In RUSH the places don't share digits, so several could perhaps be judged at once. The paper does not cover this. Until somebody has shown that it holds, all places share the one 5%, and none gets a level of its own.

**4. What takes a change away again?**

- *Measured.* GRASP lost 8.6 points when it could only add. RACE left out a third of its rules, the ones it valued least: two tasks lost 0.7 and 1.5 points, the third gained 9. SkillGraph retires a node that was used 20 times and helped in fewer than 15%, and merges two that share 85% of their neighbors.
- *Suggestion.* Taking a text away, or joining two into one, is a change like any other and passes the same check. After each round, the digits of a place are read once without one of its kept texts.

**5. What is a split compared with?**

- *Measured.* J.P. Morgan compares it with the leaf as it is, and that leaf goes on learning from its counts. Statistics from before the leaf was made don't count. In RUSH's first run two of the four picked questions added nothing to what turning the branch around brings by itself.
- *Suggestion.* First let a branch follow its counts, as a step of its own. Then a question has to beat that, at the decision itself and not only at the end. This asks much more of it. By our arithmetic the question on 0 and 6 would need about 67,000 validation digits to prove itself that way, and about 4,000 against the old answers. The split is judged as a whole. Judging each of its two sides alone would take far more digits.

**6. When does growth stop?**

- *Measured.* After two steps without a gain or eight in all ([TypeSafe's guide](https://docs.typesafe.ai/cookbooks/question_tuning) for Jev), after ten rounds without a gain (APO-Pair), or after a fixed number of passes. Few changes survive: one to four in a run of SkillOpt, five of ten rounds in one of Google's graphs, about three in 200 rounds of REUSE.
- *Suggestion.* Fix it before the start. "No place has enough mistakes in reach to pass" is a good reason to stop.

**7. Which fresh digits prove the result?**

- *Measured.* The score on the cases that decided is too high, by 13 to 20 points with 16 of them and by 1 to 5 with 256. Reading start and end once on 64 untouched cases removes this on average, and a gain of a few points takes a few hundred ([source](https://arxiv.org/abs/2610.09239)).
- *Suggestion.* As today, but on digits that no model and no person has seen: similar digits alone, the turned-around control, the graph and the tree, all on the same ones. Gains far below one point take thousands of digits.

<a id="misfit"></a>
## What does not fit RUSH

- **A list of likely causes written by hand.** Adding it brought VISTA 59.8 points, all its other parts together 14. RUSH starts from the simple question, without rules written by people.
- **A start that is already tuned.** GraphSkillAA grows its graph from an optimized document. Our graph and tree start empty.
- **Wide tolerances.** TRUST allows ten points of loss. All that is left to gain in RUSH is 1.6.
- **Ties count as success** (APO-Pair, Procedural Graphs). On our digits most texts change next to nothing, so most would stay.
- **One case as the judge** (RACE).
- **Rewriting the whole text** (GEPA, ERGO). No change can then be traced to a node or an edge. In ACE's tests one such step shrank 18,282 tokens to 122, and accuracy fell from 66.7 to 57.1%.
- **A tree that every picture has to pass.** In MYOPIA such trees lost to the plain question in all 12 comparisons, and one wrong turn loses the right label for good. RUSH asks questions only where an answer is in doubt, and that should stay.
- **Learning from the model's reasons.** GEPA and GRASP read them. A decision model such as Jev gives none, so a place has to follow from the pair or the branch.
- **Training the model itself** (SkillGraph, and [a moderation system at Meta](https://arxiv.org/abs/2609.22094)). RUSH keeps the model as it is.

<a id="sources"></a>
## The sources one by one

### Growing

**GraphSkillAA** ([paper](https://arxiv.org/abs/2609.20455), September 2026). The closest relative of what the owner asks for. A node says when it applies, what to do and what to avoid. An edge says that one node needs or supports another. When the model fails, the teacher compares the run with similar successes and names the node or edge at fault. If the model just slipped, or if the evidence is thin, nothing changes. Changes that belong together form one group. The first gate reads the touched cases again, and more have to be repaired than are broken or still wrong, with one more try. The second gate reads all cases with the merged graph, and if that is no better, the whole round is undone. On three tasks GPT-5.6 rose from 72.5, 42.2 and 87.7% with a flat document to 81.5, 66.7 and 91.2%. Without tracing the fault it lost 8.3 points on average, without the first gate 4.9.

*Take over:* every text has a place, a condition and something to avoid. What is checked together is undone together. *Open:* both gates use cases that the teacher learns from, and neither asks about chance. After merging, 3 to 10% of the cases outside the first gate broke.

**GRASP** ([paper](https://arxiv.org/abs/2605.29668), May 2026). It starts empty, like our graph, and never holds more than ten skills. One change is tried on 36 earlier cases, and the library without the change reads them again as well. It let in 16% of its proposals. An open model rose from 40.6 to 88.8% on a clinical test. Without the check it ended at 63.5 or 40.1%. When the check was paid for but its verdict ignored, it was 70.8 or 67.2%.

*Take over:* the right cases in the check, "remove" as a move, a fresh reading on both sides, a limit on the number of rules. *Open:* no test against chance. The change let in is typically three repairs ahead, and three out of three come up by chance in one of eight cases.

**SkillGraph and HiSkill** ([SkillGraph](https://arxiv.org/abs/2605.12039), May 2026; [HiSkill](https://arxiv.org/abs/2607.25853), July 2026). SkillGraph has the clearest rules for nodes and edges. A node is split when it was used ten times and helped in 15 to 40% of them, and retired when it was used 20 times and helped in fewer than 15%. Two nodes that share 85% of their neighbors are merged. An edge appears when two nodes helped together twice, and fades when it is not used. The same skills as a plain list did 3 and 12 points worse, a graph that no longer changes 15 and 14. HiSkill builds its graph once and doesn't grow it.

*Take over:* counts for each node, and limits for splitting, merging and retiring that are fixed before the start. *Open:* limits on counts are no test, and the model was trained along with the graph, so its share is unclear.

**Procedural Graphs** ([paper](https://arxiv.org/abs/2609.09153), Google and two universities, September 2026). An edge leads from one step to the next and says when it applies, how to go on and what to avoid. The model gets only the edges within two steps of where it stands. With the whole graph it did worse on all three tasks, on one of them even worse than without any graph (54.5 against 72.6%, and 81.5% with the part). Each round adds or deletes nodes and edges, and the new graph stays if it is as good or better in validation. Grown from nothing it brought 66.3% instead of 58.8% on one task, while a graph that was written in one go brought 55.4%. On another task an expert's graph lowered the result from 87.5 to 58.9%, and growth repaired it to 92.9%.

*Take over:* only the part of the graph that fits the case goes to the model, as in RUSH. A graph can start empty, and one written by hand can do harm. *Open:* ties stay and nothing asks about chance. With 20 validation cases one or two of them decide, as the authors say themselves.

**RACE and ACE** ([RACE](https://arxiv.org/abs/2612.03366), December 2026; [ACE](https://arxiv.org/abs/2510.04618), Stanford, SambaNova and UC Berkeley, October 2025). ACE writes lessons into a list, merges near copies and checks nothing. It still gained 10.6% on agent tasks and 8.6% on finance. RACE asks what each rule is worth by leaving it out. The marks "helpful" and "harmful" that the model itself gives were no reliable guide. The playbooks came out 56 to 63% shorter than ACE's.

*Take over:* value a kept text by leaving it out. *Open:* on which digits. The ones that let it in flatter it.

**ERGO and confusion-aware rules** ([ERGO](https://arxiv.org/abs/2607.20497), July 2026; [Amazon](https://arxiv.org/abs/2609.01564), September 2026). Both work on confused pairs of labels. ERGO's rules reach far: one mistake about a company became a rule that repaired 25 test questions or more. Over eight tasks it ended level with 20 plain examples, DSPy and GEPA (85.4 to 85.7%), but varied a little less from run to run. At Amazon a rule for each pair did better than a rule for each label (76.7 against 74.8), and with the pairs' labels as candidates the score on products rose from 66.7 to 76.7.

*Take over:* pairs are the right place to look, and a few hold most mistakes. In RUSH 0 and 6, and 2 and 7, hold 89 of the 225 in reach. One rule for several pairs with the same cause would collect more evidence than one for each. *Open:* whether such a rule exists for digits.

**GEPA** ([paper](https://arxiv.org/abs/2507.19457), version 2 of 2026). The best known of these methods, and the one that all others compare with. Two prompts with the same origin can be merged, which helped one model by 1.1 points and cost the other 2.5. In practice [Decagon](https://decagon.ai/blog/optimizing-gepa-for-production) does best with 20 to 100 examples. 500 made the prompts longer and the result 2% worse.

*Take over:* nothing beyond what RUSH has: the writer sees the mistakes themselves. *Open:* GEPA can't say which sentence of a prompt helped, and that is the owner's question.

**VISTA** ([paper](https://aclanthology.org/2026.acl-srw.8/), July 2026; [another paper of the same name](https://arxiv.org/abs/2607.02995) is about image models that disagree). It guesses the cause first and writes the change second, and the record shows which guess led to what. From a faulty prompt it reached 87.6% on school math where GEPA fell from 23.8 to 13.5%. With the fault repaired both ended at about 87%. One seed, 50 cases to learn from and 50 to decide.

*Take over:* the cause goes on record with every text, as RUSH does, and results are counted by cause.

**SkillOpt** ([paper](https://arxiv.org/abs/2605.23904), May 2026). It was best or level in all 52 comparisons, 23.5 points above no skill at all on average with GPT-5.5. Between one and four edits were let in during a whole run. When the writer no longer saw its refused edits, results fell by 1.6 to 4.6 points.

*Take over:* few good changes are normal, and the writer should see what was refused, as in RUSH. *Open:* its own check let up to 45.6% of the solved cases break, as SAGE found.

**ClinEvolve** ([paper](https://arxiv.org/abs/2612.41292), December 2026). Its limits were fixed beforehand: the goal at least one point better, other goals at most one to three points worse, new mistakes at most five points above a rerun of the unchanged agent. Mistakes against the treatment guidelines fell from 32.6 to 23.3% on 2,389 locked patients. Without the limits and the archive of versions the gain was larger, 13.6 points, but 18.7% of the patients were newly wrong. For two of three goals the limits let nothing in, and the authors report that as a result.

*Take over:* the unchanged version runs again as the measure of noise. "Nothing passed" is a result.

### Pictures

**APO-Pair** ([publication](https://www.amazon.science/publications/agentic-prompt-optimization-with-visual-contrastive-reasoning-for-fine-grained-classification), Amazon, 2026). The writer sees wrong and right pairs of pictures side by side. When it also saw a list of its refused patches, it went through 8 versions instead of 2 on one set and 18 instead of 7 on another, and the scores rose from 0.649 to 0.708 and from 0.463 to 0.591.

*Take over:* the refused texts with their results, which RUSH has. *Open:* the paper doesn't say how many runs that was, and ties count as success.

**FieldGuideRAG and ReCoG** ([FieldGuideRAG](https://arxiv.org/abs/2610.40971), University of Memphis, October 2026; [ReCoG](https://arxiv.org/abs/2610.31282), Chung-Ang University, October 2026). Two graphs for telling similar pictures apart. FieldGuideRAG has a control that few others have: a note on what sets two species apart lifted Qwen3-VL from 62.9 to 65.1%. But a general sentence about the same look-alikes already brought 63.6%, and a note on another species pulled it down to 59.5%. All three were tested against no note, not against each other. Qwen2.5-VL gained nothing from the right note. ReCoG got 85.0 of its 86.3% with edges to the two nearest neighbors only, in 26 calls instead of 190.

*Take over:* [a line that says nothing in particular](#neutral) as a control, if the owner wants it. Edges only where labels are really confused. RUSH drew 43 of the 45 pairs at once. *Open:* whether a second model gains from the same line.

**A writer that sees many pictures** ([BLPO](https://arxiv.org/abs/2602.11340), Meta, February 2026, revised in August). Judges of generated images. A writer that gets more and more pictures at once writes worse prompts, so the pictures are first put into words, by a prompt that is tuned as well. With that, 10 to 15 mistakes at a time worked best. On unsafe images the score of a Qwen judge rose from 0.65 to 0.80.

*Open:* our writer gets up to 16 pictures at once. Nobody has checked whether fewer would do better.

### Trees

**Split test** ([paper](https://proceedings.mlr.press/v306/i-amoukou26a.html), J.P. Morgan, ICML 2026). A candidate split runs beside the leaf without it. Both predict each new case before its label is known, and a bet on the difference grows or shrinks. The levels are fixed before the first case. They add up to 5% over all splits that will ever be tried, so deeper and later splits have to be clearer. A split that failed is not tested again. No language model is involved.

*Take over:* the comparison with a leaf that goes on learning, and one budget for the whole tree. *Open:* it needs new cases all the time, and our free digits end at about 50,000. On a set that is read several times its promise does not hold.

**SemTree** ([paper](https://arxiv.org/abs/2610.13999), October 2026). Questions with yes, no and unknown, in the main test answered by Jev. The tree is built from the judge's own answers. It reached 67.7% where Jev got 68.2% by being asked directly. A tree built for another judge fell to 47.9% with Jev. Eight new questions written for the mistakes brought 3.3 points: 975 answers repaired, 701 spoiled.

*Take over:* the way to grow is shared, the tree itself belongs to one model. "Unknown" as a third answer. In RUSH a question that doesn't apply is answered with no, and for two of the four picked questions no stands for the other label. *Open:* no test against chance.

**MYOPIA** ([paper](https://arxiv.org/abs/2610.21573), DFKI and others, October 2026). Trees against the plain question on pictures, digits included. The models knew the features by name but often did not see them in the picture. Describing the digits lowered all three models on MNIST (91.5 to 86.4%, 94.4 to 89.2%, 59.3 to 40.2%), as [sentences written by hand](DESIGN-priors-and-fundamental-rules.md#hand-written-hints) did in RUSH.

*Take over:* no descriptions of what the model already knows.

### Accepting a change

**REUSE** ([paper](https://arxiv.org/abs/2609.33180), September 2026). Two conditions: the set that decides had no part in the search, and nothing but the decision goes back to the writer. Then the level for one candidate is 5% divided by the round, by the number of changes kept before, and by all histories that could have led there. Half of it decides, and the other half pays for a lower limit on the gain of the whole run. A plain correction for all tries kept everything safe too, but gained only 2.4 points instead of 7.0.

*Take over:* the level, and the rule about what goes back. *Open:* tested on programs for tables. The proposals came from a language model, but no language model was judged, so changing answers were no issue.

**SAGE and PACE** ([SAGE](https://arxiv.org/abs/2609.36043), September 2026; [PACE](https://arxiv.org/abs/2606.08106), June 2026). SAGE changed nothing in SkillOpt but the check. Of its 8.7 points, 6.2 came from comparing case by case and 2.5 from the test. PACE reads case after case and stops as soon as it is clear.

*Take over:* the case by case count, which RUSH has, for each text alone. *Open:* neither covers a whole run.

**TRUST, TAME and Statistical Gödel Machines** ([TRUST](https://arxiv.org/abs/2611.10787) and [TAME](https://arxiv.org/abs/2611.40416), November 2026; [the third](https://arxiv.org/abs/2510.10232), first version October 2025). All three look at a whole run and not at one decision. TAME adds a limit for every category and measures it from the start. Measured from the version before, small losses add up without anybody noticing. The strictest forms are safe but slow: in TRUST's tests two variants of the third let in three updates in all runs together.

*Take over:* a limit for every digit, measured from the start. RUSH checks the average of the ten digits, against the step before and against the simple question. *Open:* TAME's margin needs far more cases than we have when the start is at 98.4%.

**Two studies of the winner's curse** ([authors at Meta and Microsoft](https://arxiv.org/abs/2610.09239), October 2026; [Harvard and MIT](https://arxiv.org/abs/2612.35155), December 2026). The best of several candidates looks better than it is. In the second study by about four points at each step. There each half of the cases picks a winner and the other half checks it. This way 64 to 84% of the kept edits were real gains, with a single check half 46 to 58%. RUSH has seen it too: on the training digits that picked them, the eight lines of the graph repaired 25 answers and spoiled 6, and in validation 10 and 11.

*Take over:* the best of three has to be measured on digits that did not pick it, as RUSH does within a round. *Open:* halves that are used again are no longer fresh. In RUSH the half that picked in round 1 picks again in round 3.

### Cost, and simple searches

**Simple loops do about as well as elaborate ones.** [ReAPO](https://arxiv.org/abs/2611.36061) (UiPath) lets one agent rewrite and check, and matches or beats GEPA on most of six tasks with 2 to 7 times fewer readings. In [an audit of optimizers](https://arxiv.org/abs/2611.22605), writing prompts and keeping the best matched GEPA with 55% fewer. [BudgetAPO](https://arxiv.org/abs/2610.05671) first measures the noise with 16 calls and sizes its checks by it. At 250 calls it was first on all five models, while GEPA returned the prompt it was given in 86% of the runs. [Explore more, validate less](https://arxiv.org/abs/2610.27367) keeps 100 candidates and validates 20.

*For RUSH:* how texts are written is probably not what holds us back. How they are judged is. And a few calls that show the noise are worth having before anything is judged.

### Decision models, because Jev comes next

**[Optimizers on Jev](https://arxiv.org/abs/2612.23206)** (independent, December 2026). One sentence for each option brought 3.5 points. On top of that the optimizers brought up to 5.3, and 0.9 to 3.3 on fresh cases. Batches of 20 were needed, because three cases usually held no mistake. According to a benchmark it cites, 13% of Jev's answers change when the options change their order. A run cost $0.08 to $2.92 for Jev and $0.52 to $10.46 for the writer.

**[Rules of thumb](https://arxiv.org/abs/2611.39712)** (independent, November 2026). The most similar labeled examples were the strongest help: 6 to 11 points with equally many for every label, but only 0 to 3 with natural shares or older examples. A one-line description of each option brought 11 to 25 points where the names were vague or invented, and about nothing where they were clear. That fits [what RUSH starts from](DESIGN-priors-and-fundamental-rules.md): words add only what the model doesn't know yet. A persona, a polite phrase or capitals stayed within 2 points. With 30% wrong labels among the examples Jev lost 7. Sent twice, the same request got the same answer in 96.8 to 100% of the cases.

**[TypeSafe's own guide](https://docs.typesafe.ai/cookbooks/question_tuning)** changes one thing in each step, on 196 training and 196 validation cases, and keeps it if the error of the probabilities falls. 86.2% became 97.6% with about 5,000 requests.

*For RUSH:* Jev gives a probability, and that could show a change earlier than right and wrong. But one method for every model has to work without it. The order of the ten options has to stay the same on both sides, or be drawn alike. *Open:* all of this was measured on text.

### Companies

- **Databricks** ([MemAlign](https://www.databricks.com/blog/memalign-building-better-llm-judges-human-feedback-scalable-memory), February 2026) turns experts' remarks into guidelines and keeps the cases as examples. The judge reads all guidelines and the five nearest examples. Two to ten remarks help already, for about $0.03. The page names no check for a single guideline. People can delete a remark, and the memory follows.
- **OpenAI** has two recipes. In [the one of 2025](https://developers.openai.com/cookbook/examples/partners/self_evolving_agents/autonomous_agent_retraining) a new prompt goes in when enough graders pass it, and every version can be restored. In [the one of May 2026](https://developers.openai.com/cookbook/examples/agents_sdk/agent_improvement_loop) traces and test results become a list of suggested changes, and a person approves each before it goes in.
- **Xiaohongshu** ([CaseLaw](https://arxiv.org/abs/2611.11812), November 2026) moderates posts without any written rule. The 16 nearest of 40,000 labeled cases vote. When the policy changes, cases get new labels, and it then led the best other method by 10.7 to 18.7 points. It shows how far the bar in RUSH, similar examples alone, can carry.
- **Amazon, J.P. Morgan, Microsoft, Meta, UiPath, Decagon and TypeSafe** stand above with their methods.

<a id="reading"></a>
## How this was read

| How | Sources |
| --- | --- |
| In full | PACE, SAGE |
| Main text, without proofs and most appendices | REUSE, split test, TRUST, TAME, both studies of the winner's curse, GraphSkillAA with its appendix, GRASP, SkillOpt, RACE, ERGO, confusion-aware rules, VISTA, headroom study, [prompt optimization is a coin flip](https://arxiv.org/abs/2604.14585), SemTree, optimizers on Jev |
| Method and main results | GEPA, ACE, ClinEvolve, CaseLaw, SkillGraph, HiSkill, BLPO, ReAPO, BudgetAPO, explore more, rules of thumb, Statistical Gödel Machines, FieldGuideRAG, ReCoG, MYOPIA, Procedural Graphs, rule files for a code agent, [a study of single edits](https://arxiv.org/abs/2605.26655), [LLMT](https://arxiv.org/abs/2610.10227) |
| Opening and main numbers only | The audit of optimizers, the system at Meta, hints for repairing code, VisionSI, [false claims by research agents](https://arxiv.org/abs/2612.02507), [naive prompt optimization](https://arxiv.org/abs/2608.27266), [coding agents as optimizers](https://arxiv.org/abs/2609.26261), [error taxonomies](https://arxiv.org/abs/2602.00997), [RSIBench](https://arxiv.org/abs/2612.41450), [GEPA-Curator](https://arxiv.org/abs/2610.37651), [FEST](https://arxiv.org/abs/2606.08800) |
| Through a tool that sums up a page, so a detail may be off | APO-Pair and the pages of Databricks, OpenAI, GEPA's tool, Decagon and TypeSafe |

Most of these are preprints that nobody has reviewed yet. All numbers are the authors' own, on their own tasks, unless this page calls them our arithmetic. The Codex session has done a reading of its own and keeps its remarks in private notes, at its own wish.

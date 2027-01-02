# A tour of the RUSH web app

This page describes each part of the RUSH site, so that the "Where to start" links in the [README](../README.md#website-and-demos) work when you read the repository on GitHub. Each section says where the view sits in the menu, what to do there, its address, and which file in this repository explains it in more depth.

## Opening a view

Every view has its own address, the part after `#`. You can open it in two places.

- **Hosted site.** Each section below has an "Open on the hosted site" link. The hosted site runs the last release, which can trail `main` by a few changes.
- **Your own checkout.** Start the server as in the [README quickstart](../README.md#quickstart), then open `http://127.0.0.1:8876/web/` followed by the view's `?demo=…#…` part. That address exists only on the machine running the server, so it is not a link here.

The site holds two separate experiments. `?demo=genai` opens GenAI images (AI-generated or a real photograph?) and `?demo=mnist` opens MNIST digits (which digit is it?). An address without this part opens the one you looked at last, and the page then adds it to its address, so Back and Reload show the same one again. Each has its own starting question, results and next step, and the switch at the top of every page, **GenAI images** and **MNIST digits**, changes between them and stays on the page you are on. The menu has five items: **Overview**, **Prompt lab**, **Run**, **Results** and **Out of the box**. Results holds three pages, Findings (it opens there), Summary and Review, and the way to the [Archive](#archive). Out of the box is [every model side by side](#baseline-comparison), a page of its own with the same menu.

The pages show only the experiments that began on 22 December 2026 or later. Everything older, and one side test with made-up labels, is in the Archive.

| View | Menu | Address |
| --- | --- | --- |
| [Baseline comparison](#baseline-comparison) | Out of the box. In short: Overview, then Baselines | `zero-shot.html?demo=mnist`, `zero-shot.html?demo=genai`, `#about-baselines` |
| [The core idea](#the-core-idea) | Overview, then The core idea | `#about-rules` |
| [Graph or tree](#graph-or-tree) | Overview, then Graph or tree | `#about-graph-tree` |
| [About](#about) | Overview, then Review loop | `#about-example` |
| [Model costs](#model-costs) | Overview, then Model costs | `#about-prices` |
| [Prompt lab](#prompt-lab) | Prompt lab | `#lab` |
| [Run the loop](#run-the-loop) | Run | `#loop` |
| [Findings](#findings) | Results, then Findings (also **What we found** on Overview) | `#findings` |
| [Graduation & Escalation](#findings) | Results, then Findings for MNIST digits, its last part | `#escalation` |
| [Run summary](#run-summary) | Results, then Summary | `#summary` |
| [Adjudicate](#adjudicate) | Results, then Review | `#adjudicate` |
| [Archive](#archive) | Results, then Archive | `#archive` |
| [Technical reference](#technical-reference) | Overview, then Technical reference | `#about-details` |

## The first screen

**Two datasets to explore** stands under the title: a card for GenAI images and one for MNIST digits, each with its question. The dataset on screen says "Showing now", and a tap on the other card opens it. The rest of the page then follows that dataset.

One line below the cards says where the experiments stand for the dataset on screen: how many new images the simple question gets right, and whether a learned rule has beaten it. It is read from the study records. While a graph or tree grows, the line says which iteration it is at and how much it has kept, and changes by itself. Further down, **Two experiments, each on its own** shows MNIST and GenAI with the exact question the judges get, how many images they get right with it, what was learned since, and a link into the Prompt lab.

## Baseline comparison

**Menu:** **Out of the box** for every model, and Overview, then **Baselines** under "On this page", for the short form. **Address:** `zero-shot.html?demo=mnist` and `#about-baselines`. [Open on the hosted site ↗](https://rush.attiladobi.com/zero-shot.html?demo=mnist)

How good is a model out of the box? Zero-shot means that it gets one image and one simple question, with no rules and no examples. A graph or a tree is worth its price only if it beats that.

**Out of the box** in the menu opens every model side by side for the dataset on show, with the question, what each model got right or wrong, and how it was counted. The page is a file of its own, `web/zero-shot.html`. It has the same menu as the rest of the site, written a second time in that file, so a new entry goes into both. A test compares the two. **All models side by side** on each card of the Overview and **Zero-shot baselines** at the top of [Findings](#findings) lead there too.

**On the Overview** two cards, one for each dataset, show the best of all models and the best one that runs for free on our own cards: for digits how many of each digit they missed, for photos how many AI pictures they found and how many real photos they flagged. A model's name leads to its entry in the [Run history](#agreed-studies).

**A caution stands beside the AI photos** wherever models are shown side by side: on that page, on the card, in Findings and in the Run history. It says why the photo results are [no ranking of companies](../EXPERIMENTS.md#no-ranking-of-companies). Its words are `caution` in `web/baseline-runs.json`, and a test compares the other places with them. For the same reason the sentences on the AI photos give the range of all models and name no winner.

The cards read [`web/baseline-runs.json`](../web/baseline-runs.json), the file behind the Run history. The page of all models holds its rows in `web/zero-shot.js`, and a test compares each of them with that file.

More in this repository: [Every model out of the box](../EXPERIMENTS.md#out-of-the-box) has the result in short, and [rule 2](COORDINATION.md#baseline-request) has the request and how an answer is counted.

## The core idea

**Menu:** Overview, then **The core idea** under "On this page". **Address:** `#about-rules`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#about-rules)

"Learn the rule, not the example": hold your hand over a stove once and you learn that fire makes heat and heat damages skin, not that the blue ring causes pain. Pick one of five situations (this stove, the neighbor's stove, a turned hand, a red campfire, a blue ring with the gas off) to see how the rule learned from the example and the fundamental rule each answer it. The page states as a bet, which the experiments test, that priors like these let an AI labeler learn from a few examples.

## Graph or tree

**Menu:** Overview, then **Graph or tree** under "On this page". **Address:** `#about-graph-tree`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=mnist#about-graph-tree)

"The graph is a cheat sheet. The tree plays 20 questions." Two small pictures stand side by side, on a phone too, and show how Claude Haiku 5.5 read one real handwritten 8. On the left, one message holds the digit, the question and the whole cheat sheet, and one answer comes back. On the right, three messages follow one another, and each answer picks the next question. Under each picture stand one sentence and a link to the real drawing in the [Prompt lab](#prompt-lab). What Haiku reads lights up. On the left the whole sheet does so in the same moment and streams into the answer. On the right it is one question at a time, and the 8 flies from each answer to the next question. **Play again** starts over. When your device asks for less motion, the finished pictures stand there and nothing moves.

The pictures shorten the questions and draw the rule as grey lines. **Show the exact words** opens the full text of both ways: the question, the rule, the 27 labeled digits, the three questions and every answer as recorded, with a link to everything the model gets, word for word. Both datasets show the same digit.

More in this repository: [How the graph differs from the tree](../README.md#how-the-graph-differs-from-the-tree) has the same example and a table.

## About

**Menu:** Overview, then **Review loop** under "On this page". **Address:** `#about-example`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#about-example)

The walkthrough follows one disputed example in four steps: **Compare votes**, **Verify the label**, **Refine the rule** and **Check the impact**. Follow the decision, check the human reference, compare the revised instruction and inspect the proposed production review. Switch demos to change the example. The walkthrough is illustrative. It cannot change a label, approve a release or start a paid run.

The Overview also links the two hosted demos: **Watch a Judge Learn** (hosted on ChatGPT, with a lo-fi soundtrack) and **Active learning loops** (hosted on Claude).

More in this repository: the [presenter script](DEMO-FLOW.md) walks through the same story for a live demo, and [What production would require](../README.md#what-production-would-require) covers corrected labels and policy rulings.

## Model costs

**Menu:** Overview, then **Model costs**. **Address:** `#about-prices`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#about-prices)

A calculator that compares one call per judge per item. Enter the same token budget for all judges (input tokens per call, output tokens per call), change the call volume and compare uncached list rates. **Show** picks which judges to list: the current picks, the default three, the extended five, the frontier three, local or hosted models, or all of them. The rates exclude cache adjustments, discounts, retries, drafting and review. Changing an estimate never starts a run.

More in this repository: the [model note](model-check.md) records the provider sources and the recommended defaults, and [the rate registry](../pipeline/providers/pricing.py) is the source of truth for prices.

## Prompt lab

**Menu:** Prompt lab. **Address:** `#lab`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#lab)

The Prompt lab shows the policy the judges read, how it was learned and why each change was kept. For the photos it opens on the fullest graph and tree of an earlier run. For the digits it opens on the graph and the tree that the runs of December 23 grew, and **The graph of Jul 7** leads to the larger one of July (`&example=earlier`). One line above the drawing says what came from an AI draft and what the run learned. **Newest run**, or **Final test** when the newest run is the one on show, leads to the newest experiment (`&now=1`), named by what it tried to learn, its date and its result. Beside a newer run, the final test of the one on show stays as text. A run of the one method for every model names its model. A picker appears when there is more than one. When no graph or tree has been learned yet, the page says so and shows the question the judges get, with the number each judge gets right. A graph or tree that has kept nothing yet is drawn all the same: the question in the middle, one direction per iteration, and one dot per rule or question that the run tried. Dropped ones are faint, kept ones shine and have a line to the question. When many writers draft at once, a bigger dot did better when it was tried out. Selecting a dot shows its text and why it was dropped. Once a rule or question is kept, the usual graph or tree appears below the drawing, and stands alone when the run is over. Both follow the run without a reload.

The graph and the tree stand on a dark stage in both page themes. In the graph, lights travel along the links, a rule that the run learned glows, and a rule that it reworded has a ring. In the tree, lights take the branches down to an answer, and more of them take the branches that more training answers took. They stand still when your device asks for less motion.

It has three tabs: **Graph**, **Tree** and **Details**. With the first two, a line at the tabs says how a model uses what is drawn: it gets the whole graph at once, with every image, but only one question of the tree at a time. **Graph or tree?** at its end leads to [one real digit, read both ways](#graph-or-tree). Below it stand the drawing, one bar and one line of words:

- **Watch it grow** plays the growth from its start. Drag the bar beside it, or use the arrow keys on it, to stop at any step. The button at the end opens the full screen, and Escape closes it.
- The line under the bar says which step is on show and what it changed. **Trace this change** opens the images, votes and checks behind it.
- Tap a rule, a question or an answer to read it. On a phone its card lies over the lower end of the screen, and on wide screens it stands beside the drawing. **Walk one image through it** on the tree asks you its questions one by one.
- **The digits graph of December 23** learned one rule in words and 27 labeled digits, and each of those digits is a node. The ten answers stand in a ring, and every labeled digit stands beside its right answer with a green line to it. A dashed red line leads to the answer the model had given instead. **See an 8 once read as 2**, in the line below the drawing, picks one of them out. The lines are for people: the model gets the pictures with their labels, not the lines. The frame has the colour of the step that added the digit. Select a digit, an answer or a step to see what belongs to it.
- <a id="graph-of-pairs"></a>**A graph that [grew for all pairs of digits](TECHNICAL-REFERENCE.md#pair-growth)** has a drawing of its own. The ten digits stand in a ring. Between two of them lies a plate with one dot for every labeled digit from training that is one of the two and was in doubt between them, on the side of its right answer. The more there are, the wider the links to the two digits. A small page at the edge is a line in words. Tap a plate to read its lines and see its digits. The model is asked the simple question first. Only in doubt between two digits is it asked again, next to the six labeled training digits that look most like the new one, three of each answer, and with the lines kept for that pair. The digits on the plate are only on record and don’t go along, so the page never calls the pairs rules. Qwen 4’s graph of 28 December 2026 is one.
- <a id="graph-with-themes"></a>**A graph that grew [with themes](TECHNICAL-REFERENCE.md#themes)** has a grey node for each theme. Its rules hang from it, and an exception hangs from the rule that it limits. **What the judges read**, beside the drawing, has the same order as their text. No such graph has grown with a real model yet.
- **A tree on top of a second look** has questions such as **or 9?** below its first one: is the image in doubt between this answer and a 9? The most similar labeled digit settles that, so the model is not asked it, and it has no number.
- **What the shapes mean** opens the legend. In the full screen the graph also has the search, zoom and the list of all rules.
- Under the tree, **All its questions as a list**, **Every question it tried** and **Spending by agent and model** open on a tap.
- <a id="tree-steps"></a>**How it learned, step by step**, under the tree, draws its growth as a path: recall goes up and false positives go right, so the top left is best. Every question that reached validation is a point, and a hollow one wasn't kept. Beside the plot stand the question, where the tree asks it, which mistakes led to it, what it did to the two rates and why it was kept or not. A point also picks its tree in the drawing above. The Run page draws the same path for a graph. A run without it checked two questions in one iteration, or was judged on F1.

**The images behind each kept change.** The step by step view, under the graph and in Traces, opens on the last change that the run kept. Below its cards stands every change the run kept, with what it did to the two rates and two groups of images, which mean different things:

- **Written from** are the training images in front of the drafter when it wrote the change, with the answers they had got. A change made of labeled digits is its images.
- **What it turned** are validation images whose answer went from wrong to right, and from right to wrong. The drafter never saw them. When several judges label, changes of one judge that left the majority as it was stand under a line of their own.

No record says which image of the first group led to which of the second, and the page says so. Up to twelve images of each kind are shown, at even distances from all, next to the full count. Tap one for every judge's answer, before and after. The images need no login. They come from the training and validation sets that the site has shown before, and photos with nudity stay blurred. Where the site holds no answers for a change, the page says that instead.

Versions have plain names here, such as "Version 6 of 6" or "Step 2 of 3". The version numbers in the repository appear only in the policy files. **Details** holds everything else, each part with its own address. Drafter shows recorded studies from before 22 December, so it stands there with the example that the lab opens on and in the Archive. Other runs stands there with the example only.

| Part | Address | What it shows |
| --- | --- | --- |
| Graph | `#lab` | The knowledge graph of versioned guidelines. Select a node to read the rule and trace related clauses. Its card shows the images behind it: those its last change was written from, and validation images for whose answer a judge named it as the reason. Without a selection the card lists what the run added and reworded, with a few images each. **How it learned, step by step**, open from the start, has one card per iteration with its recall and false positive rate. |
| Tree | `#policy-tree` | The decision tree, which always fits the screen as a whole. It traces the path behind a decision. A question keeps one number. When several branches ask it, it counts once, and selecting it marks all its places. A run that judges several questions together plays one question at a time: a dashed one is not confirmed by validation, and each check says what was kept, dropped or left on trial. One link leads to the largest tree the run grew and back. **Every question it tried** lists each question and why it was kept or lost, plots the score after each accepted split and sets the tree run beside a knowledge graph run on the same items. Beside the chosen question stand five images that got a yes and five that got a no, and beside a prediction five that it got right and five that it got wrong, taken at even distances from all of them. The first question of the digits has a line of images for each of its ten answers. **Show all** lists every validation image there, wrong ones first. Choose an image and its path lights up, with every answer, its probability and the judge's reason. **Where this question came from** shows the training images its writer had in front of it and the validation images that it turned, and says so when the question was written for another branch first. |
| Details → Traces | `#lab-traces` | The training images of the latest studies with each judge's answer, which need the download login. Under **Earlier runs and iteration history**: how each iteration changed the policy and why, with the path on recall against false positives, what each accepted edit changed and the images behind it. The Edit step lists every draft, how it did on the training images and which images it broke, because the drafter saw those before it wrote the next draft. |
| Details → Rules | `#lab-records` | Every rule of the graph in one table with its kind, links and edits. Select one to read it in full. |
| Details → Drafter | `#lab-drafter` | What the drafter was told, what it received and every rule it proposed in a recorded study, with the result in training and validation. |
| Details → Judge | `#lab-prompt` | What the judges are asked. The question comes first, then how many written rules and labeled examples go with it, then the whole text a judge gets, word for word, the pictures, and the size of the text. No request holds all of a [graph of pairs](#graph-of-pairs), so for one it shows the files and says which of them go along. In the Archive it also holds the earlier prompt checks and the prompt of every saved version, with the run and date that saved it. |
| Details → Sandbox | `#lab-sandbox` | Twelve made-up examples. Change a training label and watch the tree refit, then replay the decisions that changed. Nothing is saved, and no policy or run is updated. |
| Details → Other runs | `#lab-runs` | The trees of earlier runs, and links to all their graphs and results. A tree chosen here opens on the Tree tab, and one tap leads back to the example. |

### Inspect small changes in error rates

**Run** and **Prompt lab → Details → Traces** plot recall vertically and the false positive rate (FPR) horizontally. The top left is best. The shaded area is where the gate could keep the selected iteration: one rate has to get better, and then the other may slip by its tolerance. **Auto** fits each axis to the selected run and reader, including repeat measurements. Check the tick labels when comparing readers. The axes can start above zero. A numbered label may sit beside a crowded point with a line back to the measurement.

Open **Axis ranges** to enter a minimum and maximum in percent for either axis, then choose **Apply ranges**. To see FPR from zero to five thousandths of a percent, enter `0` and `0.005` in the FPR row. Leave both fields in the other row blank to keep it automatic.

- **Auto** restores one axis. **Reset** restores both. Changing the run or reader also restores Auto.
- **Show 0–100%** gives both axes the same fixed scale.
- If a range hides points, the chart tells you how many. The table still lists all iterations for the selected reader. Axis changes affect only the display. The saved measurements and gate limits stay the same.

### See which MNIST digits were confused

Below the two-axis plot, **MNIST confusion matrix** follows the selected iteration and the panel or individual judge. Select **Start** or a scored iteration to change both views. In the grid, find the actual digit in the row and the prediction in the column. A count of 2 in row 8, column 6 means two eights were read as sixes. The green diagonal counts correct answers. Red cells count mistakes. Blank cells mean zero.

**Undecided** counts validation images without a prediction. Those images have no column in the grid. For example, in MNIST run 13 the panel went from 89 correct, 2 wrong and 9 undecided at the start to 90 correct, 2 wrong and 8 undecided for the proposed edit at iteration 3. Both readings had one 1 read as 7 and one 8 read as 6. The gate dropped the proposal.

The matrix uses the first validation reading. Gate rates may include repeat judgments or a different comparison group. The benchmark stays separate. When a step has no score or the detailed counts are unavailable, the matrix says so. **Classification errors** at the bottom of Run still includes an expandable breakdown of the final policy by digit.

More in this repository: the [Prompt lab review guide](prompt-lab.md) has step by step exercises for the sandbox and the graph, and the policy files themselves are in [`policy-graph/`](../policy-graph/).

### Walk an MNIST tree

In the [Archive](#archive), choose **MNIST digits → Prompt lab → Tree**. It opens on the five grown trees and their merge. Tap a question or an answer to see its path and its card. **Walk one image through it** lets you answer question by question and step back.

A completed direct-root tree can show the retained policy’s correct count, recall, false positive rate and ties against the initial question. Earlier recorded trees remain in the picker. The [tree driver](standard-growth.md#mnist-tree-growth) runs the studies.

## Run the loop

Choose the dataset and open **Run** (`#loop`). The page starts with the [agreed studies](#agreed-studies) and what everything cost. **A run of your own** comes below them, then the run history.

A run of your own starts from the question shown there, which is step 0, even if a saved map is open in Prompt lab. Choose a verified training schedule. A missing data plan disables the run.

| Dataset | Training batches | Validation |
|---|---|---|
| GenAI | 5 × 16 by default, 4 × 20 or 2 × 40 | 200 |
| MNIST | 5 × 40 by default or 10 × 20 | 200 |

**Custom settings** lets you change the panel, image-capable drafter, example selection and recall and false positive rate tolerances. The default allows three percentage points for each rate, with at least one image of slack. The prompt, split and ten-image request size remain fixed. Rechecks preserve each changed image’s neighbors. Other images supply context and retain their first scores. Rechecks can add four full passes before retries. The panel estimate excludes drafting, screening and repeated calls. Paid calls start disabled, and starting a run needs the launch password (see [Quickstart](../README.md#quickstart)).

In **GenAI → Results → Archive**, open **Did editing the knowledge graph help?** to compare [four training batches of 20 against two of 40](kg-schedules.md). Each step shows how many decisions the draft fixed or made worse on its own training batch. Open the step to see what the writer proposed and whether it reached validation. The starting and final columns can show the very same reading if all the edits were declined. The judging pass list links the result to the local records by ID. Only aggregate results are public.

For the [GenAI comparison of 10 and 20](image-batching.md), open **Results → Archive** with GenAI selected. Choose a round to see catches, false alarms, unanswered images, cost and time. Expand the run IDs to inspect cache usage. The separate Luna check used three different groups of images.

For new runs, open **Judge requests, prompt caching and cost** to compare requested limits with actual request sizes, reported cache tokens and recorded spend per judge and pass. Provider caching can save work on the repeated instructions. Batched judges always produce new decisions. Historical records without request telemetry stay unlabeled.

### Agreed studies

A study is a fixed list of runs, such as the baseline of the simple question. **Agreed studies** at the top of **Run** names its steps and what it should cost. **Start** asks for the launch password every time, and nothing else can be changed from the page. A study that is running shows its current step and can be canceled. A step that grows a graph or a tree shows how many iterations are done, and **Follow this run** opens it while it grows. It also lists the rules or questions kept so far. Finished steps keep their results. The two datasets can each run a study at the same time, one per dataset. When the last run stopped early, **Continue** goes on with it: finished steps are not paid for again, and the step that stopped starts over. Its first try stays listed under the step with its cost, and **What the judges answered** opens every answer it paid for.

**What it costs.** The block above the studies shows what all paid runs cost today against the limit they share, $60 a day. Each dataset lists its own studies. A study that read both says what is on the other one, and what it cost in total. **Growing or labeling** says what this dataset's studies paid for growing graphs, growing trees, labeling with the simple question, final tests and tries that broke off and ran again, and how much of it went to models that read images and how much to writing drafts. **Preparation tests** lists the small paid tests that prepared a study and ran outside the site, one line each (`web/side-tests.json`). **Today, by agent and model** and **All time, both datasets** split the cost: judges, deciders (models that answer one question at a time, alone or in a tree), drafter, gate reviewer and tree merge, each with its models, calls and tokens.

**One method for every model.** Since 28 December 2026 every model takes [the same frozen steps](COORDINATION.md#frozen-method), whether it is large or cheap, hosted or on our own cards. These studies stand first, with their costs in a block of their own. A graph or a tree counts there only for what it adds to six similar labeled digits alone, so the first table of a final reading compares the four ways to ask: the simple question, the similar digits alone, the graph on top and the tree on top. **Against the simple question, and every other comparison** opens the rest. The studies before that follow under **The earlier experiment**. Their graphs and trees grew in other ways, so the numbers do not compare.

**Side tests, outside the agreed experiment.** In the earlier experiment a cheap model labels (Haiku, Luna, a Flash-Lite Gemini or a Decisions API) and a graph or a tree is grown for it. A study outside the one method in which a larger model labels keeps its record, answers and cost, but stands under this heading on the Run page and in Findings, comes last in Prompt lab's picker, and counts in no headline.

**Results** lists the studies that ran, newest first. A study that grew a graph or a tree opens with its verdicts: whether each one beat the simple question on final images (the page says how many of them an earlier step had used), how many images that fixed and broke, and how sure that is. [The rule behind a verdict](graph-vs-tree-rule.md) was fixed before the runs. **Better, not proven** is a gain inside the tolerance that misses the strict test, and it is not a win. **Against the best model without any learning** sets the graph and the tree beside the model that did best with the simple question alone, on the same final images. **Controls and checks** shows how far changes that learned nothing get, such as a tuned cutoff. A gain that one of them may explain says so. **Other readers and policies** holds every comparison without a planned verdict. Below that, each study shows one table per dataset. Every reader has its own row, and a second reading of the same question sits under the first with the number of answers that changed. A policy that was read several times shows its average. Images a judge left unanswered, and ties of the panel, are named beside its count of right answers. Neither counts as right. A study that asks again about digits in doubt also has **What a second look changes**: how many of the mistakes these digits held, what each way of asking again repaired and spoiled, how many mistakes it leaves that a line or a question about the two labels can repair, and how it does beside the look with six similar digits, from which a graph and a tree start. Then:

- **What ran** lists the steps with their cost, and what each growth step kept. A judges step links to its **Run record** and to **Every image and judge**, where the **Images** picker holds both readings. Judges that read training and validation images, or the two halves of a practice plan, have one **Every answer** for each. A tree step links to the **Tree and its questions**. A Decisions step lists **Every answer** of each model, wrong ones first, with the probability it gave that answer, the exact question and a JSON download. A final reading opens **Every image and reader**: what each policy changed, image by image, for the reader you pick.
- The two short codes under a step identify its image split and image list. The record at the bottom names the study and the code version that ran it.
- **Spending** splits the cost by agent and model.

**Run history** (`#run-history`) starts with the **baseline runs** (`#baselineRuns`): every model out of the box, before any graph or tree. It shows the simple baseline prompt word for word, with the picture and the three things that come back: the label, the confidence score and a reason of at most 25 tokens. One chart holds every model, with recall up and the false positive rate to the right. Above the chart of the AI photos stands [the caution](#baseline-comparison). Pick a point to read its result. Below it each run has an entry of its own with the date, the settings, the result and its 95% range, the tokens, the speed and the cost, and an address such as `#baseline-haiku`. An answer counts when it is complete and keeps its reason to 25 tokens. If it doesn't, the model is asked once more, and what is still missing counts as wrong. Where the first answers alone give another number, the entry names it too. Each dataset shows its own runs. The counts are in [`web/baseline-runs.json`](../web/baseline-runs.json).

Below that, the page compares the initial question with the last accepted edit. **Every run** lists the baseline runs, all graph runs, tree studies and tree forests of the dataset, newest first, with what each one kept and cost. July's runs were numbered from 1 again in December, so the older ones carry the month in their name.

Open a run in that list to see its spending: each agent, each model within it with its calls and tokens, and **Spending by step**. The run record and the tree view show the same split. Money that the record totals but cannot split is named as such. Some studies of 21 and 22 December published totals only, so the run pickers name them and link here. Their totals are in [`web/study-runs.json`](../web/study-runs.json), written by [`scripts/build_study_runs.py`](../scripts/build_study_runs.py); every other run is split when you open it.

Open **Run records and gate decisions** for the run picker, curves and individual decisions. A direct run link opens its record. When no new hosted study is selected, the published comparison identifies its dataset and run number.

See the [current experiment sheet](../EXPERIMENTS.md) for validation results and the [protocol](standard-growth.md) for how the question is scored.

More in this repository: [What the loop learns](../README.md#what-the-loop-learns) in the README, the [experiment design](RESEARCH.md), and [one mini-batch, end to end](DESIGN-minibatch-gradient-descent.md).

## Findings

The page opens on the newest finished studies: whether a learned graph or tree beat the simple question on fresh images, whether a simpler change may explain that, and the number to beat. While a study runs, it starts with what the graph or tree has kept so far. A win says so when the best model is still ahead without any learning, and more right answers at the price of more false alarms are no win. All of it is read from the study records on the [Run page](#agreed-studies). The page never mixes the two datasets.

**One method for every model** is the first part of the digits page, above **The earlier experiment**. Each model that takes [the frozen steps](COORDINATION.md#frozen-method) has one part, and its title says whether the graph or the tree beat *similar digits alone*, not the simple question. The table below it holds the four ways to ask on the same final digits, with the digits that the graph and the tree fixed and lost against the similar ones. If something that needs no words gets as far, a sentence says so. Until the final test, the table shows the digits to learn from: what the first two ways get there, and how far the graph and the tree are. The readings that led up to it wait behind their titles. The Overview says the same in one sentence, on the card of the digits.

**Results report ↗** at the top, and in the footer of every page, opens the written report on both studies, with every table and what it cost. It is a document of its own, so the page and the report are corrected separately.

**Other readers and policies**, under each final test, shows what the learned policies did for the models that did not learn them. These models read the simple question twice. The table names both scores, and a policy whose score lies between them is marked **No clear change**, even if its p against the first reading is small. **Not read by every model** in a heading means that some models never read the final images of that test.

**A study in which nothing learned** has a part of its own below the newest result. Its models took no part in the learning and read a policy that an earlier study had grown, for example the Decisions APIs with a grown tree. It says how far that policy carries. It never leads the page, and the headline and the line on Overview don't count it.

**Graduation & Escalation** is the last part of the digits page, below everything on learning. Two lines at the top of the page name both parts, and the second one leads there. It shows when a second opinion is worth its price: GPT-6 Luna read 8,500 digits, and Gemini Decision 2 decided only where Luna was less than 90% sure. The table sets this beside four other ways to decide, with bars for the mistakes and the cost of each, and the button below it opens the full results (PDF, three pages). That test ran outside the site, so its single answers are not here. More in this repository: [Graduation & Escalation](../README.md#graduation--escalation-know-when-to-pay-for-a-second-opinion).

The rest of this section describes the reports from before 22 December, which are in the [Archive](#archive) (`?archive=1&demo=genai#archive`).

In **GenAI → Results → Archive**, select **Explore six rule proposals**. Choose a numbered proposal to see the rule, the original training step, corrections, new mistakes and a second reading. The dashed line connects the baseline and numbered proposals in display order. Every proposal starts from the same unchanged policy. In the Run and Audit plots the dashed line follows consecutive scored iterations, including rejected edits. Gaps mark missing scores. Arrows compare each edit with the policy that produced it. Set axis limits to inspect small changes, or reset both to automatic. [The report](rule-study.md) explains how these proposals differ from adopted changes.

For a new custom KG run, open **Drafting and examples** to switch between **One rule** and **Multiple files**. Custom GenAI runs prioritize majority mistakes and default to showing the visual drafter all selected examples. Adjust the limits down from 10 errors or splits and 5 correct examples. To attach fewer images, choose a fixed cap of four or scale from four to eight with batch size. The written evidence stays available either way. Open an iteration to see which examples had images. Pick a highlighted gain on the validation plot to inspect the change. If several changes were scored together, the whole group shares the result.

On GenAI, **Can the drafter use fewer images?** compares text, four images and all selected examples. Expand a step for the recorded writer cost, correctness breakdown and rejection status. The chart uses ordinary rates without caching. **Run IDs and total cost** includes both starting-policy controls and the separate format checks. For future graph runs, **Prompt lab → Traces** shows which edit failed structural checks and whether a later attempt passed.

For GenAI, scroll to **Do the edits still help in the original groups of ten?** Open either step to compare catches and false alarms. Below it, **Is it worth showing the writer the images?** compares six pairs of drafts. Expand a pair for token counts, example counts and results. The cost record includes the excluded attempt. These are development results. MNIST has its own findings.

**Menu:** Results, then **Findings**, or **What we found** on Overview. **Address:** `#findings`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#findings)

The Archive holds what round one of the tree versus knowledge graph study found (18 to 21 December 2026), one page per dataset. Each page has four headline numbers, a key to the names (the three ways to label: ask directly, knowledge graph, decision tree; who answers: Gemini, Luna and the two Decisions APIs, with exact model ids; and the words used), one figure of quality, cost and time on the 200 test images grouped by way of labeling (GenAI adds AI images caught and real photos wrongly flagged), the cost and time of each learning run, how it was measured with the exact models and their provider pages, the story so far, the experiments grouped by what held up and what did not work yet, and the ideas noted at the time. Each experiment links to its run on the site (`?run=<id>#run-history` opens a graph run on the Run page, `?tree=<id>#policy-tree` a tree run or set of trees in the Prompt lab) and says whether it is traceable on the site. Findings from one-off tests with no run record are marked as not yet traceable. The numbers come from [FINDINGS-round-one.md](FINDINGS-round-one.md) (PR 14) and `docs/data/tree-vs-graph.comparison.json` (PR 16).

## Run summary

**Menu:** Results, then **Summary**. **Address:** `#summary`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#summary)

Results image by image. It opens on the run that Run and the newest experiment of Prompt lab show, never on a side test. Pick a run, an iteration and a set of images. Images the judges got wrong come first. Open one to read each judge's reasoning and the clauses it cited. A majority can repeat a common error, so check the reasoning as well as the vote count.

## Adjudicate

**Menu:** Results, then **Review**. **Address:** `#adjudicate`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#adjudicate)

The adjudication queue: images from every run where the judges disagreed with the expert's label or with each other, most important first. Select **Review** to inspect the votes, clause citations and disputed labels, and decide on a label. Open an image to see its full record. Protected benchmark images are left out of this public queue, and a line says how many. How the queue is ranked is under **Scoring and review priority** in the Technical reference (`#about-scoring`).

More in this repository: [What production would require](../README.md#what-production-would-require) explains what to do when the reference label, the instruction or the policy turns out to be wrong.

<a id="benchmarks"></a>

## Archive

**Menu:** Results, then **Archive**. **Address:** `#archive` (`#benchmarks` still works). [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#archive)

Everything from before 22 December 2026, kept in full and out of the current pages: the July and December runs, their graphs, trees and traces, the round-one findings and the studies of 21 and 22 December. Most of these runs began with rules written by hand, so their scores cannot be compared with the current experiments. `?archive=1` in an address opens a page in the Archive, and a link to an older run goes there by itself. A note at the top of every archived page says so and leads back.

**Benchmark scores** lists the scores from 9 July to 20 December 2026, before and after each run's edits. Not every run used the same images or policy, so compare only rows with the same benchmark set, and open **Settings** to see how a run was set up.

**A side test, stopped** is the hidden-rule test of 22 December (`?demo=mnist&task=flag`). It used made-up labels to check the learning loop itself, says nothing about MNIST or GenAI, and was stopped. Its result, graph, tree, answers, steps and cost stay open to inspection there.

More in this repository: the [MNIST benchmark anchors](mnist-benchmarks-v0.md) and the [experiment design](RESEARCH.md).

## Technical reference

**Menu:** Overview, then **Technical reference**. **Address:** `#about-details`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#about-details)

Expandable sections with the architecture diagrams, the scoring definitions, the label experiments and the parameter defaults. Old links to `#about-knobs` still work.

More in this repository: the [technical report](TECHNICAL-REPORT.md) and the [foundation architecture](architecture.md).

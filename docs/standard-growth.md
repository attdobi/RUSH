# Does a learned rule improve on the simple prompt?

Compare the last policy kept in a run with its own step 0 on the same development validation images. **The saved graph in Prompt lab is for inspection.** Selecting a map there cannot seed a new live run. For the code, records and settings behind this protocol, see the [technical reference](TECHNICAL-REFERENCE.md).

**This loop is the agreed way to grow a graph and a tree.** Each step labels a small batch of new images with the policy that was kept last. Every departure from it is written down and needs the project owner's yes before the run ([rules 9 to 13](COORDINATION.md#agreed-loop)).

This page describes the runs that start from the Run page with 80 or 200 training images. The growth studies of 22 and 23 December left this loop. They labeled all or nearly all training images first, one judge learned alone, and the checks were stricter: [how both arms grew](graph-vs-tree-rule.md#how-both-arms-grow), [what was different](../EXPERIMENTS.md#the-standard-run-and-these-runs).

**One loop for every area.** An area supplies its question, its labels, its images and the rates that count. Nothing in the drafter's instructions says what to look for, and the form of a rule is the same everywhere.

## Step 0

A knowledge graph (KG) is a policy document that serves as the prompt: the rules and relationships needed for high decision quality. Each one starts at `v0.0` with one task node, no edges and no visual rules. The judge sees the question plus the standard output instructions. The ten MNIST labels belong to the output format. They add no graph nodes, except in a graph [with themes](#themes).

| Dataset | Question | First possible addition |
| --- | --- | --- |
| GenAI | Is this image AI-generated (made by a generative image model) rather than a real photograph? | One visible rule and its exception |
| MNIST | Review the image and return the digit in the image (0–9). | One visible rule and its exception |

The [KG driver](../scripts/run_experiment.py) rejects live warm starts, altered templates, compressed policies and cached votes. Dry rehearsals also default to `v0.0`. To reproduce round one offline, name the historical version explicitly. The project owner identifies `v0.1` as an AI draft from round one. That graph already contains rules, so treating it as the starting question would give the new run a head start.

## Data and schedules

The [hosted presets](../pipeline/web/study.py) pin the manifest and split fingerprints and use seed 42. Each schedule partitions a fixed training order without reusing images.

| Dataset | Training images | Steps × images per step | Separate validation images |
| --- | ---: | --- | ---: |
| GenAI | 80 | **5 × 16**, 4 × 20 or 2 × 40 | 200 |
| MNIST | 200 | **5 × 40** or 10 × 20 | 200 |

The bold schedules are the defaults. Live KG growth requires a frozen development-only `--split-plan`. Only `fit_ids` supply training examples. The gate reuses `gate_ids` to decide which edits survive. The protected benchmark (`validation_ids` in the plan) stays closed. Both final benchmark switches are disabled for live KG growth.

## One KG step with the default settings

```mermaid
flowchart TD
    A[Current question and retained rules] --> B[Judge the next training batch]
    B --> C[Draft one rule]
    C --> D{Valid and better on training?}
    D -->|Retry once with feedback| C
    D -->|Attempts exhausted| F[Keep current policy]
    D -->|Yes| E{Pass fixed validation?}
    E -->|No| F
    E -->|Yes| G[Add one rule under the root]
```

1. **Judge.** Luna, Gemini 3.5 Flash-Lite and Haiku read up to ten images per request. `kg-brief-v1` requires a label, confidence in that choice and a visible cue capped at 25 tokens. Confidence is self-reported. Missing, duplicate or invalid votes fail the pass.
2. **Draft.** `majority_first` prioritizes a majority for the same wrong class, then other disagreements. Agreement and confidence help rank examples within each group. Astra Medium sees up to ten misaligned images and five correct examples with reference labels, votes and cues. Feedback from up to eight prior steps includes corrections, losses, recall, false positive rate (FPR) and rejection reasons. It changes the drafter prompt only. Model weights stay fixed and validation images stay out of the draft.
3. **Screen.** Check the rule structure and rescore the same training batch. Corrections must outnumber losses. At least one rate must improve and both must stay within tolerance. A failed attempt can receive one retry. The next step uses only retained rules.
4. **Validate.** The metric gate rechecks both policies twice in the original ten-image groups affected by changed answers. Only changed items receive updated votes. A one-sided paired sign test must favor corrections at *p* ≤ 0.10. Recall must rise or FPR must fall. Each rate may regress by at most three percentage points or one image’s effect, whichever is larger. The same limits apply against step 0, and both rates cannot worsen against it. F1 alone could hide rising false alarms.

<a id="themes"></a>**A graph with themes and links.** With the default settings every rule hangs right under the question. The agreed design asks for more: themes, the findings under them, and links such as exceptions. The setting `--themes` grows such a graph. Each step still makes one change, and it is a finding under a theme, an exception to a finding, or the split of a finding in two. The ten digits are themes from the start. For a yes/no question the drafter names them. All checks stay as they are above. The setting is built and rehearsed without a model, and no real run has used it. [How it works](TECHNICAL-REFERENCE.md#themes)

## Trees

The [GenAI tree driver](../scripts/run_tree_experiment.py) starts with the same question. A Decisions API score of 0.5 or higher routes to AI. The other branch predicts a real photograph. The root counts as depth one and zero learned splits. Constant predictions and the earlier first-split exception are offline comparisons.

By default the tree tries one split per step at an eligible leaf with the most training errors. It ranks questions by Gini impurity reduction, requires at least three training images per child, tests for chance gains and applies the rate gate from the first learned split. Default limits are depth four and 16 leaves. For GenAI, boosted and forest runs use the same question. Live runs require a development-only plan. Forest readout and reanalysis use the development split on that plan. Resume checks bind the record to the plan fingerprint. Historical simulations and saved trees remain available as offline controls.

A tree and a KG can share the question while using different scoring interfaces. Keep the same router and cutoff within each tree comparison. Report direct versus grown scores separately for each judge or router. Compare APIs in a separate experiment.

### MNIST tree growth

At `t0`, ask the judges' question: **“Review the image and return the digit in the image (0–9).”** For a Decisions router this is the direct baseline. A single call for one image returns one choice from ten possible answers. An ordinary judge can answer it too. The graph starts from the same question. Compare each method to its own measured starting point. Trees before 23:00 UTC on 22 December asked “Which handwritten digit, 0 to 9, does the image show?”, so their starting scores do not compare.

* **Route.** Choose `decisions/gpt-6-luna` or `decisions/gemini-decision-2`. A paired panel is also supported. The ordered choices are `0` through `9`. The choice has its own cache key. In particular, `0` and `1` are literal digits. Never bundle the initial choice with the yes/no questions.
* **Record.** Keep the supplied digit, distribution, probability for the chosen branch and provider confidence separately. If the choice is absent, only a unique probability maximum can supply it. A malformed or unresolved choice stops the reading. A valid disagreement between judges counts as a panel tie. The full validation denominator includes ties as misses for the true digit.
* **Grow.** At depth one there are ten leaves and zero learned splits. With the default limit of 16 leaves, at most six additional splits fit. Each accepted split adds one leaf. For example, an image initially read as 1 could receive a question about a closed loop. Only the images on that branch need the follow-up in path mode. This example illustrates routing and makes no claim about a learned rule.
* **Evaluate.** The default single-tree schedule adds 40 training items per step for five steps. Rank eligible leaves by their training errors. Test the best supported visual question by impurity reduction and the chance screen. Apply the paired recall and FPR gate against the incumbent and the initial question from the first split. Keep the first readings separate from rechecks. Report macro averages over ten one-vs-rest classes.
* **Audit.** In MNIST → Prompt lab → Tree, select a recorded tree. Completed direct-root runs with saved `validation_panel` readings can show the start and retained scores. The Run tab launches KG studies. The tree driver remains separate.

A read-only estimate for an installed, audited development plan uses the following command. Substitute its location for the placeholder. Run the same command for the other router so the first comparison is per router.

```sh
python scripts/run_tree_experiment.py --area MNIST_Digits \
  --models decisions/gpt-6-luna --split-plan "<development-plan.json>" \
  --seed 42 --batch-n 40 --k-max 5 --examples-mode contrast \
  --drafter-feedback on --gate-objective recall_fpr --estimate
```

The estimate makes no model calls. Live growth requires the existing spend flags and an explicit cap. Use only the frozen development plan. Neither benchmark nor document readout is available during live growth. Forest fits retain the direct question and exclude it from learned-rule counts. Boosting and the optional model-based forest merger remain binary-only.

<a id="before-the-freeze"></a>
## Before the rules of a growth are frozen

Sizes, limits and what the writer gets to see decide how much can change at all. If they leave no room, an empty result says nothing about graphs or trees. So these checks come before the first image is read. They use stored answers and made-up rules. No model is asked, except for the timing.

1. **Follow the whole course, batch after batch, with perfect rules and perfect questions.** How many changes could stay? If it is one or none, change the setup and not the judge. Each batch by itself looks better than the course, because a refusal decides what the next batch may try.
2. **Follow it again with imperfect ones,** for example rules that repair 60 of 100 mistakes they are written for and spoil 5 of 1,000 right answers.
3. **Count the kinds of mistakes.** On the validation images a kind that comes up fewer than four times can't pass the sign test at 0.10 by itself. In a tree, a leaf with a single mistake can't be split either: three images have to go to each side, so two right answers would move with the wrong one.
4. **After a refusal the tree goes on to its next leaf.** Otherwise every step asks about the same one.
5. **Read one complete request to the writer** and hold it against step 2 of [one KG step](#one-kg-step-with-the-default-settings). Does it say what became of up to eight earlier steps, with the reasons? How a change is judged? Which mistakes the batch holds? RUSH's own programs have `--drafter-feedback on` for this. It is the default for the graph, and a single tree needs the option. A program written for one study can lose all of it without anybody noticing.
6. **Run the checks of form on a few real drafts.** A check that forbids an ordinary word throws good rules away, and the writer never hears why. Put a rule that has worked before through the writer's answer form as well. The digit rules that stayed in December say when to choose 8 and when to keep the other digit ([both rules of the third round](../EXPERIMENTS.md#the-third-round-digits--23-december-2026)). A form with room for one digit only can't return such a rule.
7. **Ask what a change can move.** A rule that speaks for one class can find more of it. It can't clear a false alarm. That takes an exception, or a rule for the other class.
8. **Time the slowest judge on about 20 images,** once with the simple question and once with a rule in the prompt. A model that thinks before it answers may think much longer then. Count the passes over images that only show the curve as well.
9. **Ask what ends the run.** An answer that can't be read counts as wrong [after one retry](TECHNICAL-REFERENCE.md#own-card-tries), and a request that never got through goes out again. Neither may end a run of many hours, or keep the next model from starting. The fastest model goes first, so that a fault in the last steps shows early.
10. **Turn every limit into whole images, where it is checked.** With 100 images of a class, a limit of five in 1,000 is half an image, so nothing may be lost at all. A limit is never less than the effect of one image ([step 4](#one-kg-step-with-the-default-settings)). Choose the number of validation images for the judge with the fewest mistakes: it leaves the fewest to repair, and every model reads the same images.
11. **Have a control that is known to help.** If every graph stays empty, nobody can tell whether the rules or the judge were the problem. So a judge that has never read a helpful graph reads one first, on training images whose simple answers are stored. The stored answers of a model on our own cards count only while its server version and its settings are the same, so a few of these images are read again first. They have to repeat with the same probabilities, because an update can move every probability and still change hardly any answer. For digits it is the graph of the third round. AI photos have no such graph yet. The control tests the judge. The growth itself still starts from the simple question.
12. **Ask where a rule applies, not only what it says.** [A graph rule speaks to every image](graph-vs-tree-rule.md#how-both-arms-grow), also to those it does not fit. The two rules of 23 December are about 8, 7 and 9, and they cost a few right answers at [almost every other digit](../EXPERIMENTS.md#the-third-round-digits--23-december-2026). So read a rule as the judge gets it: does it say which images it is for, and what holds for all others? With [`--themes`](TECHNICAL-REFERENCE.md#themes) a digit rule starts with its pair, for example “8 or 7”. In every check, count the answers broken outside the rule’s own classes by themselves, because a total can hide them.

Then every difference from this page goes into the plan, with its reason ([rule 10](COORDINATION.md#agreed-loop)).

## Read the result

The Run comparison uses first-pass `validation_panel` scores at step 0 and the last accepted step. Rechecked scores explain the gate decision separately. A tied panel counts as a miss for the true class and flags no other class. MNIST rates average across all ten digits. If nothing passed, the starting score carries forward without a fresh measurement.

Repeated validation guides selection. Differences across runs or APIs cannot establish a gain from prompt optimization. This change added no paid measurements or benchmark results.

## What could still bias the result?

A rule from a previous run can carry information about that run’s training examples and validation decisions. Transferring the rule changes the baseline even when the examples are disjoint. It constitutes evaluation leakage if those decisions contain information about the evaluation examples. A fresh root prevents policy carryover. Independent data controls are still necessary.

* The hosted launcher checks the template, manifest and audited split at configuration and dispatch. A missing or changed input stops launch. A custom panel or tolerance uses the same start and data roles.
* Keep model IDs, prompts, grouping, split fingerprint and measurement procedure fixed within a comparison. Keep the original first pass distinct from extra readings triggered by changed labels. Record proposed rules, rejections, cost and elapsed time even if all edits fail.
* Do not claim generalization from a repeatedly consulted validation set. Freeze the method and policy before a separate evaluation on untouched examples. Any previously inspected test set is historical evidence.

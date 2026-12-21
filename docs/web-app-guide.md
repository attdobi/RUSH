# A tour of the RUSH web app

This page describes each part of the RUSH site, so that the "Where to start" links in the [README](../README.md#website-and-demos) work when you read the repository on GitHub. Each section says where the view sits in the menu, what to do there, its address, and which file in this repository explains it in more depth.

## Opening a view

Every view has its own address, the part after `#`. You can open it in two places.

- **Hosted site.** Each section below has an "Open on the hosted site" link. The hosted site runs the last release, which can trail `main` by a few changes.
- **Your own checkout.** Start the server as in the [README quickstart](../README.md#quickstart), then open `http://127.0.0.1:8876/web/` followed by the view's `?demo=…#…` part. That address exists only on the machine running the server, so it is not a link here.

The site has two demos. `?demo=genai` opens the GenAI image demo (AI-generated image or camera photo) and `?demo=mnist` opens the MNIST digit demo. The dataset menu in the header switches between them. The menu has four items: **Overview**, **Prompt lab**, **Run** and **Results**. Results holds four pages: Findings (it opens there), Summary, Review and Benchmarks.

| View | Menu | Address |
| --- | --- | --- |
| [The core idea](#the-core-idea) | Overview, then The core idea | `#about-rules` |
| [About](#about) | Overview, then Review loop | `#about-example` |
| [Model costs](#model-costs) | Overview, then Model costs | `#about-prices` |
| [Prompt lab](#prompt-lab) | Prompt lab | `#lab` |
| [Run the loop](#run-the-loop) | Run | `#loop` |
| [Findings](#findings) | Results, then Findings (also **What we found** on Overview) | `#findings` |
| [Run summary](#run-summary) | Results, then Summary | `#summary` |
| [Adjudicate](#adjudicate) | Results, then Review | `#adjudicate` |
| [Benchmarks](#benchmarks) | Results, then Benchmarks | `#benchmarks` |
| [Technical reference](#technical-reference) | Overview, then Technical reference | `#about-details` |

## The core idea

**Menu:** Overview, then **The core idea** under "On this page". **Address:** `#about-rules`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#about-rules)

"Learn the rule, not the example": hold your hand over a stove once and you learn that fire makes heat and heat damages skin, not that the blue ring causes pain. Pick one of five situations (this stove, the neighbor's stove, a turned hand, a red campfire, a blue ring with the gas off) to see how the rule learned from the example and the fundamental rule each answer it. The page states as a bet, which the experiments test, that priors like these let an AI labeler learn from a few examples.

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

The Prompt lab shows the policy the judges read, how it was learned and why each change was kept. It has five parts, each with its own address.

| Part | Address | What it shows |
| --- | --- | --- |
| Graph | `#lab` (records: `#lab-records`) | The knowledge graph of versioned guidelines. Select a node to read the rule, trace related clauses and step through a run's iterations: one card per iteration shows how the graph grew, with its missed and false positive rates. |
| Tree | `#policy-tree` | The decision tree for each accepted version. It traces the path behind a decision, plots the score after each accepted split and sets the tree run beside a knowledge graph run on the same items. |
| Sandbox | `#lab-sandbox` | Twelve made-up examples. Change a training label and watch the tree refit, then replay the decisions that changed. Nothing is saved, and no policy or run is updated. |
| Audit | `#lab-history` | How each iteration changed the policy and why: the path on missed against false positives with the key rule of each step, what each accepted edit changed, the images behind it, and the net change since the first iteration. |
| Prompt | `#lab-prompt` | The compiled policy: every guideline file of one version joined into the single document a judge labels from, in full or compressed form. |

On a phone, tap a tree node to highlight its path. The page and diagram stay where you left them. Scroll down past the legend to read the details. On wide screens they appear beside the tree.

### Inspect small changes in error rates

**Run** and **Prompt lab → Audit** plot the false positive rate (FPR) horizontally and the missed rate (1 − recall) vertically. Lower is better on both. **Auto** fits each axis to the selected run and reader, including repeat measurements. Check the tick labels when comparing readers. The axes can start above zero. A numbered label may sit beside a crowded point with a line back to the measurement.

Open **Axis ranges** to enter a minimum and maximum in percent for either axis, then choose **Apply ranges**. To see FPR from zero to five thousandths of a percent, enter `0` and `0.005` in the FPR row. Leave both fields in the other row blank to keep it automatic.

- **Auto** restores one axis. **Reset** restores both. Changing the run or reader also restores Auto.
- **Show 0–100%** gives both axes the same fixed scale.
- If a range hides points, the chart tells you how many. The table still lists all iterations for the selected reader. Axis changes affect only the display. The saved measurements and gate limits stay the same.

### See which MNIST digits were confused

Below the two-axis plot, **MNIST confusion matrix** follows the selected iteration and the panel or individual judge. Select **Start** or a scored iteration to change both views. In the grid, find the actual digit in the row and the prediction in the column. A count of 2 in row 8, column 6 means two eights were read as sixes. The green diagonal counts correct answers. Red cells count mistakes. Blank cells mean zero.

**Undecided** counts validation images without a prediction. Those images have no column in the grid. For example, in MNIST run 13 the panel went from 89 correct, 2 wrong and 9 undecided at the start to 90 correct, 2 wrong and 8 undecided for the proposed edit at iteration 3. Both readings had one 1 read as 7 and one 8 read as 6. The gate dropped the proposal.

The matrix uses the first validation reading. Gate rates may include repeat judgments or a different comparison group. The benchmark stays separate. When a step has no score or the detailed counts are unavailable, the matrix says so. **Classification errors** at the bottom of Run still includes an expandable breakdown of the final policy by digit.

More in this repository: the [Prompt lab review guide](prompt-lab.md) has step by step exercises for the sandbox and the graph, and the policy files themselves are in [`policy-graph/`](../policy-graph/).

## Run the loop

Under **Custom settings → Images per API request**, optionally keep cases in their original groups for rechecks. Use fixed validation, recall and false positive rate, and 10 images per request for each hosted judge. Other images in those groups supply context. Only cases where the panel went from right to wrong or wrong to right get new scores. Rechecks can add four full passes of requests before retries. The fixed research schedules keep their original behavior.

**Menu:** Run. **Address:** `#loop`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#loop)

Choose a knowledge graph experiment. In **Custom settings**, open **Evaluation and label noise** for the recall and false positive rate limits. The default metric rule uses three percentage points per rate, with at least one image of slack. Legacy macro F1 uses a single minimum gain instead. **Edit panel** lists every judge, including checked judges hidden by a filter. The panel estimate excludes drafting, screening and repeated calls. **Allow paid calls** starts unchecked.

Open **Images per API request** to choose 2, 5, 10 or 20 independently for OpenAI, Google Gemini and Anthropic Claude. The default is 10. **Validation set size** counts all images in one pass. **Training batch** counts the examples for one learning step. The estimate updates as you change the panel, validation size or request limits. A warning appears if the development pool cannot supply that validation set and leave room for training.

In **GenAI → Results → Findings**, open **Did editing the knowledge graph help?** to compare [four training batches of 20 against two of 40](kg-schedules.md). Each step shows how many decisions the draft fixed or made worse on its own training batch. Open the step to see what the writer proposed and whether it reached validation. The starting and final columns can show the very same reading if all the edits were declined. The judging pass list links the result to the local records by ID. Only aggregate results are public.

For the [GenAI comparison of 10 and 20](image-batching.md), open **Results → Findings** with GenAI selected. Choose a round to see catches, false alarms, unanswered images, cost and time. Expand the run IDs to inspect cache usage. The separate Luna check used three different groups of images.

For new runs, open **Judge requests, prompt caching and cost** to compare requested limits with actual request sizes, reported cache tokens and recorded spend per judge and pass. Provider caching can save work on the repeated instructions. Batched judges always produce new decisions. Historical records without request telemetry stay unlabeled.

When the frozen GenAI development plan is installed, two study schedules appear. Each uses the same ordered 80 training images and 200 separate validation images. Choose four batches of 20 or two of 40. Each selection is a separate experiment. The benchmark stays closed.

**Run history** shows each proposal, its effect by reader, and why it was kept or dropped. Open **Prompt lab → Graph** to see the policy the selected run retained. For instance, MNIST v9.2 was accepted in run 9 at iteration 2. A larger number does not rank policy quality. Run 13 retained its handwritten starting policy v0.1. Browse an older version, then use **Back to Run** to restore the selected run’s final policy. **Audit** downloads the run or an iteration with its recorded settings.

More in this repository: [What the loop learns](../README.md#what-the-loop-learns) in the README, the [experiment design](RESEARCH.md), and [one mini-batch, end to end](DESIGN-minibatch-gradient-descent.md).

## Findings

In **GenAI → Results → Findings**, select **Explore six rule proposals**. Choose a numbered proposal to see the rule, the original training step, corrections, new mistakes and a second reading. The dashed line connects the baseline and numbered proposals in display order. Every proposal starts from the same unchanged policy. In the Run and Audit plots the dashed line follows consecutive scored iterations, including rejected edits. Gaps mark missing scores. Arrows compare each edit with the policy that produced it. Set axis limits to inspect small changes, or reset both to automatic. [The report](rule-study.md) explains how these proposals differ from adopted changes.

For a new custom KG run, open **Drafting and examples** to switch between **One rule** and **Multiple files**. Custom GenAI runs prioritize majority mistakes and default to showing the visual drafter all selected examples. Adjust the limits down from 10 errors or splits and 5 correct examples. To attach fewer images, choose a fixed cap of four or scale from four to eight with batch size. The written evidence stays available either way. Open an iteration to see which examples had images. Pick a highlighted gain on the validation plot to inspect the change. If several changes were scored together, the whole group shares the result.

On GenAI, **Can the drafter use fewer images?** compares text, four images and all selected examples. Expand a step for the recorded writer cost, correctness breakdown and rejection status. The chart uses ordinary rates without caching. **Run IDs and total cost** includes both starting-policy controls and the separate format checks. For future graph runs, **Prompt lab → Audit** shows which edit failed structural checks and whether a later attempt passed.

For GenAI, scroll to **Do the edits still help in the original groups of ten?** Open either step to compare catches and false alarms. Below it, **Is it worth showing the writer the images?** compares six pairs of drafts. Expand a pair for token counts, example counts and results. The cost record includes the excluded attempt. These are development results. MNIST has its own findings.

**Menu:** Results, then **Findings**, or **What we found** on Overview. **Address:** `#findings`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#findings)

What round one of the tree versus knowledge graph study found (18 to 21 December 2026), one page per area: the page follows the dataset menu, so `?demo=genai#findings` shows GenAI images and `?demo=mnist#findings` MNIST digits, with a link to the other area. Each page has four headline numbers, a short summary of what both areas showed, a key to the names (the three ways to label: ask directly, knowledge graph, decision tree; who answers: Gemini, Luna and the two Decisions APIs, with exact model ids; and the words used), one figure of quality, cost and time on the 200 test images grouped by way of labeling (GenAI adds AI images caught and real photos wrongly flagged), the cost and time of each learning run, how it was measured with the exact models and their provider pages, the story so far, the experiments grouped by what held up and what did not work yet, and what comes next. Each experiment links to its run on the site (`?run=<id>#run-history` opens a graph run on the Run page, `?tree=<id>#policy-tree` a tree run or set of trees in the Prompt lab) and says whether it is traceable on the site. Findings from one-off tests with no run record are marked as not yet traceable. The numbers come from [FINDINGS-round-one.md](FINDINGS-round-one.md) (PR 14) and `docs/data/tree-vs-graph.comparison.json` (PR 16).

## Run summary

**Menu:** Results, then **Summary**. **Address:** `#summary`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#summary)

Results image by image. Pick a run, an iteration and a set of images. Images the judges got wrong come first. Open one to read each judge's reasoning and the clauses it cited. A majority can repeat a common error, so check the reasoning as well as the vote count.

## Adjudicate

**Menu:** Results, then **Review**. **Address:** `#adjudicate`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#adjudicate)

The adjudication queue: images from every run where the judges disagreed with the expert's label or with each other, most important first. Select **Review** to inspect the votes, clause citations and disputed labels, and decide on a label. Open an image to see its full record. How the queue is ranked is under **Scoring and review priority** in the Technical reference (`#about-scoring`).

More in this repository: [What production would require](../README.md#what-production-would-require) explains what to do when the reference label, the instruction or the policy turns out to be wrong.

## Benchmarks

**Menu:** Results, then **Benchmarks**. **Address:** `#benchmarks`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#benchmarks)

Each run's panel score on the same benchmark images, before and after its edits. Compare versions on a shared split, and open **Settings** to see how a run was set up. Record the selection history, and keep independent evidence for final claims.

More in this repository: the [MNIST benchmark anchors](mnist-benchmarks-v0.md) and the [experiment design](RESEARCH.md).

## Technical reference

**Menu:** Overview, then **Technical reference**. **Address:** `#about-details`. [Open on the hosted site ↗](https://rush.attiladobi.com/?demo=genai#about-details)

Expandable sections with the architecture diagrams, the scoring definitions, the label experiments and the parameter defaults. Old links to `#about-knobs` still work.

More in this repository: the [technical report](TECHNICAL-REPORT.md) and the [foundation architecture](architecture.md).

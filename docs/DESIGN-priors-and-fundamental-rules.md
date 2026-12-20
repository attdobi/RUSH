# Learning the fundamental rule: priors and overfitting in RUSH

Status: design note and hypothesis, 20 December 2026. No experiment in this note has been run or paid for. The project owner marked this idea as critical to the project; read it before changing how either arm drafts, checks or shows rules.

A living copy with charts is kept in the project's doc space; this file is the version agents read in the repository. When the two differ, update both.

## Summary

A labeler that learns the fundamental rule behind a label, and not the surface cue that came with it, needs fewer examples and holds up on images it has never seen. Our working hypothesis is that this is why the knowledge graph beat the grown decision tree on the AI image benchmark. The graph starts from strong priors about what makes an image AI-generated; the tree starts from labels alone and grabs whatever separates the training images, such as a square image size.

This is a hypothesis, not a result. It makes three claims, and each one gets its own test below:

1. Rules stated as a cause and a mechanism generalize; rules stated as a surface cue overfit.
2. Strong priors are what let a labeler learn from a few examples, the way a person does.
3. The knowledge graph won because of its priors, not because it is a graph. A tree given the same priors should close most of the gap.

## The stove example

A person who holds a hand over a lit stove once learns "fire causes heat, which causes cell damage when I hold my extremities nearby for too long." They do not learn "the blue ring causes pain." That one burn is enough because the rule was mostly in place before it happened.

Because they learned the mechanism, they never run the three tests a pure pattern learner would need:

| Test a pattern learner would need | Why a person skips it | The same thing in machine learning terms |
| --- | --- | --- |
| Try the neighbor's stove | The rule is about fire, not about this stove | Generalizing to new instances and new sources (distribution shift) |
| Rotate the hand and try again | Burning does not depend on the angle of the hand; a person already knows that | Invariance to a nuisance change such as rotation |
| Try a red campfire | Colour goes with temperature but does not cause the burn; red is a little cooler and still burns | A surface feature that correlates with the label but does not cause it (a shortcut) |

The rule has three parts, and each carries knowledge from before the burn: a cause (fire), a mechanism (heat, then cell damage) and conditions (extremities, nearby, too long). The burn only had to confirm which known mechanism applied. That is what a prior is: knowledge that narrows the space of possible rules before any example arrives, so one example is enough to pick the right rule.

The conditions matter as much as the cause. The rule also says when nothing happens: a quick pass of the hand, a stove that is off. A surface rule cannot say that, because it does not know why it worked.

## Fundamental rules versus surface cues

A rule can sit on one of four levels, and only the top two survive a change in the data.

| Level | What the rule says | Stove | AI images | MNIST digits | Holds when the data changes? |
| --- | --- | --- | --- | --- | --- |
| 1. Observation | This example had this label | "This stove hurt me" | "Image 123 is AI" | "This exact picture is an 8" | No |
| 2. Surface cue | Something that came with the label in this data | "The blue ring causes pain" | "Square images are AI" (249 of 250 AI images in our set are square) | "Ink at the centre of the grid means 8" | Only in data collected the same way |
| 3. Mechanism | Why the label happens, and when it does not | "Fire makes heat, heat damages cells, if the hand stays close too long" | "A generator draws hands as texture with no skeleton behind them, so finger counts and joints drift; not when blur, gloves or a prosthetic explain it" | "An 8 has two closed loops; a 3 leaves both open on the left" | Yes, across sources, angles and colours |
| 4. Principle | The fundamental rule many mechanisms follow from | "Heat damages tissue" (also true of kettles, irons, the sun) | "A photo records light from a real scene, so it obeys physics, anatomy, optics and spelling; a generator has no scene behind it, so it fails where the whole image must agree" | "A digit is defined by how its strokes connect, not by where the ink lands" | Yes, also in areas never trained on, as long as the principle is true |

A learner that starts from labels alone climbs this ladder from the bottom and often stops at level 2, because a surface cue is the easiest thing that fits. A learner with strong priors starts at levels 3 and 4 and uses the examples to check which mechanism applies and where its edges are.

The hand-written v0.1 policy graph (`policy-graph/Generative_AI/v0.1`, `policy-graph/MNIST_Digits/v0.1`) is already written mostly at level 3. Its hands node names the mechanism and the exceptions; its MNIST 8 node calls "two enclosed regions" the decisive feature; and its boundary nodes say what is not evidence, such as compression, filters and game renders. Those boundary nodes are the red campfire: they tell the judge which look-alike cues to ignore.

## Why strong priors prevent overfitting

With few examples, many rules fit the training data equally well, and a learner without priors picks whichever fits best, which is usually the shortcut. On 100 training images, "square", "thin bright outline" and "eyeglasses" all separated some AI images from real ones. Nothing in the labels alone says that these are worse rules than "hands with fused fingers".

A prior ranks the candidate rules before any example arrives:

```
p(rule | data) ∝ p(data | rule) · p(rule)
```

When the data is small, the prior term decides. A rule that comes with a mechanism gets a high prior; a rule whose only support is that it fit this sample gets a low one, so it needs much more evidence before it is kept.

- **Less variance.** A prior acts as a regularizer. It accepts a little bias in exchange for a large cut in variance, and variance is what overfitting is.
- **Fewer false discoveries.** A learner with no priors has to try many candidate rules, and each extra candidate is another chance to fit noise. Our chance test pays for that: the bar gets stricter with every candidate, and with 11 or more candidates per family, 200 permutations could never clear it. Priors shrink the search to a few plausible rules.
- **Learning from few examples.** The judge model arrives with a world model of hands, light, text and strokes, as a person does. The policy's job is to point that knowledge at the right mechanism; the labeled examples only confirm it and set the thresholds.

A strong prior is only an asset when it is right. A strong wrong prior ("smooth skin means AI", which would flag every beauty-filtered photo) is bias that a few examples cannot wash out. That is why the recall and FPR gate stays: it is how RUSH corrects a prior that the data contradicts.

## What we have seen so far

On the AI image benchmark (val200, 100 AI and 100 real images), the arm that carries the most prior knowledge to the judge wins, and the arm that learned from labels alone found shortcuts. Figures from `docs/FINDINGS-round-one.md`:

| Arm | Judge | AI images missed | Real photos flagged | Right of 200 |
| --- | --- | --- | --- | --- |
| Graph v0.1, whole text | Gemini 3.1 Flash-Lite | 17% | 9% | 173 |
| Seed tree, 4 questions compiled from v0.1 | Gemini 3.1 Flash-Lite | 39% | 3% | 158 |
| Grown tree, 2 splits drafted from labels (old F1 gate) | Gemini 3.1 Flash-Lite | 12% | 36% | 152 |
| Seed tree through the Decisions API, cut picked on validation | GPT-6 Luna | 19% | 29% | 152 |

The graph is ahead of the seed tree and the grown tree beyond chance (paired tests, p 0.013 and 0.009). Growing the tree from labels traded 27 fewer misses for 33 more false alarms.

Every question the tree arm drafted from labels sits at level 2 of the ladder or below:

| Rule the tree arm proposed | Level | What happened |
| --- | --- | --- |
| "Are the image's width and height equal?" | Surface cue (file format) | At the gate, recall 0.07 to 0.87 and FPR 0 to 0.41; refused. Within groups of the same shape and source its separation falls from 0.36 to 0.11 |
| "A thin bright outline tracing the main subject's edge" | Surface cue | Kept under the old F1 gate; yes on 74 of 100 AI and 60 of 100 real validation images; judges agreed on 53% |
| "Is a person wearing eyeglasses or sunglasses?" | Subject proxy | Kept under the old F1 gate on 6 yes answers; refused on replay under the recall and FPR gate |
| "Is a nonhuman animal the main subject?" | Subject proxy | Proposed, not chosen |

This evidence fits the hypothesis but does not prove it. The seed tree was compiled from the same v0.1 graph and still lost, 158 to 173, so part of the gap comes from the format: four yes/no questions carry far less of the graph than its 17 nodes with their exceptions, and one wrong answer sends an image down the wrong branch for good. Both arms also share a blind spot, AI images that show none of the listed artifacts. MNIST cannot speak to priors yet: the judges are near the ceiling with the v0.1 graph, and the five-tree forest started on 20 December has not reported.

## Hypotheses

| | Hypothesis | Prediction | What would prove it wrong |
| --- | --- | --- | --- |
| H1 | Rule level predicts robustness | Rules at levels 3 and 4 keep their accuracy when the source, angle or encoding of the images changes; rules at level 2 lose it | Surface and mechanism rules lose the same amount under the same shift |
| H2 | Priors buy sample efficiency | With priors, an arm trained on 10 to 25 images is already close to its accuracy at 100; without priors, it is far from it | The learning curves with and without priors have the same shape |
| H3 | The graph won because of its priors, not its format | Giving the tree the same priors closes most of the gap; taking the priors out of the graph opens one | The graph keeps the same lead whether or not either has priors |
| H4 | Fundamental rules converge | Trees and graphs grown with priors from different seeds and orders settle on the same rules more often than those grown from labels alone | Rule overlap across seeds is the same with and without priors |
| H5 | The gate catches a wrong prior | A planted wrong prior looks good on training images but fails the shortcut check, the shift tests or the gate | A planted wrong prior passes every check and is kept |

## Experiments

Cheapest first. Costs are rough estimates from round one prices; confirm with `--estimate`. All read the working benchmark (val200); the final benchmark (test200) stays locked until the whole study ends. Paid runs follow the project's budget rule: the standing $10 a day, anything larger needs the owner's go.

The core test (E1) is a 2x2, each cell read once on the same images by the same two judges:

| | Tree (yes/no questions) | Graph (whole text to the judge) |
| --- | --- | --- |
| **Rich priors** (why, mechanism, exceptions) | v0.1 compiled into questions that keep each exception (to build) | v0.1 as written (have: 173 of 200) |
| **Poor priors** (cues only) | Questions drafted from labels alone (closest today: grown tree, 152) | The same cues with the why and the exceptions removed (to build) |

A fifth cell with no policy at all measures the judge's own prior. Prediction (H3): moving up a row changes the score more than moving across a column. Today's seed tree (158) sits between the two tree cells.

| Step | Tests | What it does | Data | Cost (estimate) | Needs |
| --- | --- | --- | --- | --- | --- |
| E0. Grade the rules we have | H1 | Place the 17 v0.1 nodes and the 34 questions of the December tree runs on the ladder with a written rubric and two raters; compare each level's separation overall and within shape and source groups | Answers already paid for | Under $0.10, no judge calls | Nothing |
| E1. Priors by format, read only | H3 | Read the four cells plus the no-policy cell | val200 | $3 to $6 | Standing budget |
| E5. Plant a wrong prior | H5 | Add "square images are AI" or "smooth skin means AI" to v0.1 and see which check stops it | val200 and the red campfire set | About $1.50 | Standing budget |
| E2. Shift tests | H1 | Read the E1 cells on the three shifted sets below | Shifted copies of val200, selected pairs, a new-source set | $8 to $15 | Owner's OK to read unused source images |
| E3. Learning curves | H2 | Grow both arms with and without priors from 10, 25, 50 and 100 training images | Training pool, same validation and benchmark | About $15 for the two ends on the graph arm; about $60 for the full grid | Owner's go |
| E4. Convergence | H4 | Two 5-tree forests, with and without priors in the drafter; compare rule recurrence | MNIST first, then AI images | About $15 per forest | Owner's go |

The three shifted sets are the stove's three tests:

- **The neighbor's stove (new source).** AI images from generators, and photos from cameras, not in the training data (about 19,000 unused images in the GenAI source tree).
- **The rotated hand (nuisance change).** The same 200 images mirrored, turned 90 degrees and re-saved as a lower-quality JPEG. Nothing is cropped, per the standing rule.
- **The red campfire (cue and cause come apart).** Pairs selected, not edited: AI images that are not square next to real photos that are; real photos with beauty filters; stylized AI art next to game renders.

In E3 and E4, "with priors" means the drafter gets the area's fundamental rule and must write every rule as cause, mechanism, visible effect and exceptions; "without" is today's prompt. In E4, two questions count as one rule when their answers agree on at least 90% of training images, as `pipeline/tree/forest.py` already does.

## What changes in RUSH (none built yet)

1. **A rule template for nodes and questions:** cause, mechanism, visible effect, exceptions. A tree question carries its exceptions inside it: "Do the hands show extra or fused fingers that blur, gloves, a prosthetic or a crop cannot explain?"
2. **A fundamental rule at the root of each area**, in the root node and the drafter prompt (level 4 above). Working statements, to be refined as results come in.
3. **The drafter must give the why.** A rule whose only support is that it separated the training images is recorded as a surface cue and needs a larger effect and a stricter chance test before the gate sees it. This extends PR 10's guidance (no subject proxies, no image-file questions) and its shortcut check.
4. **An invariance check beside the shortcut check:** score each candidate on mirrored and re-encoded copies of its training images; refuse it when its separation falls by more than half, the shortcut check's threshold. Costs one more read of those images per candidate.
5. **Rule level in the audit trail:** a `rule_level` field (observation, surface cue, mechanism, principle) on every node and question, set by the drafter, checked by a rater and shown in the Prompt lab beside node purity.

Put them behind switches, off by default, so earlier runs stay comparable.

Suggested home page text (the site work owns the final wording):

> If you hold your hand over a stove, you don't learn "blue rings cause pain"; you learn that fire makes heat and heat damages skin if you stay too long, and you never need to test your neighbor's stove. RUSH teaches AI labelers the same way: each rule in its policy says why a label applies and when it does not, not just which pixels came with it. Our bet, which we are testing, is that strong priors like these keep a labeler from overfitting, so it can learn from a handful of examples, as a person does.

## How the policy grows: one or two rules per step

The policy grows by one or two rules per iteration, so every change in recall and FPR can be traced to the rule that drove it. A full cycle is 10 or 20 iterations, and a run can have several cycles, each starting from the last accepted version (the project owner, 20 December 2026).

| Term | Meaning | In the code today |
| --- | --- | --- |
| Iteration (step) | The drafter proposes one or two rules, as new or changed graph nodes or one tree split, and the gate keeps or rejects them | One "cycle" of the loop. The graph arm allows up to 3 changed node files per edit (`--max-changes`, cap 5); the tree arm grows at most one split |
| Cycle | 10 or 20 iterations over the training pool | One run at `--k-max 10` or `20` (default 5) |
| Multiple cycles | Further cycles start from the last accepted policy, like epochs | Not one command yet; a run can start from a later version with `--policy-version` |

Why one or two rules at a time:

- **Attribution.** A step's change in recall and FPR then has one primary driver, so the audit trail can say which rule did it and why. With many rules per step the credit is spread, and a shortcut can hide behind a good rule.
- **A clean test of the priors hypothesis.** Each kept rule carries its own rule level, mechanism and recall and FPR change, so H1 can be read straight off the trail.
- **The stove.** One experience confirms one rule.

To match this, the graph arm's default should drop to `--max-changes 2`, and a stack of drafts (`--stack-size`) should hold at most two rules, or the record must split the gain per rule.

Each accepted step records and shows:

- The key rule: its text, rule level, mechanism and exceptions.
- Its change in recall and FPR on validation, from the step before and from the start of the run.
- The validation images it flipped, wrong to right and right to wrong.
- When a step kept two rules, each rule's share. For a tree split this is exact, because the flipped images passed through it; for a graph, re-read only the flipped images with each rule alone, a few cents per step.

On the site's 2D plot (misses against false alarms, bottom left better), choosing a step opens a panel on the right with this summary: the primary driver of the improvement, and why it moved recall and FPR. The owner's reference is a slide that plots each point as a change from a baseline, with the good quadrant (more recall, fewer false positives) shaded. The site owns the drawing; this note says what the record behind it must hold.

## Risks and confounds

| Risk | Why it matters | How the plan handles it |
| --- | --- | --- |
| The judge brings its own priors | No arm is prior-free; "poor priors" means the policy carries none | The no-policy cell measures the judge's own prior |
| Authorship, not priors | v0.1 was written by a person who knew the task | Rich and poor cells share the same cues and author |
| Format, not priors | The seed tree lost 158 to 173 with the same source | The 2x2 measures the format effect on its own |
| A strong wrong prior | Raises FPR, the costly error in trust and safety | The hard recall and FPR gate stays; E5 tests it on purpose |
| Generators improve | Artifact rules weaken as generators get better | State rules at the principle level, refresh the benchmark, keep provenance cues |
| Small sets and noisy reads | Under about 10 images of 200 is noise; re-reading removed 69 of 115 first-reading flips | Paired tests, re-asks, 500 to 1,000 validation images next |
| Benchmark reuse | Every arm has read val200 many times | Final claims only on test200, read once |
| Rule level is a judgement call | Raters can disagree | Written rubric, two raters, agreement reported |

## Next steps that need no spend

1. Write the grading rubric and grade the 17 v0.1 nodes and 34 December tree questions (E0).
2. Build the poor graph and the rich tree.
3. Make the shifted copies of val200 and select the red campfire pairs.
4. Add the rule template and `rule_level` to the drafter prompts behind a switch.
5. Use the five-tree MNIST forest's rule overlap as the baseline for E4 when it reports.

## References

- Geirhos et al., [Shortcut learning in deep neural networks](https://arxiv.org/abs/2004.07780), Nature Machine Intelligence 2, 665 to 673 (2020).
- Lapuschkin et al., [Unmasking Clever Hans predictors and assessing what machines really learn](https://pmc.ncbi.nlm.nih.gov/articles/PMC6411769), Nature Communications 10, 1096 (2019).
- Lake, Ullman, Tenenbaum and Gershman, [Building machines that learn and think like people](https://arxiv.org/abs/1604.00289), Behavioral and Brain Sciences 40, e253 (2017).
- Tenenbaum, Kemp, Griffiths and Goodman, [How to grow a mind: statistics, structure, and abstraction](https://collaborate.princeton.edu/en/publications/how-to-grow-a-mind-statistics-structure-and-abstraction/), Science 331, 1279 to 1285 (2011).
- Arjovsky, Bottou, Gulrajani and Lopez-Paz, [Invariant risk minimization](https://arxiv.org/abs/1907.02893), arXiv 1907.02893 (2019).
- Schölkopf et al., [Toward causal representation learning](https://arxiv.org/abs/2102.11107), arXiv 2102.11107 (2021), also in Proceedings of the IEEE.

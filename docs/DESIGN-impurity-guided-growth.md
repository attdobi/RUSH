# Impurity-guided growth for trees and knowledge graphs

RUSH changes the questions or policy rules a model reads. Model weights stay fixed. Training images supply examples and candidate scores. Validation images decide which changes survive. Keep benchmark images out of question banks, drafts and selection. Repeated comparisons on the same benchmark are exploratory.

## What node purity measures

A pure node contains one reference class. A mixed node has higher Gini impurity or entropy. A pure node can still predict the wrong label every time.

* Each tree sample pairs an image with a router. Every node along its path gets the final prediction, so an internal node’s accuracy describes the whole subtree below it.
* Each decisive graph vote counts at every policy node it cites. Node counts overlap. A citation alone cannot establish which rule caused an error.

[`purity.py`](../pipeline/experiment/purity.py) records the class mix, sample and image counts, errors and decision rates. On binary tasks, `--fp-cost` weights negative samples in purity, error totals and boosting loss. It defaults to 1 and leaves the validation rule unchanged. [The purity report](../scripts/node_purity_report.py) works from saved answers. Use `--role fit` for growth decisions.

## How a tree selects features

In [the tree runner](../scripts/run_tree_experiment.py), a feature is a yes or no question. The default run starts with one leaf, adds up to 20 training images per iteration and attempts one split per iteration for five iterations. `--init-tree` supplies a starting policy. `--k-max 0` scores it without growth.

1. **Choose a leaf.** The default `--leaf-priority errors` tries the eligible mixed leaf with the most training errors. `--leaf-priority impurity` ranks leaves by total sample weight times weighted impurity. This bounds what a perfect split could remove. A failed leaf must gain more samples before another attempt.
2. **Compare questions.** By default the drafter proposes three. [Split scoring](../pipeline/tree/growth.py) selects the largest decrease in Gini impurity across the two children. `--criterion entropy` changes that measure. Ties favor fewer errors, then question ID. Missing answers follow the more common known branch, with ties going to no.
3. **Reject weak splits.** Defaults require different child labels, gain of at least 0.01 and three effective images per child, measured as samples divided by router count. Depth is capped at four and leaves at 16. The permutation test shuffles labels by image within matching router groups. Its default 0.05 threshold is divided by the number of questions tested in that attempt. This correction covers one attempt only.

## Candidate screens and shortcuts

| Switch | Single tree | Boosting |
| --- | --- | --- |
| `--candidates` | 3 | 8 |
| `--carry-over` | 1 rejected question | 0 |
| `--drafter-feedback` | off | on |
| `--examples-mode` | random | contrast |
| `--screen-min-yes` | 0 | 10 answers |
| `--screen-min-agreement` | 0 | 0.70 |

Agreement measures unanimity on images read by multiple routers. The screen skips that check when agreement cannot be measured. Feedback includes past attempts and validation rates. Contrast examples pair errors with examples from another class.

Tree mode accepts up to 40 questions via `--question-bank`. It switches candidate batching from `per_question` to `per_image`. Bank questions compete with new questions at each attempted leaf. [The bank builder](../scripts/build_question_bank.py) ranks usable questions by the absolute gap in yes rates between classes, preferring the within-group gap when available. Bank rank never guarantees a split.

For binary tasks, `--shortcut-check on` enables an optional [tree screen](../pipeline/experiment/cue_bank.py). For gaps of at least 20 percentage points, it compares answers within groups of the same image shape and source. It rejects a question if groups containing both classes cover less than half the answers, the gap reverses or its magnitude falls below half the original. Missing metadata and unmeasured shortcuts limit this check. It defaults to off and does not apply to boosting or multiclass trees.

## Boosted trees

[`--mode boost`](../pipeline/tree/boost_crank.py) supports binary tasks only. Each round tests questions on all training images seen so far. It fits a small tree by estimated reduction in logistic loss, using each prediction’s error and the curvature of the loss. Accepted trees add points to a running score. A positive score predicts the positive class.

Defaults use depth two, learning rate 0.5, L2 regularization 1 and minimum child curvature 1. Size and permutation checks still apply. The gate judges each round as a unit.

## Forests and merges

[The forest runner](../scripts/run_tree_forest.py) grows five trees by default with different seeds on one split plan. It pools their questions and reuses training answers by default. Each comparison uses images with complete answers across the panel. Check coverage before comparing scores.

One merge fits a tree from pooled training answers. A second lets a model combine existing questions using training statistics and validation scores. `--no-llm-merge` skips it. Separate fits on alternating trees measure agreement. The best single tree by validation accuracy across image and router pairs becomes the reference. Each merge faces the hard gate on panel votes using fixed answers without repeat calls. Agreement between trees does not measure correctness.

## Knowledge graph optimizer

[The graph runner](../scripts/run_experiment.py) samples errors randomly by default (`--strategy random_misalignment`). `--strategy impurity_focus` selects the cited node with the largest weighted error total among nodes where at least two judges erred. It records a single-judge fallback if needed. The drafter sees that node’s errors and correct examples first, with guidance to split, narrow or broaden the rule.

By default an edit can change three node files. The training screen (`--draft-screen on`) allows two attempts. A draft must correct more decisions than it breaks, improve recall or reduce false positives, and keep both rates within tolerance. The gate normally judges one edit at a time. `--stack-size` can group screened edits for one verdict.

## What the default gate protects

The [hard gate](../pipeline/experiment/__init__.py) requires higher recall or a lower false positive rate. The other rate may worsen by at most three percentage points or one image’s effect, whichever is larger. Both must stay within tolerance of the run’s start and cannot both worsen against it. A new run resets that reference.

By default the gate counts all validation images, treating undecided votes as unflagged. Growth runs reread changed outcomes twice. Corrections must beat new errors in a one-sided sign test at 0.10. A first split from one leaf instead needs a net increase in correct images alongside the rate checks. `--flip-check-at-stump` restores the sign test.

Graph runs also give a reviewer model veto power by default. The optional `--boost-gate soft` tests a drop in validation log loss while keeping both rates within tolerance and forbidding a net increase in errors. Switching to `--gate-objective macro_f1` replaces the separate rate checks. Reusing validation for selection means a passing gate still needs independent evaluation.

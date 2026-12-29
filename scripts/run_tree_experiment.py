#!/usr/bin/env python3
"""Grow a decision-tree policy (the tree arm of the tree-vs-graph comparison).

The first question asks for the task label. Every learned split below it
asks one yes/no question about the image. The resulting decision
is deterministic given the answers. Growth follows the knowledge-graph loop's
defaults (``scripts/run_experiment.py``): seeded training batches, one drafter
call and one split attempt per cycle. The default gate checks recall and
false positive rate separately. Macro-F1 is available for legacy runs.
GenAI starts with the simple question as its root, including boost mode.
The router's yes/no answer sets the original prediction. The usual rate
gates apply from the first learned split. Constant predictions and custom
seeds remain available offline for historical comparisons.
MNIST starts with the direct Decisions digit question, one choice over 0–9.
A digit branch can then split on a visual cue. Boost remains binary only.

    k = 0   score the starting tree on the gate items
    k >= 1  route a new training batch -> pick the leaf with the most training errors
            -> drafter proposes candidate questions -> routers answer them on
            the training items at that leaf -> best split by impurity decrease ->
            gate -> accept or skip
    end     (--validation-final) score start and final trees on the locked
            benchmark (test) items; (--flip-repeats N) re-ask the frozen tree N
            times with no cache and report how often outcomes change;
            (--document-final) also hand the final tree to the ordinary judge
            panel as a Markdown policy document and score that on the benchmark (test)

SAFE BY DEFAULT. Without ``--live --allow-spend`` nothing leaves the machine:
routers and the drafter are offline fakes. ``--estimate`` prints worst-case
call counts and a cost bound and exits. A live run also needs
``--max-cost-usd``. The cap is checked before every router call is sent and
before each drafter exchange, so a run can pass it only by the calls already
in flight (``--concurrency`` per judge); answers already paid for stay in
``answers.jsonl``.

Dry run (no spend, proves the plumbing; no split is expected to pass):

    python scripts/build_split_plan.py --area Generative_AI --seed 42
    python scripts/run_tree_experiment.py --area Generative_AI \
        --models openai/gpt-6-luna-low,anthropic/claude-haiku-5-5-low,google/gemini-3.5-flash-lite \
        --split-plan data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json \
        --validation-final

Dry run with a planted synthetic signal (still no spend; the numbers describe
the simulator, not a model):

        ... --simulate-accuracy 0.9

Live growth requires a fingerprinted development-only plan. Only the
training and validation (gate) roles can be read. The benchmark and
document readouts above are for historical, offline plans only.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _public_path(path: Path | str | None) -> str | None:
    """A path fit for a run record that may be published: relative to the
    repository when inside it, ``~``-relative when under the home folder,
    else the file name alone. Never an absolute path (public repo rule)."""
    if path is None:
        return None
    p = Path(path).expanduser()
    if not p.is_absolute():
        return str(path)
    for base, prefix in ((ROOT, ""), (Path.home(), "~/")):
        try:
            return prefix + str(p.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return p.name
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import grown_graph  # noqa: E402
from pipeline.experiment.spend import UsageLog  # noqa: E402
from pipeline.experiment.split_plan import POOL_SPLIT, load_split_plan  # noqa: E402
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default  # noqa: E402
from pipeline.manifest import VALID_SPLITS  # noqa: E402
from pipeline.providers.decisions import LOCAL_PREFIX, is_decision_model, zero_shot_question  # noqa: E402
from pipeline.providers.registry import on_our_own_card  # noqa: E402
from pipeline.scoring import _common  # noqa: E402
from pipeline.scoring.decision_quality_multiclass import make_label_coercer  # noqa: E402
from pipeline.scoring.tasks import MNIST_MULTICLASS, task_for_area  # noqa: E402
from pipeline.tree import question_pool  # noqa: E402
from pipeline.tree.answers import (  # noqa: E402
    DECISIONS_MODELS,
    DECISIONS_PREFIX,
    ROUTER_SYSTEM_PROMPT,
    ROUTER_USER_INSTRUCTIONS,
    FakeRouter,
    ImageRef,
    build_router,
    known_router_ids,
)
from pipeline.tree.crank import (  # noqa: E402
    ASK_SCOPES,
    GATE_MODES,
    QUESTION_SHAPES,
    TreeConfig,
    TreeCrank,
    mint_tree_experiment_id,
    tree_experiments_root,
)
from pipeline.tree.drafter import MAX_CANDIDATES_HARD_CAP, fake_question_drafter  # noqa: E402
from pipeline.tree.first_answer import SURE  # noqa: E402
from pipeline.tree.growth import CRITERIA, DEFAULT_PERMUTATIONS  # noqa: E402
from pipeline.tree.model import ROOT_ID, DecisionTree  # noqa: E402
from pipeline.web.demo_area import (  # noqa: E402
    DEFAULT_POLICY_AREA, DIGIT_IMAGE_AREAS, FLAG_POLICY_AREA, MNIST_POLICY_AREA,
)

# Assumptions behind --estimate (stated in its output; none is a measurement).
EST_IMAGE_TOKENS = {**{area: 300 for area in DIGIT_IMAGE_AREAS}, "default": 1500}
EST_QUESTION_TOKENS = 60
DOCUMENT_READOUT_MAX_CONCURRENCY = 4   # run_bulk_labeling.py advises at most 4 per provider
EST_ANSWER_TOKENS = 20      # output per extra question in a batched call
EST_DRAFTER_INPUT_TOKENS = 6000
EST_DRAFTER_OUTPUT_TOKENS = 2500
DRAFTER_PARSE_ATTEMPTS = 3


# Tree, boost and forest runs default to Astra medium independently of
# exp.DEFAULT_DRAFTER_MODEL. The startup message names the chosen drafter.
TREE_DRAFTER_MODEL = "openai/gpt-6.3-astra-medium"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", default=MNIST_POLICY_AREA)
    ap.add_argument("--models", required=True,
                    help="Router panel, comma-separated: registry ids and/or "
                         "decisions/gpt-6-luna (OpenAI Decisions API), "
                         "decisions/gemini-decision-2 (Google Decisions API), "
                         "decisions/local/<name> (an open Decisions model on a server "
                         "of your own, with --question-shape alone).")
    ap.add_argument("--split-plan", type=Path, required=True,
                    help="Frozen training / validation (gate) / benchmark (test) plan from scripts/build_split_plan.py.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Run seed (default: the split plan's seed).")
    ap.add_argument("--k-max", type=int, default=5, help="Crank turns (cycles).")
    ap.add_argument("--batch-n", type=int, help="New training items per cycle (40 for the direct digit root, 20 otherwise).")
    ap.add_argument("--init-tree", type=Path, default=None,
                    help="Replay a supplied starting tree offline. Live runs accept only "
                         "the exact direct question and original class leaves for this dataset.")
    ap.add_argument("--stump-label", default=None,
                    help="Offline only. Start at a constant prediction for historical comparisons. "
                         "The bootstrap and synthetic simulations use the first class by default.")
    ap.add_argument("--candidates", type=int, default=None,
                    help=f"Candidate questions per drafter call (1-{MAX_CANDIDATES_HARD_CAP}; "
                         "default 3 in tree mode, 8 in boost mode).")
    ap.add_argument("--refine-rounds", type=int, default=0,
                    help="Extra drafter calls per split attempt that see measured results "
                         "of the earlier candidates (0 = one drafter call per cycle, "
                         "matching the knowledge-graph loop).")
    ap.add_argument("--carry-over", type=int, default=None,
                    help="Best rejected questions per leaf that are asked again, on more "
                         "training items, the next time that leaf is tried (default 1 in "
                         "tree mode, 0 in boost mode; 0 = off). They join that attempt's "
                         "chance-test family and the gate still decides.")
    ap.add_argument("--splits-per-cycle", type=int, default=1)
    ap.add_argument("--criterion", choices=list(CRITERIA), default="gini")
    ap.add_argument("--leaf-priority", choices=["errors", "impurity"], default="errors",
                    help="Which leaf to split next: errors (most fit errors, default) or "
                         "impurity (largest weighted impurity mass = best-first growth; "
                         "see docs/DESIGN-impurity-guided-growth.md).")
    ap.add_argument("--fp-cost", type=float, default=1.0,
                    help="Weight of a negative (a possible false positive) in the "
                         "impurity priority, the node purity table and, in boost mode, "
                         "the loss. 1 = neutral.")
    # Drafter fixes (docs/drafter-acceptance-review.md, plan step G). Off by
    # default in tree mode (runs stay comparable), on in boost mode.
    ap.add_argument("--drafter-feedback", choices=["on", "off"], default=None,
                    help="on: the drafter packet carries the gate rule, current recall "
                         "and FPR, and every question tried so far with its measured "
                         "separation and judge agreement (default off in tree mode, on "
                         "in boost mode).")
    ap.add_argument("--root-examples", type=Path, metavar="FILE",
                    help="Private JSON list of 2 to 20 distinct, class-balanced training IDs "
                         "in presentation order. Replaces the random sample at the root only. "
                         "Requires --binary-stump-bootstrap, --k-max 1, --examples-mode random "
                         "and --batch-n equal to the training set size.")
    ap.add_argument("--judge-evidence", type=Path, action="append", default=[], metavar="FILE",
                    help="label_votes.jsonl of a judge pass on the simple question over the "
                         "training images (repeatable). The drafter then sees each judge's "
                         "label, confidence and short reason beside every example.")
    ap.add_argument("--root-answers", type=Path, action="append", default=[], metavar="FILE",
                    help="label_votes.jsonl of passes in which the --models judges answered the "
                         "simple question on every training and validation image (repeatable). "
                         "The tree starts from those answers and asks only follow-up questions, "
                         "so a graph and a tree with one judge share the same start. Yes/no "
                         "tasks and the simple starting question only.")
    ap.add_argument("--root-answers-again", type=Path, action="append", nargs="+", default=[],
                    metavar="FILE",
                    help="The files of one more reading of the same questions by the same judges, "
                         "once for each reading that --gate-reask adds. Needed for "
                         "--sum-readings with --root-answers.")
    ap.add_argument("--start-policy", metavar="EXP", default=None,
                    help="The graph run whose rules the judges had for --root-answers. The tree then "
                         "grows below the graph's answers. The writers see its rules, and a final "
                         "reading starts the tree from the same graph.")
    ap.add_argument("--examples-mode", choices=["random", "contrast"], default=None,
                    help="contrast: drafter examples come as pairs, a wrongly decided "
                         "image next to one of the other class decided the same way "
                         "(default random in tree mode, contrast in boost mode).")
    ap.add_argument("--contrast-pairs", type=int, default=TreeConfig.contrast_pairs, metavar="N",
                    help="With --examples-mode contrast in tree mode: at most N pairs, whatever the "
                         "number of classes (default: as many images as the random mode shows).")
    ap.add_argument("--candidate-batching", choices=["per_question", "per_image"],
                    default=None,
                    help="tree: per_image asks every candidate about an image in one "
                         "router call, so screening many candidates is cheap (boost "
                         "mode always does).")
    ap.add_argument("--screen-min-yes", type=int, default=None,
                    help="A candidate needs at least this many yes answers to be chosen "
                         "(default 0 = off in tree mode, 10 in boost mode).")
    ap.add_argument("--screen-min-agreement", type=float, default=None,
                    help="A candidate needs the judges to agree on at least this share "
                         "of images (default 0 = off in tree mode, 0.7 in boost mode).")
    ap.add_argument("--shortcut-check", choices=["off", "on"], default="off",
                    help="Tree mode: refuse a candidate whose separation at the leaf vanishes "
                         "among images of the same shape and source (default off; "
                         "pipeline/experiment/cue_bank.py).")
    ap.add_argument("--training-screen", choices=["off", "on"], default="off",
                    help="Tree mode, on for a tree that is compared with a graph: before the "
                         "gate, a question must fix more of the training images seen so far "
                         "than it breaks and keep recall and FPR within the gate's tolerance, "
                         "as a graph draft must. The steps also use the graph's training "
                         "images and wording rules, and a reply refused for its wording is "
                         "asked again without using a draft (default off).")
    ap.add_argument("--redraft-images", type=int, default=0, metavar="N",
                    help="With --training-screen on: after a question fails, show the drafter up "
                         "to N training images it broke and has not seen (default 0).")
    ap.add_argument("--sum-readings", action="store_true",
                    help="With --training-screen on: ask each changed image --gate-reask more times "
                         "with and without the question and add up the right answers, instead of "
                         "counting images by their majority. The question must gain more than "
                         "--gate-flip-alpha allows for chance, judged by request of ten. Applies to "
                         "the training check and the gate. The gate also holds the first reading, "
                         "the one of all images, to its limits. The drafter sees only mistakes that "
                         "repeat in every reading. The graph worker has the same option.")
    ap.add_argument("--screen-alpha", type=float, default=TreeConfig.screen_alpha, metavar="P",
                    help="With --sum-readings: a question passes the training check when chance "
                         "would give its gain with at most this probability, divided by the "
                         "number of questions this step has tested, on images its writer was not "
                         "shown. Recall and FPR are then limited at the gate only. The graph "
                         "worker has the same option (default 1, off).")
    ap.add_argument("--first-batch-n", type=int, default=None, metavar="N",
                    help="Training images of the first step (default: --batch-n).")
    ap.add_argument("--min-mistakes", type=int, default=TreeConfig.min_mistakes, metavar="N",
                    help="With --sum-readings: ask a new question only where at least N mistakes "
                         "repeat in every reading, and first where most do (default 1). Several "
                         "in one request of ten images count once.")
    ap.add_argument("--every-branch", action="store_true",
                    help="With --screen-alpha: ask a question that changes answers at its branch "
                         "also at every other branch where it corrects answers, and check all "
                         "its changes together.")
    ap.add_argument("--waiting-questions", action="store_true",
                    help="With --screen-alpha: a question whose two branches predict the same "
                         "label may stay in the tree until a question below it changes an answer. "
                         "The gate then decides on both.")
    ap.add_argument("--writers", type=int, default=TreeConfig.writers, metavar="N",
                    help="With --screen-alpha: N drafters work side by side, each on one kind of "
                         "mistake (a branch and the true label of the images it gets wrong), and see "
                         "right answers next to the mistakes. Every question goes into a pool and is "
                         "asked on one half of the training images. The best ones are then checked "
                         "one at a time on the other half and at the gate. All training images are "
                         "there from the first step (default 0, one drafter at one branch).")
    ap.add_argument("--pool-min-net", type=int, default=TreeConfig.pool_min_net, metavar="N",
                    help="With --writers: a question of the pool is worth a check when it sets at "
                         "least N more images right than wrong on the half it was asked on, and new "
                         "questions are written when none is (default %(default)s).")
    ap.add_argument("--idle-rounds", type=int, default=TreeConfig.idle_rounds, metavar="N",
                    help="With --writers: growth ends after N rounds of writers in a row that gave no kept question "
                         "(default %(default)s). The graph worker has the same option. 0 with --split-on-confidence: "
                         "no writer is asked.")
    ap.add_argument("--split-on-confidence", action="store_true",
                    help="With --writers: the pool starts with the questions whether the judge was at least "
                         f"{', '.join(map(str, SURE[:-1]))} or {SURE[-1]}% sure of its first answer. The first answer "
                         "settles them, so they need no call.")
    ap.add_argument("--second-reader-votes", action="append", default=[], type=Path, metavar="FILE",
                    help="label_votes.jsonl of another judge under the simple question, for every image of this "
                         "plan. Repeatable. With --split-on-confidence the pool also gets questions on how sure "
                         "that judge is, once no question about the judge itself is worth a check. A finished "
                         "tree with such a question needs it as well. Yes/no tasks only.")
    ap.add_argument("--per-request", dest="root_per_request", type=int, default=TreeConfig.root_per_request,
                    metavar="N", help="Images that shared a request when the judges gave their first answers "
                                      "(default %(default)s).")
    ap.add_argument("--short-trials", action=argparse.BooleanOptionalAction, default=TreeConfig.short_trials,
                    help="With --writers and --question-shape judge, branch or alone: a chat judge answers yes or no "
                         "alone while the questions of the pool are only ranked. Every check keeps the score and "
                         "the reason. The graph worker has the same option.")
    ap.add_argument("--short-answers", action="store_true",
                    help="With --question-shape judge, branch or alone: a chat judge answers every question below the "
                         "first with yes or no alone, in the checks too. The final reading asks the same way.")
    ap.add_argument("--question-shape", choices=QUESTION_SHAPES, default=TreeConfig.question_shape,
                    help="single: one image per call. judge: a chat judge gets ten images per "
                         "request and answers with a confidence and a short reason, as it does "
                         "for a policy. branch: the same, and all ten images are at the branch that "
                         "asks the question. alone: the same request with one image and the question "
                         "after it, so that the chance test counts every image by itself. Decisions models "
                         "always get one image.")
    ap.add_argument("--examples-per-class", type=int, default=TreeConfig.examples_per_class,
                    metavar="N", help="Tree mode: images shown to the drafter for each class at "
                    "the leaf (default %(default)s).")
    ap.add_argument("--question-bank", type=Path, default=None,
                    help="Tree mode: questions tested at every leaf next to the drafter's "
                         "(JSON list, cue_bank.json of an earlier run, a saved tree, or one "
                         "question per line; at most 40). Implies --candidate-batching "
                         "per_image.")
    ap.add_argument("--mode", choices=["tree", "boost"], default="tree",
                    help="tree (one decision tree, default) or boost (gradient-boosted "
                         "question trees, binary tasks; docs/DESIGN-impurity-guided-growth.md).")
    ap.add_argument("--boost-gate", choices=["hard", "soft"], default="hard",
                    help="boost: hard (default) = the tree and graph rule, recall or FPR "
                         "must improve and only the other may get worse within its "
                         "tolerance; soft = improvement in the validation log loss with a "
                         "sign test, recall/FPR as guardrails, at most one of them worse.")
    ap.add_argument("--learning-rate", type=float, default=0.5, help="boost: eta.")
    ap.add_argument("--reg-lambda", type=float, default=1.0, help="boost: L2 on leaf weights.")
    ap.add_argument("--min-split-loss", type=float, default=0.0, help="boost: gamma.")
    ap.add_argument("--min-child-weight", type=float, default=1.0,
                    help="boost: hessian each child must keep.")
    ap.add_argument("--boost-depth", type=int, default=2, choices=[1, 2],
                    help="boost: depth of each round's tree.")
    ap.add_argument("--hard-n", type=int, default=10,
                    help="boost: hardest training images (largest |g|) shown to the drafter.")
    ap.add_argument("--easy-n", type=int, default=5,
                    help="boost: confidently right training images shown to the drafter.")
    ap.add_argument("--seed-weight", type=float, default=1.0,
                    help="boost: points of the seed tree's leaves (rule 0).")
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--min-leaf", type=int, default=3,
                    help="Minimum images each child of a split must keep.")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--max-leaves", type=int, default=16)
    ap.add_argument("--chance-alpha", type=float, default=0.05,
                    help="Permutation-test level for a split (Bonferroni over the "
                         "candidates tested at the leaf). 0 turns the guard off.")
    ap.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="--gate-objective macro_f1 only: gate system macro-F1 must improve "
                         "by more than this.")
    ap.add_argument("--gate-objective", choices=list(exp.GATE_OBJECTIVES),
                    default=exp.DEFAULT_GATE_OBJECTIVE,
                    help="recall_fpr (default): recall and false positive rate are the two "
                         "gates, each with a tolerance, and one must improve. macro_f1: the "
                         "old single-number rule.")
    ap.add_argument("--gate-recall-tol", type=float, default=exp.DEFAULT_GATE_RECALL_TOL,
                    help="recall_fpr: how far recall may fall in one step (and against the "
                         "run's start) while FPR improves (default 0.03).")
    ap.add_argument("--gate-fpr-tol", type=float, default=exp.DEFAULT_GATE_FPR_TOL,
                    help="recall_fpr: how far FPR may rise in one step (and against the "
                         "run's start) while recall improves (default 0.03).")
    ap.add_argument("--gate-rel-tol", type=float, default=exp.DEFAULT_GATE_REL_TOL,
                    help="recall_fpr: optional extra allowance as a share of the value "
                         "before (default 0, off).")
    ap.add_argument("--gate-abs-tol", type=float, default=exp.DEFAULT_GATE_ABS_TOL,
                    help="recall_fpr: absolute floor of that allowance (default 0).")
    ap.add_argument("--gate-min-items", type=int, default=exp.DEFAULT_GATE_MIN_ITEMS,
                    help="recall_fpr: the allowance is at least this many images' worth of "
                         "each rate on the compared items (default 1; 0 turns it off).")
    ap.add_argument("--gate-flip-alpha", type=float, default=exp.DEFAULT_GATE_FLIP_ALPHA,
                    help="recall_fpr: the gate images an edit changed must lean right: "
                         "good flips (wrong to right) outnumber bad flips (right to wrong) "
                         "with a one-sided sign test p at or below this (default 0.10; "
                         "4 good and 0 bad pass, 3 and 0 do not). 1 turns it off.")
    ap.add_argument("--gate-shape", choices=["alone", "shared"], default="alone",
                    help="How the gate asks a candidate on the validation images: alone "
                         "(one question a call) or shared (in one call with the other "
                         "candidates screened beside it, as the training screen asked; "
                         "needs --candidate-batching per_image). A judge can answer "
                         "differently in the two shapes (scripts/call_shape_check.py).")
    ap.add_argument("--binary-stump-bootstrap", action="store_true",
                    help="Offline only. One binary tree and router. Require complete validation "
                         "coverage, both labels and a significant net gain over the stump. "
                         "Measure subsequent recall and FPR against the first kept split.")
    ap.add_argument("--flip-check-at-stump", action="store_true",
                    help="Apply the flip check to the first split from a one-leaf stump "
                         "too. Off by default: a stump's right answers come from its fixed "
                         "label (on MNIST every validation 0), not from any rule.")
    ap.add_argument("--gate-reask", type=int, default=exp.DEFAULT_GATE_REASK,
                    help="recall_fpr: re-ask the gate images a split flipped this many more "
                         "times (fresh answers for every question on their paths) and count "
                         "each router's majority over all readings (default 2; 0 turns it "
                         "off).")
    ap.add_argument("--gate-basis", choices=list(exp.GATE_BASES),
                    default=exp.DEFAULT_GATE_BASIS,
                    help="recall_fpr: all (default) counts every gate item, undecided as "
                         "not flagged; common counts only items both versions decided.")
    ap.add_argument("--gate-mode", choices=list(GATE_MODES), default="metric")
    ap.add_argument("--ask-scope", choices=list(ASK_SCOPES), default="path",
                    help="path = one question per call, only along the item's path; "
                         "tree = every question in the tree in one call per item.")
    ap.add_argument("--drafter-model", default=TREE_DRAFTER_MODEL,
                    help=f"Writes the candidate questions (default {TREE_DRAFTER_MODEL}, "
                         "the drafter of every tree run so far; the graph loop's "
                         "default differs).")
    ap.add_argument("--drafter-effort", choices=["low", "medium", "high", "xhigh"],
                    default=None,
                    help="Reasoning effort for an OpenAI drafter, overriding the effort its id "
                         "pins (default: the id's).")
    ap.add_argument("--drafter-context", choices=["text_only", "text_and_images"],
                    default=None,
                    help="text_and_images (default since 2026-12-20; text_only for a "
                         "Gemini drafter): the drafter sees example images from the leaf "
                         "as well as the question text.")
    ap.add_argument("--allow-label-questions", action="store_true",
                    help="Keep questions that ask for the label itself (off by default: "
                         "such a tree is a zero-shot classifier, not a policy).")
    ap.add_argument("--validation-final", action="store_true",
                    help="Historical offline plans only. Score start and final on the benchmark.")
    ap.add_argument("--flip-repeats", type=int, default=0,
                    help="Uncached re-asks of the frozen tree for the flip rate.")
    ap.add_argument("--document-final", action="store_true",
                    help="After growth, also score the final tree in document mode: the "
                         "judge panel reads the rendered tree as its policy and walks it "
                         "itself (one call per item and model). Needs --validation-final.")
    ap.add_argument("--flip-n", type=int, default=None,
                    help="Items re-asked per flip repeat (seeded subset; default: all).")
    ap.add_argument("--concurrency", type=int, default=16,
                    help="Router calls in flight per hosted judge: each judge has its "
                         "own lane, so with two judges 16 means 32 calls in flight "
                         "(a local model always 1).")
    ap.add_argument("--max-cost-usd", type=float, default=None,
                    help="Hard spend cap. Required with --live.")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--estimate", action="store_true",
                    help="Print worst-case call counts and a cost bound, then exit.")
    ap.add_argument("--simulate-accuracy", type=float, default=None,
                    help="Dry runs only: plant a synthetic signal (routers answer a "
                         "made-up rule correctly with this probability).")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=None,
                    help="Where run folders go (default: data/tree-experiments).")
    ap.add_argument("--experiment-id", default=None)
    args = ap.parse_args(argv)
    if args.batch_n is None:
        digits = (args.area == MNIST_POLICY_AREA and args.stump_label is None
                  and args.simulate_accuracy is None and not args.binary_stump_bootstrap)
        args.batch_n = 40 if digits else 20
    return args


def _image_meta(manifest: Path, planned: list[str], images: dict[str, Any],
                by_id: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Shape and source of each planned image for the shortcut check: sizes
    from the manifest when it has them (portable manifests do), else from the
    image file's header; source from the manifest's dataset field."""
    from pipeline.experiment import cue_bank

    try:
        meta = cue_bank.load_manifest_meta(manifest, planned)
    except (OSError, ValueError):
        meta = {}
    for image_id in planned:
        row = meta.setdefault(image_id, {})
        if "source" not in row and getattr(by_id.get(image_id), "dataset", None):
            row["source"] = by_id[image_id].dataset
        path = getattr(images.get(image_id), "path", None)
        if "shape" not in row and path is not None and Path(path).is_file():
            shape = cue_bank.shape_from_file(path)
            if shape:
                row["shape"] = shape
    return meta


def build_config(args: argparse.Namespace, *, seed: int, models: list[str],
                 live: bool) -> TreeConfig:
    boost_mode = getattr(args, "mode", "tree") == "boost"
    carry_over = args.carry_over if args.carry_over is not None else (0 if boost_mode else 1)

    def _mode_default(value: Any, tree_default: Any, boost_default: Any) -> Any:
        if value is not None:
            return value
        return boost_default if boost_mode else tree_default

    drafter_fix = dict(
        drafter_feedback=_mode_default(getattr(args, "drafter_feedback", None), "off", "on"),
        examples_mode=_mode_default(getattr(args, "examples_mode", None), "random", "contrast"),
        candidate_batching=(getattr(args, "candidate_batching", None)
                            or ("per_image" if getattr(args, "question_bank_texts", None)
                                else "per_question")),
        screen_min_yes=_mode_default(getattr(args, "screen_min_yes", None), 0, 10),
        screen_min_agreement=_mode_default(getattr(args, "screen_min_agreement", None),
                                           0.0, 0.7),
    )
    if not boost_mode:
        drafter_fix["shortcut_check"] = getattr(args, "shortcut_check", None) or "off"
        drafter_fix["question_bank"] = tuple(getattr(args, "question_bank_texts", None) or ())
        drafter_fix["training_screen"] = getattr(args, "training_screen", None) or "off"
        drafter_fix["redraft_images"] = getattr(args, "redraft_images", None) or 0
        drafter_fix["sum_readings"] = getattr(args, "sum_readings", False)
        for name in ("screen_alpha", "first_batch_n", "min_mistakes", "waiting_questions",
                     "every_branch", "question_shape", "contrast_pairs", "writers", "pool_min_net",
                     "idle_rounds", "split_on_confidence", "root_per_request", "short_trials", "short_answers"):
            drafter_fix[name] = getattr(args, name, getattr(TreeConfig, name))
        drafter_fix["examples_per_class"] = (getattr(args, "examples_per_class", None)
                                             or TreeConfig.examples_per_class)
    candidates = _mode_default(args.candidates, 3, 8)
    extra: dict[str, Any] = {}
    cls: type[TreeConfig] = TreeConfig
    if boost_mode:
        from pipeline.tree.boost_crank import BoostConfig

        cls = BoostConfig
        extra = dict(boost_gate=args.boost_gate, learning_rate=args.learning_rate,
                     reg_lambda=args.reg_lambda, min_split_loss=args.min_split_loss,
                     min_child_weight=args.min_child_weight, boost_depth=args.boost_depth,
                     hard_n=args.hard_n, easy_n=args.easy_n, seed_weight=args.seed_weight)
    return cls(
        **extra,
        area=args.area, models=models, seed=seed, drafter_model=args.drafter_model,
        drafter_effort=getattr(args, "drafter_effort", None),
        **drafter_fix,
        k_max=args.k_max, batch_n=args.batch_n, candidates=candidates,
        refine_rounds=args.refine_rounds, carry_over=carry_over,
        splits_per_cycle=args.splits_per_cycle,
        criterion=args.criterion, leaf_priority=args.leaf_priority, fp_cost=args.fp_cost,
        min_gain=args.min_gain, min_leaf=args.min_leaf,
        max_depth=args.max_depth, max_leaves=args.max_leaves,
        chance_alpha=args.chance_alpha, permutations=args.permutations,
        epsilon=args.epsilon, gate_objective=args.gate_objective,
        gate_rel_tol=args.gate_rel_tol, gate_abs_tol=args.gate_abs_tol,
        gate_recall_tol=args.gate_recall_tol, gate_fpr_tol=args.gate_fpr_tol,
        gate_min_items=args.gate_min_items, gate_basis=args.gate_basis,
        gate_flip_alpha=args.gate_flip_alpha, gate_reask=args.gate_reask,
        flip_check_at_stump=args.flip_check_at_stump,
        binary_stump_bootstrap=getattr(args, "binary_stump_bootstrap", False),
        gate_shape=args.gate_shape,
        gate_mode=args.gate_mode, ask_scope=args.ask_scope,
        drafter_context=(args.drafter_context
                         or exp.default_drafter_context(args.drafter_model)),
        allow_label_questions=args.allow_label_questions,
        validation_final=args.validation_final, flip_repeats=args.flip_repeats,
        flip_n=args.flip_n, concurrency=args.concurrency, max_cost_usd=args.max_cost_usd, dry_run=not live,
    )


# ---------------------------------------------------------------------------
# --estimate: worst-case call counts and a cost bound (no call is made)


def _router_call_cost(model_id: str, *, input_tokens: int,
                      extra_output_tokens: int = 0) -> dict[str, float | None]:
    """Assumed cost of one router call, and the bound of one full judge call."""
    from pipeline.providers.pricing import (
        compute_call_cost,
        estimate_input_tokens_for,
        estimate_output_tokens_for,
        estimate_per_thousand_labels,
    )

    if on_our_own_card(model_id):
        return {"assumed": 0.0, "bound": 0.0}
    if model_id.startswith(DECISIONS_PREFIX):
        spec = DECISIONS_MODELS.get(model_id)
        if spec is None:
            return {"assumed": None, "bound": None}
        rate = float(spec["input_per_mtok"]) / 1_000_000
        return {"assumed": rate * input_tokens,
                "bound": rate * estimate_input_tokens_for(model_id)}
    per_thousand = estimate_per_thousand_labels(model_id)
    assumed = compute_call_cost(
        model_id, input_tokens, estimate_output_tokens_for(model_id) + extra_output_tokens,
        image_count=1,
    )
    return {"assumed": assumed, "bound": None if per_thousand is None else per_thousand / 1000}


def estimate_run(config: TreeConfig, plan: dict[str, Any], init_tree: DecisionTree, *,
                 document_final: bool = False, root_example_count: int = 0) -> dict[str, Any]:
    """Worst-case router/drafter calls for a run, with a priced bound.

    Call counts are true upper bounds for ``path`` scope (every item is taken
    to walk the deepest possible path and every split to be attempted). The
    dollar figures rest on token assumptions and are NOT measurements.
    """
    from pipeline.providers.pricing import compute_call_cost

    m = len(config.models)
    fit_n, gate_n, val_n = (len(plan[f"{r}_ids"]) for r in ("fit", "gate", "validation"))
    d0 = init_tree.max_depth
    growth_steps = config.k_max * config.splits_per_cycle
    d_final = max(d0, min(config.max_depth, d0 + growth_steps))
    tree_scope = config.ask_scope == "tree"
    per_image = config.candidate_batching == "per_image"
    # Calls per (item, router) to decide under the start / the final tree.
    per_item_start = (1 if d0 else 0) if tree_scope else d0
    per_item_final = (
        (1 if d0 else 0) + (1 if growth_steps else 0) if tree_scope else d_final
    )
    # Digit choices have their own request shape, even with whole-tree
    # batching. Additional predicates share a separate image request.
    digit_root = bool(init_tree.node(ROOT_ID).options)
    per_item_repeat = (1 + int(digit_root and d_final > 1)) if tree_scope else d_final
    flip_items = min(config.flip_n or 10**9, val_n if config.validation_final else gate_n)

    fit_seen = 0
    fit_calls = candidate_calls = gate_calls = 0
    for k in range(1, config.k_max + 1):
        size = config.first_batch_n if k == 1 and config.first_batch_n else config.batch_n
        batch = min(size, fit_n - fit_seen)
        fit_seen += batch
        depth_k = max(d0, min(config.max_depth, d0 + (k - 1) * config.splits_per_cycle))
        if tree_scope:
            # One call for the new batch, then one more per seen item whenever
            # an accepted split adds a question it has not been asked yet.
            batch_calls = int(depth_k > 0) + int(digit_root and depth_k > 1)
            fit_calls += batch * m * batch_calls + fit_seen * m * config.splits_per_cycle
        else:
            fit_calls += batch * m * depth_k
        if per_image:
            # One call per (image, router) per drafter round holds every new
            # candidate; the carried questions ride in the first round's call.
            # A question bank is asked in a call of its own before drafting
            # (cached after the first time; counted every time here).
            per_attempt = 1 + config.refine_rounds + (1 if config.question_bank else 0)
        else:
            per_attempt = config.candidates * (1 + config.refine_rounds) + (
                config.carry_over if k > 1 else 0)
        candidate_calls += fit_seen * m * per_attempt * config.splits_per_cycle
        gate_calls += gate_n * m * config.splits_per_cycle
    calls = {
        "gate_baseline": gate_n * m * per_item_start,
        "fit": fit_calls,
        "candidates": candidate_calls,
        "gate": gate_calls,
        "validation": val_n * m * per_item_final if config.validation_final else 0,
        "repeat": config.flip_repeats * m * per_item_repeat * flip_items,
    }
    if digit_root:
        # In the worst case every validation item flips. Independent
        # paired readings share their prefix within each repeat.
        calls["gate_rechecks"] = (growth_steps * config.gate_reask * gate_n * m * per_item_repeat
                                  if config.gate_objective == "recall_fpr" else 0)
    router_calls = sum(calls.values())
    document_models = [mid for mid in config.models if not mid.startswith(DECISIONS_PREFIX)]
    document_calls = val_n * len(document_models) if document_final else 0
    drafter_exchanges = growth_steps * (config.writers or 1 + config.refine_rounds)
    drafter_calls = drafter_exchanges * DRAFTER_PARSE_ATTEMPTS

    image_tokens = EST_IMAGE_TOKENS.get(config.area, EST_IMAGE_TOKENS["default"])
    prompt_tokens = (len(ROUTER_SYSTEM_PROMPT) + len(ROUTER_USER_INSTRUCTIONS)) // 4
    questions_per_call = (
        min(config.max_leaves - 1, init_tree.n_questions + growth_steps) if tree_scope else 1
    )
    input_tokens = prompt_tokens + EST_QUESTION_TOKENS * max(1, questions_per_call) + image_tokens
    per_model = {mid: _router_call_cost(mid, input_tokens=input_tokens) for mid in config.models}
    calls_per_model = router_calls / max(1, m)

    # per_image: a candidate call carries up to candidates + carry_over
    # questions, so its assumed input is larger than a one-question call's.
    candidate_questions = (max(config.candidates + config.carry_over,
                               len(config.question_bank)) if per_image else 1)
    extra_questions = max(0, candidate_questions - max(1, questions_per_call))
    extra_tokens = EST_QUESTION_TOKENS * extra_questions
    per_model_candidate = (
        {mid: _router_call_cost(mid, input_tokens=input_tokens + extra_tokens,
                                extra_output_tokens=EST_ANSWER_TOKENS * extra_questions)
         for mid in config.models}
        if extra_tokens else per_model
    )
    # With the shared gate shape every tree question carries the questions it
    # was screened with, wherever it is asked (gate, re-asks, new training
    # images, readout); only the seed tree's own questions go alone.
    shaped_calls = (router_calls - calls["gate_baseline"] if config.gate_shape == "shared"
                    else candidate_calls)
    candidate_calls_per_model = shaped_calls / max(1, m)

    def _total(key: str) -> float | None:
        if any(per_model[mid][key] is None or per_model_candidate[mid][key] is None
               for mid in config.models):
            return None
        if not extra_tokens:
            return round(sum(per_model[mid][key] * calls_per_model
                             for mid in config.models), 4)
        return round(sum(
            per_model[mid][key] * calls_per_model
            + (per_model_candidate[mid][key] - per_model[mid][key]) * candidate_calls_per_model
            for mid in config.models), 4)

    # The drafter sees example images of the leaf it splits by default since
    # 2026-12-20 (drafter_context text_and_images): up to examples_per_class
    # images for each of up to max_example_classes classes per call.
    if config.drafter_context == "text_and_images":
        drafter_images = (2 * config.contrast_pairs if config.contrast_pairs else
                          min(config.max_example_classes, len(init_tree.classes))
                          * config.examples_per_class)
        if config.writers:
            drafter_images = 3 * question_pool.SHOWN
        if root_example_count:
            drafter_images = (root_example_count if growth_steps == 1 else
                              max(root_example_count, drafter_images))
    else:
        drafter_images = 0
    drafter_input_tokens = EST_DRAFTER_INPUT_TOKENS + drafter_images * image_tokens
    drafter_unit = compute_call_cost(
        config.drafter_model, drafter_input_tokens, EST_DRAFTER_OUTPUT_TOKENS,
        image_count=drafter_images,
    )
    drafter_cost = None if drafter_unit is None else round(drafter_unit * drafter_calls, 4)
    assumed, bound = _total("assumed"), _total("bound")
    # A document-mode call IS a full judge call, so the repo's own per-label
    # estimate applies to it directly.
    document_cost = 0.0
    for mid in document_models if document_final else []:
        unit = per_model[mid]["bound"]
        document_cost = None if unit is None or document_cost is None else (
            document_cost + unit * val_n
        )
    if document_cost is not None:
        document_cost = round(document_cost, 4)

    def _sum(*parts: float | None) -> float | None:
        return None if any(p is None for p in parts) else round(sum(parts), 4)  # type: ignore[arg-type]
    return {
        "kind": "estimate (no call was made)",
        "area": config.area,
        "models": list(config.models),
        "ask_scope": config.ask_scope,
        "items": {"fit": fit_n, "gate": gate_n, "validation": val_n},
        "worst_case_router_calls": {**calls, "total": router_calls},
        "worst_case_drafter_calls": drafter_calls,
        "document_readout_judge_calls": document_calls,
        "deepest_path_assumed": d_final,
        "router_cost_usd": {
            "assumed": assumed,
            "upper_bound": bound,
            "per_call_by_model": {
                mid: {k: (None if v is None else round(v, 6)) for k, v in row.items()}
                for mid, row in per_model.items()
            },
        },
        "drafter_cost_usd_assumed": drafter_cost,
        "document_readout_cost_usd_assumed": document_cost,
        "total_cost_usd_assumed": _sum(assumed, drafter_cost, document_cost),
        "total_cost_usd_upper_bound": _sum(bound, drafter_cost, document_cost),
        "assumptions": {
            "router_input_tokens_per_call": input_tokens,
            **({"candidate_batching": "per_image: one call per (image, router) per drafter "
                                      f"round, up to {candidate_questions} questions and "
                                      f"{input_tokens + extra_tokens} input tokens each"}
               if per_image else {}),
            "image_tokens": image_tokens,
            "router_output_tokens": "pricing.estimate_output_tokens_for(model)",
            "upper_bound": "every router call priced as one full knowledge-graph judge "
                           "call (pricing.estimate_per_thousand_labels)",
            "drafter_tokens_per_call": [drafter_input_tokens, EST_DRAFTER_OUTPUT_TOKENS],
            "drafter_images_per_call": drafter_images,
            "drafter_calls": f"{drafter_exchanges} exchange(s) x {DRAFTER_PARSE_ATTEMPTS} "
                             "parse attempts",
            "caching": "no prompt-cache discount assumed",
        },
    }


def estimate_boost(config: Any, plan: dict[str, Any], init_tree: DecisionTree | None
                   ) -> dict[str, Any]:
    """Worst-case router and drafter calls of a boost run, priced like the
    tree estimate. Every round is taken to be accepted (so every gate image
    is asked the new questions); re-asks of flipped gate images are not
    counted. NOT a measurement."""
    from pipeline.providers.pricing import compute_call_cost

    m = len(config.models)
    fit_n, gate_n, val_n = (len(plan[f"{r}_ids"]) for r in ("fit", "gate", "validation"))
    has_seed = bool(init_tree is not None and init_tree.question_nodes())
    fit_seen = 0
    fit_calls = candidate_calls = gate_calls = 0
    for k in range(1, config.k_max + 1):
        batch = min(config.batch_n, fit_n - fit_seen)
        fit_seen += batch
        if has_seed or k > 1:
            fit_calls += batch * m              # rule questions on the new images
        candidate_calls += fit_seen * m         # all candidates in one call
        gate_calls += gate_n * m                # the round's new questions
    calls = {
        "gate_baseline": gate_n * m if has_seed else 0,
        "fit": fit_calls, "candidates": candidate_calls, "gate": gate_calls,
        "validation": 2 * val_n * m if config.validation_final else 0,
    }
    router_calls = sum(calls.values())
    image_tokens = EST_IMAGE_TOKENS.get(config.area, EST_IMAGE_TOKENS["default"])
    prompt_tokens = (len(ROUTER_SYSTEM_PROMPT) + len(ROUTER_USER_INSTRUCTIONS)) // 4
    questions = max(config.candidates, (init_tree.n_questions if init_tree else 0)
                    + config.k_max * (3 if config.boost_depth == 2 else 1))
    input_tokens = prompt_tokens + EST_QUESTION_TOKENS * questions + image_tokens
    per_model = {mid: _router_call_cost(mid, input_tokens=input_tokens) for mid in config.models}
    per_model_calls = router_calls / max(1, m)

    def _total(key: str) -> float | None:
        if any(per_model[mid][key] is None for mid in config.models):
            return None
        return round(sum(per_model[mid][key] * per_model_calls for mid in config.models), 4)

    drafter_calls = config.k_max * DRAFTER_PARSE_ATTEMPTS
    # The drafter sees the hard and easy images (hard_n + easy_n) unless it is
    # text only; each image is priced as input tokens plus any per-image fee.
    drafter_images = (config.hard_n + config.easy_n
                      if config.drafter_context == "text_and_images" else 0)
    drafter_input = EST_DRAFTER_INPUT_TOKENS + drafter_images * image_tokens
    unit = compute_call_cost(config.drafter_model, drafter_input,
                             EST_DRAFTER_OUTPUT_TOKENS, image_count=drafter_images)
    drafter_cost = None if unit is None else round(unit * drafter_calls, 4)
    assumed, bound = _total("assumed"), _total("bound")
    return {
        "kind": "estimate (no call was made)",
        "mode": "boost",
        "area": config.area,
        "models": list(config.models),
        "items": {"fit": fit_n, "gate": gate_n, "validation": val_n},
        "worst_case_router_calls": {**calls, "total": router_calls},
        "worst_case_drafter_calls": drafter_calls,
        "router_cost_usd": {"assumed": assumed, "upper_bound": bound},
        "drafter_model": config.drafter_model,
        "drafter_cost_usd_per_call": None if unit is None else round(unit, 4),
        "drafter_cost_usd_assumed": drafter_cost,
        "total_cost_usd_assumed": (None if assumed is None or drafter_cost is None
                                   else round(assumed + drafter_cost, 4)),
        "total_cost_usd_upper_bound": (None if bound is None or drafter_cost is None
                                       else round(bound + drafter_cost, 4)),
        "assumptions": {
            "router_input_tokens_per_call": input_tokens,
            "every_round_accepted": True,
            "gate_reasks": "not counted (only the gate images a round flips)",
            "drafter_calls": (f"{DRAFTER_PARSE_ATTEMPTS} per round (every reply "
                              "unparsable twice); usually 1"),
            "drafter_images_per_call": drafter_images,
            "drafter_input_tokens_per_call": drafter_input,
        },
    }


# ---------------------------------------------------------------------------
# --document-final: the same tree, executed by the ordinary judge panel


def document_readout(
    *, crank: TreeCrank, plan: dict[str, Any], manifest: Path, task: Any, live: bool,
    concurrency: int, max_cost_usd: float | None,
) -> dict[str, Any]:
    """Score the final tree in document mode on the locked benchmark (test) items.

    The rendered tree (``<run>/policy``) is handed to
    ``scripts/run_bulk_labeling.py --policy-dir`` exactly the way the
    knowledge-graph driver hands over a candidate bundle, so the judges, the
    prompt, the image prep and the scoring are the knowledge-graph arm's own.
    Only the policy text differs. Run artifacts stay inside the tree run's
    folder (``<run>/document-runs``).
    """
    from pipeline.io_paths import mint_run_id
    from pipeline.providers.pricing import estimate_per_thousand_labels

    tree = crank.tree
    ids = sorted(plan["validation_ids"])
    judges = [m for m in crank.config.models if not m.startswith(DECISIONS_PREFIX)]
    block: dict[str, Any] = {
        "mode": "document", "version": tree.version, "fingerprint": tree.fingerprint(),
        "models": judges, "n": len(ids),
    }
    if not judges:
        block["skipped"] = "no model in the panel can read a policy document"
        return block
    if live and max_cost_usd is not None:
        bound = sum((estimate_per_thousand_labels(m) or 0.0) / 1000 * len(ids) for m in judges)
        left = max_cost_usd - crank.cost_total
        if bound > left:
            block["skipped"] = (f"estimated ${bound:.2f} for the document readout exceeds "
                                f"the ${max(left, 0.0):.2f} left under the cap")
            return block
    runs_root = crank.out_dir / "document-runs"
    run_id = mint_run_id()
    argv = [
        sys.executable, "-u", str(ROOT / "scripts" / "run_bulk_labeling.py"),
        "--area", crank.config.area, "--models", ",".join(judges),
        "--manifest", str(manifest), "--policy-dir", str(crank.out_dir / "policy"),
        "--policy-graph-version-label", f"tree.{crank.experiment_id}.{tree.version}",
        "--sample-ids", ",".join(ids), "--allow-holdout",
        # The bulk labeler's own advice is at most 4 calls per provider.
        "--concurrency", str(min(int(concurrency), DOCUMENT_READOUT_MAX_CONCURRENCY)),
        "--runs-root", str(runs_root), "--run-id", run_id,
    ]
    if live:
        argv += ["--live", "--allow-spend"]
    proc = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True, check=False)
    run_dir = runs_root / run_id
    block.update({"run_id": run_id, "run_dir": str(run_dir), "returncode": proc.returncode})
    if not (run_dir / "label_votes.jsonl").is_file():
        block["error"] = ((proc.stderr or "") + (proc.stdout or ""))[-600:]
        return block
    block["metrics"] = exp.load_run_panel_metrics(run_dir, manifest, task=task, restrict_ids=ids)
    cost, calls, errored = 0.0, len(ids) * len(judges), 0
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        total = (run_manifest.get("per_model_timing") or {}).get("total") or {}
        cost = round(float(total.get("total_cost_usd") or 0.0), 6)
        totals = run_manifest.get("totals") or {}
        errored = int(totals.get("errored_calls") or 0)
        calls = int(totals.get("completed_calls") or 0) + errored
    block.update({
        "cost_usd": cost, "calls": calls, "errored_calls": errored,
        "cost_per_1k_decisions_usd": round(cost / max(1, len(ids)) * 1000, 4),
    })
    return block


# ---------------------------------------------------------------------------


def load_records(manifest: Path) -> list[SimpleNamespace]:
    """Check split membership and file identity without requiring benchmark labels."""
    records = {}
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["sample_id"]
            if key in records or row["split"] not in VALID_SPLITS:
                raise ValueError("Duplicate sample ID or invalid image split")
            records[key] = SimpleNamespace(
                sample_id=key, split=row["split"], repo_rel_path=row["repo_rel_path"],
                sha256=row.get("sha256", ""), source=row.get("source_sha256"),
                dataset=row.get("dataset", ""),
            )
    return list(records.values())


def tree_plan(args: argparse.Namespace, manifest: Path, *, live: bool):
    """The plan names all roles for overlap checks, even when one stays sealed."""
    if live and (args.validation_final or args.document_final):
        raise ValueError("Live tree growth cannot request a benchmark readout")
    records = load_records(manifest)
    plan = load_split_plan(args.split_plan, records, score_benchmark=args.validation_final)
    if plan.get("area") != args.area:
        raise ValueError(f"the split plan is for area {plan.get('area')!r}, not {args.area!r}")
    if live or plan.get("development_only"):
        if (plan.get("development_only") is not True or not plan.get("fingerprint")
                or plan.get("pool_split") != POOL_SPLIT):
            raise ValueError("A frozen development-only plan with a fingerprint and dev_golden pool is required")
        # Protect even locked images outside the plan's benchmark sample.
        roles = {i: role for role in ("fit", "gate") for i in plan[role + "_ids"]}
        seen = {}
        for row in records:
            role = "locked" if row.split != POOL_SPLIT else roles.get(row.sample_id)
            if not role:
                continue
            for identity in (row.repo_rel_path, row.sha256, row.source):
                if identity and seen.setdefault(identity, role) != role:
                    raise ValueError("The same image crosses training, validation or protected roles")
    return plan, records


def tree_truth(manifest, task, plan, planned):
    """Exclude locked rows before label conversion, including during offline replay."""
    if not plan.get("development_only"):
        return exp.load_truth_labels(manifest, task=task, restrict_ids=planned)
    rows = _common.load_ground_truth(manifest, splits=(POOL_SPLIT,),
                                     label_coercer=make_label_coercer(task.classes))
    return {i: rows[i].label for i in planned if i in rows}


def simple_binary_tree(area: str = DEFAULT_POLICY_AREA) -> DecisionTree:
    """The same question and class mapping as the direct Decisions control."""
    task = task_for_area(area)
    positive = task.positive_class
    (negative,) = (c for c in task.classes if c != positive)
    question = zero_shot_question(task.classes, positive)
    if positive is None or question.kind != "yes_no":
        raise ValueError(f"A yes/no start needs a binary task, not {area}")
    # The fixed control is not a learned split. Drafters still cannot
    # propose questions that simply name the class.
    tree = DecisionTree.stump(area=area, classes=task.classes, label=positive,
                              meta={"init": "simple_prompt"})
    return tree.split_leaf(ROOT_ID, question=question.instructions, yes_label=positive,
                           no_label=negative)


def simple_mnist_tree() -> DecisionTree:
    """Use the same choice prompt, answer order and label mapping as direct scoring."""
    task = MNIST_MULTICLASS
    question = zero_shot_question(task.classes, task.positive_class)
    if question.kind != "choice" or question.options != tuple(task.classes):
        raise ValueError("MNIST needs a direct choice over all ten digits")
    return DecisionTree.digit_root(area=MNIST_POLICY_AREA, classes=task.classes,
                                   question=question.instructions, meta={"init": "simple_prompt"})


def simple_tree(area: str) -> DecisionTree:
    return simple_mnist_tree() if area == MNIST_POLICY_AREA else simple_binary_tree(area)


def starting_tree(args: argparse.Namespace) -> tuple[DecisionTree | None, str]:
    """Choose t0 independently of any labels. Validate every paid start before dispatch."""
    live = args.live and args.allow_spend
    digits = args.area == MNIST_POLICY_AREA
    if not digits and args.area not in (DEFAULT_POLICY_AREA, FLAG_POLICY_AREA):
        raise ValueError("Unknown tree area")
    if digits and args.mode == "boost":
        raise ValueError("Boost requires a binary task. Use --mode tree for MNIST.")
    if digits and (live or args.question_shape != "single") and not args.root_answers:
        routers = [m.strip() for m in args.models.split(",") if m.strip()]
        if not routers or any(m not in DECISIONS_MODELS for m in routers):
            raise ValueError("A chat judge and a model on a server of your own choose the digit "
                             "in their own pass on the starting question. Name that pass with "
                             "--root-answers, or choose decisions/gpt-6-luna or "
                             "decisions/gemini-decision-2.")
    offline_start = (args.stump_label is not None or args.binary_stump_bootstrap
                     or args.simulate_accuracy is not None)
    if live and offline_start:
        raise ValueError("Live trees start at the simple prompt. Constant or simulated "
                         "starts and --binary-stump-bootstrap are offline only.")
    if args.mode == "boost" and not (0 < args.seed_weight < math.inf):
        raise ValueError("--seed-weight must be positive and finite")
    if args.init_tree is not None:
        if args.stump_label is not None:
            raise ValueError("choose either --init-tree or --stump-label")
        try:
            tree = DecisionTree.load(args.init_tree)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"bad --init-tree: {exc}") from exc
        task = task_for_area(args.area)
        if tree.area != args.area or tuple(tree.classes) != tuple(task.classes):
            raise ValueError(f"--init-tree is for {tree.area} with classes {list(tree.classes)}, "
                             f"expected {args.area} / {list(task.classes)}")
        if args.k_max == 0:
            # Nothing grows. The finished tree is only read, live or not.
            return tree, "finished_tree"
        if not live:
            return tree, "supplied_tree"
        if tree.structure() != simple_tree(args.area).structure():
            dataset = {MNIST_POLICY_AREA: "MNIST", DEFAULT_POLICY_AREA: "GenAI"}.get(args.area, args.area)
            raise ValueError(f"Live --init-tree must match the complete {dataset} simple prompt tree.")
        # Recreate the seed below so a file cannot inject provenance or training examples.
    if not offline_start:
        return simple_tree(args.area), "simple_prompt"

    # Synthetic answers map arbitrary questions to random class subsets.
    # Keep the historical simulation separate from the measured control.
    if args.mode == "boost":
        return None, "empty_boost"
    task = task_for_area(args.area)
    label = args.stump_label if args.stump_label is not None else task.classes[0]
    if label not in task.classes:
        raise ValueError(f"--stump-label must be one of {list(task.classes)}")
    return DecisionTree.stump(area=args.area, classes=task.classes, label=label,
                              meta={"init": "stump"}), "stump"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tag = "[tree]"
    live = bool(args.live and args.allow_spend)
    if args.live and not args.allow_spend:
        print(f"{tag} refusing --live without --allow-spend", file=sys.stderr)
        return 2
    if live and args.max_cost_usd is None:
        print(f"{tag} a live run needs --max-cost-usd (a hard spend cap)", file=sys.stderr)
        return 2
    if args.document_final and not args.validation_final:
        print(f"{tag} --document-final needs --validation-final", file=sys.stderr)
        return 2
    boost_mode = args.mode == "boost"
    if boost_mode and args.document_final:
        print(f"{tag} --document-final is for a single tree, not --mode boost",
              file=sys.stderr)
        return 2
    if boost_mode and args.area == MNIST_POLICY_AREA:
        print(f"{tag} --mode boost requires a binary task. For MNIST use --mode tree.", file=sys.stderr)
        return 2
    if live and args.simulate_accuracy is not None:
        print(f"{tag} --simulate-accuracy is for dry runs only", file=sys.stderr)
        return 2
    if args.gate_mode == "off" and not live and args.simulate_accuracy is None:
        print(f"{tag} --gate-mode off on a plain dry run would accept splits made of "
              "hash noise; use --simulate-accuracy or a live run", file=sys.stderr)
        return 2

    area = args.area
    task = task_for_area(area)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        print(f"{tag} --models is empty", file=sys.stderr)
        return 2
    unknown = [m for m in models if m not in set(known_router_ids()) and not is_decision_model(m)]
    if unknown:
        print(f"{tag} unknown router id(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    ours = [m for m in models if m.startswith(LOCAL_PREFIX)]
    if ours and args.question_shape != "alone":
        print(f"{tag} {', '.join(ours)}: a Decisions model on a server of your own reads a tree "
              "with --question-shape alone", file=sys.stderr)
        return 2
    if args.drafter_context is None:
        args.drafter_context = exp.default_drafter_context(args.drafter_model)
    if (args.drafter_model.startswith("google/")
            and args.drafter_context == "text_and_images"):
        print(f"{tag} gemini drafters support --drafter-context text_only", file=sys.stderr)
        return 2

    try:
        init_tree, start_kind = starting_tree(args)
    except ValueError as exc:
        print(f"{tag} {exc}", file=sys.stderr)
        return 2
    if area == FLAG_POLICY_AREA and args.manifest is None:
        print(f"{tag} {area} has no default images. Name them with --manifest.", file=sys.stderr)
        return 2
    manifest = args.manifest or (
        MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default()
    )
    try:
        plan, records = tree_plan(args, manifest, live=live)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{tag} bad --split-plan: {exc}", file=sys.stderr)
        return 2
    seed = args.seed if args.seed is not None else int(plan["seed"])

    if args.question_bank is not None or args.shortcut_check != "off":
        if boost_mode:
            print(f"{tag} --question-bank and --shortcut-check are tree-mode options",
                  file=sys.stderr)
            return 2
    if args.question_bank is not None:
        from pipeline.experiment import cue_bank
        from pipeline.tree.drafter import label_leak_reason
        from pipeline.tree.drafter_quality import format_cue_reason

        try:
            bank = cue_bank.load_question_bank(args.question_bank)
        except (OSError, ValueError) as exc:
            print(f"{tag} bad --question-bank: {exc}", file=sys.stderr)
            return 2
        kept = []
        for text in bank:
            why = (format_cue_reason(text) if args.shortcut_check != "on" else None) or (
                None if args.allow_label_questions
                else label_leak_reason(text, area=area, classes=task.classes))
            if why:
                print(f"{tag} question bank: dropped {text!r} ({why})", file=sys.stderr)
            else:
                kept.append(text)
        if not kept:
            print(f"{tag} --question-bank holds no usable question", file=sys.stderr)
            return 2
        args.question_bank_texts = kept
    try:
        config = build_config(args, seed=seed, models=models, live=live)
        config.validate()
    except ValueError as exc:
        print(f"{tag} {exc}", file=sys.stderr)
        return 2

    try:
        config.validate_start(task, init_tree)
    except ValueError as exc:
        print(f"{tag} {exc}", file=sys.stderr)
        return 2
    planned = [*plan["fit_ids"], *plan["gate_ids"]]
    if args.validation_final:
        planned.extend(plan["validation_ids"])
    truth = {}
    if not args.estimate or args.root_examples is not None:
        truth = tree_truth(manifest, task, plan, plan["fit_ids"] if args.estimate else planned)
    root_examples = None
    if args.root_examples is not None:
        try:
            root_examples = json.loads(args.root_examples.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"{tag} --root-examples needs a readable JSON file", file=sys.stderr)
            return 2
        try:
            config.validate_root_examples(root_examples, fit_ids=plan["fit_ids"],
                                          truth=truth, task=task)
        except ValueError as exc:
            print(f"{tag} {exc}", file=sys.stderr)
            return 2
    if args.estimate:
        estimate = (estimate_boost(config, plan, init_tree) if boost_mode else
                    estimate_run(config, plan, init_tree,  # type: ignore[arg-type]
                                 document_final=args.document_final,
                                 root_example_count=len(root_examples or [])))
        estimate["development_only"] = plan.get("development_only") is True
        estimate["tree_start"] = start_kind
        estimate["start_questions"] = init_tree.n_questions if init_tree else 0
        estimate["start_leaves"] = init_tree.n_leaves if init_tree else 0
        estimate["root_options"] = list(init_tree.node(ROOT_ID).options) if init_tree else []
        print(json.dumps(estimate, indent=1))
        return 0

    start_graph = None
    if args.start_policy:
        try:
            if not args.root_answers:
                raise ValueError("needs the graph's answers, --root-answers")
            start_graph = grown_graph.load_start(ROOT, args.start_policy, area)
        except (OSError, ValueError) as exc:
            print(f"{tag} --start-policy: {exc}", file=sys.stderr)
            return 2
    evidence = first_answers = second_reader = None
    answers_again: list[dict] = []
    if args.second_reader_votes and not args.root_answers:
        print(f"{tag} --second-reader-votes: needs the judge's own answers, --root-answers", file=sys.stderr)
        return 2
    if args.judge_evidence or args.root_answers:
        from pipeline.tree import judge_votes

        version = start_graph.version if start_graph else judge_votes.SIMPLE
        try:
            reading = start_kind == "finished_tree"
            if boost_mode or (
                    init_tree.nodes[ROOT_ID].question != simple_tree(area).nodes[ROOT_ID].question):
                raise ValueError("needs a single tree that starts from the simple question")
            if args.judge_evidence:
                evidence = judge_votes.drafter_evidence(
                    judge_votes.read_votes(args.judge_evidence, live=live, version=version), plan["fit_ids"],
                    judge_votes.cut_digits(args.judge_evidence, task))
            if config.sum_readings and args.root_answers and (
                    len(args.root_answers_again) != config.gate_reask):
                raise ValueError(f"--sum-readings needs --root-answers-again {config.gate_reask} "
                                 "times, once for each further reading")
            if args.root_answers:
                first_answers, *answers_again = (judge_votes.root_answers(
                    judge_votes.read_votes(files, live=live, version=version),
                    # A finished tree reads the gate images only.
                    image_ids=plan["gate_ids"] if reading else planned,
                    models=models, task=task, cut=judge_votes.cut_digits(files, task),
                    **({"max_missing": 1.0} if reading else {}))
                    for files in (args.root_answers, *args.root_answers_again))
            if args.second_reader_votes:
                second_reader = judge_votes.second_reader(
                    judge_votes.read_votes(args.second_reader_votes, live=live),
                    image_ids=plan["gate_ids"] if reading else planned, task=task)
        except (OSError, ValueError) as exc:
            print(f"{tag} judge votes: {exc}", file=sys.stderr)
            return 2

    if config.binary_stump_bootstrap and {truth.get(i) for i in plan["gate_ids"]} != set(task.classes):
        print(f"{tag} binary stump bootstrap requires both classes in validation", file=sys.stderr)
        return 2
    permitted = set(planned)
    by_id = {r.sample_id: r for r in records if r.sample_id in permitted}
    from pipeline.providers.ontology import get_ontology

    max_image_size = get_ontology(area).max_image_size
    images = {
        i: ImageRef(image_id=i, path=ROOT / by_id[i].repo_rel_path,
                    sha256=by_id[i].sha256, max_image_size=max_image_size)
        for i in planned
    }

    usage = UsageLog()
    notes: dict[str, Any] = {"tree_start": start_kind, "manifest": _public_path(manifest),
                             "split_plan_file": _public_path(args.split_plan)}
    # The passes the votes came from, so the record can be traced back.
    for name, files in (("judge_evidence_runs", args.judge_evidence),
                        ("root_answer_runs", args.root_answers)):
        if files:
            notes[name] = [path.resolve().parent.name for path in files]
    if args.root_answers_again:
        notes["root_answer_again_runs"] = [[path.resolve().parent.name for path in files]
                                           for files in args.root_answers_again]
    if second_reader:
        notes["second_reader"] = {"model": second_reader.model_id,
                                  "runs": [path.resolve().parent.name for path in args.second_reader_votes]}
    if start_graph:
        shown = Counter(label for label, _ in start_graph.examples)
        notes["start_policy"] = {"record": args.start_policy, "version": start_graph.version,
                                 "rules": start_graph.rules,
                                 **({"example_pictures": dict(sorted(shown.items()))} if shown else {})}
    drafter_provider = "openai"
    if live:
        missing = [i for i in planned if not images[i].path.is_file()]  # type: ignore[union-attr]
        if missing:
            print(f"{tag} {len(missing)} planned image(s) missing on disk "
                  f"(first: {missing[0]}); nothing was called", file=sys.stderr)
            return 2
        from pipeline.providers.registry import MODEL_REGISTRY, get_chat_callable

        if args.drafter_model not in MODEL_REGISTRY:
            print(f"{tag} unknown --drafter-model {args.drafter_model}", file=sys.stderr)
            return 2
        drafter_provider = MODEL_REGISTRY[args.drafter_model].provider
        routers = [build_router(m) for m in models]
        drafter_chat = get_chat_callable(args.drafter_model, usage_sink=usage)
    else:
        strategy = None
        if args.simulate_accuracy is not None:
            from pipeline.tree.simulate import simulated_strategy

            try:
                strategy = simulated_strategy(
                    truth, task.classes, accuracy=args.simulate_accuracy, seed=seed
                )
            except ValueError as exc:
                print(f"{tag} --simulate-accuracy: {exc}", file=sys.stderr)
                return 2
            notes["simulation"] = {
                "accuracy": args.simulate_accuracy,
                "warning": "answers were synthesized from the gold labels by "
                           "pipeline.tree.simulate; every number in this run describes "
                           "the simulator, not a model or a policy",
            }
        routers = [FakeRouter(m, strategy=strategy) for m in models]
        if boost_mode:
            from pipeline.tree.boost import fake_boost_drafter

            drafter_chat = fake_boost_drafter()
        else:
            drafter_chat = fake_question_drafter()

    def _image_loader(image_id: str) -> dict[str, Any] | None:
        from pipeline.labeling.image_prep import prepare_image

        prepared = prepare_image(ROOT / by_id[image_id].repo_rel_path)
        return {"mime_type": prepared.mime_type, "b64": prepared.to_base64()}

    experiment_id = args.experiment_id or mint_tree_experiment_id()
    out_root = args.out_root or tree_experiments_root(ROOT)
    out_dir = out_root / experiment_id
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"{tag} {out_dir} already holds a run; pick another --experiment-id",
              file=sys.stderr)
        return 2

    mode = "LIVE" if live else ("dry-run (simulated signal)" if "simulation" in notes else "dry-run")
    start_label = ("empty boosted model" if init_tree is None else
                   f"{start_kind.replace('_', ' ')} ({init_tree.n_questions} "
                   f"question{'s' if init_tree.n_questions != 1 else ''})")
    print(
        f"{tag} {experiment_id} (seed {seed}): routers {', '.join(models)} | "
        f"{'boost ' if boost_mode else ''}{start_label} -> k_max {args.k_max} | "
        f"training {len(plan['fit_ids'])} / validation (gate) {len(plan['gate_ids'])} / "
        f"benchmark {'requested' if args.validation_final else 'sealed'} | drafter {args.drafter_model} | "
        f"{mode}",
        flush=True,
    )
    crank_cls: Any = TreeCrank
    if boost_mode:
        from pipeline.tree.boost_crank import BoostCrank

        crank_cls = BoostCrank
    crank = crank_cls(
        config=config, plan=plan, truth=truth, images=images, task=task, routers=routers,
        drafter_chat=drafter_chat, out_dir=out_dir, experiment_id=experiment_id,
        init_tree=init_tree, image_loader=_image_loader, drafter_usage=usage,
        drafter_provider=drafter_provider, notes=notes,
        root_examples=root_examples, judge_evidence=evidence, root_answers=first_answers,
        **({"root_answers_again": answers_again} if answers_again else {}),
        **({"second_reader": second_reader} if second_reader else {}),
        image_meta=_image_meta(manifest, planned, images, by_id),
    )
    state = crank.run()
    if args.document_final and state["status"] == "completed":
        print(f"{tag} document readout: {crank.tree.version} read as a policy document on "
              f"the {len(plan['validation_ids'])} benchmark (test) items (locked split {plan['validation_split']})", flush=True)
        crank.record_document_readout(document_readout(
            crank=crank, plan=plan, manifest=manifest, task=task, live=live,
            concurrency=args.concurrency, max_cost_usd=args.max_cost_usd,
        ))
        state = crank.state

    summary = state.get("summary") or {}
    print(f"{tag} {state['phase']}")
    if start_kind == "simple_prompt" and area == MNIST_POLICY_AREA:
        snapshots = [c["validation_panel"] for c in state["cycles"] if c.get("validation_panel")]
        def describe(score):
            return (f"{score['correct']}/{score['n']} correct, {score['undecided']} ties, "
                    f"recall {score['recall']:.2%}, FPR {score['fpr']:.3%}")
        if snapshots and state["status"] == "completed":
            print(f"{tag} validation, direct -> retained: "
                  f"{describe(snapshots[0])} -> {describe(snapshots[-1])}")
    else:
        print(f"{tag} gate system macro-F1 {summary.get('gate_macro_f1_start')} -> "
              f"{summary.get('gate_macro_f1_final')}")
    print(f"{tag} spend ${state.get('cost_usd_total', 0):.4f} | "
          f"router calls {summary.get('ledger', {}).get('router_calls')} | "
          f"drafter calls {summary.get('ledger', {}).get('drafter_calls')}")
    benchmark = state.get("benchmark") or {}
    if benchmark.get("final"):
        start = (benchmark["start"]["metrics"].get(exp.SYSTEM_SCORER) or {}).get("macro_f1")
        final = (benchmark["final"]["metrics"].get(exp.SYSTEM_SCORER) or {}).get("macro_f1")
        print(f"{tag} benchmark system macro-F1 {start} -> {final} "
              f"({benchmark['n']} benchmark (test) items, locked split {benchmark['split']})")
    document = benchmark.get("document") or {}
    if document.get("metrics"):
        doc_f1 = (document["metrics"].get(exp.SYSTEM_SCORER) or {}).get("macro_f1")
        print(f"{tag} same tree read as a document by the judges: system macro-F1 {doc_f1}")
    elif document:
        print(f"{tag} document readout not scored: "
              f"{document.get('skipped') or document.get('error')}")
    print(f"{tag} state: {out_dir / 'experiment.json'}")
    if boost_mode:
        print(f"{tag} final model: {out_dir / 'boost.final.json'} "
              f"(scorecard: {out_dir / 'policy' / (area + '.boost.md')})")
    else:
        print(f"{tag} final tree: {out_dir / 'tree.final.json'} "
              f"(readable: {out_dir / 'policy' / (area + '.tree.md')})")
    if "simulation" in notes:
        print(f"{tag} NOTE: simulated signal. These numbers are not measurements.")
    if state["status"] == "completed":
        return 0
    return 3 if state["status"] == "stopped_budget" else 1


if __name__ == "__main__":
    raise SystemExit(main())

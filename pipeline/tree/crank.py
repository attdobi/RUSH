"""The tree crank: grow a decision-tree policy under the RUSH loop's rules.

One run mirrors ``scripts/run_experiment.py`` (the knowledge-graph crank) so
the two arms can be compared cycle for cycle:

    k = 0   score the starting tree on the GATE items
    k >= 1  add a seeded batch of TRAINING (fit) items, route them through the tree
            -> pick the leaf with the most fit errors
            -> ONE drafter call proposes candidate yes/no questions
            -> routers answer each candidate on the fit samples at that leaf
            -> the best split by impurity decrease (with min-leaf, min-gain,
               label-change and chance guards) becomes the candidate tree
            -> gate: compare recall and FPR on the validation items by default
    end     score the start and final trees on the locked BENCHMARK (test) items

Roles come from a frozen split plan (:mod:`pipeline.experiment.split_plan`).
The drafter only ever sees training (fit) items. Benchmark (test) answers live in their own
store and the crank refuses to ask about a benchmark (test) item until growth has
finished, so nothing learned on the benchmark (test) can reach a split or a gate.

Everything a model produces is injected (``routers``, ``drafter_chat``), so
the whole loop runs offline with fakes; no call is made from this module
unless a live router or chat callable is passed in.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import secrets
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from pipeline import experiment as exp
from pipeline.experiment import cue_bank, judge_pass
from pipeline.experiment.spend import Spend, own_usage, tree_stage, with_effort
from pipeline.providers import anthropic_files, kg_label
from pipeline.providers.registry import on_our_own_card, own_card_on_record
from pipeline.scoring.tasks import ScoringTask
from pipeline.tree import drafter_quality, first_answer, growth, question_pool, trace
from pipeline.tree.answers import (
    Answer,
    DECISIONS_PREFIX,
    RATE_LIMIT_RETRIES,
    AnswerStore,
    ImageGroup,
    ImageRef,
    ProviderGuard,
    Question,
    Router,
    RouterBilling,
    RouterCall,
    RouterRateLimited,
    RouterUnavailable,
    TRANSIENT,
    answers_by_pair,
    ask_stream,
    is_billing_error,
    is_rate_limited,
    valid_digit_answer,
    unread_retries,
)
from pipeline.tree.drafter import (
    MAX_CANDIDATES_HARD_CAP,
    build_question_messages,
    parse_candidates,
)
from pipeline.tree.judge_votes import FirstAnswer
from pipeline.tree.model import (
    ROOT_ID,
    Decision,
    DecisionTree,
    TreeNode,
    child_id,
    depth_of,
    normalize_question,
    question_id,
)
from pipeline.web.demo_area import DIGIT_IMAGE_AREAS

SCHEMA = "rush-tree-experiment/1"
GATE_MODES = ("metric", "off")
ASK_SCOPES = ("path", "tree")
PHASES = ("fit", "candidates", "gate", "validation", "repeat", "document")
DRAFTER_FEEDBACK_MODES = ("off", "on")
EXAMPLES_MODES = ("random", "contrast")
CANDIDATE_BATCHING = ("per_question", "per_image")
QUESTION_SHAPES = ("single", "judge", "branch", "alone")
BY_BRANCH = QUESTION_SHAPES[2:]  # a question goes out in requests of the branch that asks it
SHORTCUT_CHECK_MODES = ("off", "on")
MAX_QUESTION_BANK = 40
GATE_METRIC = "gate_system_macro_f1"


# One router call to make: about one image, or about a group that shares a request.
Job = tuple[Router, ImageRef | ImageGroup, Sequence[Question]]


class BudgetExceeded(RuntimeError):
    """The run's ``max_cost_usd`` cap was reached; no further call is made."""


class RouterFailing(RuntimeError):
    """A live router may have billed usage that the spend cap cannot see."""


# Stop once a router has made this many live calls and every one failed
# with no usage reported (see RouterFailing).
ROUTER_FAILURE_MIN_CALLS = 8


def stop_status(exc: BaseException) -> str:
    """The run's end status for an exception that ended it."""
    if isinstance(exc, BudgetExceeded):
        return "stopped_budget"
    if isinstance(exc, RouterFailing):
        return "stopped_router_errors"
    if isinstance(exc, RouterUnavailable):
        return "stopped_provider_unavailable"
    if isinstance(exc, RouterRateLimited):
        return "stopped_rate_limited"
    if isinstance(exc, RouterBilling) or is_billing_error(f"{type(exc).__name__}: {exc}"):
        # The drafter's provider can refuse for billing too.
        return "stopped_billing"
    return "failed"


class ValidationLocked(RuntimeError):
    """Something tried to ask about a benchmark (test) item before growth ended."""


def shared_call(question: Question, companions: Sequence[Question], place: int,
                known: Mapping[str, Any] | set[str]) -> list[Question]:
    """One shared-shape call: ``question`` at ``place`` among ``companions``
    (the screen call's order), without companions already answered.

    Dropping answered companions keeps the others' order, so the question
    moves up by as many answered companions as stood before it.
    """
    order = [*companions[:place], question, *companions[place:]]
    out: list[Question] = []
    seen: set[str] = set()
    for q in order:
        if q.question_id in seen:
            continue
        if q.question_id != question.question_id and q.question_id in known:
            continue
        seen.add(q.question_id)
        out.append(q)
    return out


@dataclass
class TreeConfig:
    area: str
    models: list[str]
    seed: int
    drafter_model: str = "openai/gpt-6.3-astra-medium"  # every tree run so far
    # Reasoning effort sent instead of the one in the model id (OpenAI drafters).
    drafter_effort: str | None = None
    k_max: int = 5
    batch_n: int = 20
    candidates: int = 3
    refine_rounds: int = 0
    # Best rejected questions per leaf that are asked again, on more fit
    # data, the next time that leaf is tried (they join the Bonferroni family
    # there, and the gate still decides). 0 turns it off.
    carry_over: int = 1
    splits_per_cycle: int = 1
    criterion: str = "gini"
    # Which leaf to try next (docs/DESIGN-impurity-guided-growth.md):
    # "errors" (most fit errors, the original rule) or "impurity" (largest
    # weighted impurity mass, best-first growth). fp_cost weighs negatives
    # (possible false positives) in that mass and in the node purity table.
    leaf_priority: str = "errors"
    fp_cost: float = 1.0
    min_gain: float = 0.01
    min_leaf: int = 3
    max_depth: int = 4
    max_leaves: int = 16
    chance_alpha: float = 0.05
    permutations: int = growth.DEFAULT_PERMUTATIONS
    epsilon: float = 0.0
    # The gate's objective, shared with the graph loop (exp.recall_fpr_rule):
    # recall and FPR as two gates with a tolerance (default), or macro F1.
    gate_objective: str = exp.DEFAULT_GATE_OBJECTIVE
    gate_rel_tol: float = exp.DEFAULT_GATE_REL_TOL
    gate_abs_tol: float = exp.DEFAULT_GATE_ABS_TOL
    gate_recall_tol: float = exp.DEFAULT_GATE_RECALL_TOL
    gate_fpr_tol: float = exp.DEFAULT_GATE_FPR_TOL
    gate_min_items: int = exp.DEFAULT_GATE_MIN_ITEMS
    gate_basis: str = exp.DEFAULT_GATE_BASIS
    gate_flip_alpha: float = exp.DEFAULT_GATE_FLIP_ALPHA
    # A one-leaf stump has no rule: its right answers come from the label it
    # was given (on MNIST every validation "0" is right by default, so the
    # first split that moves the zeros counts ten bad flips and the sign test
    # refuses it whatever the gain; found on the RUSH machine, 20 December).
    # So the flip check starts with the first real rule. In its place the
    # first split must get more validation images right than the stump (a
    # falling FPR alone is not enough: a stump labels every image, so almost
    # any split lowers it). Recall/FPR and the anchor still apply. True
    # restores the old behaviour.
    flip_check_at_stump: bool = False
    # How the gate asks a candidate question on the validation images.
    # "alone": one question per call (the old way). "shared": the candidate
    # rides in one call with the other candidates screened beside it, the
    # same call the training screen made, so a judge sees the question the
    # same way at both steps (Luna said yes on 45% of answers alone and 34%
    # in shared calls, Gemini 26% and 25%; call-shape check, 20 December).
    # Needs candidate_batching "per_image".
    gate_shape: str = "alone"
    gate_reask: int = exp.DEFAULT_GATE_REASK
    gate_mode: str = "metric"
    ask_scope: str = "path"
    examples_per_class: int = 4
    max_example_classes: int = 4
    drafter_context: str = exp.DEFAULT_DRAFTER_CONTEXT  # images too, since 2026-12-20
    allow_label_questions: bool = False
    # Drafter options from docs/drafter-acceptance-review.md, step G.
    # The tree disables these by default for comparability with earlier
    # runs. The boosted tree enables them.
    #   drafter_feedback "on": the packet carries the gate rule and current
    #     recall/FPR (gate_context) and every question tried so far in the run
    #     with its separation and judge agreement (tried_questions), and the
    #     system prompt gains drafter_quality.DRAFTER_FEEDBACK_GUIDANCE.
    #   examples_mode "contrast": the examples are pairs, a wrongly routed
    #     image next to an image of the other class that ends at the same leaf.
    #     contrast_pairs is the most to show (default: as many images as the
    #     random mode would show).
    #   candidate_batching "per_image": all candidate questions about an
    #     image go to a router in one call (the boosted arm always does this).
    #   screen_min_yes / screen_min_agreement: a candidate with fewer yes
    #     answers, or judges agreeing on fewer images, cannot be chosen
    #     (0 = off).
    drafter_feedback: str = "off"
    examples_mode: str = "random"
    contrast_pairs: int | None = None
    candidate_batching: str = "per_question"
    screen_min_yes: int = 0
    screen_min_agreement: float = 0.0
    # Candidate question checks use pipeline/experiment/cue_bank.py.
    #   shortcut_check "on": a candidate whose separation at the leaf vanishes
    #     among images of the same shape and source cannot be chosen (on the
    #     Generative_AI sets 249 of 250 AI images are square, 171 of 250 real).
    #   question_bank: questions tested at every leaf next to the drafter's
    #     (answers are cached, so each is asked once per image and judge); the
    #     drafter sees their scores at the leaf and examples they miss.
    #     Needs candidate_batching "per_image".
    #   training_screen "on": the check a graph draft passes before the gate
    #     (exp.screen_draft_rule). A question cannot be chosen if, on the
    #     training images seen so far, it breaks more than it fixes or moves
    #     recall or FPR past the tolerance. The step's next draft sees why.
    #     The run then also reads the plan's training images in the graph's
    #     order and applies the graph's wording rules.
    #   redraft_images: training images a failed question broke that the next
    #     draft of the step gets to see.
    #   sum_readings: each changed image is asked one plus gate_reask times
    #     with and without the split, and the right answers are added up, in
    #     the training check and at the gate. The drafter sees only mistakes
    #     that repeat in every reading. As in the graph loop.
    shortcut_check: str = "off"
    question_bank: tuple[str, ...] = ()
    training_screen: str = "off"
    redraft_images: int = 0
    sum_readings: bool = False
    # Deeper growth (docs/graph-vs-tree-rule.md, "How both arms grow"):
    #   screen_alpha: the training check's limit for chance, shared between the
    #     drafts of one step. Below 1 it replaces the check's limits on recall
    #     and FPR, and leaves out the images the drafter was shown.
    #   first_batch_n: training images of the first step (None: batch_n).
    #   min_mistakes: a branch gets a question only when it holds this many
    #     mistakes that repeat in every reading. Several in one request of ten
    #     images count once, as in the chance test. The branch with the most
    #     mistakes is next.
    #   every_branch: a question that changes answers at the branch it was
    #     written for is also asked at every other branch where it corrects
    #     answers. All its changes are checked together.
    #   waiting_questions: a question whose two branches predict the same label
    #     changes no answer yet. It waits in the tree until a question below it
    #     changes one, and the validation check then decides on both.
    #   question_shape: "single" asks one image per call. "judge" gives chat
    #     judges the request they get for a policy: ten images, one question,
    #     and an answer, a confidence and a short reason for each image. The ten
    #     are a mix from the whole set. With "branch" all ten are at the branch
    #     that asks the question. A judge then tells them apart far better.
    #     "alone" is the judges' request with one image and the question after it, so every
    #     image counts by itself.
    #   writers: so many drafters write side by side, each up to ``candidates``
    #     questions about one kind of mistake (pipeline/tree/question_pool.py). A step
    #     then tries the best questions of the pool, one after the other, at most
    #     as many as a step has drafts. 0: one drafter per step, for one branch.
    #   pool_min_net: a question of the pool is worth a try when it sets so many
    #     more images right than wrong on the half of the images to look at.
    #   split_on_confidence: the pool starts with questions about how sure the judge was of its
    #     first answer (pipeline/tree/first_answer.py), and a second reader, if there is one. They
    #     need no call. With idle_rounds 0 no writer adds others.
    #   root_per_request: how many images shared a request when the judges gave the first answers.
    #   short_trials: the pool's answers are yes or no alone, without the score and
    #     the reason. They only rank the questions.
    #   short_answers: every answer to a question below the first is yes or no alone,
    #     also in the checks and when the finished tree is read. A judge that has to
    #     give a reason says yes more often, also where the answer is no.
    screen_alpha: float = 1.0
    first_batch_n: int | None = None
    min_mistakes: int = 1
    waiting_questions: bool = False
    every_branch: bool = False
    question_shape: str = "single"
    writers: int = 0
    pool_min_net: int = 3
    idle_rounds: int = question_pool.MAX_IDLE_ROUNDS
    split_on_confidence: bool = False
    root_per_request: int = judge_pass.PER_REQUEST
    short_trials: bool = False
    short_answers: bool = False
    validation_final: bool = False
    flip_repeats: int = 0
    flip_n: int | None = None
    concurrency: int = 4
    max_cost_usd: float | None = None
    dry_run: bool = True
    # A constant binary classifier sits at (0,0) or (1,1). The opt-in
    # bootstrap establishes the first measured operating point for the gate.
    binary_stump_bootstrap: bool = False

    def validate(self) -> None:
        if not self.models:
            raise ValueError("at least one router model is required")
        if len(set(self.models)) != len(self.models):
            raise ValueError("router models must be distinct")
        # k_max = 0 scores a finished tree (--init-tree) with no growth, for
        # example with another router.
        if self.k_max < 0 or self.batch_n < 1:
            raise ValueError("k_max must be >= 0 and batch_n >= 1")
        if not 1 <= self.candidates <= MAX_CANDIDATES_HARD_CAP:
            raise ValueError(f"candidates must be 1..{MAX_CANDIDATES_HARD_CAP}")
        if self.refine_rounds < 0 or self.splits_per_cycle < 1:
            raise ValueError("refine_rounds must be >= 0 and splits_per_cycle >= 1")
        if self.carry_over < 0:
            raise ValueError("carry_over must be >= 0")
        if self.gate_objective not in exp.GATE_OBJECTIVES:
            raise ValueError(f"gate_objective must be one of {exp.GATE_OBJECTIVES}")
        if min(self.gate_rel_tol, self.gate_abs_tol, self.gate_min_items,
               self.gate_recall_tol, self.gate_fpr_tol) < 0:
            raise ValueError("gate tolerances must be >= 0")
        if self.gate_basis not in exp.GATE_BASES:
            raise ValueError(f"gate_basis must be one of {exp.GATE_BASES}")
        if not 0 < self.gate_flip_alpha <= 1:
            raise ValueError("gate_flip_alpha must be in (0, 1]")
        if self.binary_stump_bootstrap and (
            type(self) is not TreeConfig or len(self.models) != 1 or self.gate_mode != "metric"
            or self.gate_basis != "all" or self.gate_objective != "recall_fpr"
            or self.gate_flip_alpha >= 1
        ):
            raise ValueError("binary stump bootstrap requires a single tree and router, metric "
                             "recall_fpr gate on all items and a sign test with alpha below 1")
        if not 0 <= self.gate_reask <= 5:
            raise ValueError("gate_reask must be 0..5")
        if self.criterion not in growth.CRITERIA:
            raise ValueError(f"criterion must be one of {growth.CRITERIA}")
        if self.leaf_priority not in growth.LEAF_PRIORITIES:
            raise ValueError(f"leaf_priority must be one of {growth.LEAF_PRIORITIES}")
        if self.fp_cost <= 0:
            raise ValueError("fp_cost must be positive")
        if self.min_leaf < 1 or self.max_depth < 1 or self.max_leaves < 2:
            raise ValueError("min_leaf >= 1, max_depth >= 1 and max_leaves >= 2 are required")
        if not (0 <= self.chance_alpha < 1):
            raise ValueError("chance_alpha must be in [0, 1)")
        if self.epsilon < 0 or self.min_gain < 0:
            raise ValueError("epsilon and min_gain must be non-negative")
        if self.gate_mode not in GATE_MODES:
            raise ValueError(f"gate_mode must be one of {GATE_MODES}")
        if self.drafter_feedback not in DRAFTER_FEEDBACK_MODES:
            raise ValueError(f"drafter_feedback must be one of {DRAFTER_FEEDBACK_MODES}")
        if self.examples_mode not in EXAMPLES_MODES:
            raise ValueError(f"examples_mode must be one of {EXAMPLES_MODES}")
        if self.candidate_batching not in CANDIDATE_BATCHING:
            raise ValueError(f"candidate_batching must be one of {CANDIDATE_BATCHING}")
        if self.screen_min_yes < 0 or not 0 <= self.screen_min_agreement <= 1:
            raise ValueError("screen_min_yes must be >= 0 and screen_min_agreement in [0, 1]")
        if self.shortcut_check not in SHORTCUT_CHECK_MODES:
            raise ValueError(f"shortcut_check must be one of {SHORTCUT_CHECK_MODES}")
        if self.training_screen not in ("off", "on"):
            raise ValueError("training_screen must be off or on")
        if self.redraft_images < 0 or (self.redraft_images and self.training_screen != "on"):
            raise ValueError("redraft_images must be >= 0 and needs training_screen")
        if self.sum_readings and (
            type(self) is not TreeConfig or self.training_screen != "on" or self.gate_reask < 1
            or self.gate_objective != "recall_fpr" or self.binary_stump_bootstrap
        ):
            raise ValueError("sum_readings needs a single tree with training_screen, a recall_fpr "
                             "gate, gate_reask of at least 1 and no stump bootstrap")
        if self.min_mistakes < 1 or (self.first_batch_n is not None and self.first_batch_n < 1):
            raise ValueError("min_mistakes and first_batch_n must be >= 1")
        if not 0 < self.screen_alpha <= 1:
            raise ValueError("screen_alpha must be in (0, 1]")
        if (self.waiting_questions or self.min_mistakes > 1 or self.screen_alpha < 1) and (
                not self.sum_readings or self.splits_per_cycle != 1 or self.carry_over
                or self.question_bank or self.gate_mode != "metric"):
            raise ValueError("waiting_questions, min_mistakes and screen_alpha need sum_readings, the "
                             "metric gate and one question per step, without carry_over or a "
                             "question bank")
        if (self.waiting_questions or self.every_branch) and self.screen_alpha >= 1:
            raise ValueError("waiting_questions and every_branch need screen_alpha below 1")
        if self.writers < 0 or self.pool_min_net < 1:
            raise ValueError("writers must be >= 0 and pool_min_net >= 1")
        if self.root_per_request < 1 or self.idle_rounds < (0 if self.split_on_confidence else 1) or (
                self.split_on_confidence and not self.writers):
            raise ValueError("root_per_request and idle_rounds must be >= 1, and split_on_confidence needs writers. "
                             "With it idle_rounds may be 0")
        if self.writers and (self.screen_alpha >= 1 or self.every_branch or self.redraft_images):
            raise ValueError("writers need screen_alpha below 1, and take no every_branch or redraft_images")
        if self.question_shape not in QUESTION_SHAPES:
            raise ValueError(f"question_shape must be one of {', '.join(QUESTION_SHAPES)}")
        if self.question_shape != "single" and (
                self.ask_scope != "path" or self.gate_shape != "alone"
                or self.candidate_batching == "per_image"):
            raise ValueError("the judges' request holds one question, so question_shape judge, branch or alone "
                             "needs ask_scope path, gate_shape alone and one candidate question per call")
        if self.question_shape in BY_BRANCH and (type(self) is not TreeConfig or self.every_branch):
            raise ValueError(f"question_shape {self.question_shape} needs a single tree and takes no every_branch")
        if self.short_answers and self.question_shape == "single":
            raise ValueError("short_answers needs question_shape judge, branch or alone")
        if len(self.question_bank) > MAX_QUESTION_BANK:
            raise ValueError(f"question_bank holds at most {MAX_QUESTION_BANK} questions")
        if self.gate_shape not in ("alone", "shared"):
            raise ValueError("gate_shape must be alone or shared")
        if self.gate_shape == "shared" and self.candidate_batching != "per_image":
            raise ValueError("gate_shape shared needs candidate_batching per_image "
                             "(the gate then asks the way the screen did)")
        if self.gate_shape == "shared" and self.ask_scope != "path":
            raise ValueError("gate_shape shared needs ask_scope path (tree scope already "
                             "asks every tree question in one call)")
        if self.question_bank and self.candidate_batching != "per_image":
            raise ValueError("question_bank needs candidate_batching per_image "
                             "(one call per image and judge for every question)")
        if self.ask_scope not in ASK_SCOPES:
            raise ValueError(f"ask_scope must be one of {ASK_SCOPES}")
        if self.drafter_context not in {"text_only", "text_and_images"}:
            raise ValueError("drafter_context must be text_only or text_and_images")
        if self.flip_repeats < 0:
            raise ValueError("flip_repeats must be >= 0")
        if self.flip_n is not None and self.flip_n < 1:
            raise ValueError("flip_n must be >= 1")
        if self.max_cost_usd is not None and (
                not math.isfinite(self.max_cost_usd) or self.max_cost_usd < 0):
            raise ValueError("max_cost_usd must be non-negative and finite")

    def validate_start(self, task: ScoringTask, tree: DecisionTree | None) -> None:
        # The limits are for growth. A finished tree that is only read (k_max 0) may be larger.
        if self.k_max and tree is not None and tree.node(ROOT_ID).options:
            if self.max_leaves < tree.n_leaves or self.max_depth < tree.max_depth:
                raise ValueError("MNIST depth and leaf limits must accommodate the starting tree "
                                 "(at least ten leaves and depth one)")
        if self.binary_stump_bootstrap and (
            len(task.classes) != 2 or task.positive_class is None
            or (tree is not None and tree.n_leaves != 1)
        ):
            raise ValueError("binary stump bootstrap requires a one-leaf binary starting tree")

    def validate_root_examples(self, ids: Any, *, fit_ids: Sequence[str],
                               truth: Mapping[str, str], task: ScoringTask) -> None:
        """Validate the private ordered sample before any provider call."""
        if (not self.binary_stump_bootstrap or self.k_max != 1 or self.batch_n != len(fit_ids)
                or self.examples_mode != "random"):
            raise ValueError("--root-examples requires --binary-stump-bootstrap, --k-max 1, "
                             "--examples-mode random and a batch covering the entire training set")
        if (not isinstance(ids, list) or not 2 <= len(ids) <= 20
                or not all(isinstance(i, str) and i.strip() for i in ids)
                or len(set(ids)) != len(ids) or not set(ids).issubset(fit_ids)):
            raise ValueError("--root-examples must be a JSON list of 2 to 20 distinct training IDs")
        if Counter(truth.get(i) for i in ids) != {c: len(ids) // 2 for c in task.classes}:
            raise ValueError("--root-examples requires equal numbers of both training classes")


def mint_tree_experiment_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S")
    return f"texp-{stamp}-{secrets.token_hex(3)}"


def tree_experiments_root(repo_root: Path | str) -> Path:
    """Tree runs live apart from ``data/experiments`` so the knowledge-graph
    web views (which list that folder) are untouched."""
    return Path(repo_root) / "data" / "tree-experiments"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Keep sub-microdollar charges through accumulation (a cached Luna token
# costs $0.00000001). Display rounding belongs in the UI.
USD_DIGITS = 12
ERROR_COUNTS = ("errors", "question_errors", "refusals", "safety_blocks", "unpriced_calls")


def router_call_counts(call: RouterCall) -> dict[str, int]:
    """Call failures and individual Decisions errors have different denominators."""
    # An HTTP success may consist entirely of refusals or missing answers.
    # It still needs billable usage. Transport failures follow the usual guard.
    replied = not call.error or call.error == "no_usable_answers" or bool(call.question_errors)
    # A Decisions model on a server of our own costs nothing, so its zero is a price.
    unpriced = (call.source == "live" and call.model_id.startswith(DECISIONS_PREFIX)
                and not on_our_own_card(call.model_id)
                and replied and (not call.input_tokens or call.input_tokens < 0
                                 or not call.cost_usd or call.cost_usd < 0
                                 or not math.isfinite(call.cost_usd)))
    return {
        "errors": int(bool(call.error)),
        "question_errors": len(call.question_errors),
        "refusals": sum(reason == "refusal" for reason in call.question_errors.values()),
        "safety_blocks": int((call.error or "").startswith("safety_block:")),
        "unpriced_calls": int(unpriced),
    }


def router_call_record(call: RouterCall, *, phase: str, k: int | None = None,
                       stage: str | None = None) -> dict[str, Any]:
    """Shared call log for tree growth and forest readouts."""
    return {
        "role": "router", "phase": phase, "stage": stage, "k": k, "call_id": call.call_id,
        "model_id": call.model_id, "image_id": call.image_id,
        "image_key": call.image_key, "question_ids": call.question_ids,
        "input_tokens": call.input_tokens, "output_tokens": call.output_tokens,
        "cached_input_tokens": call.cached_input_tokens,
        "cache_creation_input_tokens": call.cache_creation_input_tokens,
        "cost_usd": call.cost_usd, "latency_ms": call.latency_ms,
        "attempts": call.attempts, "error": call.error,
        "question_errors": call.question_errors,
        "source": call.source, "recorded_at": _utcnow_iso(),
        **({"image_ids": [image.image_id for image in call.group.images],
            "filler_ids": [image.image_id for image in call.group.fillers]} if call.group else {}),
    }


def _blank_ledger() -> dict[str, dict[str, float]]:
    return {
        phase: {"calls": 0, "questions": 0, **dict.fromkeys(ERROR_COUNTS, 0), "input_tokens": 0,
                "output_tokens": 0, "cost_usd": 0.0}
        for phase in (*PHASES, "drafter")
    }


def _ledger_delta(after: Mapping[str, Mapping[str, float]],
                  before: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for phase, row in after.items():
        diff = {key: round(row[key] - before[phase][key], USD_DIGITS) for key in row}
        if any(diff.values()):
            out[phase] = diff
    out["router_calls"] = int(
        sum(v["calls"] for p, v in out.items() if p not in {"drafter", "document"})
    )
    out["drafter_calls"] = int(out.get("drafter", {}).get("calls", 0))
    # Holistic judge calls of a document-mode readout (not router calls).
    out["document_calls"] = int(out.get("document", {}).get("calls", 0))
    phases = [v for v in out.values() if isinstance(v, dict)]
    for key in ERROR_COUNTS:
        out[key] = int(sum(v[key] for v in phases))
    out["cost_usd"] = round(sum(v["cost_usd"] for v in phases), USD_DIGITS)
    return out


def _confidence_digest(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The headline numbers of a trace aggregate (the full one is in
    ``state["traces"]``)."""
    out: dict[str, Any] = {}
    for model_id, row in (summary.get("models") or {}).items():
        out[model_id] = {
            "hard_accuracy": row["hard"]["accuracy"],
            "hard_macro_f1": row["hard"]["macro_f1"],
            "soft_accuracy": row["soft"]["accuracy"],
            "soft_macro_f1": row["soft"]["macro_f1"],
            "soft_complete_share": row["soft_complete_share"],
            "mean_confidence": row["mean_confidence"],
            "unsure_share": row["unsure_share"],
            "cost_per_1k_decisions_usd": row["cost_per_1k_decisions_usd"],
        }
    return out


def _tree_info(tree: DecisionTree) -> dict[str, Any]:
    return {
        "version": tree.version,
        "fingerprint": tree.fingerprint(),
        "n_leaves": tree.n_leaves,
        "n_questions": tree.n_questions,
        "max_depth": tree.max_depth,
    }


def _only(check: Mapping[str, Any], shown: Collection[str]) -> dict[str, Any]:
    """A training check for the drafter: its counts, and only images the drafter has seen."""
    return {**{key: value for key, value in check.items() if key != "first_reading"},
            **{key: [i for i in check[key] if i in shown] for key in ("good_ids", "bad_ids")}}


def stump_first_split(comparison: Mapping[str, Any]) -> tuple[bool, str]:
    """The test for a first split from a one-leaf stump, in place of the
    flip check: more gate images right than the stump (wrong to right
    outnumbers right to wrong). Not a recall rise: a binary stump labelled
    with the positive class already has recall 1."""
    flips = comparison.get("flips") or {}
    good, bad = int(flips.get("good") or 0), int(flips.get("bad") or 0)
    if good > bad:
        return True, (f"first split from a stump: {good} gate image(s) went wrong to right "
                      f"and {bad} right to wrong")
    return False, (f"first split from a stump must get more gate images right than the "
                   f"stump: {good} wrong to right, {bad} right to wrong")


def flip_alpha_for(tree: DecisionTree, cfg: "TreeConfig") -> float:
    """The flip check's level against ``tree``: off (1.0) for a one-leaf
    stump unless explicitly enabled or bootstrapping."""
    if tree.n_leaves <= 1 and not (cfg.flip_check_at_stump or cfg.binary_stump_bootstrap):
        return 1.0
    return cfg.gate_flip_alpha


def _bootstrap_rule(comparison: Mapping[str, Any], predicted: Mapping[str, str],
                    truth: Mapping[str, str], cfg: TreeConfig) -> dict[str, Any]:
    """Require evidence against the constant before fixing the reference rates."""
    flips = comparison["flips"]
    good, bad = flips["good"], flips["bad"]
    p = exp.sign_test_p(good, bad)  # Compare the full precision value.
    both = len(set(truth.values())) == 2 and set(predicted.values()) == set(truth.values())
    complete = (predicted.keys() == truth.keys()
                and comparison["n_before"] == comparison["n_after"] == len(truth))
    failures = []
    if not complete:
        failures.append("incomplete validation coverage")
    if not both:
        failures.append("both classes must occur in the references and predictions")
    if good <= bad:
        failures.append("no net gain over the stump")
    if p > cfg.gate_flip_alpha:
        failures.append("paired gain did not pass the sign test")
    return {
        "objective": cfg.gate_objective, "phase": "binary_stump_bootstrap",
        "reference_version": "t0", "rate_limits_applied": False, "pass": not failures,
        "reason": (", ".join(failures) if failures else
                   "first split beat the constant with both classes and complete coverage"),
        "complete": complete, "both_classes": both, "truth_counts": dict(Counter(truth.values())),
        "prediction_counts": dict(Counter(predicted.values())), "flip_checked": True,
        "flip_alpha": cfg.gate_flip_alpha, "flip_ok": p <= cfg.gate_flip_alpha,
        "flips_good": good, "flips_bad": bad, "flip_p": p, "net_gain": good - bad,
        **{k: comparison[k] for k in ("recall_before", "recall_after", "fpr_before", "fpr_after")},
    }


class TreeCrank:
    """One seeded tree-growth run. Construct, then call :meth:`run`."""

    def __init__(
        self,
        *,
        config: TreeConfig,
        plan: Mapping[str, Any],
        truth: Mapping[str, str],
        images: Mapping[str, ImageRef],
        task: ScoringTask,
        routers: Sequence[Router],
        drafter_chat: Callable[..., str],
        out_dir: Path | str,
        experiment_id: str | None = None,
        init_tree: DecisionTree | None = None,
        image_loader: Callable[[str], Mapping[str, Any] | None] | None = None,
        drafter_usage: list[dict[str, Any]] | None = None,
        drafter_provider: str = "openai",
        log: Callable[[str], None] | None = None,
        notes: Mapping[str, Any] | None = None,
        image_meta: Mapping[str, Mapping[str, Any]] | None = None,
        root_examples: list[str] | None = None,
        judge_evidence: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        root_answers: Mapping[tuple[str, str], FirstAnswer] | None = None,
        root_answers_again: Sequence[Mapping[tuple[str, str], FirstAnswer]] = (),
        second_reader: first_answer.SecondReader | None = None,
    ) -> None:
        config.validate()
        config.validate_start(task, init_tree)
        from pipeline.experiment.split_plan import plan_summary, validate_split_plan

        validate_split_plan(plan)
        if [r.model_id for r in routers] != list(config.models):
            raise ValueError("routers must match config.models, in order")
        self.config = config
        self.plan = dict(plan)
        self.plan_summary = plan_summary(plan)
        self.task = task
        self.routers = list(routers)
        self.drafter_chat = drafter_chat
        self.drafter_usage = drafter_usage if drafter_usage is not None else []
        self.drafter_provider = drafter_provider
        self.image_loader = image_loader
        self.images = dict(images)
        # Shape and source per image, for the shortcut check (cue_bank).
        self.image_meta = {str(k): dict(v) for k, v in (image_meta or {}).items()}
        self._bank_seen: dict[tuple[str, str], frozenset] = {}
        self.out_dir = Path(out_dir)
        self.experiment_id = experiment_id or mint_tree_experiment_id()
        self._log = log or (lambda text: print(f"[tree] {text}", flush=True))

        self.fit_pool: list[str] = sorted(self.plan["fit_ids"])
        self.gate_ids: list[str] = sorted(self.plan["gate_ids"])
        self.validation_ids: list[str] = sorted(self.plan["validation_ids"])
        needed = [*self.fit_pool, *self.gate_ids]
        if config.validation_final:
            needed.extend(self.validation_ids)
        missing = [i for i in needed if i not in truth or i not in self.images]
        if missing:
            raise ValueError(
                f"{len(missing)} planned item(s) lack a label or an image record "
                f"(first: {missing[0]})"
            )
        self.truth = {i: str(truth[i]) for i in needed}
        # Keep the selection and its filename out of serialized config and notes.
        if root_examples is not None:
            config.validate_root_examples(root_examples, fit_ids=self.fit_pool,
                                          truth=self.truth, task=task)
        self._root_examples = tuple(root_examples or ())
        # What the judges said about each training image under the simple
        # question (pipeline/tree/judge_votes.py), shown to the drafter.
        self._judge_evidence = dict(judge_evidence or {})
        if set(self._judge_evidence) - set(self.fit_pool):
            raise ValueError("judge evidence may come from training images only")
        # The same judges' answers as the tree's own first answers.
        self._root_answers = dict(root_answers or {})
        if any(set(first) - {(i, m) for i in needed for m in config.models}
               for first in (self._root_answers, *root_answers_again)):
            raise ValueError("first answers are for images or judges outside this run")
        if len(root_answers_again) != (
                config.gate_reask if config.sum_readings and self._root_answers else 0):
            raise ValueError("sum_readings needs one more set of first answers per further reading")
        if config.binary_stump_bootstrap and {self.truth[i] for i in self.gate_ids} != set(task.classes):
            raise ValueError("binary stump bootstrap requires both classes in validation")
        self._bootstrap_votes: list[dict[str, Any]] | None = None
        self._validation_set = frozenset(self.validation_ids)
        self._gate_set = frozenset(self.gate_ids)
        self._seen: list[str] = []  # training images so far, the oldest first
        self._validation_open = False

        self.out_dir.mkdir(parents=True, exist_ok=True)
        # question_shape branch: the ten images that each image was asked with, by judge, branch
        # and question.
        self._company: dict[tuple[str, str, str], dict[str, tuple[str, ...]]] = {}
        # Growth reads and writes ONLY this store. Validation answers go to a
        # separate file that no growth step holds a handle on.
        self.store = AnswerStore(self.out_dir / "answers.jsonl")
        self.validation_store = AnswerStore(self.out_dir / "answers.validation.jsonl")
        # sum_readings: the further readings. Each has its own first answers
        # and, like the first reading, keeps every answer it has once been given.
        self._further = [AnswerStore(self.out_dir / f"answers.r{n}.jsonl")
                         for n in range(2, config.gate_reask + 2)] if config.sum_readings else []
        self._first_answers = dict(zip(self._further, root_answers_again))
        # The questions that recorded answers settle, so that nobody is asked. Those about a second
        # reader wait until no question about the judge itself is worth a check.
        self._settled = first_answer.Settled(second_reader)
        self._second_waits = config.split_on_confidence and second_reader is not None
        # The comparison of the last kept split, where the gate's rates go on.
        self._standing: dict[str, Any] | None = None

        if init_tree is None:
            # Cold start from labels alone: one leaf. Its label is the first
            # class in task order — no fit item is read to choose it.
            init_tree = DecisionTree.stump(
                area=config.area, classes=task.classes, label=task.classes[0], version="t0",
                meta={"init": "stump"},
            )
        if tuple(init_tree.classes) != tuple(task.classes):
            raise ValueError("the starting tree's classes do not match the task")
        if init_tree.version != "t0":
            # A run's start is always t0 and its accepted splits t1, t2, ...
            # (the site reads trees/t<n>.json). A loaded tree keeps the name
            # it had where it came from (a forest merge "m-llm", another
            # run's "t4") in meta, and its fingerprint is unchanged.
            original = init_tree.version
            init_tree = init_tree.copy()
            init_tree.version = "t0"
            init_tree.meta.setdefault("init_version", original)
        self.base_tree = init_tree
        for node in init_tree.nodes.values():
            if first_answer.is_about_a_second_reader(str(node.question)) and str(node.question_id) not in self._settled:
                raise ValueError(f"this tree needs the answers of a second reader: {node.question}")
        self.tree = init_tree
        # waiting_questions: the kept tree plus the questions that wait for one
        # below them. Growth goes on from here. Validation has not seen it.
        self._grown: DecisionTree | None = None
        # The step that added each waiting question, by its place in the tree,
        # and the last validation check that refused a tree with it.
        self._waiting: dict[str, int] = {}
        self._refused_at: dict[str, int] = {}
        # Every accepted version, oldest first. Splits only ever extend a
        # leaf, so each entry is a prefix of the next and of the final tree.
        self.versions: list[tuple[int, DecisionTree]] = [(0, init_tree)]
        self.notes = dict(notes or {})
        self.ledger = _blank_ledger()
        self.spend = Spend()
        self._spend_step = 0
        self.state: dict[str, Any] = {}
        self._t0 = time.monotonic()
        # model id -> [live calls, failed calls with no usage reported]
        self._router_health: dict[str, list[int]] = {}
        self._guard = ProviderGuard(log=self._log)
        self._rate_limited_unknown = 0
        # Every candidate reading of this run (all leaves, all cycles), for
        # the drafter's tried-question table and the run's hit rate.
        self._tried_rows: list[dict[str, Any]] = []
        self._qualities: list[dict[str, Any]] = []
        # ``writers``: the questions, what the reader said to them on the images
        # to look at, the places tried, and the sheets each kind of mistake had.
        self._pool: dict[str, question_pool.Drafted] = {}
        self._pool_answers = AnswerStore(self.out_dir / "answers.pool.jsonl") if config.writers else None
        self._pool_tried: set[tuple[str, str]] = set()
        # What a question set right at a branch when it was refused there, alone or below another.
        # A refused pair is in there twice: its second question, and the two together.
        self._pool_refused: dict[tuple[str, frozenset[str]], float] = {}
        self._refusals: Counter[str] = Counter()
        self._pool_says: dict[str, dict[tuple[str, str], str]] = {}
        self._look: frozenset[str] = frozenset()
        self._ask_everywhere: list[question_pool.Drafted] = []
        self._sheets_had: Counter[tuple[str, str]] = Counter()
        self._idle_rounds = 0
        # Writers note what they cost while others are still at work.
        self._books = threading.Lock()

    @property
    def working(self) -> DecisionTree:
        """The tree that gets the next question."""
        return self._grown or self.tree

    # ------------------------------------------------------------------
    # State I/O

    @property
    def state_path(self) -> Path:
        return self.out_dir / "experiment.json"

    def _write(self) -> None:
        self.state["updated_at"] = _utcnow_iso()
        self.state["cost_usd_total"] = self.cost_total
        self.state["ledger_total"] = _ledger_delta(self.ledger, _blank_ledger())
        self.state["spend"] = self.spend.block(self.cost_total)
        fd, tmp = tempfile.mkstemp(dir=str(self.out_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.state, fh, indent=1, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, self.state_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _phase(self, text: str) -> None:
        self.state["phase"] = text
        self._write()
        self._log(text)

    @property
    def cost_total(self) -> float:
        return round(sum(row["cost_usd"] for row in self.ledger.values()), USD_DIGITS)

    def _append_jsonl(self, name: str, row: Mapping[str, Any]) -> None:
        with (self.out_dir / name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(row), sort_keys=True) + "\n")

    # ------------------------------------------------------------------
    # Router dispatch

    def _guard_roles(self, image_ids: Sequence[str], phase: str) -> None:
        touches_validation = any(i in self._validation_set for i in image_ids)
        if phase in {"validation", "repeat"}:
            if not self._validation_open:
                raise ValidationLocked(
                    "benchmark (test) items stay locked until growth has finished"
                )
            return
        if touches_validation:
            raise ValidationLocked(
                f"phase {phase!r} tried to route a benchmark (test) item; the benchmark is "
                "only scored after the tree is frozen"
            )

    def _check_budget(self) -> None:
        cap = self.config.max_cost_usd
        if cap is not None and self.cost_total >= cap:
            raise BudgetExceeded(
                f"spent ${self.cost_total:.4f} of the ${cap:.4f} cap; stopping before "
                "the next router or drafter call"
            )

    def _check_routers_alive(self) -> None:
        if any(row["unpriced_calls"] for row in self.ledger.values()):
            raise RouterFailing("Decisions returned a response without usable billing data; "
                                "the recorded cost excludes unpriced calls")
        for model_id, (n_calls, n_unpriced) in sorted(self._router_health.items()):
            if n_calls >= ROUTER_FAILURE_MIN_CALLS and n_unpriced == n_calls:
                raise RouterFailing(
                    f"all {n_calls} live calls to {model_id} failed with no usage reported "
                    "(they may still have been billed); stopping before the next call"
                )

    def _dispatch(
        self,
        jobs: list[Job],
        *,
        phase: str,
        k: int | None,
        store: AnswerStore | list[AnswerStore],
        on_call: Callable[[int, RouterCall], None] | None = None,
    ) -> list[RouterCall]:
        """Run router jobs in a rolling pool (one lane per judge) and log
        every answer as it comes back. The budget, router health and rate
        limits are checked before every submit, so the cap can be passed only
        by the calls already in flight. A call that failed on a rate limit is
        asked again, up to ``RATE_LIMIT_RETRIES`` times, and a request that left
        images without a usable answer up to ``unread_retries`` times. ``store`` is one
        store or one per job. ``on_call``
        runs after each call is logged and may append jobs (and their
        stores). Calls come back in job order."""
        jobs = jobs if isinstance(jobs, list) else list(jobs)
        results: dict[int, RouterCall] = {}
        tries: dict[int, int] = {}     # job index -> earlier rate-limited tries
        stamps: dict[int, int] = {}
        waiting: dict[int, int] = {}   # queued retry -> answers it would fill

        def _before_submit() -> None:
            self._check_budget()
            # The guard first: a rate limit or billing refusal is not a dead
            # router, and says so in the end status.
            self._guard.check()
            self.state["rate_limit_pauses"] = self._guard.pauses_total
            self._check_routers_alive()

        def _on_submit(index: int) -> None:
            stamps[index] = self._guard.stamp()

        try:
            self._consume(jobs, store, phase, k, on_call, results, tries, stamps, waiting,
                          _before_submit, _on_submit)
            # The final replies may arrive after the last before_submit check.
            self._check_routers_alive()
        except BudgetExceeded:
            # A drained, unpriced reply must also stop the enclosing forest.
            # It would otherwise treat a capped tree as complete and keep paying.
            self._check_routers_alive()
            raise
        finally:
            # Retries never answered (the run stopped first) leave unknowns.
            if waiting:
                self._rate_limited_unknown += sum(waiting.values())
                self.state["rate_limited_unknown_answers"] = self._rate_limited_unknown
        return [results[i] for i in sorted(results)]

    def _consume(self, jobs: list[Job],
                 store: AnswerStore | list[AnswerStore], phase: str, k: int | None,
                 on_call: Callable[[int, RouterCall], None] | None,
                 results: dict[int, RouterCall], tries: dict[int, int],
                 stamps: dict[int, int], waiting: dict[int, int],
                 before_submit: Callable[[], None],
                 on_submit: Callable[[int], None]) -> None:
        """The body of ``_dispatch``: log each call as it comes back."""
        for index, call in ask_stream(jobs, concurrency=self.config.concurrency,
                                      before_submit=before_submit, on_submit=on_submit):
            waiting.pop(index, None)
            target = store[index] if isinstance(store, list) else store
            for part in call.members or [call]:
                target.put_call(part, phase=phase, k=k)
            row = self.ledger[phase]
            row["calls"] += 1
            row["questions"] += call.n_answers
            counts = router_call_counts(call)
            for key, count in counts.items():
                row[key] += count
            row["input_tokens"] += int(call.input_tokens or 0)
            row["output_tokens"] += int(call.output_tokens or 0)
            cost = 0.0 if counts["unpriced_calls"] else float(call.cost_usd or 0.0)
            row["cost_usd"] = round(row["cost_usd"] + cost, USD_DIGITS)
            # A repeat reading goes to a store of its own.
            stage = ("recheck" if phase == "gate" and target is not self.store
                     else tree_stage(phase, k))
            self._spend_step = max(self._spend_step, k or 0)
            self.spend.add(step=self._spend_step if k is None else k, stage=stage, role="router",
                           model_id=call.model_id, input_tokens=call.input_tokens,
                           cached_input_tokens=call.cached_input_tokens,
                           output_tokens=call.output_tokens, cost_usd=cost)
            kind = self._guard.note(call, stamps.get(index, 0))
            limited = kind in TRANSIENT
            if (call.source == "live" and not counts["safety_blocks"]
                    and kind not in (*TRANSIENT, "billing")):
                health = self._router_health.setdefault(call.model_id, [0, 0])
                health[0] += 1
                health[1] += 1 if (call.error and call.cost_usd is None) else 0
            self._append_jsonl("calls.jsonl", router_call_record(call, phase=phase, k=k,
                                                                 stage=stage))
            if limited and tries.get(index, 0) < RATE_LIMIT_RETRIES:
                # Asked again at the end of its judge's queue (after any
                # pause) until answered; the answer then replaces the stored
                # unknown, and the retry, not this call, carries the image's
                # path on.
                tries[len(jobs)] = tries.get(index, 0) + 1
                waiting[len(jobs)] = call.n_answers
                jobs.append(jobs[index])
                if isinstance(store, list):
                    store.append(store[index])
                continue
            if limited:
                self._rate_limited_unknown += call.n_answers
                self.state["rate_limited_unknown_answers"] = self._rate_limited_unknown
            results[index] = call
            router, images, questions = jobs[index]
            if tries.get(index, 0) < unread_retries(call.model_id) and isinstance(images, ImageGroup) and (
                    again := images.for_the_unread(call.question_errors)):
                tries[len(jobs)] = tries.get(index, 0) + 1
                jobs.append((router, again, questions))
                if isinstance(store, list):
                    store.append(store[index])
            if on_call is not None:
                on_call(index, call)

    def _ensure_routed(
        self,
        tree: DecisionTree,
        image_ids: Sequence[str],
        *,
        phase: str,
        k: int | None,
        store: AnswerStore | None = None,
        stores: Sequence[AnswerStore] | None = None,
    ) -> None:
        """Ask whatever is still needed to decide ``image_ids`` under ``tree``.

        ``path`` scope asks one tree question per call, lazily along each
        (image, router) path — the next question depends on the last answer.
        ``tree`` scope asks every unanswered question in the tree in one call
        per (image, router). Cached answers are never asked again.

        Each (store, image, router) path moves on as soon as its own answer is
        back, without waiting for the other images, and several ``stores``
        (independent readings) are routed side by side.

        With the shared gate shape, a tree question goes out with the
        questions it was screened and gated with (its node's ``asked_with``)
        that the (image, router) has not answered yet, in the screen call's
        own order (``asked_place`` is the tree question's place there), so it
        is read in the same kind of call at every step: the gate, its re-asks,
        new training images and any later readout.

        A digit question without a valid answer is asked once more, and never
        again after that. The image then stays undecided. A chat judge chose its
        digits in its own passes on the starting question, so the tree doesn't
        ask it for one. The run ends when a router leaves more images undecided
        than ``exp.allowed_unanswered``.
        """
        self._guard_roles(image_ids, phase)
        targets = list(stores) if stores else [store if store is not None else self.store]
        question_nodes = tree.question_nodes()
        root = tree.node(ROOT_ID)
        self._put_root_answers(root, image_ids, targets)
        if not question_nodes:
            return
        grouped = [router for router in self.routers if self._reads_in_groups(router)]
        if grouped:
            self._route_groups(tree, image_ids, grouped, targets, phase=phase, k=k)
        alone = [router for router in self.routers if router not in grouped]
        jobs: list[Job] = []
        job_stores: list[AnswerStore] = []

        def _queue_next(target: AnswerStore, image: ImageRef, router: Router) -> None:
            known = target.answers_for(image.key, router.model_id)
            if root.options and not self._digit_answered(root, image, router.model_id, target):
                if self._root_answers or target.tries(
                        image.key, str(root.question_id), router.model_id) > 1:
                    return
                # Use the direct baseline call verbatim. A digit is a
                # categorical choice and never shares a call with predicates.
                questions = [Question(str(root.question_id), str(root.question), options=root.options)]
            elif self.config.ask_scope == "tree":
                need = [n for n in question_nodes if str(n.question_id) not in known]
                seen: set[str] = set()
                questions = []
                for node in need:
                    if node.question_id not in seen:
                        seen.add(str(node.question_id))
                        questions.append(Question(str(node.question_id), str(node.question)))
            else:
                nxt = self._next_question(tree, image, router.model_id, target)
                if nxt is None:
                    return
                known = target.answers_for(image.key, router.model_id)
                companions, place = self._asked_with(nxt)
                questions = shared_call(Question(str(nxt.question_id), str(nxt.question)),
                                        companions, place, known)
            if not questions:
                return
            jobs.append((router, image, questions))
            job_stores.append(target)

        for target in targets:
            for image_id in image_ids:
                image = self.images[image_id]
                for router in alone:
                    _queue_next(target, image, router)
        by_model = {router.model_id: router for router in alone}

        def _after(index: int, call: RouterCall) -> None:
            # The same path's next question, from the answer just logged.
            _queue_next(job_stores[index], jobs[index][1], by_model[call.model_id])

        if jobs:
            self._dispatch(jobs, phase=phase, k=k, store=job_stores, on_call=_after)
        if root.options:
            for target in targets:
                for router in self.routers:
                    lost = sum(self._digit_is_missing(root, self.images[i], router.model_id, target)
                               for i in image_ids)
                    if lost > exp.allowed_unanswered(len(image_ids)):
                        raise RouterFailing(
                            f"{router.model_id} did not return a valid digit for {lost} of "
                            f"{len(image_ids)} images. No score assigned to this incomplete reading.")

    def _next_question(self, tree: DecisionTree, image: ImageRef, model_id: str, target: AnswerStore
                       ) -> TreeNode | None:
        """The next question on an image's path that needs a call. The first answer settles some."""
        while True:
            node = tree.next_question(target.answers_for(image.key, model_id))
            if node is None or str(node.question_id) not in self._settled:
                return node
            self._from_first_answer(str(node.question_id), image, model_id, target, first=target)

    def _from_first_answer(self, qid: str, image: ImageRef, model_id: str, target: AnswerStore, *,
                           first: AnswerStore) -> None:
        """Put what the recorded answers say into ``target``. ``first`` holds the judge's own ones."""
        if not target.has(image.key, qid, model_id):
            root = str(self.base_tree.node(ROOT_ID).question_id)
            target.put(self._settled.answer(first.get(image.key, root, model_id), qid))

    def _reads_in_groups(self, router: Router) -> bool:
        """Hosted chat judges can. A hosted Decisions API reads one image per call, and so does a local model.

        In the shape "alone" a group is one image. There a model of our own, whether it chats or only decides,
        gets the request of the other judges.
        """
        if self.config.question_shape == "single":
            return False
        if on_our_own_card(router.model_id):
            return self._one_by_one
        return not router.model_id.startswith(DECISIONS_PREFIX)

    def _calls_for(self, router: Router, question: Question, images: Sequence[ImageRef],
                   node_id: str) -> list[Job]:
        """The calls that ask ``router`` the question of one branch about ``images``.

        In the shape "judge", the images stay in the requests of ten that every
        pass of the judges over the whole set uses. So the judge sees the usual
        mix, and the images of one branch are spread over many requests. The
        shapes "branch" and "alone" give the branch requests of its own (:meth:`_requests_at`).
        """
        if not self._reads_in_groups(router):
            return [(router, image, [question]) for image in images]
        asked = {image.image_id for image in images}
        jobs: list[Job] = []
        for group in (self._requests_at(router.model_id, node_id, question.question_id, sorted(asked))
                      if self.config.question_shape in BY_BRANCH
                      else self._requests_with(images[0].image_id)):
            sent = tuple(self.images[i] for i in group)
            if mine := tuple(image for image in sent if image.image_id in asked):
                jobs.append((router, ImageGroup(
                    mine, tuple(image for image in sent if image.image_id not in asked), sent,
                    label_only=self.config.short_answers, pictures_first=self._one_by_one), [question]))
        return jobs

    @property
    def _one_by_one(self) -> bool:
        return self.config.question_shape == "alone"

    def _requests_for(self, ids: Collection[str]) -> list[list[str]]:
        """``ids`` in requests of their own: ten images each, or one in the shape "alone"."""
        return [[i] for i in ids] if self._one_by_one else judge_pass.requests_of(ids)

    def _requests_with(self, image_id: str) -> list[list[str]]:
        """The requests of ten that a judge gets when it reads the whole set of this image."""
        return judge_pass.requests_of(self._set_of(image_id))

    def _set_of(self, image_id: str) -> Sequence[str]:
        return (self.validation_ids if image_id in self._validation_set
                else self.gate_ids if image_id in self._gate_set else self._seen)

    def _requests_at(self, model_id: str, node_id: str, question_id: str, ids: Sequence[str]
                     ) -> list[tuple[str, ...]]:
        """The requests that ask a judge a question about ``ids`` among images of the same branch.

        An image keeps the nine it was first asked with. A further reading is about a few
        images, and the others of their request go along again. An image that comes to the
        branch only then gets nine that were there before. In the shape "alone" it has no company.
        """
        if question_id in self._settled:
            # Nobody was asked. The images shared the request of the first answer.
            asked = set(ids)
            return [group for one in judge_pass.requests_of(self._set_of(ids[0]), self.config.root_per_request)
                    if (group := tuple(i for i in one if i in asked))] if ids else []
        if self._one_by_one:
            return [(i,) for i in ids]
        known = self._company.setdefault((model_id, node_id, question_id), {})
        there = [i for i in known if self._set_of(i) is self._set_of(ids[0])]
        for group in judge_pass.requests_of(i for i in ids if i not in known):
            company = there[:judge_pass.PER_REQUEST - len(group)]
            known.update(dict.fromkeys(group, (*group, *company)))
        return list(dict.fromkeys(known[i] for i in ids))

    def _route_groups(self, tree: DecisionTree, image_ids: Sequence[str], routers: Sequence[Router],
                      targets: Sequence[AnswerStore], *, phase: str, k: int | None) -> None:
        """Ask the open questions on the images' paths, in groups.

        Every image that waits for the same question goes out together, or in the shapes
        "branch" and "alone" every image that waits for it at the same branch. Then the next
        questions on the paths follow, and so on down the tree. An image without a digit has no path.
        """
        root = tree.node(ROOT_ID)
        by_branch = self.config.question_shape in BY_BRANCH
        while True:
            jobs: list[Job] = []
            stores: list[AnswerStore] = []
            for target in targets:
                for router in routers:
                    waiting: dict[tuple[str, str], tuple[TreeNode, list[ImageRef]]] = {}
                    for image_id in image_ids:
                        image = self.images[image_id]
                        if root.options and not self._digit_answered(root, image, router.model_id, target):
                            continue
                        node = self._next_question(tree, image, router.model_id, target)
                        if node is not None:
                            at = str(node.question_id), node.node_id if by_branch else ""
                            waiting.setdefault(at, (node, []))[1].append(image)
                    for (question_id, _), (node, images) in waiting.items():
                        calls = self._calls_for(router, Question(question_id, str(node.question)), images,
                                                node.node_id)
                        jobs += calls
                        stores += [target] * len(calls)
            if not jobs:
                return
            self._dispatch(jobs, phase=phase, k=k, store=stores)

    def _digit_answered(self, root: TreeNode, image: ImageRef, model_id: str,
                        store: AnswerStore) -> bool:
        return valid_digit_answer(store.get(image.key, str(root.question_id), model_id),
                                  require_live=not self.config.dry_run)

    def _digit_is_missing(self, root: TreeNode, image: ImageRef, model_id: str, store: AnswerStore) -> bool:
        """A digit that a judge's own passes give as unknown was ``given_up``. It is wrong and not missing."""
        row = store.get(image.key, str(root.question_id), model_id)
        return ((row is None or row.source != "judge_votes")
                and not self._digit_answered(root, image, model_id, store))

    def _put_root_answers(self, root: Any, image_ids: Sequence[str],
                          targets: Sequence[AnswerStore]) -> None:
        """Copy the judges' recorded first answers into every reading.

        A repeat reading uses the same first answer. Both trees it compares
        share that answer, so only the follow-up questions are asked again.
        With ``sum_readings`` every reading has first answers of its own.
        """
        if not self._root_answers:
            return
        for target in targets:
            recorded = self._first_answers.get(target, self._root_answers)
            for image_id in image_ids:
                key = self.images[image_id].key
                for model_id in self.config.models:
                    if (image_id, model_id) not in recorded:
                        continue
                    answer, probability, reason = recorded[image_id, model_id]
                    if not target.has(key, str(root.question_id), model_id):
                        target.put(Answer(
                            image_id=image_id, image_key=key, question_id=str(root.question_id),
                            model_id=model_id, answer=answer, probability=probability, reason=reason,
                            n_images_in_call=self.config.root_per_request, source="judge_votes",
                            phase="root", cost_usd=0.0, recorded_at=_utcnow_iso()))

    def _asked_with(self, node: Any) -> tuple[list[Question], int]:
        """The questions ``node``'s question was screened and gated with, and
        its own place in that call (shared shape only).

        A node saved before ``asked_place`` was recorded keeps the old shape:
        its question first.
        """
        if self.config.gate_shape != "shared":
            return [], 0
        provenance = node.provenance or {}
        companions = [Question(str(q["question_id"]), str(q["question"]))
                      for q in provenance.get("asked_with") or []
                      if q.get("question_id") and q.get("question")]
        try:
            place = int(provenance.get("asked_place") or 0)
        except (TypeError, ValueError):
            place = 0
        return companions, max(0, min(place, len(companions)))

    def _ask_question(
        self, question: Question, pairs: Sequence[tuple[str, str]], leaf_id: str, *, phase: str,
        k: int | None,
    ) -> None:
        """Ask one question at a leaf for specific (image, router) pairs (cache-aware)."""
        self._guard_roles([image_id for image_id, _ in pairs], phase)
        if question.question_id in self._settled:
            for image_id, model_id in pairs:
                self._from_first_answer(question.question_id, self.images[image_id], model_id, self.store,
                                        first=self.store)
            return
        jobs: list[Job] = []
        for router in self.routers:
            images = [self.images[image_id] for image_id, model_id in pairs
                      if model_id == router.model_id
                      and not self.store.has(self.images[image_id].key, question.question_id, model_id)]
            if images:
                jobs += self._calls_for(router, question, images, leaf_id)
        if jobs:
            self._dispatch(jobs, phase=phase, k=k, store=self.store)

    def _ask_questions(
        self, questions: Sequence[Question], pairs: Sequence[tuple[str, str]], *,
        phase: str, k: int | None,
    ) -> None:
        """Ask several questions for specific (image, router) pairs, one call
        per pair holding every question that pair still lacks (cache-aware)."""
        self._guard_roles([image_id for image_id, _ in pairs], phase)
        by_model = {router.model_id: router for router in self.routers}
        unique: list[Question] = []
        seen: set[str] = set()
        for question in questions:
            if question.question_id not in seen:
                seen.add(question.question_id)
                unique.append(question)
        jobs: list[Job] = []
        for image_id, model_id in pairs:
            image = self.images[image_id]
            need = [q for q in unique
                    if not self.store.has(image.key, q.question_id, model_id)]
            if need:
                jobs.append((by_model[model_id], image, need))
        if jobs:
            self._dispatch(jobs, phase=phase, k=k, store=self.store)

    # ------------------------------------------------------------------
    # Scoring helpers

    def _decide(
        self, tree: DecisionTree, image_ids: Sequence[str], store: AnswerStore | None = None,
    ) -> tuple[list[growth.Sample], dict[tuple[str, str], Decision]]:
        store = store if store is not None else self.store
        samples = growth.make_samples(image_ids, self.config.models, self.truth)
        answers = answers_by_pair(store, [self.images[i] for i in image_ids], self.config.models)
        root = tree.node(ROOT_ID)
        read = [s for s in samples if not root.options or self._digit_answered(
            root, self.images[s.image_id], s.model_id, store)]
        decided = growth.route(tree, read, answers)
        return samples, {s.pair: decided.get(s.pair) or tree.undecided() for s in samples}

    def _metrics(self, decisions: Mapping[tuple[str, str], Decision],
                 image_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        truth = {i: self.truth[i] for i in image_ids}
        return exp.panel_metrics(growth.votes_from_decisions(decisions), truth, task=self.task)

    def _validation_panel(self, decisions: Mapping[tuple[str, str], Decision]) -> dict[str, Any]:
        """First-pass gate metrics on every image. A panel tie is a missed digit."""
        truth = {i: self.truth[i] for i in self.gate_ids}
        labels = exp.system_decisions(growth.votes_from_decisions(decisions), truth, task=self.task)
        metrics = exp.compute_multiclass_metrics(
            [labels.get(i, exp.UNDECIDED) for i in truth], list(truth.values()),
            classes=self.task.classes, abstain=self.task.abstain,
        )
        rates = exp.gate_rates(metrics, self.task)
        return {"n": len(truth), "correct": sum(labels.get(i) == t for i, t in truth.items()),
                "undecided": len(truth) - len(labels), "recall": rates["recall"], "fpr": rates["fpr"]}

    @staticmethod
    def _path_stats(decisions: Mapping[tuple[str, str], Decision]) -> dict[str, Any]:
        if not decisions:
            return {"mean_path_length": None, "defaulted_share": None}
        n_steps = sum(d.depth for d in decisions.values())
        n_defaulted = sum(d.n_defaulted for d in decisions.values())
        return {
            "mean_path_length": round(n_steps / len(decisions), 4),
            "defaulted_share": round(n_defaulted / n_steps, 4) if n_steps else 0.0,
        }

    def _record_traces(
        self, tree: DecisionTree, image_ids: Sequence[str], store: AnswerStore, *, role: str,
        k: int | None = None,
    ) -> dict[str, Any]:
        """Write the per-item decision paths of ``tree`` on ``image_ids`` from
        answers already logged (no call is made) and return their aggregate.

        One JSON line per (item, router) in ``traces/<role>-<version>.jsonl``:
        every step with its question, answer, P(yes) and branch confidence,
        plus the leaf, label, truth, soft label and cost. ``k`` is the step
        whose validation check asked about ``tree``. It then names the file,
        because a refused tree leaves its version to the next one.
        """
        rows = trace.build_traces(
            tree, store, self.images, image_ids, self.config.models,
            {i: self.truth[i] for i in image_ids},
            ask_scope=self.config.ask_scope, role=role,
        )
        name = f"{role}-{tree.version if k is None else f'k{k}'}.jsonl"
        trace.write_traces(self.out_dir / "traces" / name, rows)
        summary = trace.aggregate(rows, self.task.classes)
        entry = {"role": role, "version": tree.version, "file": f"traces/{name}",
                 "n": len(rows), "aggregate": summary, **({} if k is None else {"k": k})}
        index = self.state.setdefault("traces", [])
        index[:] = [e for e in index if e["file"] != entry["file"]]
        index.append(entry)
        return summary

    # ------------------------------------------------------------------
    # The drafter

    def _examples(self, members: Sequence[growth.Sample], *, k: int, leaf_id: str
                  ) -> list[dict[str, Any]]:
        """Use the ordered packet only for the first root. Else sample by seed."""
        if self._root_examples and k == 1 and leaf_id == ROOT_ID:
            if {s.image_id for s in members} != set(self.fit_pool):
                raise ValueError("The controlled root must contain the entire training set")
            return [{"image_id": i, "truth": self.truth[i]} for i in self._root_examples]
        by_class: dict[str, set[str]] = {}
        for sample in members:
            by_class.setdefault(sample.truth, set()).add(sample.image_id)
        ranked = sorted(by_class, key=lambda c: (-len(by_class[c]), c))
        out: list[dict[str, Any]] = []
        for label in ranked[: self.config.max_example_classes]:
            pool = sorted(by_class[label])
            rng = random.Random(f"{self.config.seed}:examples:{k}:{leaf_id}:{label}")
            picked = pool if len(pool) <= self.config.examples_per_class else sorted(
                rng.sample(pool, self.config.examples_per_class)
            )
            out.extend({"image_id": image_id, "truth": label} for image_id in picked)
        return out

    def _contrast_examples(
        self, members: Sequence[growth.Sample], *, k: int, leaf_id: str, leaf_label: str,
        prefer_wrong: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Contrastive pairs at the leaf (fit only): ``(examples, pairs)``.

        Each pair is an image the leaf labels wrongly (its truth is not the
        leaf's label) next to an image of another class that the leaf labels
        rightly. The choice is seeded; no image is used twice. There are at most
        ``contrast_pairs`` pairs, or as many images as in the random mode
        (``examples_per_class`` for each class at the leaf, at least two
        classes). Both lists are empty when the leaf has no rightly labelled or
        no wrongly labelled image.
        """
        truth_of = {s.image_id: s.truth for s in members}
        wrong = sorted(i for i, t in truth_of.items() if t != leaf_label)
        right = sorted(i for i, t in truth_of.items() if t == leaf_label)
        n_classes = min(len(set(truth_of.values())), self.config.max_example_classes)
        most = self.config.contrast_pairs or self.config.examples_per_class * max(2, n_classes) // 2
        n_pairs = min(len(wrong), len(right), most)
        if self.config.screen_alpha < 1:
            n_pairs = min(n_pairs, exp.mistakes_to_show(len(wrong)))
        if n_pairs < 1:
            return [], []
        rng = random.Random(f"{self.config.seed}:contrast:{k}:{leaf_id}")
        if prefer_wrong:
            # Wrongly labelled images that no usable bank question reads
            # correctly come first; the rest fill the remaining pairs.
            first = [i for i in wrong if i in prefer_wrong]
            rest = [i for i in wrong if i not in prefer_wrong]
            take = rng.sample(first, min(n_pairs, len(first)))
            take += rng.sample(rest, n_pairs - len(take))
            picked_wrong = sorted(take)
        else:
            picked_wrong = sorted(rng.sample(wrong, n_pairs))
        picked_right = rng.sample(right, n_pairs)
        examples: list[dict[str, Any]] = []
        pairs: list[dict[str, Any]] = []
        for n, (a, b) in enumerate(zip(picked_wrong, picked_right), start=1):
            examples.append({"image_id": a, "truth": truth_of[a], "pair": n})
            examples.append({"image_id": b, "truth": truth_of[b], "pair": n})
            pairs.append({"pair": n, "a": a, "b": b})
        return examples, pairs

    def _repeated_mistakes(self, members: Sequence[growth.Sample], leaf_label: str, *, k: int
                           ) -> tuple[list[growth.Sample], dict[str, int]]:
        """The leaf's samples without the mistakes that do not repeat, for the drafter.

        An image that the tree decides wrongly now and rightly in another
        reading is chance, and no question can explain it.
        """
        wrong = sorted({s.image_id for s in members if s.truth != leaf_label})
        lasting = set(wrong)
        self._ensure_routed(self.working, wrong, phase="fit", k=k, stores=self._further)
        for store in self._further:
            decided = exp.system_decisions(
                growth.votes_from_decisions(self._decide(self.working, wrong, store)[1]),
                self.truth, task=self.task)
            lasting = {i for i in lasting if decided.get(i) not in (None, self.truth[i])}
        return ([s for s in members if s.truth == leaf_label or s.image_id in lasting],
                {"readings": 1 + len(self._further), "wrong_once": len(wrong),
                 "wrong_every_time": len(lasting),
                 "in_requests": sum(1 for group in self._requests_for(
                     {s.image_id for s in members} if self.config.question_shape in BY_BRANCH else self._seen)
                                    if lasting.intersection(group))})

    def _mistakes_at(self, by_leaf: Mapping[str, Sequence[growth.Sample]], *, k: int
                     ) -> dict[str, dict[str, int]]:
        """The mistakes at each leaf that repeat in every reading (:meth:`_repeated_mistakes`)."""
        labels = {leaf.node_id: str(leaf.label) for leaf in self.working.leaves()}
        # All leaves at once first: their images are asked side by side.
        self._ensure_routed(
            self.working, sorted({s.image_id for leaf_id, members in by_leaf.items()
                                  for s in members if s.truth != labels[leaf_id]}),
            phase="fit", k=k, stores=self._further)
        return {leaf_id: self._repeated_mistakes(members, labels[leaf_id], k=k)[1]
                for leaf_id, members in by_leaf.items()}

    def _draws(self, before: DecisionTree, after: DecisionTree, ids: Sequence[str],
               asked_first: str | None = None) -> list[list[str]]:
        """``ids`` by the request that asked them the question ``after`` adds to ``before``.

        Images of one request share the judge's mood, so the chance test counts
        a request once. Each question goes to the images that wait for it, in the
        requests of the whole set or of their branch. A draft went to the leaf
        ``asked_first`` before the others. If an image met several new questions,
        the last decides.
        """
        _, decisions = self._decide(after, ids)
        by_branch = self.config.question_shape in BY_BRANCH
        last: dict[str, tuple[Any, ...]] = {}
        for (image_id, model_id), decision in sorted(decisions.items()):
            for step in decision.path:
                old = before.nodes.get(step.node_id)
                if old is None or old.is_leaf:
                    last[image_id] = ((model_id, step.node_id, step.question_id) if by_branch
                                      else (step.question_id, step.node_id == asked_first))
        requests = self._requests_with(ids[0]) if ids and not by_branch else []
        return [draw for asked in sorted(set(last.values()))
                for group in requests or self._requests_at(*asked, [i for i in ids if last.get(i) == asked])
                if (draw := [i for i in group if last.get(i) == asked])]

    def _sum_readings(self, before: DecisionTree, after: DecisionTree,
                      votes: tuple[list[dict[str, Any]], list[dict[str, Any]]],
                      comparison: dict[str, Any], truth: dict[str, str], *, phase: str, k: int,
                      asked_first: str | None = None, **gate: Any) -> dict[str, Any]:
        """The comparison of two trees over all readings (:func:`exp.summed_comparison`).

        Both trees answer again for the images that changed, once per further
        reading. The graph loop counts in the same way (``--sum-readings``).
        """
        changed = exp.flipped_ids(comparison)
        for tree in (before, after):
            self._ensure_routed(tree, changed, phase=phase, k=k, stores=self._further)
        again = [[growth.votes_from_decisions(self._decide(tree, changed, store)[1])
                  for store in self._further] for tree in (before, after)]
        return exp.summed_comparison(
            [votes[0], *again[0]], [votes[1], *again[1]], changed, truth, task=self.task,
            requests=self._draws(before, after, sorted(truth), asked_first),
            basis=self.config.gate_basis, **gate)

    def _write_cue_bank(self) -> None:
        """Every question this run asked on training images, scored on all of
        its training answers and ranked (``cue_bank.json``): the next run's
        ``--question-bank``, and the knowledge-graph side's cue list. No call
        is made."""
        pos = self.task.positive_class
        if pos is None:
            return
        from pipeline.tree.model import question_id as _qid

        texts: dict[str, str] = {}
        for q in (*self.config.question_bank, *(r["question"] for r in self._tried_rows),
                  *self.tree.questions().values()):
            if q:
                text = normalize_question(q)
                texts.setdefault(_qid(text), text)
        fit = set(self.fit_pool)
        answers = cue_bank.answers_by_cue(
            (row.to_dict() for row in self.store.rows() if row.image_id in fit),
            phases=("fit", "candidates"))
        rows = cue_bank.rank_cues(
            {qid: text for qid, text in texts.items() if qid in answers}, answers,
            self.truth, positive_class=pos, meta=self.image_meta or None,
            min_yes=self.config.screen_min_yes or drafter_quality.DEFAULT_SCREEN_MIN_YES,
            min_agreement=(self.config.screen_min_agreement
                           or drafter_quality.DEFAULT_SCREEN_MIN_AGREEMENT))
        if not rows:
            return
        cue_bank.write_bank(self.out_dir / "cue_bank.json", rows,
                            source={"experiment_id": self.experiment_id,
                                    "images": "training (fit) images seen during growth"})
        self.state["cue_bank"] = {"file": "cue_bank.json", **cue_bank.summary(rows)}

    def _leaf_answers(self, question_id: str, members: Sequence[growth.Sample],
                      ) -> dict[str, dict[str, str]]:
        """``{image_id: {model_id: yes|no}}`` for one question at a leaf, from
        the answers already logged."""
        out: dict[str, dict[str, str]] = {}
        for sample in members:
            row = self.store.get(self.images[sample.image_id].key, question_id,
                                 sample.model_id)
            if row is not None and row.answer in ("yes", "no"):
                out.setdefault(sample.image_id, {})[sample.model_id] = row.answer
        return out

    def _bank_at_leaf(
        self, tree: DecisionTree, leaf_id: str, members: Sequence[growth.Sample], *,
        k: int, skip: set[str],
    ) -> tuple[list[tuple[str, str]], list[dict[str, Any]], set[str]]:
        """Ask and score the question bank at one leaf.

        Returns the bank questions to test here (not on the leaf's path, not
        carried), one row per question for the drafter (gain at the leaf,
        separation, stratified separation, agreement, yes count, why it is
        refused), and the wrongly labelled images at the leaf that no usable
        bank question reads correctly.
        """
        from pipeline.tree.model import question_id as _qid

        cfg = self.config
        on_path = {normalize_question(node.question or "") for node, _ in tree.path_to(leaf_id)}
        texts = [normalize_question(q) for q in cfg.question_bank]
        texts = [q for q in dict.fromkeys(texts) if q not in on_path and q not in skip]
        if not texts:
            return [], [], set()
        pairs = [s.pair for s in members]
        self._phase(f"cycle {k}/{cfg.k_max}: question bank, {len(texts)} question(s) on "
                    f"{len(members)} fit samples at leaf {leaf_id}")
        self._ask_questions([Question(_qid(q), q) for q in texts], pairs,
                            phase="candidates", k=k)
        image_ids = sorted({s.image_id for s in members})
        ids = {_qid(q): q for q in texts}
        answers = {qid: self._leaf_answers(qid, members) for qid in ids}
        pos = self.task.positive_class
        ranked = cue_bank.rank_cues(
            ids, answers, self.truth, positive_class=pos or "",
            meta=self.image_meta if cfg.shortcut_check == "on" else None,
            image_ids=image_ids, min_yes=cfg.screen_min_yes,
            min_agreement=cfg.screen_min_agreement)
        rows: list[dict[str, Any]] = []
        good: dict[str, float] = {}
        for r in ranked:
            gain = self._score(r["question"], "", leaf_id, members, n_candidates=1,
                               alpha=0.0, k=k).gain
            rows.append({key: r.get(key) for key in (
                "question", "separation", "stratified_separation", "router_agreement",
                "n_yes", "refused")} | {"gain_at_leaf": gain})
            sep = r.get("separation")
            if (not r.get("refused") and sep is not None
                    and abs(float(sep)) >= drafter_quality.HIT_MIN_SEPARATION):
                good[r["question_id"]] = 1.0 if float(sep) > 0 else -1.0
        uncovered: set[str] = set()
        if pos is not None:
            missed = cue_bank.uncovered_images(
                answers, {i: self.truth[i] for i in image_ids}, good,
                positive_class=pos)
            leaf_label = str(tree.node(leaf_id).label)
            uncovered = {i for i in (*missed["missed_positive"], *missed["missed_negative"])
                         if self.truth[i] != leaf_label}
        return [(q, "question bank") for q in texts], rows, uncovered

    def _gate_context(self, tree: DecisionTree) -> dict[str, Any]:
        """What the drafter is told about the gate: the rule in words and the
        current tree's recall and FPR on the gate items, from answers already
        logged (no call is made, and no gate image id is included)."""
        cfg = self.config
        _, decisions = self._decide(tree, self.gate_ids)
        votes = growth.votes_from_decisions(decisions)
        now = exp.gate_comparison(
            votes, votes, {i: self.truth[i] for i in self.gate_ids}, task=self.task,
            basis=cfg.gate_basis if cfg.gate_objective == "recall_fpr" else "common",
        )
        rule_text = exp.gate_rule_text(
            cfg.gate_objective, rel_tol=cfg.gate_rel_tol, abs_tol=cfg.gate_abs_tol,
            epsilon=cfg.epsilon, min_items=cfg.gate_min_items, basis=cfg.gate_basis,
            recall_tol=cfg.gate_recall_tol, fpr_tol=cfg.gate_fpr_tol,
            flip_alpha=cfg.gate_flip_alpha, area=cfg.area,
            readings=1 + len(self._further), drafter=True,
        )
        if cfg.binary_stump_bootstrap and tree.n_leaves == 1:
            rule_text = ("The first split must predict both labels, answer every validation item "
                         "and fix more errors than it introduces against the constant prediction "
                         f"with paired sign-test p <= {cfg.gate_flip_alpha:g}. Recall and FPR "
                         "tolerances begin with the first accepted split.")
        elif cfg.binary_stump_bootstrap:
            rule_text = ("The first accepted split is the starting policy for all rate checks. "
                         "Any incomplete validation coverage fails the gate. " + rule_text)
        return drafter_quality.gate_context(
            rule_text=rule_text,
            recall=now.get("recall_before"), fpr=now.get("fpr_before"),
            recall_tol=cfg.gate_recall_tol, fpr_tol=cfg.gate_fpr_tol, n_gate=len(self.gate_ids),
        )

    def _example_images(self, examples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if self.config.drafter_context != "text_and_images":
            return []
        if self.image_loader is None:
            if self.config.dry_run:
                return []
            raise ValueError("Missing training image loader for visual drafting")
        out: list[dict[str, Any]] = []
        for example in examples:
            image_id = str(example["image_id"])
            if image_id not in self.fit_pool:
                raise ValueError("Tree drafter examples must come from training")
            try:
                loaded = self.image_loader(image_id)
            except Exception:
                if self.config.dry_run:
                    continue
                raise ValueError("Could not prepare a training image for the tree drafter") from None
            if not loaded or not loaded.get("b64"):
                if self.config.dry_run:
                    continue
                raise ValueError("Missing training image for visual tree drafting")
            out.append({**example, "b64": loaded["b64"],
                        "mime_type": loaded.get("mime_type") or "image/jpeg"})
        return out

    def _draft(self, messages: list[dict[str, Any]], parse: Callable[[str], Any], *,
               k: int, tag: str) -> tuple[Any, dict[str, Any]]:
        """One drafter exchange (re-asked on malformed JSON), cost-accounted."""
        from pipeline.policy_diff import DRAFT_RETRIES, call_and_parse_with_reask
        from pipeline.providers.pricing import compute_call_cost

        self._check_budget()
        used = own_usage(self.drafter_usage)
        error: str | None = None
        raw, parsed, convo = "", None, messages
        try:
            raw, parsed, convo = call_and_parse_with_reask(
                self.drafter_chat, messages, parse=parse, parse_attempts=3,
                model_id=self.config.drafter_model, reasoning_effort="high",
                timeout_s=300.0, retries=DRAFT_RETRIES, backoff_s=2.0,
                **({"reasoning_effort_override": self.config.drafter_effort}
                   if self.config.drafter_effort else {}),
            )
        except Exception as exc:  # noqa: BLE001 - a bad draft skips the split
            error = f"drafter_error: {type(exc).__name__}: {exc}"[:400]
        rows = used()
        cost = 0.0
        for row in rows:
            cost += compute_call_cost(
                row.get("model_id") or self.config.drafter_model,
                row.get("input_tokens"), row.get("output_tokens"), image_count=0,
                cached_input_tokens=row.get("cached_input_tokens"),
                cache_creation_input_tokens=row.get("cache_creation_input_tokens"),
            ) or 0.0
        # Offline chat fakes report no usage; count the exchange as one call.
        n_calls = len(rows) if rows else 1
        tokens = {key: sum(int(r.get(key) or 0) for r in rows)
                  for key in ("input_tokens", "cached_input_tokens", "output_tokens")}
        effort = self.config.drafter_effort
        with self._books:
            ledger = self.ledger["drafter"]
            ledger["calls"] += n_calls
            ledger["errors"] += 1 if error else 0
            ledger["input_tokens"] += tokens["input_tokens"]
            ledger["output_tokens"] += tokens["output_tokens"]
            ledger["cost_usd"] = round(ledger["cost_usd"] + cost, USD_DIGITS)
            self._spend_step = max(self._spend_step, k)
            self.spend.add(step=k, stage=tree_stage("drafter", k), role="drafter",
                           model_id=with_effort(self.config.drafter_model, effort), calls=n_calls,
                           cost_usd=cost, **tokens)
            self._append_jsonl("calls.jsonl", {
                "role": "drafter", "phase": "drafter", "stage": tree_stage("drafter", k),
                "k": k, "tag": tag, "model_id": self.config.drafter_model,
                "reasoning_effort": effort, "n_calls": n_calls, **tokens,
                "cost_usd": round(cost, USD_DIGITS), "error": error, "recorded_at": _utcnow_iso(),
            })
        agents = self.out_dir / "agents"
        agents.mkdir(parents=True, exist_ok=True)
        from pipeline.providers.base import strip_image_bytes

        (agents / f"k{k}-{tag}.json").write_text(
            json.dumps({"k": k, "tag": tag, "messages": strip_image_bytes(convo),
                        "raw_response": raw, "error": error}, indent=1) + "\n",
            encoding="utf-8",
        )
        return parsed, {"model": self.config.drafter_model, "n_calls": n_calls,
                        "reasoning_effort": sorted({str(r["reasoning_effort"]) for r in rows
                                                    if r.get("reasoning_effort")}) or None,
                        "reasoning_tokens": sum(int(r.get("reasoning_tokens") or 0) for r in rows),
                        "cost_usd": round(cost, USD_DIGITS), "error": error}

    # ------------------------------------------------------------------
    # One split attempt at one leaf

    def _attempt_split(
        self, leaf_id: str, members: Sequence[growth.Sample], *, k: int, j: int,
        tried: list[str], carried: list[tuple[str, str, frozenset]] | None = None,
        seen: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Draft, test and gate one split at ``leaf_id``.

        ``carried`` holds (question, rationale, samples seen then) for
        questions rejected at this leaf before, the near misses: they are
        asked again on today's members next to the drafter's new questions,
        and their chance test runs only on the samples added since (they were
        picked as the best near miss on the old ones). On return the list
        holds this attempt's near misses (or nothing, if the leaf was split).
        ``seen`` is every training image so far, for ``training_screen``.
        """
        carried = carried if carried is not None else []
        cfg = self.config
        screened = cfg.training_screen == "on"
        tree = self.working
        leaf = tree.node(leaf_id)
        counts = Counter(s.truth for s in members)
        record: dict[str, Any] = {
            "leaf_id": leaf_id,
            "leaf_label": leaf.label,
            "depth": depth_of(leaf_id),
            "class_counts": dict(sorted(counts.items())),
            "n_samples": len(members),
            "drafter": [],
            "rejected_questions": [],
            "candidates": [],
            "status": "open",
        }
        # What the drafter gets to see of the leaf.
        evidence = members
        if cfg.sum_readings:
            evidence, record["repeated_mistakes"] = self._repeated_mistakes(
                members, str(leaf.label), k=k)
            if not record["repeated_mistakes"]["wrong_every_time"]:
                record["status"] = "no_valid_split"
                record["reason"] = "no mistake at this leaf repeats in every reading"
                return record
        # The question bank first: its answers are mostly cached, and the
        # drafter is then asked for what the bank misses.
        bank_tests: list[tuple[str, str]] = []
        bank_rows: list[dict[str, Any]] = []
        prefer_wrong: set[str] = set()
        if cfg.question_bank:
            bank_tests, bank_rows, prefer_wrong = self._bank_at_leaf(
                tree, leaf_id, members, k=k,
                skip={c[0] for c in carried})
            record["question_bank"] = bank_rows
            record["bank_uncovered_wrong"] = len(prefer_wrong)
        contrast_pairs: list[dict[str, Any]] = []
        examples: list[dict[str, Any]] = []
        if cfg.examples_mode == "contrast":
            examples, contrast_pairs = self._contrast_examples(
                evidence, k=k, leaf_id=leaf_id, leaf_label=str(leaf.label),
                prefer_wrong=prefer_wrong or None)
            record["contrast_pairs"] = contrast_pairs
        if not contrast_pairs:
            # Random mode, or a leaf with nothing to pair.
            examples = self._examples(evidence, k=k, leaf_id=leaf_id)
        if self._judge_evidence:
            examples = [{**e, "judges": self._judge_evidence.get(e["image_id"], [])}
                        for e in examples]
        feedback = cfg.drafter_feedback == "on"
        gate_context = self._gate_context(self.tree) if feedback else None
        if gate_context is not None:
            # A split is scored over image-router pairs, even when both
            # readers see the same image. Describe support in those units.
            gate_context["training_split"] = {
                "unique_images": len({s.image_id for s in members}),
                "router_answers": len(members),
                "min_answers_per_branch": cfg.min_leaf * len(cfg.models),
                "min_yes_answers": max(cfg.screen_min_yes, cfg.min_leaf * len(cfg.models)),
                "min_router_agreement": cfg.screen_min_agreement,
                "criterion": cfg.criterion,
                "min_gain": cfg.min_gain,
                "chance_alpha_before_correction": cfg.chance_alpha,
                "guidance": (
                    "Before proposing each question, check that the cue recurs across "
                    "different training examples and has a clear counterexample. A cue "
                    "visible on only one image is unlikely to fill both branches. "
                    "Prefer an observable mechanism that should hold across subjects "
                    "and framing. "
                    + ("Best is a question whose two branches predict different labels. A question "
                       "that puts most of the mistakes on one side also helps, even if both "
                       "branches still predict the same label. The next question is then asked "
                       "below it. " if cfg.waiting_questions else
                       "The two branches must predict different labels. ")
                    + "If fewer questions are defensible, return fewer. Count each "
                    "reader's answer separately for branch size."
                ),
            }
            if screened:
                gate_context["training_check"] = (
                    "Before validation, the tree with your question is scored on every "
                    "training image seen so far. It must fix more images than it breaks"
                    + (" and keep recall and FPR within the same tolerances. "
                       if cfg.screen_alpha >= 1 else
                       ", by more than chance explains, on the images you were not shown. Recall "
                       "and FPR are limited at validation only. ")
                    + ("If your question also corrects answers in other branches, it is asked "
                       "there too, and all its changes count together. " if cfg.every_branch else "")
                    + (f"Each image whose answer changed is asked {1 + len(self._further)} times "
                       "with and without the question, and the right answers are added up. "
                       if self._further else "")
                    + "previous_attempts gives "
                    "the result for each question of this step (good_ids and bad_ids name the "
                    "shown examples it fixed and broke). After a failed check, keep what the "
                    "question fixed and narrow what it broke."
                    + (" broken_examples shows more training images it broke. Say what sets "
                       "them apart from the ones it fixed." if cfg.redraft_images else "")
                )
        per_image = cfg.candidate_batching == "per_image"
        record["example_ids"] = [e["image_id"] for e in examples]
        images = self._example_images(examples)
        pairs = [s.pair for s in members]

        tested: list[tuple[str, str]] = []  # (question text, rationale)
        # per_image batching: the call each question was screened in, in its
        # own order, so a kept question is later asked the same way.
        screen_call: dict[str, list[Question]] = {}
        previous: list[dict[str, Any]] = []
        # What the next draft of this step gets to see: questions refused for
        # their wording, and training images a question broke.
        turned_down: list[dict[str, Any]] = []
        broken: list[dict[str, Any]] = []
        shown = [str(i) for i in record["example_ids"]]
        # What the drafter had been shown when it wrote each question.
        seen_by_writer: dict[str, frozenset[str]] = {}
        from pipeline.tree.model import question_id as _qid

        record["carried_questions"] = [c[0] for c in carried]
        seen_before = {c[0]: c[2] for c in carried}
        for question, rationale in bank_tests:
            # A bank question tested here before is retested on new samples
            # only, like a carried one.
            earlier = self._bank_seen.get((leaf_id, question))
            if earlier is not None:
                seen_before[question] = earlier
            tested.append((question, rationale))
        # per_image batching: the carried questions wait for the round's new
        # ones, so one call per (image, router) holds them all.
        pending: list[Question] = []
        for question, rationale, _seen in carried:
            if per_image:
                pending.append(Question(_qid(question), question))
            else:
                self._ask_question(Question(_qid(question), question), pairs, leaf_id,
                                   phase="candidates", k=k)
            tested.append((question, rationale))
        for round_no in range(1 + cfg.refine_rounds):
            messages = build_question_messages(
                tree=tree, leaf_id=leaf_id, class_counts=counts, examples=examples,
                max_candidates=cfg.candidates, k=k,
                previous_attempts=[*previous, *turned_down] or None,
                images=images or None, provider=self.drafter_provider,
                tried_here=[*tried, *(q for q, _ in tested)],
                gate_context=gate_context,
                tried_questions=(drafter_quality.tried_table(self._tried_rows) or None
                                 if feedback else None),
                contrast_pairs=contrast_pairs or None,
                question_bank=bank_rows or None,
                broken_examples=broken or None,
            )
            refused: list[dict[str, str]] = []
            if cfg.binary_stump_bootstrap and gate_context:
                messages[0]["content"] += (
                    "\n\nFor this run the first accepted split establishes the reference rates. "
                    "The gate_context rule takes precedence over general gate guidance above."
                )

            def _parse(raw: str) -> Any:
                candidates, rejected = parse_candidates(
                    raw, tree=tree, leaf_id=leaf_id, max_candidates=cfg.candidates,
                    allow_label_questions=cfg.allow_label_questions,
                    already_tried=[*tried, *(q for q, _ in tested)],
                    forbidden_terms=shown, plain_wording=screened,
                    # With the shortcut check on, it decides about size and
                    # shape questions from the answers, not from the wording.
                    # Digits all share one image size: no file cue exists there,
                    # and "wider than tall" is a stroke question.
                    reject_format_cues=((feedback or bool(cfg.question_bank))
                                        and cfg.shortcut_check != "on"
                                        and cfg.area not in DIGIT_IMAGE_AREAS),
                )
                if screened and rejected and not candidates:
                    # As for the graph: say what was wrong and ask again. This
                    # does not use one of the step's drafts.
                    refused.extend(rejected)
                    raise ValueError("; ".join(r["reason"] for r in rejected)
                                     + ". Ask a different question")
                return candidates, rejected

            parsed, meta = self._draft(messages, _parse, k=k, tag=f"drafter-s{j}-r{round_no}")
            record["drafter"].append(meta)
            record["rejected_questions"].extend(refused)
            if parsed is None and refused:
                # Its last reply was refused too. That draft is used up.
                turned_down += [{"question": r["question"], "failed": r["reason"]} for r in refused]
                continue
            if parsed is None:
                break
            candidates, rejected = parsed
            record["rejected_questions"].extend(rejected)
            if not candidates:
                break
            seen_by_writer.update((c.question, frozenset(shown)) for c in candidates)
            n_carried = len(carried) if round_no == 0 else 0
            carried_note = f" plus {n_carried} carried" if n_carried else ""
            self._phase(
                f"cycle {k}/{cfg.k_max}: testing {len(candidates)} new candidate question(s)"
                f"{carried_note} on {len(members)} training (fit) samples at leaf {leaf_id}"
            )
            if per_image:
                call = [*pending, *(Question(c.question_id, c.question) for c in candidates)]
                for q in call:
                    screen_call[q.text] = call
                self._ask_questions(call, pairs, phase="candidates", k=k)
                pending = []
                tested.extend((cand.question, cand.rationale) for cand in candidates)
            else:
                for cand in candidates:
                    self._ask_question(Question(cand.question_id, cand.question), pairs, leaf_id,
                                       phase="candidates", k=k)
                    tested.append((cand.question, cand.rationale))
            if screened:
                scored, _ = self._evaluate(tested, leaf_id, members, seen, seen_before=seen_before,
                                           seen_by_writer=seen_by_writer, k=k)
                if any(ev.valid for ev in scored):
                    break  # As for the graph: the first draft that passes goes to the gate.
            else:
                # Feedback for a refinement round: measured, guard-free scores.
                scored = [self._score(q, r, leaf_id, members, n_candidates=1, alpha=0.0, k=k)
                          for q, r in tested]
            previous = [
                {
                    "question": ev.question, "gain": ev.gain,
                    "yes_class_counts": ev.counts_yes, "no_class_counts": ev.counts_no,
                    "router_agreement": ev.router_agreement,
                    **({"also_asked_at": [other.leaf_id for other in ev.also]} if ev.also else {}),
                    **({"failed": ev.reject_reason,
                        "training_check": _only(ev.extra["training_check"], shown)}
                       if screened else {}),
                }
                for ev in scored
            ]
            if cfg.redraft_images and round_no < cfg.refine_rounds:
                new = self._broken_by(scored[-1], shown=shown, k=k, attempt=round_no + 1)
                record.setdefault("counterexample_ids", []).append([e["image_id"] for e in new])
                shown += [e["image_id"] for e in new]
                broken += new
                images += self._example_images(new)
        if pending:
            # The drafter gave nothing new: the carried questions still get
            # their reading on today's members.
            for q in pending:
                screen_call[q.text] = pending
            self._ask_questions(pending, pairs, phase="candidates", k=k)
        tried.extend(q for q, _ in tested)

        evals, qualities = self._evaluate(tested, leaf_id, members, seen, seen_before=seen_before,
                                          seen_by_writer=seen_by_writer, k=k)
        for question, _ in bank_tests:
            self._bank_seen[(leaf_id, question)] = frozenset(pairs)
        return self._settle(record, evals, qualities, k=k, j=j, pairs=pairs, carried=carried,
                            bank_texts={q for q, _ in bank_tests}, screen_call=screen_call)

    def _settle(
        self, record: dict[str, Any], evals: Sequence[growth.SplitEval],
        qualities: Sequence[dict[str, Any]], *, k: int, j: int, pairs: Sequence[tuple[str, str]],
        carried: list[tuple[str, str, frozenset]], bank_texts: Collection[str] = (),
        screen_call: Mapping[str, list[Question]] | None = None,
    ) -> dict[str, Any]:
        """Choose among the tested questions, and take the best one to the gate."""
        cfg, tree, leaf_id = self.config, self.working, record["leaf_id"]
        record["candidates"] = [ev.to_dict() for ev in evals]
        carried_texts = set(record["carried_questions"])
        for row, quality in zip(record["candidates"], qualities):
            row["carried"] = row["question"] in carried_texts
            if bank_texts:
                row["from_bank"] = row["question"] in bank_texts
            row["quality"] = quality
        best = growth.choose_best(evals)
        self._qualities.extend(qualities)
        chosen_row: dict[str, Any] | None = None
        for ev, quality in zip(evals, qualities):
            if ev is best:
                outcome = "chosen, validation gate pending"
            elif not ev.valid:
                outcome = f"rejected: {ev.reject_reason}"
            else:
                outcome = "not chosen"
            row = {"question": ev.question, "cycle_k": k, "where": leaf_id,
                   "separation": quality["separation"], "n_yes": quality["n_yes"],
                   "router_agreement": quality["router_agreement"], "outcome": outcome}
            if quality.get("separation_class") is not None:
                row["separation_class"] = quality["separation_class"]
            self._tried_rows.append(row)
            if ev is best:
                chosen_row = row
        self.state["drafter_quality"] = drafter_quality.hit_rate(self._qualities)
        # Near misses for the next try at this leaf: rejected, but they
        # separated the classes at least a little.
        near = sorted(
            (ev for ev in evals if not ev.valid and ev.gain > 0 and ev.n_yes and ev.n_no),
            key=lambda ev: (-ev.gain, ev.p_value if ev.p_value is not None else 1.0,
                            ev.question_id),
        )[: cfg.carry_over]
        carried[:] = [(ev.question, ev.rationale, frozenset(pairs)) for ev in near]
        record["carry_next"] = [ev.question for ev in near]
        if best is None:
            record["status"] = "no_valid_split"
            record["reason"] = (
                "the drafter returned no usable question" if not evals
                else "no candidate passed the split guards"
            )
            return record

        n_accepted = int(self.state.get("n_accepted", 0))
        candidate_tree = growth.apply_split(
            tree, best, version=f"t{n_accepted + 1}",
            provenance={"experiment_id": self.experiment_id, "cycle": k},
        )
        record["chosen"] = {"question": best.question, "question_id": best.question_id,
                            "gain": best.gain, "yes_label": best.yes_label,
                            "no_label": best.no_label, "p_value": best.p_value,
                            "carried": best.question in carried_texts,
                            **({"also_at": [other.leaf_id for other in best.also]} if best.also else {})}
        grown = candidate_tree
        if best.yes_label == best.no_label:
            # No answer changes yet, so there is nothing to validate.
            record["status"] = "stacked"
            record["learned"] = self._learned(best, accepted=False)
            if chosen_row is not None:
                chosen_row["outcome"] = "waits for a question below it"
            self._waiting[leaf_id] = k
            self.state["cycles"][-1]["stack"] = {"outcome": "on trial", "gated_at": None}
            self._grow_to(grown, k)
            return record
        if cfg.waiting_questions:
            # Questions that wait elsewhere in the tree have no part in this check.
            candidate_tree = growth.without_idle(grown, self.tree)
        companions: list[Question] = []
        place = 0
        if cfg.gate_shape == "shared":
            call = (screen_call or {}).get(best.question)
            if call:
                # The screen call itself, in its own order.
                place = next(i for i, q in enumerate(call) if q.text == best.question)
                companions = [q for q in call if q.text != best.question]
            else:
                # A bank question: its answers came from earlier calls.
                companions = [Question(str(ev.question_id), str(ev.question))
                              for ev in evals if ev is not best]
        if companions:
            # The new question keeps the questions it was screened with and
            # its place among them, so every later call that asks it is the
            # same shared call: same companions, same order.
            provenance = candidate_tree.nodes[best.leaf_id].provenance
            provenance["asked_with"] = [
                {"question_id": q.question_id, "question": q.text} for q in companions]
            provenance["asked_place"] = place
        trees_dir = self.out_dir / "trees"
        candidate_tree.save(trees_dir / f"k{k}.s{j}.candidate.json")

        accept, comparison, after = self._gate_trees(
            self.tree, candidate_tree, record, k=k, j=j,
            what=f"the candidate split at {leaf_id}", companions=companions, place=place)
        record["learned"] = self._learned(best, accepted=accept)
        if cfg.waiting_questions:
            self._record_traces(candidate_tree, self.gate_ids, self.store, role="gate", k=k)
            self._settle_waiting(candidate_tree, k, accept)
        if accept:
            carried.clear()  # the leaf is split; its children start fresh
            record["carry_next"] = []
            if cfg.sum_readings:
                self._standing = comparison
            self.tree = candidate_tree
            if cfg.waiting_questions:
                self._grow_to(grown, k)
            self.versions.append((k, candidate_tree))
            self.state["n_accepted"] = n_accepted + 1
            candidate_tree.save(trees_dir / f"{candidate_tree.version}.json")
            record["status"] = "accepted"
            record["new_version"] = candidate_tree.version
            record["gate_metrics_after"] = self._metrics(after, self.gate_ids)
            if chosen_row is not None:
                chosen_row["outcome"] = "kept"
        else:
            record["status"] = "skipped"
            if chosen_row is not None:
                chosen_row["outcome"] = "rejected: the validation gate did not accept it"
        return record

    # ------------------------------------------------------------------
    # Many writers (``writers``, pipeline/tree/question_pool.py)

    def _grow_from_pool(self, cycle: dict[str, Any], by_leaf: Mapping[str, Sequence[growth.Sample]],
                        *, k: int) -> str | None:
        """One step: try the best questions of the pool until one goes into the tree.

        New ones are written when no stored question is worth a try, at most once
        in a step. Returns why growth is over, if it is.
        """
        if self.working.n_leaves >= self.config.max_leaves:
            return f"the tree had {self.working.n_leaves} branches, the most it may have"
        if self.config.split_on_confidence and k == 1:
            self._offer(first_answer.QUESTIONS, by_leaf, k=k)
        if self._ask_everywhere:
            # A kept question may help at other branches, too. Each one gets its own check.
            self._ask_pool([(one, list(by_leaf)) for one in self._ask_everywhere], by_leaf, k=k)
            self._ask_everywhere = []
        may_write = self._idle_rounds < self.config.idle_rounds
        for j in range(1 + self.config.refine_rounds):
            place = self._best_place(by_leaf)
            if place is None and self._second_waits:
                # What is free comes first. The second reader is paid for each image that needs it.
                self._second_waits = False
                self._offer(self._settled.questions_about_second, by_leaf, k=k)
                place = self._best_place(by_leaf)
            if place is None and may_write:
                may_write = False
                self._idle_rounds += 1
                if not self._write_questions(cycle, by_leaf, k=k):
                    return (f"no branch above the limit of {self.config.max_depth} questions held two "
                            "lasting mistakes of one kind")
                place = self._best_place(by_leaf)
            if place is None:
                break
            attempts = self._try_place(place, by_leaf[place.leaf_id], k=k, j=j)
            cycle["splits"] += attempts
            if attempts[-1]["status"] == "accepted":
                self._idle_rounds = 0
                return None
            self._refusals[place.leaf_id] += 1
            if attempts[-1]["status"] == "stacked":
                return None
        if self._idle_rounds >= self.config.idle_rounds and not self._second_waits and self._best_place(by_leaf) is None:
            if not self.config.idle_rounds:
                return "no question about how sure a reader was is worth a check any more, and no writer was to be asked"
            return (f"{self._idle_rounds} round{'s' * (self._idle_rounds != 1)} of {self.config.writers} "
                    "writers in a row gave no "
                    "question that was kept")
        return None

    def _offer(self, questions: Iterable[str], by_leaf: Mapping[str, Sequence[growth.Sample]], *, k: int) -> None:
        """Questions that need no writer and no call, because recorded answers settle them."""
        labels = {leaf.node_id: str(leaf.label) for leaf in self.working.leaves()}
        wrong = {leaf_id: [s.image_id for s in members if s.image_id in self._look and s.truth != labels[leaf_id]]
                 for leaf_id, members in by_leaf.items()}
        kinds = question_pool.kinds_of_mistakes(wrong, labels, self.truth)
        for question in questions if kinds else ():
            one = question_pool.Drafted(question, question_id(question),
                                        "The program tries this, no writer.", kinds[0], k)
            self._pool[one.question_id] = one
            self._ask_pool([(one, list(by_leaf))], by_leaf, k=k)
            self._note_question(one, by_leaf, below=None, k=k)
        self._write()

    def _note_question(self, one: question_pool.Drafted, by_leaf: Mapping[str, Sequence[growth.Sample]], *,
                       below: Any, k: int) -> None:
        """A new question of the pool, with what it does at the branch it is there for."""
        kind = one.kind
        self.state["pool"].append({
            "question_id": one.question_id, "question": one.question, "rationale": one.rationale, "step": k,
            "leaf_id": kind.leaf_id, "label": kind.label, "true": kind.true, "below": below,
            **question_pool.at_branch(one, [s for s in by_leaf[kind.leaf_id] if s.image_id in self._look],
                                      self._pool_says, label=kind.label, classes=self.task.classes),
            "status": "ranked", "tried": []})

    def _best_place(self, by_leaf: Mapping[str, Sequence[growth.Sample]]) -> question_pool.Place | None:
        """Where a question of the pool sets most images right, on the images to look at.

        After every refusal at a branch, its questions have to be that much better than those elsewhere.
        """
        cfg = self.config
        places = question_pool.ranked(
            self._pool.values(),
            {leaf.node_id: (str(leaf.label), [s for s in by_leaf.get(leaf.node_id, ())
                                              if s.image_id in self._look])
             for leaf in self.working.leaves()},
            self._pool_says, classes=self.task.classes, min_leaf=cfg.min_leaf * len(cfg.models),
            max_depth=cfg.max_depth, skip=self._pool_tried, refused=self._pool_refused,
            min_more=cfg.pool_min_net,
            on_path={leaf.node_id: [str(node.question_id) for node, _ in
                                    self.working.path_to(leaf.node_id)]
                     for leaf in self.working.leaves()})
        return max((place for place in places if place.net >= cfg.pool_min_net),
                   key=lambda place: place.net / (1 + self._refusals[place.leaf_id]), default=None)

    def _write_questions(self, cycle: dict[str, Any], by_leaf: Mapping[str, Sequence[growth.Sample]],
                         *, k: int) -> int:
        """A round of writers side by side, and one reading of every new question.

        Returns how many writers there were. None, if there is nothing left to fix.
        """
        cfg = self.config
        labels = {leaf.node_id: str(leaf.label) for leaf in self.working.leaves()}
        wrong: dict[str, set[str]] = {}
        right: dict[str, list[str]] = {}
        for leaf_id in labels.keys() & by_leaf.keys():
            evidence, _ = self._repeated_mistakes(by_leaf[leaf_id], labels[leaf_id], k=k)
            seen = {s.image_id: s.truth for s in evidence if s.image_id in self._look}
            right[leaf_id] = sorted(i for i, truth in seen.items() if truth == labels[leaf_id])
            if depth_of(leaf_id) < cfg.max_depth:
                wrong[leaf_id] = {i for i, truth in seen.items() if truth != labels[leaf_id]}

        def sheet(n: int, kind: question_pool.Kind, turn: int | None) -> question_pool.Sheet:
            more: dict[str, Any] = {}
            if turn is not None and depth_of(kind.leaf_id) + 1 < cfg.max_depth and (
                    found := question_pool.to_build_on(
                        self._pool.values(), kind, right[kind.leaf_id],
                        [s for s in by_leaf[kind.leaf_id] if s.image_id in self._look],
                        self._pool_says, classes=self.task.classes, turn=turn)):
                one, answer, mistakes, others = found
                more = dict(below=(one, answer), wrong=mistakes, right_here=others)
            return question_pool.sheet(kind, right, labels, seed=f"{cfg.seed}:sheet:{k}:{n}", **more)

        kinds = question_pool.kinds_of_mistakes(wrong, labels, self.truth)
        sheets = [sheet(n, *one) for n, one in enumerate(
            question_pool.share_out(kinds, cfg.writers, self._sheets_had), start=1)]
        if not sheets:
            return 0
        self._phase(f"cycle {k}/{cfg.k_max}: {len(sheets)} writers draft questions side by side")
        context = self._writers_context(self._gate_context(self.tree))

        def write(job: tuple[int, question_pool.Sheet]) -> tuple[list[Any], dict[str, Any], list[dict[str, str]]]:
            return self._write_sheet(*job, by_leaf[job[1].kind.leaf_id], context, k=k)

        with ThreadPoolExecutor(len(sheets)) as writers:
            written = list(writers.map(write, enumerate(sheets, start=1)))
        if all(meta["error"] for _, meta, _ in written):
            # Without this, growth would end as if there were nothing left to ask.
            raise RuntimeError(f"all {len(sheets)} writers failed, the first with "
                               f"{written[0][1]['error']}")
        new: list[tuple[question_pool.Drafted, list[str]]] = []
        rows, built_on = [], {}
        for n, (one, (candidates, meta, refused)) in enumerate(zip(sheets, written), start=1):
            ids = []
            below = one.below and {"question_id": one.below[0].question_id, "answer": one.below[1]}
            for c in candidates:
                if c.question_id not in self._pool:
                    drafted = question_pool.Drafted(c.question, c.question_id, c.rationale, one.kind, k)
                    self._pool[c.question_id] = drafted
                    # Its own branch, and the branches where these images belong. With one image per
                    # request that would take minutes, so only its own.
                    new.append((drafted, [one.kind.leaf_id, *(
                        leaf_id for leaf_id, label in labels.items()
                        if label == one.kind.true and not self._one_by_one)]))
                    ids.append(c.question_id)
                    built_on[c.question_id] = below
            rows.append({"writer": n, "leaf_id": one.kind.leaf_id, "label": one.kind.label,
                         "true": one.kind.true, "n_mistakes": len(one.kind.mistakes), "below": below,
                         "wrong_ids": list(one.wrong), "right_ids": list(one.right_here),
                         "right_elsewhere_ids": list(one.right_elsewhere), "question_ids": ids,
                         "rejected_questions": refused, "drafter": meta})
        cycle["pool"] = {"sheets": rows, "n_questions": len(new)}
        self._phase(f"cycle {k}/{cfg.k_max}: the reader answers {len(new)} new questions")
        self._ask_pool(new, by_leaf, k=k)
        for drafted, _ in new:
            self._note_question(drafted, by_leaf, below=built_on[drafted.question_id], k=k)
        self._write()
        return len(sheets)

    def _writers_context(self, context: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config
        context["how_questions_are_chosen"] = (
            "Every question is first asked about other training images of this leaf. Those that separate "
            "the labels best are then checked on training images that no writer has seen. There the tree "
            "with the question must fix more images than it breaks, by more than chance explains. Each "
            f"image whose answer changed is asked {1 + len(self._further)} times with and without the "
            "question, and the right answers are added up. Recall and FPR are limited at validation only. "
            "A question that puts most of the mistakes on one side also helps, even if both branches still "
            "predict the same label. The next question is then asked below it.")
        context["guidance"] = (
            "Check that the cue recurs across the wrong examples and is missing in the right ones. "
            "right_answers_elsewhere shows what most images with the true label of these mistakes look "
            "like. Prefer a mechanism that should hold for images you have not seen. Each question "
            "should ask about a different visible feature. If fewer are defensible, return fewer.")
        if start := self.notes.get("start_policy"):
            context["rules_behind_the_first_answer"] = {
                "note": "The judges had these rules when they gave the first answer on the path and the cues "
                        "beside the examples. The rules stay. Ask about what they miss or get wrong.",
                "rules": [rule for rule in start["rules"] if rule != kg_label.BY_EXAMPLE]}
            if shown := start.get("example_pictures"):
                context["rules_behind_the_first_answer"]["labeled_pictures"] = {
                    "note": "They also saw this many labeled training images, by true label, in front of the "
                            "one to judge.", "by_label": shown}
        return context

    def _write_sheet(self, n: int, sheet: question_pool.Sheet, members: Sequence[growth.Sample],
                     context: Mapping[str, Any], *, k: int
                     ) -> tuple[list[Any], dict[str, Any], list[dict[str, str]]]:
        """One writer: its questions, what the call cost, and the questions refused for their wording."""
        cfg, kind = self.config, sheet.kind

        def row(image_id: str, **more: Any) -> dict[str, Any]:
            return {"image_id": image_id, "truth": self.truth[image_id], **more,
                    **({"judges": self._judge_evidence.get(image_id, [])} if self._judge_evidence else {})}

        pairs = [{"pair": p, "a": a, "b": b}
                 for p, (a, b) in enumerate(zip(sheet.wrong, sheet.right_here), start=1)]
        paired = [row(i, pair=p["pair"]) for p in pairs for i in (p["a"], p["b"])]
        examples = [*paired, *(row(i) for i in (*sheet.wrong[len(pairs):], *sheet.right_here[len(pairs):]))]
        elsewhere = [row(i) for i in sheet.right_elsewhere]
        same_kind = [one for one in self._pool.values()
                     if (one.kind.label, one.kind.true) == (kind.label, kind.true)]
        if sheet.below:
            above, answer = sheet.below
            said = self._pool_says[above.question_id]
            members = [s for s in members if said.get(s.pair) == answer]
        branch = [s for s in members if s.image_id in self._look]
        checked = {row["question_id"]: row["tried"][-1]["outcome"] for row in self.state["pool"] if row["tried"]}
        measured = [{"question": one.question, **question_pool.at_branch(
            one, branch, self._pool_says, label=kind.label, classes=self.task.classes),
            **({"checked": checked[one.question_id]} if one.question_id in checked else {})}
            for one in same_kind]
        measured.sort(key=lambda m: -(m["gain"] or 0.0))
        messages = build_question_messages(
            tree=self.working, leaf_id=kind.leaf_id, class_counts=Counter(s.truth for s in members),
            examples=examples, max_candidates=cfg.candidates, k=k, writer=n,
            previous_attempts=measured[:8] or None, right_elsewhere=elsewhere or None,
            images=[*self._example_images(examples),
                    *self._example_images([{**e, "elsewhere": True} for e in elsewhere])] or None,
            provider=self.drafter_provider, tried_here=[one.question for one in same_kind],
            gate_context=context, contrast_pairs=pairs or None,
            candidate_above=sheet.below and {"question": above.question, "answer": answer})
        refused: list[dict[str, str]] = []

        def parse(raw: str) -> list[Any]:
            candidates, rejected = parse_candidates(
                raw, tree=self.working, leaf_id=kind.leaf_id, max_candidates=cfg.candidates,
                allow_label_questions=cfg.allow_label_questions,
                already_tried=[one.question for one in same_kind], forbidden_terms=sheet.shown,
                plain_wording=True, reject_format_cues=cfg.area not in DIGIT_IMAGE_AREAS)
            refused.extend(rejected)
            if rejected and not candidates:
                raise ValueError("; ".join(r["reason"] for r in rejected) + ". Ask different questions")
            return candidates

        candidates, meta = self._draft(messages, parse, k=k, tag=f"writer{n}")
        return candidates or [], meta, refused

    def _ask_pool(self, asked: Sequence[tuple[question_pool.Drafted, Sequence[str]]],
                  by_leaf: Mapping[str, Sequence[growth.Sample]], *, k: int) -> None:
        """Ask each question at the named branches, about the images to look at.

        This only ranks the questions, so a branch gets requests of its own. With short trials
        the judges name the answer alone. Both cost a fraction of what a check does.
        """
        jobs: list[Job] = []
        short = self.config.short_trials or self.config.short_answers
        for router in self.routers:
            in_groups = self._reads_in_groups(router)
            for one, leaves in asked:
                question = Question(one.question_id, one.question)
                for leaf_id in dict.fromkeys(leaves):
                    ids = [s.image_id for s in by_leaf.get(leaf_id, ())
                           if s.model_id == router.model_id and s.image_id in self._look
                           and s.pair not in self._pool_says.get(one.question_id, {})]
                    self._guard_roles(ids, "candidates")
                    if one.question_id in self._settled:
                        for i in ids:
                            self._from_first_answer(one.question_id, self.images[i], router.model_id,
                                                    self._pool_answers, first=self.store)
                        continue
                    for group in self._requests_for(ids) if in_groups else [[i] for i in ids]:
                        images = tuple(self.images[i] for i in group)
                        jobs.append((router, ImageGroup(
                            images, label_only=short, pictures_first=self._one_by_one)
                            if in_groups else images[0], [question]))
        if jobs:
            self._dispatch(jobs, phase="candidates", k=k, store=self._pool_answers)
        for one, leaves in asked:
            says = self._pool_says.setdefault(one.question_id, {})
            for leaf_id in leaves:
                for s in by_leaf.get(leaf_id, ()):
                    row = self._pool_answers.get(self.images[s.image_id].key, one.question_id, s.model_id)
                    if row is not None and row.answer in ("yes", "no"):
                        says[s.pair] = row.answer

    def _try_place(self, place: question_pool.Place, members: Sequence[growth.Sample], *, k: int, j: int
                   ) -> list[dict[str, Any]]:
        """Check a question of the pool on the other half of the training images, then the gate.

        One that needs a second question below it is checked together with that one. If the pair fails,
        the first may still wait in the tree for a better one, if it tells the labels apart well enough.
        What yes and no predict was decided on the first half, so this half only tests it.
        """
        rest = [s for s in members if s.image_id not in self._look]
        attempts = [] if place.then is None else self._try_pair(place, rest, k=k, j=j)
        one, pair = place.drafted.question_id, bool(attempts)
        if not pair or attempts[0]["status"] != "accepted":
            attempts.append(self._try_question(place, rest, k=k, j=j))
        if attempts[0]["status"] not in ("accepted", "stacked"):
            # All that a pair sets right counts for its second question. The first changes nothing alone.
            for ids in ([place.then.question_id], [one, place.then.question_id]) if pair else ([one],):
                at = place.leaf_id, frozenset(ids)
                self._pool_refused[at] = max(place.net, self._pool_refused.get(at, 0.0))
        return attempts

    def _try_pair(self, place: question_pool.Place, rest: Sequence[growth.Sample], *, k: int, j: int
                  ) -> list[dict[str, Any]]:
        """Check two questions as one change of the tree. The first alone changes no answer.

        It goes into the growing tree untested, so that the check of the second one below it is the
        check of both. If that fails, it is taken out again. The list is empty if the first question
        leaves too few images on one side.
        """
        one, leaf_id = place.drafted, place.leaf_id
        self._phase(f"cycle {k}/{self.config.k_max}: checking two questions at {leaf_id} as one change, "
                    f"on {len(rest)} training images that no writer saw")
        self._ask_question(Question(one.question_id, one.question), [s.pair for s in rest], leaf_id,
                           phase="candidates", k=k)
        first = self._score(one.question, one.rationale, leaf_id, rest, n_candidates=1, alpha=0.0, k=k,
                            require_label_change=False, labels=self._as_before(leaf_id))
        if min(first.n_yes, first.n_no) < self.config.min_leaf * len(self.config.models):
            return []
        before, self._grown = self._grown, growth.apply_split(
            self.working, first, version=self.working.version,
            provenance={"experiment_id": self.experiment_id, "cycle": k})
        below = child_id(leaf_id, place.side)
        there = growth.group_by_leaf(*self._decide(self.working, sorted({s.image_id for s in rest})))
        attempt = self._try_question(
            question_pool.Place(below, place.then, place.net, place.gain, gives=place.gives),
            there.get(below, []), k=k, j=j, under=place)
        kept = attempt["status"] == "accepted"
        if kept:
            self._ask_everywhere.append(one)
        else:
            self._grown = before
        if "learned" in attempt:
            attempt["learned"] = [*self._learned(first, accepted=kept), *attempt["learned"]]
        self._note_outcome(one, leaf_id, "kept" if kept else "refused with a second question", k=k)
        return [attempt]

    def _as_before(self, leaf_id: str) -> tuple[str, str]:
        """What yes and no predict for a question that changes no answer at this branch."""
        label = str(self.working.node(leaf_id).label)
        return label, label

    def _note_outcome(self, one: question_pool.Drafted, leaf_id: str, outcome: str, *, k: int) -> None:
        row = next(r for r in self.state["pool"] if r["question_id"] == one.question_id)
        row["status"] = outcome
        row["tried"].append({"step": k, "leaf_id": leaf_id, "outcome": outcome})

    def _try_question(self, place: question_pool.Place, rest: Sequence[growth.Sample], *, k: int, j: int,
                      under: question_pool.Place | None = None) -> dict[str, Any]:
        """Check one question. ``under`` is the place of a pair whose first question it comes below."""
        one, leaf_id = place.drafted, place.leaf_id
        record: dict[str, Any] = {
            "leaf_id": leaf_id, "leaf_label": self.working.node(leaf_id).label,
            "depth": depth_of(leaf_id), "n_samples": len(rest),
            "class_counts": dict(sorted(Counter(s.truth for s in rest).items())),
            "from_pool": {"question_id": one.question_id, "step": one.step, "net": place.net,
                          "gain": round(place.gain, 4), "written_for": one.kind.leaf_id,
                          **({"then": place.then.question} if place.then else {}),
                          **({"after": {"question_id": under.drafted.question_id, "leaf_id": under.leaf_id,
                                        "question": under.drafted.question, "answer": under.side}}
                             if under else {})},
            "drafter": [], "example_ids": [], "carried_questions": [], "rejected_questions": [],
            "candidates": [], "status": "open",
        }
        self._phase(f"cycle {k}/{self.config.k_max}: checking a question at {leaf_id} on "
                    f"{len(rest)} training images that no writer saw")
        pairs = [s.pair for s in rest]
        self._ask_question(Question(one.question_id, one.question), pairs, leaf_id,
                           phase="candidates", k=k)
        waiting_above = sum(leaf_id.startswith(f"{node}.") for node in self._waiting)
        evals, qualities = self._evaluate(
            [(one.question, one.rationale)], leaf_id, rest,
            [i for i in self._seen if i not in self._look],
            seen_before={}, seen_by_writer={one.question: frozenset()}, k=k, first=j + 1,
            may_wait=under is None and waiting_above < question_pool.MAX_WAITING,
            labels=self._as_before(leaf_id) if place.then else place.gives)
        if under is None:
            self._pool_tried.add((leaf_id, one.question_id))
        self._settle(record, evals, qualities, k=k, j=j, pairs=pairs, carried=[])
        if record["status"] == "accepted":
            self._ask_everywhere.append(one)
        self._note_outcome(one, leaf_id, {
            "accepted": "kept", "stacked": "waits", "skipped": "refused at validation"}.get(
            record["status"], "refused in training"), k=k)
        return record

    @staticmethod
    def _learned(ev: growth.SplitEval, *, accepted: bool) -> list[dict[str, Any]]:
        return [{"kind": "question", "question": ev.question, "question_id": ev.question_id,
                 "leaf_id": ev.leaf_id, "yes_label": ev.yes_label, "no_label": ev.no_label,
                 **({"also_at": [other.leaf_id for other in ev.also]} if ev.also else {}),
                 "accepted": accepted}]

    def _grow_to(self, tree: DecisionTree, k: int) -> None:
        """``tree`` gets the next question. Its waiting questions are not validated yet."""
        tree = tree.copy()
        tree.version = f"k{k}"
        self._grown = tree
        tree.save(self.out_dir / "trees" / f"k{k}.json")
        self.state["grown_tree"] = _tree_info(tree)

    def _settle_waiting(self, checked: DecisionTree, k: int, accepted: bool) -> None:
        """Note on the steps of the waiting questions in ``checked`` how validation went."""
        among = {node: step for node, step in self._waiting.items()
                 if node in checked.nodes and not checked.node(node).is_leaf}
        if not among:
            return
        cycles = {c["k"]: c for c in self.state["cycles"]}
        cycles[k]["stack_gate"] = {"cycles": sorted({*among.values(), k}),
                                   "outcome": "kept" if accepted else "rejected"}
        for node, step in among.items():
            if accepted:
                del self._waiting[node]
                cycles[step]["stack"] = {"outcome": "kept", "gated_at": k}
            else:
                self._refused_at[node] = k

    def _drop_waiting(self) -> None:
        """Growth is over: a question that still waits changed no answer, and is not kept."""
        cycles = {c["k"]: c for c in self.state["cycles"]}
        for node, step in self._waiting.items():
            refused = self._refused_at.get(node)
            cycles[step]["stack"] = {"outcome": "rejected" if refused else "not gated",
                                     "gated_at": refused}

    def _gate_trees(self, tree: DecisionTree, candidate_tree: DecisionTree,
                    record: dict[str, Any], *, k: int, j: int, what: str,
                    companions: Sequence[Question] = (), place: int = 0,
                    ) -> tuple[bool, dict[str, Any], dict[tuple[str, str], Decision]]:
        """The validation check of ``candidate_tree`` against ``tree``.

        Writes ``gate`` and ``gate_reask`` on ``record``. Returns whether the
        candidate is accepted, the comparison and the candidate's decisions.
        """
        # The gate: same rule and same code as the knowledge-graph loop.
        cfg = self.config
        self._phase(f"cycle {k}/{cfg.k_max}: gate eval of {what}")
        self._ensure_routed(candidate_tree, self.gate_ids, phase="gate", k=k)
        _, before = self._decide(tree, self.gate_ids)
        _, after = self._decide(candidate_tree, self.gate_ids)
        gate_truth = {i: self.truth[i] for i in self.gate_ids}
        basis = cfg.gate_basis if cfg.gate_objective == "recall_fpr" else "common"
        votes_before = growth.votes_from_decisions(before)
        votes_after = growth.votes_from_decisions(after)
        comparison = exp.gate_comparison(
            votes_before, votes_after, gate_truth, task=self.task, basis=basis,
        )
        # Re-ask only the gate images the split flipped (same rule as the
        # graph loop): each repeat is a fresh answer store, so every question
        # on their paths is asked again (each in its own shared call when the
        # gate shape is shared), and the before and after trees read the same
        # answers up to the new question.
        reask_ids = (exp.flipped_ids(comparison)
                     if cfg.gate_objective == "recall_fpr" and cfg.gate_reask else [])
        first_flips = comparison.get("flips") or {}
        first = comparison if cfg.sum_readings else None
        if cfg.sum_readings:
            self._phase(f"cycle {k}/{cfg.k_max}: re-asking {len(reask_ids)} flipped gate "
                        f"images, readings 2 to {cfg.gate_reask + 1} side by side")
            comparison = self._sum_readings(
                tree, candidate_tree, (votes_before, votes_after), comparison, gate_truth,
                phase="gate", k=k, standing=self._standing)
        elif reask_ids:
            again_before: list[list[dict[str, Any]]] = []
            again_after: list[list[dict[str, Any]]] = []
            self._phase(f"cycle {k}/{cfg.k_max}: re-asking {len(reask_ids)} flipped gate "
                        f"images, readings 2 to {cfg.gate_reask + 1} side by side")
            reask_stores = [
                AnswerStore(self.out_dir / f"answers.gate-reask.k{k}.s{j}.r{r + 1}.jsonl")
                for r in range(1, cfg.gate_reask + 1)
            ]
            # The readings are independent, so they are asked together.
            self._ensure_routed(candidate_tree, reask_ids, phase="gate", k=k,
                                stores=reask_stores)
            self._ensure_routed(tree, reask_ids, phase="gate", k=k, stores=reask_stores)
            for store in reask_stores:
                _, b = self._decide(tree, reask_ids, store)
                _, a = self._decide(candidate_tree, reask_ids, store)
                again_before.append(growth.votes_from_decisions(b))
                again_after.append(growth.votes_from_decisions(a))
            votes_before = exp.majority_over_readings(votes_before, again_before, reask_ids)
            votes_after = exp.majority_over_readings(votes_after, again_after, reask_ids)
            comparison = exp.gate_comparison(
                votes_before, votes_after, gate_truth, task=self.task, basis=basis,
            )
        if reask_ids:
            after_flips = comparison.get("flips") or {}
            record["gate_reask"] = {
                "repeats": cfg.gate_reask, "ids": reask_ids,
                "counts": "sum" if cfg.sum_readings else "majority",
                "first_reading": {key: first_flips.get(key) for key in ("good", "bad", "sign_p")},
                "after_reask": {key: after_flips[key] for key in exp.FLIP_TOTALS if key in after_flips},
            }
        gate_rule = None
        if cfg.binary_stump_bootstrap and tree.n_leaves == 1:
            predicted = exp.system_decisions(votes_after, gate_truth, task=self.task)
            gate_rule = _bootstrap_rule(comparison, predicted, gate_truth, cfg)
            metric_pass = gate_rule["pass"]
            if metric_pass:
                # Freeze the same rechecked votes that actually cleared the gate.
                self._bootstrap_votes = votes_after
                self.state["bootstrap_reference"] = {
                    "version": candidate_tree.version, "cycle": k, "split": j,
                    "recall": comparison["recall_after"], "fpr": comparison["fpr_after"],
                }
        elif cfg.gate_objective == "recall_fpr":
            # Prevent cumulative drift from the first policy with a rule.
            if cfg.binary_stump_bootstrap:
                if self._bootstrap_votes is None:
                    raise RuntimeError("Missing accepted bootstrap reference")
                reference = self._bootstrap_votes
            else:
                _, start = self._decide(self.base_tree, self.gate_ids)
                reference = growth.votes_from_decisions(start)
            anchor = exp.since_start(comparison) if cfg.sum_readings else exp.gate_comparison(
                reference, votes_after,
                gate_truth, task=self.task, basis=basis,
            )
            gate_rule = exp.recall_fpr_rule(comparison, rel_tol=cfg.gate_rel_tol,
                                            abs_tol=cfg.gate_abs_tol,
                                            recall_tol=cfg.gate_recall_tol,
                                            fpr_tol=cfg.gate_fpr_tol,
                                            min_items=cfg.gate_min_items, anchor=anchor,
                                            first=first, flip_alpha=flip_alpha_for(tree, cfg))
            if cfg.binary_stump_bootstrap:
                gate_rule.update(phase="growth", rate_limits_applied=True,
                                 reference_version=self.state["bootstrap_reference"]["version"])
                if comparison["n_before"] != len(gate_truth) or comparison["n_after"] != len(gate_truth):
                    gate_rule.update({"pass": False, "reason": "incomplete validation coverage"})
            if flip_alpha_for(tree, cfg) >= 1 > cfg.gate_flip_alpha:
                ok, why = stump_first_split(comparison)
                gate_rule = {**gate_rule, "stump_first_split": {"pass": ok, "reason": why}}
                if gate_rule["pass"] and not ok:
                    gate_rule["pass"] = False
                    gate_rule["reason"] = "; ".join(
                        r for r in (gate_rule.get("reason"), why) if r)
            metric_pass = gate_rule["pass"]
        else:
            metric_pass = exp.metric_passes(
                comparison["value_before"], comparison["value_after"], epsilon=cfg.epsilon
            )
        accept = metric_pass if cfg.gate_mode == "metric" else True
        if cfg.gate_mode == "off" and comparison["value_after"] is None:
            accept = False  # an unmeasurable split is never applied
        record["gate"] = {
            "metric": GATE_METRIC if cfg.gate_objective == "macro_f1" else "gate_system_recall_fpr",
            "objective": cfg.gate_objective,
            "scorer": exp.SYSTEM_SCORER,
            "rule": gate_rule,
            "rel_tol": cfg.gate_rel_tol,
            "abs_tol": cfg.gate_abs_tol,
            "recall_tol": cfg.gate_recall_tol,
            "fpr_tol": cfg.gate_fpr_tol,
            "min_items": cfg.gate_min_items,
            "flip_alpha": cfg.gate_flip_alpha,
            "flip_check": ("off: the incumbent is a one-leaf stump; more images right "
                           "than the stump instead"
                           if flip_alpha_for(tree, cfg) >= 1 > cfg.gate_flip_alpha
                           else "on"),
            "flips": comparison.get("flips"),
            "shape": cfg.gate_shape,
            "companions": [q.question_id for q in companions],
            "asked_place": place,
            "reask": cfg.gate_reask,
            "basis": basis,
            "recall_before": comparison.get("recall_before"),
            "recall_after": comparison.get("recall_after"),
            "fpr_before": comparison.get("fpr_before"),
            "fpr_after": comparison.get("fpr_after"),
            "mode": cfg.gate_mode,
            "value_before": comparison["value_before"],
            "value_after": comparison["value_after"],
            "comparison": comparison,
            "epsilon": cfg.epsilon,
            "metric_pass": metric_pass,
            "decision": "accept" if accept else "skip",
            "decided_by": "metric_rule" if cfg.gate_mode == "metric" else "gate_off",
            "n_changed_decisions": sum(
                1 for pair in before if before[pair].label != after[pair].label
            ),
        }
        return bool(accept), comparison, after

    def _score(self, question: str, rationale: str, leaf_id: str,
               members: Sequence[growth.Sample], *, n_candidates: int, alpha: float,
               k: int, test_members: Sequence[growth.Sample] | None = None,
               require_label_change: bool = True, labels: tuple[str, str] | None = None
               ) -> growth.SplitEval:
        cfg = self.config
        from pipeline.tree.model import question_id as _qid

        qid = _qid(question)
        answers: dict[tuple[str, str], str] = {}
        for sample in members:
            row = self.store.get(self.images[sample.image_id].key, qid, sample.model_id)
            if row is not None:
                answers[sample.pair] = row.answer
        return growth.evaluate_split(
            question, members, answers, leaf_id=leaf_id, classes=self.task.classes,
            leaf_label=str(self.working.node(leaf_id).label), n_models=len(cfg.models),
            criterion=cfg.criterion, min_leaf=cfg.min_leaf, min_gain=cfg.min_gain,
            alpha=alpha, n_candidates=n_candidates, n_permutations=cfg.permutations,
            seed=f"{cfg.seed}:{k}", rationale=rationale, test_members=test_members,
            require_label_change=require_label_change, labels=labels,
        )

    def _score_draft(self, question: str, rationale: str, leaf_id: str,
                     members: Sequence[growth.Sample], *, n_drafts: int, shown: Collection[str],
                     k: int, may_wait: bool = True, labels: tuple[str, str] | None = None
                     ) -> growth.SplitEval:
        """``screen_alpha``: score the ``n_drafts``-th question of a step.

        A question that changes answers is tested for chance by the training
        check. One that waits changes none, so what counts is how well its
        branches separate the labels, on images its drafter was not shown.
        If both branches agree on a label that the leaf does not have, the
        question decides nothing and is refused. So is every one that would
        have to wait, unless it ``may_wait``.
        """
        cfg = self.config
        ask = dict(n_candidates=n_drafts, k=k, labels=labels)
        ev = self._score(question, rationale, leaf_id, members, alpha=0.0,
                         require_label_change=not (cfg.waiting_questions and may_wait), **ask)
        if ev.valid and ev.yes_label == ev.no_label:
            waits = ev.yes_label == self.working.node(leaf_id).label
            ev = self._score(question, rationale, leaf_id, members, alpha=cfg.screen_alpha,
                             test_members=[m for m in members if m.image_id not in shown],
                             require_label_change=not waits, **ask)
        return ev

    def _evaluate(self, tested: Sequence[tuple[str, str]], leaf_id: str,
                  members: Sequence[growth.Sample], seen: Sequence[str], *,
                  seen_before: Mapping[str, Collection[tuple[str, str]]],
                  seen_by_writer: Mapping[str, Collection[str]], k: int, first: int = 1,
                  may_wait: bool = True, labels: tuple[str, str] | None = None
                  ) -> tuple[list[growth.SplitEval], list[dict[str, Any]]]:
        """Score every question tested at this leaf in this attempt, with all guards.

        The questions share one Bonferroni family. ``seen_before`` holds the
        samples a question was already tested on: it is judged on new ones.
        With ``screen_alpha`` the family grows draft by draft, as in the graph
        loop, and a question is judged on images outside ``seen_by_writer``.
        ``first`` is the number of the first one among the step's drafts. ``labels`` are what
        yes and no predict, if that was decided on other images.
        """
        cfg = self.config
        by_draft = cfg.screen_alpha < 1
        evals = [
            self._score_draft(q, r, leaf_id, members, n_drafts=n, shown=seen_by_writer[q], k=k,
                              may_wait=may_wait, labels=labels)
            for n, (q, r) in enumerate(tested, start=first)
        ] if by_draft else [
            self._score(
                q, r, leaf_id, members, n_candidates=len(tested), alpha=cfg.chance_alpha,
                k=k, test_members=(
                    [m for m in members if m.pair not in seen_before[q]]
                    if q in seen_before else None
                ),
            )
            for q, r in tested
        ]
        qualities = [
            drafter_quality.candidate_quality(
                ev.counts_yes, ev.counts_no, positive_class=self.task.positive_class,
                router_agreement=ev.router_agreement,
            )
            for ev in evals
        ]
        if cfg.screen_min_yes > 0 or cfg.screen_min_agreement > 0:
            # The screen: too few yes answers, or judges who do not agree,
            # cannot be chosen. A screened candidate was still tested, so it
            # stays in the Bonferroni family above.
            for ev, quality in zip(evals, qualities):
                failed = drafter_quality.screen(
                    quality, min_yes=cfg.screen_min_yes,
                    min_agreement=cfg.screen_min_agreement,
                )
                if failed:
                    ev.extra["screen"] = failed
                    if ev.valid:
                        ev.valid = False
                        ev.reject_reason = failed
        if cfg.shortcut_check == "on" and self.task.positive_class is not None:
            for ev, quality in zip(evals, qualities):
                score = cue_bank.score_cue(
                    self._leaf_answers(ev.question_id, members), self.truth,
                    positive_class=self.task.positive_class, meta=self.image_meta,
                    image_ids={s.image_id for s in members})
                quality["stratified_separation"] = score["stratified_separation"]
                quality["stratified_coverage"] = score["stratified_coverage"]
                failed = cue_bank.shortcut_reason(score)
                if failed:
                    # The more basic reason goes first, whatever else failed.
                    ev.extra["shortcut"] = failed
                    ev.reject_reason = (failed if ev.valid or not ev.reject_reason
                                        else f"{failed}; {ev.reject_reason}")
                    ev.valid = False
        if cfg.training_screen == "on":
            for n, ev in enumerate(evals, start=first):
                if cfg.every_branch and ev.valid and ev.yes_label != ev.no_label:
                    ev.also = self._elsewhere(ev, seen, k=k)
                check = ev.extra["training_check"] = self._training_check(
                    ev, seen, k=k, **(dict(chance_level=cfg.screen_alpha / n,
                                           shown=seen_by_writer[ev.question]) if by_draft else {}))
                if ev.valid and not check["pass"]:
                    ev.valid, ev.reject_reason = False, f"training check: {check['reason']}"
        return evals, qualities

    def _training_check(self, ev: growth.SplitEval, seen: Sequence[str], *, k: int,
                        chance_level: float | None = None, shown: Collection[str] = (),
                        ) -> dict[str, Any]:
        """The graph drafter's training check, for the tree with this split.

        A split changes only the images at its leaf, and those have answered
        the question. So calls are made only with ``sum_readings``, which
        asks about the changed images again.
        """
        cfg = self.config
        if chance_level is not None and ev.yes_label == ev.no_label:
            return {"pass": ev.valid, "flips_good": 0, "flips_bad": 0, "good_ids": [], "bad_ids": [],
                    "n_common": len(seen), "reason": f"both branches predict {ev.yes_label}"
                    + (", so it waits for a question below it" if ev.valid else "")}
        truth = {i: self.truth[i] for i in seen}
        trees = self.working, growth.apply_split(self.working, ev, version="draft")
        votes = tuple(growth.votes_from_decisions(self._decide(tree, seen)[1]) for tree in trees)
        comparison = exp.gate_comparison(*votes, truth, task=self.task, basis=cfg.gate_basis)
        first = comparison if cfg.sum_readings else None
        if first:
            comparison = self._sum_readings(*trees, votes, first, truth, phase="candidates", k=k,
                                            asked_first=ev.leaf_id, shown=shown)
        return exp.screen_draft_rule(
            comparison, rel_tol=cfg.gate_rel_tol, abs_tol=cfg.gate_abs_tol, first=first,
            min_items=cfg.gate_min_items, recall_tol=cfg.gate_recall_tol, fpr_tol=cfg.gate_fpr_tol,
            chance_level=chance_level)

    def _elsewhere(self, ev: growth.SplitEval, seen: Sequence[str], *, k: int
                   ) -> list[growth.SplitEval]:
        """``ev``'s question at every other leaf where it corrects answers.

        With many labels, one kind of mistake is spread over many leaves: an 8
        read as a 0, as a 2 and as a 9. A graph rule reaches all of them at once.
        The question is asked wherever enough images have the label it gives,
        and stays where it gives that label to more right answers than wrong ones.
        """
        cfg = self.config
        old = self.working.node(ev.leaf_id).label
        gives = ev.yes_label if ev.yes_label != old else ev.no_label
        members = growth.group_by_leaf(*self._decide(self.working, seen))
        leaves = [
            leaf for leaf in self.working.leaves()
            if leaf.node_id != ev.leaf_id and leaf.label != gives
            and depth_of(leaf.node_id) < cfg.max_depth
            and sum(s.truth == gives for s in members.get(leaf.node_id, ()))
            >= cfg.min_leaf * len(cfg.models)]
        self._ask_question(Question(ev.question_id, ev.question),
                           [s.pair for leaf in leaves for s in members[leaf.node_id]],
                           ev.leaf_id, phase="candidates", k=k)
        found = [(leaf, self._score(ev.question, ev.rationale, leaf.node_id, members[leaf.node_id],
                                    n_candidates=1, alpha=0.0, k=k)) for leaf in leaves]
        return [other for leaf, other in found if other.valid and (other.yes_label, other.no_label)
                == tuple(gives if label == gives else leaf.label for label in (ev.yes_label, ev.no_label))]

    def _broken_by(self, ev: growth.SplitEval, *, shown: Sequence[str], k: int, attempt: int
                   ) -> list[dict[str, Any]]:
        """Training images a failed question broke, for the drafter to see."""
        ids = exp.pick_broken(
            ev.extra["training_check"]["bad_ids"], self.truth, shown=shown,
            limit=self.config.redraft_images, seed=self.config.seed, k=k, attempt=attempt)
        return [{"image_id": i, "truth": self.truth[i], "broken_by": ev.question,
                 **({"judges": self._judge_evidence.get(i, [])} if self._judge_evidence else {})}
                for i in ids]

    # ------------------------------------------------------------------
    # Final readouts (validation is unlocked only here)

    def _decision_cost(self, tree: DecisionTree, image_ids: Sequence[str],
                       store: AnswerStore) -> dict[str, Any]:
        """Measured cost of deciding ``image_ids`` under ``tree`` from scratch:
        the logged cost of every answer the decision needs (path scope: the
        answers on the path; tree scope: every question in the tree)."""
        _, decisions = self._decide(tree, image_ids, store)
        # Each distinct question once: a question at two nodes is one answer
        # (and one share of a call's cost), as in the traces.
        all_questions = list(tree.questions())
        per_model = {m: 0.0 for m in self.config.models}
        n_answers = 0
        for (image_id, model_id), decision in decisions.items():
            needed = (all_questions if self.config.ask_scope == "tree"
                      else list(dict.fromkeys(str(step.question_id) for step in decision.path)))
            for qid in needed:
                row = store.get(self.images[image_id].key, qid, model_id)
                if row is not None:
                    n_answers += 1
                    per_model[model_id] += float(row.cost_usd or 0.0)
        total = sum(per_model.values())
        n = max(1, len(image_ids))
        return {
            "n_images": len(image_ids),
            "n_answers": n_answers,
            "cost_usd": round(total, USD_DIGITS),
            "cost_per_1k_decisions_usd": round(total / n * 1000, 4),
            "per_model_cost_per_1k_usd": {
                m: round(v / n * 1000, 4) for m, v in sorted(per_model.items())
            },
            "answers_per_decision": round(n_answers / max(1, len(decisions)), 4),
        }

    def _validation_readout(self) -> None:
        self._validation_open = True
        ids = self.validation_ids
        # ``split`` is the data set's own name for the locked images
        # (MNIST's is called "validation", Generative_AI's "holdout"); in this
        # project they are the benchmark (test), never validation.
        block: dict[str, Any] = {"n": len(ids), "split": self.plan["validation_split"],
                                 "set": "benchmark (test)"}
        self.state["benchmark"] = block
        for tag, tree in (("start", self.base_tree), ("final", self.tree)):
            if tag == "final" and tree.fingerprint() == self.base_tree.fingerprint():
                block["final"] = block["start"]
                continue
            self._phase(f"benchmark (test) readout: {tree.version} on {len(ids)} items "
                        f"(locked split {self.plan['validation_split']})")
            before = json.loads(json.dumps(self.ledger))
            self._ensure_routed(tree, ids, phase="validation", k=None,
                                store=self.validation_store)
            _, decisions = self._decide(tree, ids, self.validation_store)
            block[tag] = {
                "version": tree.version,
                "fingerprint": tree.fingerprint(),
                "metrics": self._metrics(decisions, ids),
                "ledger": _ledger_delta(self.ledger, before),
                "decision_cost": self._decision_cost(tree, ids, self.validation_store),
                **self._path_stats(decisions),
                "confidence": _confidence_digest(self._record_traces(
                    tree, ids, self.validation_store, role="validation")),
            }
            self._write()
        # Quality per accepted version, from the answers already paid for:
        # every earlier version is a prefix of the final tree, so an item's
        # path under it is a prefix of its final path and needs no new call.
        trajectory: list[dict[str, Any]] = []
        for k, tree in self.versions:
            before = json.loads(json.dumps(self.ledger))
            self._ensure_routed(tree, ids, phase="validation", k=None,
                                store=self.validation_store)
            _, decisions = self._decide(tree, ids, self.validation_store)
            system = self._metrics(decisions, ids).get(exp.SYSTEM_SCORER) or {}
            trajectory.append({
                "version": tree.version, "accepted_at_cycle": k,
                "n_leaves": tree.n_leaves, "max_depth": tree.max_depth,
                "system_macro_f1": system.get("macro_f1"),
                "system_accuracy": system.get("accuracy"),
                "extra_router_calls": _ledger_delta(self.ledger, before)["router_calls"],
            })
        block["trajectory"] = trajectory
        self._write()

    def _flip_readout(self) -> None:
        """Re-ask the frozen tree from scratch and count changed outcomes.

        The first pass is the benchmark (test) store (or the validation (gate) store when no
        benchmark (test) readout ran); each repeat uses a fresh, empty store so
        nothing is served from cache.
        """
        cfg = self.config
        if cfg.validation_final:
            ids, base_store, role = self.validation_ids, self.validation_store, "validation"
            self._validation_open = True
        else:
            ids, base_store, role = self.gate_ids, self.store, "gate"
        phase = "repeat" if role == "validation" else "gate"
        if cfg.flip_n is not None and cfg.flip_n < len(ids):
            # A seeded subset keeps the repeat spend bounded.
            ids = sorted(random.Random(f"{cfg.seed}:flip").sample(sorted(ids), cfg.flip_n))
        _, base = self._decide(self.tree, ids, base_store)
        truth = {i: self.truth[i] for i in ids}
        base_system = exp.system_decisions(
            growth.votes_from_decisions(base), truth, task=self.task
        )
        runs: list[dict[str, Any]] = []
        for r in range(1, cfg.flip_repeats + 1):
            self._phase(f"flip-rate repeat {r}/{cfg.flip_repeats} on {len(ids)} {'benchmark (test)' if role == 'validation' else 'validation (gate)'} items")
            store = AnswerStore(self.out_dir / f"answers.repeat{r}.jsonl")
            self._ensure_routed(self.tree, ids, phase=phase, k=None, store=store)
            _, again = self._decide(self.tree, ids, store)
            system = exp.system_decisions(
                growth.votes_from_decisions(again), truth, task=self.task
            )
            n_answers = n_answer_flips = 0
            for (image_id, model_id), decision in base.items():
                for step in decision.path:
                    row = store.get(self.images[image_id].key, step.question_id, model_id)
                    if row is None:
                        continue
                    n_answers += 1
                    n_answer_flips += 1 if row.answer != step.answer else 0
            per_router = {}
            for model_id in cfg.models:
                pairs = [p for p in base if p[1] == model_id]
                flips = sum(1 for p in pairs if base[p].label != again[p].label)
                per_router[model_id] = round(flips / len(pairs), 4) if pairs else None
            common = sorted(set(base_system) & set(system))
            runs.append({
                "repeat": r,
                "answer_flip_rate": round(n_answer_flips / n_answers, 4) if n_answers else None,
                "decision_flip_rate_per_router": per_router,
                "system_decision_flip_rate": (
                    round(sum(1 for i in common if base_system[i] != system[i]) / len(common), 4)
                    if common else None
                ),
                "n_answers_compared": n_answers,
            })
        self.state["flip_rate"] = {"role": role, "n": len(ids), "tree": self.tree.version,
                                   "repeats": runs}

    # ------------------------------------------------------------------
    # The run

    def _init_state(self) -> None:
        cfg = self.config
        self.state = {
            "schema": SCHEMA,
            "policy_kind": "tree",
            "experiment_id": self.experiment_id,
            "area": cfg.area,
            "seed": cfg.seed,
            "config": asdict(cfg),
            "judge_models": list(cfg.models),
            **anthropic_files.on_record(), **kg_label.order_on_record(), **own_card_on_record(cfg.models),
            "drafter_model": cfg.drafter_model,
            "k_max": cfg.k_max,
            "batch_n": cfg.batch_n,
            "gate_mode": cfg.gate_mode,
            "epsilon": cfg.epsilon,
            "dry_run": cfg.dry_run,
            "split_plan": self.plan_summary,
            "splits": {
                "pool_split": self.plan.get("pool_split"),
                "test_ids": self.gate_ids,
                "train_pool_n": len(self.fit_pool),
                "validation_split": self.plan.get("validation_split"),
                "validation_n": len(self.validation_ids),
                "validation_locked": True,
            },
            "base_tree": _tree_info(self.base_tree),
            "current_tree": _tree_info(self.tree),
            **({"grown_tree": _tree_info(self.tree)} if cfg.waiting_questions else {}),
            **({"pool": []} if cfg.writers else {}),
            "n_accepted": 0,
            "status": "running",
            "phase": "initializing",
            "started_at": _utcnow_iso(),
            "finished_at": None,
            "cycles": [],
            "benchmark": None,
            "flip_rate": None,
            "drafter_quality": drafter_quality.hit_rate([]),
            "notes": self.notes,
        }
        self.base_tree.save(self.out_dir / "trees" / f"{self.base_tree.version}.json")

    def _training_batch(self, k: int, seen: Sequence[str]) -> list[str]:
        cfg = self.config
        if cfg.writers:
            # The half to look at stays the same all run long, so every image is there at once.
            return self.fit_pool if k == 1 else []
        if cfg.training_screen == "on" and self.plan.get("development_only"):
            from pipeline.experiment.split_plan import development_batches

            return development_batches(self.plan, batch_n=cfg.batch_n, steps=cfg.k_max,
                                       seed=cfg.seed, first_n=cfg.first_batch_n)[k - 1]
        fresh = sorted(set(self.fit_pool) - set(seen))
        if not fresh:
            return []
        size = cfg.first_batch_n if k == 1 and cfg.first_batch_n else cfg.batch_n
        return exp.sample_train_batch(self.fit_pool, set(seen), seed=cfg.seed, k=k,
                                      batch_n=min(size, len(fresh)))

    def _why_no_leaf(self, choose: Callable[..., str | None]) -> str:
        """Why no branch gets a question in this step."""
        cfg = self.config
        if cfg.min_mistakes == 1:
            return "no leaf is eligible to split"
        if choose(max_depth=len(self.working.nodes)):
            return (f"every branch with repeated mistakes in {cfg.min_mistakes} requests was already "
                    f"{cfg.max_depth} questions deep")
        return f"no branch held repeated mistakes in {cfg.min_mistakes} requests of ten images"

    def _why_growth_stopped(self) -> str:
        steps = self.state["cycles"][1:]
        idle = list(itertools.takewhile(lambda c: c.get("note"), reversed(steps)))
        if idle and self.config.writers:
            return f"Growth ended in iteration {idle[0]['k']}: {idle[0]['note']}."
        return (f"From iteration {idle[-1]['k']} on, {idle[0]['note']}." if idle
                else f"All {len(steps)} iterations ran.")

    def run(self) -> dict[str, Any]:
        cfg = self.config
        self._init_state()
        self._write()
        failed_leaves: dict[str, int] = {}
        refusals: Counter[str] = Counter()
        tried_by_leaf: dict[str, list[str]] = {}
        carried_by_leaf: dict[str, list[tuple[str, str, frozenset]]] = {}
        fit_seen = self._seen
        try:
            # ---- k = 0: the starting tree on the gate items
            t_cycle = time.monotonic()
            before = json.loads(json.dumps(self.ledger))
            self._phase(f"cycle 0/{cfg.k_max}: baseline of {self.tree.version} on gate "
                        f"({len(self.gate_ids)})")
            self._ensure_routed(self.tree, self.gate_ids, phase="gate", k=0)
            _, gate_decisions = self._decide(self.tree, self.gate_ids)
            gate_metrics = self._metrics(gate_decisions, self.gate_ids)
            choice_root = bool(self.tree.node(ROOT_ID).options)
            if choice_root:
                first_pass = self._validation_panel(gate_decisions)
            self._record_traces(self.tree, self.gate_ids, self.store, role="gate")
            self.state["cycles"].append({
                "k": 0, "kind": "baseline", "status": "baseline",
                "tree_before": self.tree.version, "tree_after": self.tree.version,
                "metrics": {"test": gate_metrics},
                **({"validation_panel": first_pass} if choice_root else {}),
                "ledger": _ledger_delta(self.ledger, before),
                "wall_s": round(time.monotonic() - t_cycle, 3),
                "closed_at": _utcnow_iso(),
            })
            self._write()

            # ---- the crank
            for k in range(1, cfg.k_max + 1):
                t_cycle = time.monotonic()
                before = json.loads(json.dumps(self.ledger))
                batch = self._training_batch(k, fit_seen)
                fit_seen.extend(batch)
                if cfg.writers and k == 1:
                    self._look = question_pool.half_to_look_at(fit_seen)
                cycle: dict[str, Any] = {
                    "k": k, "status": "open", "tree_before": self.tree.version,
                    "train_ids": batch, "n_fit_seen": len(fit_seen),
                    "metrics": {}, "splits": [], "started_at": _utcnow_iso(),
                }
                self.state["cycles"].append(cycle)
                self._phase(f"cycle {k}/{cfg.k_max}: routing {len(batch)} new training (fit) items "
                            f"({len(fit_seen)} seen) under {self.working.version}")
                self._ensure_routed(self.working, fit_seen, phase="fit", k=k)
                samples, decisions = self._decide(self.working, fit_seen)
                cycle["metrics"]["train"] = self._metrics(decisions, fit_seen)
                by_leaf = growth.group_by_leaf(samples, decisions)
                cycle["leaves"] = growth.leaf_report(
                    self.working, by_leaf, n_models=len(cfg.models), criterion=cfg.criterion
                )
                # Purity of every node on the fit items seen so far (truth
                # mix, recall, FPR, F1, accuracy, split potential).
                cycle["nodes"] = growth.node_report(
                    self.working, samples, decisions, positive_class=self.task.positive_class,
                    fp_cost=cfg.fp_cost, criterion=cfg.criterion,
                )
                by_mistakes: dict[str, Any] = {}
                if cfg.min_mistakes > 1 or cfg.writers:
                    # New drafts can help a leaf that was refused, with or without new images.
                    found = self._mistakes_at(by_leaf, k=k)
                    cycle["repeated_mistakes_at"] = {
                        leaf: row["wrong_every_time"] for leaf, row in found.items()}
                    # A leaf whose mistakes lie in fewer requests could not pass the chance test.
                    by_mistakes = dict(mistakes={
                        leaf: row["wrong_every_time"] for leaf, row in found.items()
                        if row["in_requests"] >= cfg.min_mistakes},
                        skip=None, min_mistakes=cfg.min_mistakes, refusals=refusals)

                stop_reason: str | None = None
                if cfg.writers:
                    stop_reason = self._grow_from_pool(cycle, by_leaf, k=k)
                    if cycle["splits"] and cycle["splits"][-1]["status"] == "accepted":
                        gate_metrics = cycle["splits"][-1].pop("gate_metrics_after")
                        self._phase(f"cycle {k}/{cfg.k_max}: kept a question at "
                                    f"{cycle['splits'][-1]['leaf_id']} -> {self.tree.version}")
                for j in range(0 if cfg.writers else cfg.splits_per_cycle):
                    if self.working.n_leaves >= cfg.max_leaves:
                        stop_reason = f"tree already has {self.working.n_leaves} leaves (max_leaves)"
                        break
                    choose = partial(growth.select_leaf, self.working, by_leaf, **{**dict(
                        n_models=len(cfg.models), min_leaf=cfg.min_leaf,
                        max_depth=cfg.max_depth, skip=failed_leaves,
                        priority=cfg.leaf_priority, criterion=cfg.criterion,
                        positive_class=self.task.positive_class, fp_cost=cfg.fp_cost,
                    ), **by_mistakes})
                    leaf_id = choose()
                    if leaf_id is None:
                        stop_reason = self._why_no_leaf(choose)
                        break
                    attempt = self._attempt_split(
                        leaf_id, by_leaf[leaf_id], k=k, j=j,
                        tried=tried_by_leaf.setdefault(leaf_id, []),
                        carried=carried_by_leaf.setdefault(leaf_id, []), seen=fit_seen,
                    )
                    cycle["splits"].append(attempt)
                    if attempt["status"] in ("accepted", "stacked"):
                        self._ensure_routed(self.working, fit_seen, phase="fit", k=k)
                        samples, decisions = self._decide(self.working, fit_seen)
                        by_leaf = growth.group_by_leaf(samples, decisions)
                    if attempt["status"] == "stacked":
                        self._phase(f"cycle {k}/{cfg.k_max}: the question at {leaf_id} changes no "
                                    "answer yet and waits for one below it")
                    elif attempt["status"] == "accepted":
                        gate_metrics = attempt.pop("gate_metrics_after")
                        self._phase(
                            f"cycle {k}/{cfg.k_max}: ACCEPTED split at {leaf_id} -> "
                            f"{self.tree.version} (gate F1 "
                            f"{attempt['gate']['value_before']} -> "
                            f"{attempt['gate']['value_after']})"
                        )
                    else:
                        refusals[leaf_id] += 1
                        failed_leaves[leaf_id] = len(by_leaf[leaf_id])
                        self._phase(
                            f"cycle {k}/{cfg.k_max}: no split at {leaf_id} "
                            f"({attempt.get('reason') or attempt['status']})"
                        )
                n_ok = sum(1 for s in cycle["splits"] if s["status"] == "accepted")
                if n_ok:
                    cycle["status"] = "accepted"
                elif any(s["status"] == "stacked" for s in cycle["splits"]):
                    cycle["status"] = "stacked"
                elif cycle["splits"]:
                    cycle["status"] = "skipped"
                else:
                    cycle["status"] = "no_split_candidate"
                if stop_reason:
                    cycle["note"] = stop_reason
                cycle["n_accepted"] = n_ok
                cycle["tree_after"] = self.tree.version
                cycle["metrics"]["test"] = gate_metrics
                if choice_root:
                    if n_ok:
                        # The original store excludes the independent flip rechecks.
                        _, retained = self._decide(self.tree, self.gate_ids)
                        first_pass = self._validation_panel(retained)
                    cycle["validation_panel"] = first_pass
                cycle["ledger"] = _ledger_delta(self.ledger, before)
                cycle["cost_usd"] = cycle["ledger"]["cost_usd"]
                cycle["wall_s"] = round(time.monotonic() - t_cycle, 3)
                cycle["closed_at"] = _utcnow_iso()
                self.state["current_tree"] = _tree_info(self.tree)
                self.state["drafter_quality"] = drafter_quality.hit_rate(self._qualities)
                self._write()
                if stop_reason and cfg.writers:
                    break

            # ---- growth is over: the tree is frozen from here on
            self.state["growth_finished_at"] = _utcnow_iso()
            if cfg.k_max:
                self._drop_waiting()
                self.state["growth_stopped"] = self._why_growth_stopped()
            self._write_cue_bank()
            if self.tree.fingerprint() != self.base_tree.fingerprint():
                # The final tree's gate answers were paid for by the gate
                # eval that accepted it; missing ones show as not_asked.
                self._record_traces(self.tree, self.gate_ids, self.store, role="gate")
            if cfg.validation_final:
                self._validation_readout()
            if cfg.flip_repeats:
                self._flip_readout()
            self.state["status"] = "completed"
        except Exception as exc:  # noqa: BLE001 - finalize state, keep artifacts
            status = stop_status(exc)
            known = (BudgetExceeded, RouterFailing, RouterRateLimited, RouterBilling)
            text = (str(exc) if isinstance(exc, known) else f"{type(exc).__name__}: {exc}")[:600]
            self.state["status"] = status
            self.state["error"] = text
            self._log({"failed": "FAILED: ", "stopped_billing": "STOPPED, billing: "}.get(
                status, "") + text)
        if self._rate_limited_unknown:
            self._log(f"WARNING: {self._rate_limited_unknown} answer(s) stayed unknown after "
                      "rate limits or provider outages")
        if self.state["cycles"] and self.state["cycles"][-1].get("status") == "open":
            self.state["cycles"][-1]["status"] = self.state["status"]
            self.state["cycles"][-1]["closed_at"] = _utcnow_iso()

        self.state["finished_at"] = _utcnow_iso()
        self.state["wall_s"] = round(time.monotonic() - self._t0, 3)
        self.state["current_tree"] = _tree_info(self.tree)
        self.tree.save(self.out_dir / "tree.final.json")
        self.tree.write_policy_dir(self.out_dir / "policy")
        self.state["summary"] = self._summary()
        accepted = self.state["summary"]["n_accepted"]
        self.state["phase"] = (
            f"{self.state['status']}: {accepted} accepted split(s) in "
            f"{max(0, len(self.state['cycles']) - 1)} cycle(s), "
            f"{self.base_tree.version} -> {self.tree.version}"
        )
        self._write()
        return self.state

    def record_document_readout(self, block: Mapping[str, Any]) -> None:
        """Attach a document-mode benchmark (test) readout to a finished run.

        In document mode the final tree is rendered to Markdown and the
        ordinary judge panel reads it as its policy and walks the tree
        itself (``scripts/run_tree_experiment.py --document-final``). The
        readout is launched by the script; this only books its cost and
        result, so the tree arm has both execution modes in one record.
        """
        if self.state.get("status") is None or self.state.get("finished_at") is None:
            raise RuntimeError("document readout can only be recorded after run()")
        row = self.ledger["document"]
        row["calls"] += int(block.get("calls") or 0)
        row["errors"] += int(block.get("errored_calls") or 0)
        row["cost_usd"] = round(row["cost_usd"] + float(block.get("cost_usd") or 0.0), USD_DIGITS)
        bench = self.state.get("benchmark")
        if not isinstance(bench, dict):
            bench = {"n": len(self.validation_ids), "split": self.plan["validation_split"]}
            self.state["benchmark"] = bench
        bench["document"] = dict(block)
        if isinstance(self.state.get("summary"), dict):
            self.state["summary"]["cost_usd_total"] = self.cost_total
            self.state["summary"]["ledger"] = _ledger_delta(self.ledger, _blank_ledger())
        self._write()

    def _summary(self) -> dict[str, Any]:
        cycles = self.state.get("cycles", [])

        def _system(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
            return dict((metrics or {}).get(exp.SYSTEM_SCORER) or {})

        baseline = _system(cycles[0]["metrics"].get("test")) if cycles else {}
        final = _system(cycles[-1]["metrics"].get("test")) if cycles else {}
        best_k = None
        best_f1 = baseline.get("macro_f1")
        for cycle in cycles[1:]:
            f1 = _system(cycle.get("metrics", {}).get("test")).get("macro_f1")
            if f1 is not None and (best_f1 is None or f1 > best_f1):
                best_f1, best_k = f1, cycle["k"]
        return {
            "policy_kind": "tree",
            "n_cycles": max(0, len(cycles) - 1),
            "n_accepted": sum(c.get("n_accepted", 0) for c in cycles[1:]),
            "n_split_attempts": sum(len(c.get("splits", [])) for c in cycles[1:]),
            "base_tree": _tree_info(self.base_tree),
            "final_tree": _tree_info(self.tree),
            "gate_macro_f1_start": baseline.get("macro_f1"),
            "gate_macro_f1_final": final.get("macro_f1"),
            "gate_accuracy_start": baseline.get("accuracy"),
            "gate_accuracy_final": final.get("accuracy"),
            "iterations_to_best_gate": best_k,
            "cost_usd_total": self.cost_total,
            "ledger": _ledger_delta(self.ledger, _blank_ledger()),
            "wall_s": self.state.get("wall_s"),
        }


__all__ = [
    "ROUTER_FAILURE_MIN_CALLS",
    "RouterFailing",
    "RouterBilling",
    "RouterRateLimited",
    "RouterUnavailable",
    "is_billing_error",
    "is_rate_limited",
    "stop_status",
    "ASK_SCOPES",
    "BudgetExceeded",
    "GATE_METRIC",
    "GATE_MODES",
    "PHASES",
    "SCHEMA",
    "TreeConfig",
    "TreeCrank",
    "ValidationLocked",
    "mint_tree_experiment_id",
    "tree_experiments_root",
]

"""The boosting crank: grow gradient-boosted question trees under RUSH's rules.

Same run shape, roles and gate as the tree crank (:mod:`pipeline.tree.crank`)
so the arms compare cycle for cycle on one split plan:

    k = 0   score the starting model (the seed tree as round 0, or an empty
            model) on the VALIDATION (gate) items
    k >= 1  add a seeded batch of TRAINING (fit) items; answer every rule
            question on them; compute each (image, router) sample's
            gradient and hessian under the current model
            -> the drafter sees the images with the largest |g| (the hard
               boundary) and a few easy ones, and proposes yes/no questions
            -> routers answer every candidate on EVERY training image (one
               call per image and router for all candidates)
            -> grow one small tree (stump or depth 2) by Newton gain, with
               hessian, size and chance guards; leaf weights shrunk by eta
            -> gate: the candidate model against the current one on the
               validation (gate) items, the recall/FPR rule with its flip
               check, re-asks and anchor (the same exp functions)
    end     score the start and final models on the locked benchmark items

The model and the math are in :mod:`pipeline.tree.boost`; the reasoning is
written up in ``docs/DESIGN-impurity-guided-growth.md``. Binary tasks only
(Generative_AI); MNIST would need one score per class.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline import experiment as exp
from pipeline.experiment import soft_gate
from pipeline.tree import boost, drafter_quality, growth
from pipeline.tree.answers import AnswerStore, Question, answers_by_pair
from pipeline.tree.crank import (
    BudgetExceeded,
    RouterFailing,
    TreeConfig,
    TreeCrank,
    _blank_ledger,
    _ledger_delta,
    _utcnow_iso,
)
from pipeline.tree.model import normalize_question, question_id

BOOST_SCHEMA_RUN = "rush-boost-experiment/1"
BOOST_GATES = ("soft", "hard")


def soft_gate_check(
    before: Mapping[tuple[str, str], Any],
    after: Mapping[tuple[str, str], Any],
    truth: Mapping[str, str],
    *,
    positive_class: str,
    fp_cost: float,
    alpha: float,
    min_loss_gain: float = 0.0,
) -> dict[str, Any]:
    """Did the candidate lower the gate log loss, beyond chance?

    Per image: the mean over routers of the log loss. The candidate passes
    when the mean (negatives weighted by ``fp_cost``) falls by more than
    ``min_loss_gain`` and the images whose loss fell outnumber those whose
    loss rose with a one-sided sign test p <= ``alpha`` (images that did not
    move are left out). Shared with the graph loop:
    :mod:`pipeline.experiment.soft_gate`.
    """
    def _per_image(decisions: Mapping[tuple[str, str], Any]) -> dict[str, float]:
        acc: dict[str, list[float]] = defaultdict(list)
        for (image_id, model_id), d in decisions.items():
            loss = boost.log_loss({(image_id, model_id): d.margin}, truth,
                                  positive_class=positive_class, fp_cost=1.0)
            acc[image_id].append(float(loss or 0.0))
        return {i: sum(v) / len(v) for i, v in acc.items()}

    b, a = _per_image(before), _per_image(after)
    weights = {i: (1.0 if truth.get(i) == positive_class else float(fp_cost))
               for i in set(b) | set(a)}
    soft = soft_gate.loss_drop_check(b, a, alpha=alpha, min_loss_gain=min_loss_gain,
                                     weights=weights)
    for key in ("better_ids", "worse_ids", "n_common"):
        soft.pop(key, None)
    return soft


@dataclass
class BoostConfig(TreeConfig):
    """Tree-arm settings plus the boosting ones (XGBoost names in brackets).

    Inherited and used: models, seed, drafter, k_max, batch_n, candidates
    (questions per drafter call), min_leaf, chance_alpha, permutations,
    fp_cost, the gate settings, drafter_context, budget. ``carry_over``
    defaults to 0 here: a near miss re-scored on the same samples is
    biased (found for the tree arm on 2026-12-20).
    """

    carry_over: int = 0
    learning_rate: float = 0.5      # [eta] shrinkage of each round's weights
    reg_lambda: float = 1.0         # [lambda] L2 on leaf weights
    min_split_loss: float = 0.0     # [gamma] gain a split must clear
    min_child_weight: float = 1.0   # [min_child_weight] hessian per child
    boost_depth: int = 2            # [max_depth] of each round's tree
    hard_n: int = 10                # hard images shown to the drafter
    easy_n: int = 5                 # easy (right) images shown to it
    seed_weight: float = 1.0        # margin of the seed tree's leaves
    threshold: float = 0.0          # decide positive when margin > threshold
    # How a round is judged on the validation (gate) images:
    #   "hard" (default; Attila, 2026-12-20 14:08 UTC, "Hard gate for sure",
    #           for both tree and graph): the tree and graph rule unchanged.
    #           Recall or FPR must strictly improve, the other may get worse
    #           by at most its tolerance, with the flip check.
    #   "soft" (option): the improvement may show in the gate log loss
    #           instead, with a sign test over the images whose loss moved;
    #           recall and FPR stay guardrails (each within its tolerance of
    #           the current model and of the start), at most one of them may
    #           get worse in a round, and no net bad flips.
    boost_gate: str = "hard"

    def validate(self) -> None:
        super().validate()
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.reg_lambda < 0 or self.min_split_loss < 0 or self.min_child_weight < 0:
            raise ValueError("reg_lambda, min_split_loss and min_child_weight must be >= 0")
        if self.boost_depth not in (1, 2):
            raise ValueError("boost_depth must be 1 or 2")
        if self.hard_n < 1 or self.easy_n < 0:
            raise ValueError("hard_n must be >= 1 and easy_n >= 0")
        if self.seed_weight <= 0:
            raise ValueError("seed_weight must be positive")
        if self.flip_repeats:
            raise ValueError("flip-rate repeats are not wired for boost mode yet")
        if self.gate_mode != "metric" and self.gate_mode != "off":
            raise ValueError("gate_mode must be metric or off")
        if self.boost_gate not in BOOST_GATES:
            raise ValueError(f"boost_gate must be one of {BOOST_GATES}")


class BoostCrank(TreeCrank):
    """One seeded boosting run. Construct, then call :meth:`run`."""

    def __init__(self, *, config: BoostConfig, task: Any, init_tree: Any = None,
                 **kwargs: Any) -> None:
        if task.positive_class is None:
            raise ValueError("boost mode needs a binary task with a positive class")
        super().__init__(config=config, task=task, init_tree=init_tree, **kwargs)
        self.config: BoostConfig = config
        if init_tree is None:
            base = boost.BoostedTrees(area=config.area, classes=task.classes,
                                      positive_class=task.positive_class,
                                      threshold=config.threshold, version="b0",
                                      meta={"init": "empty"})
        else:
            base = boost.BoostedTrees.from_seed_tree(
                init_tree, positive_class=task.positive_class, weight=config.seed_weight)
            base.threshold = config.threshold
        self.base_model = base
        self.model = base
        self.model_versions: list[tuple[int, boost.BoostedTrees]] = [(0, base)]
        self._tried: list[str] = []

    # ------------------------------------------------------------------
    # Asking and deciding

    def _ensure_model_answered(self, model: boost.BoostedTrees, image_ids: Sequence[str], *,
                               phase: str, k: int | None,
                               store: AnswerStore | None = None) -> None:
        """Ask every rule question the model still lacks, one call per
        (image, router) with all missing questions."""
        self._ask_all(sorted(model.questions().items()), image_ids, phase=phase, k=k,
                      store=store)

    def _ask_all(self, questions: Sequence[tuple[str, str]], image_ids: Sequence[str], *,
                 phase: str, k: int | None, store: AnswerStore | None = None) -> None:
        self._guard_roles(image_ids, phase)
        store = store if store is not None else self.store
        if not questions:
            return
        jobs = []
        for image_id in image_ids:
            image = self.images[image_id]
            for router in self.routers:
                known = store.answers_for(image.key, router.model_id)
                need = [Question(qid, text) for qid, text in questions if qid not in known]
                if need:
                    jobs.append((router, image, need))
        if jobs:
            self._dispatch(jobs, phase=phase, k=k, store=store)

    def _decide_model(self, model: boost.BoostedTrees, image_ids: Sequence[str],
                      store: AnswerStore | None = None,
                      ) -> tuple[list[growth.Sample], dict[tuple[str, str], boost.BoostDecision]]:
        store = store if store is not None else self.store
        samples = growth.make_samples(image_ids, self.config.models, self.truth)
        answers = answers_by_pair(store, [self.images[i] for i in image_ids],
                                  self.config.models)
        return samples, {s.pair: model.decide(answers.get(s.pair, {})) for s in samples}

    def _model_metrics(self, decisions: Mapping[tuple[str, str], Any],
                       image_ids: Sequence[str]) -> dict[str, Any]:
        out = self._metrics(decisions, image_ids)
        margins = {pair: d.margin for pair, d in decisions.items()}
        out["boost"] = {
            "log_loss": boost.log_loss(margins, self.truth,
                                       positive_class=self.task.positive_class,
                                       fp_cost=self.config.fp_cost),
            "auc": _auc([(self.truth[i] == self.task.positive_class, d.margin)
                         for (i, _), d in decisions.items()]),
        }
        return out

    def _record_boost_traces(self, model: boost.BoostedTrees, image_ids: Sequence[str],
                             store: AnswerStore, *, role: str) -> dict[str, Any]:
        """One JSON line per (item, router): every rule's path, answers and
        points, the total margin, P(positive), the label and the truth."""
        answers = answers_by_pair(store, [self.images[i] for i in image_ids],
                                  self.config.models)
        rows = []
        for image_id in sorted(image_ids):
            for model_id in self.config.models:
                ans = answers.get((image_id, model_id), {})
                d = model.decide(ans)
                rules = []
                for i, rnd in enumerate(model.rounds):
                    path = rnd.tree.decide(ans)
                    rules.append({
                        "rule": i + 1,
                        "steps": [{"node_id": s.node_id, "question_id": s.question_id,
                                   "question": rnd.tree.node(s.node_id).question,
                                   "answer": s.answer, "branch": s.branch,
                                   "defaulted": s.defaulted} for s in path.path],
                        "leaf_id": path.leaf_id,
                        "points": round(rnd.weights.get(path.leaf_id, 0.0), 6),
                    })
                rows.append({"image_id": image_id, "model_id": model_id,
                             "truth": self.truth[image_id], "label": d.label,
                             "margin": d.margin, "p_positive": d.probability,
                             "base": model.base_score, "rules": rules})
        name = f"boost-{role}-{model.version}.jsonl"
        path = self.out_dir / "traces" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        n_right = sum(1 for r in rows if r["label"] == r["truth"])
        summary = {"n": len(rows), "accuracy": round(n_right / len(rows), 6) if rows else None}
        index = self.state.setdefault("traces", [])
        index[:] = [e for e in index if not (e["role"] == role and e["version"] == model.version)]
        index.append({"role": role, "version": model.version, "file": f"traces/{name}",
                      "n": len(rows), "aggregate": summary})
        return summary

    # ------------------------------------------------------------------
    # The gate (same rule and code as the tree split and the graph edit)

    def _gate(self, before: boost.BoostedTrees, after: boost.BoostedTrees, *,
              k: int) -> dict[str, Any]:
        cfg = self.config
        self._ensure_model_answered(after, self.gate_ids, phase="gate", k=k)
        _, d_before = self._decide_model(before, self.gate_ids)
        _, d_after = self._decide_model(after, self.gate_ids)
        gate_truth = {i: self.truth[i] for i in self.gate_ids}
        basis = cfg.gate_basis if cfg.gate_objective == "recall_fpr" else "common"
        votes_before = growth.votes_from_decisions(d_before)
        votes_after = growth.votes_from_decisions(d_after)
        comparison = exp.gate_comparison(votes_before, votes_after, gate_truth,
                                         task=self.task, basis=basis)
        record: dict[str, Any] = {}
        reask_ids = (exp.flipped_ids(comparison)
                     if cfg.gate_objective == "recall_fpr" and cfg.gate_reask else [])
        if reask_ids:
            first = comparison.get("flips") or {}
            again_b: list[list[dict[str, Any]]] = []
            again_a: list[list[dict[str, Any]]] = []
            for r in range(1, cfg.gate_reask + 1):
                self._phase(f"cycle {k}/{cfg.k_max}: re-asking {len(reask_ids)} flipped gate "
                            f"images, reading {r + 1}")
                store = AnswerStore(self.out_dir / f"answers.gate-reask.k{k}.r{r + 1}.jsonl")
                self._ensure_model_answered(after, reask_ids, phase="gate", k=k, store=store)
                _, b = self._decide_model(before, reask_ids, store)
                _, a = self._decide_model(after, reask_ids, store)
                again_b.append(growth.votes_from_decisions(b))
                again_a.append(growth.votes_from_decisions(a))
            votes_before = exp.majority_over_readings(votes_before, again_b, reask_ids)
            votes_after = exp.majority_over_readings(votes_after, again_a, reask_ids)
            comparison = exp.gate_comparison(votes_before, votes_after, gate_truth,
                                             task=self.task, basis=basis)
            after_flips = comparison.get("flips") or {}
            record["gate_reask"] = {
                "repeats": cfg.gate_reask, "ids": reask_ids,
                "first_reading": {key: first.get(key) for key in ("good", "bad", "sign_p")},
                "after_reask": {key: after_flips.get(key) for key in ("good", "bad", "sign_p")},
            }
        rule = None
        if cfg.gate_objective == "recall_fpr":
            _, start = self._decide_model(self.base_model, self.gate_ids)
            anchor = exp.gate_comparison(growth.votes_from_decisions(start), votes_after,
                                         gate_truth, task=self.task, basis=basis)
            rule = exp.recall_fpr_rule(comparison, rel_tol=cfg.gate_rel_tol,
                                       abs_tol=cfg.gate_abs_tol,
                                       recall_tol=cfg.gate_recall_tol,
                                       fpr_tol=cfg.gate_fpr_tol, min_items=cfg.gate_min_items,
                                       anchor=anchor, flip_alpha=cfg.gate_flip_alpha)
            metric_pass = rule["pass"]
            if cfg.boost_gate == "soft":
                soft = soft_gate_check(d_before, d_after, gate_truth,
                                       positive_class=self.task.positive_class,
                                       fp_cost=cfg.fp_cost, alpha=cfg.gate_flip_alpha)
                metric_pass, soft = soft_gate.combine_with_guardrails(soft, rule, comparison)
                record["soft_gate"] = soft
        else:
            metric_pass = exp.metric_passes(comparison["value_before"],
                                            comparison["value_after"], epsilon=cfg.epsilon)
        accept = metric_pass if cfg.gate_mode == "metric" else True
        if cfg.gate_mode == "off" and comparison["value_after"] is None:
            accept = False
        record["gate"] = {
            "metric": ("gate_system_macro_f1" if cfg.gate_objective == "macro_f1"
                       else "gate_system_recall_fpr"),
            "objective": cfg.gate_objective, "scorer": exp.SYSTEM_SCORER, "rule": rule,
            "rel_tol": cfg.gate_rel_tol, "abs_tol": cfg.gate_abs_tol,
            "recall_tol": cfg.gate_recall_tol, "fpr_tol": cfg.gate_fpr_tol,
            "min_items": cfg.gate_min_items, "flip_alpha": cfg.gate_flip_alpha,
            "flips": comparison.get("flips"), "reask": cfg.gate_reask, "basis": basis,
            "recall_before": comparison.get("recall_before"),
            "recall_after": comparison.get("recall_after"),
            "fpr_before": comparison.get("fpr_before"),
            "fpr_after": comparison.get("fpr_after"),
            "mode": cfg.gate_mode,
            "value_before": comparison["value_before"],
            "value_after": comparison["value_after"],
            "comparison": comparison, "epsilon": cfg.epsilon, "metric_pass": metric_pass,
            "decision": "accept" if accept else "skip",
            "decided_by": ("gate_off" if cfg.gate_mode != "metric"
                           else "soft_rule" if "soft_gate" in record else "metric_rule"),
            "boost_gate": cfg.boost_gate,
            "soft": record.get("soft_gate"),
            "n_changed_decisions": sum(1 for p in d_before
                                       if d_before[p].label != d_after[p].label),
        }
        record["accept"] = accept
        record["gate_metrics_after"] = self._model_metrics(d_after, self.gate_ids)
        return record

    def _boost_gate_context(self) -> dict[str, Any]:
        """The gate rule and the current model's recall and FPR on the gate
        items, from answers already logged (no call, no gate image id)."""
        cfg = self.config
        _, decisions = self._decide_model(self.model, self.gate_ids)
        votes = growth.votes_from_decisions(decisions)
        basis = cfg.gate_basis if cfg.gate_objective == "recall_fpr" else "common"
        now = exp.gate_comparison(votes, votes, {i: self.truth[i] for i in self.gate_ids},
                                  task=self.task, basis=basis)
        return drafter_quality.gate_context(
            rule_text=exp.gate_rule_text(
                cfg.gate_objective, rel_tol=cfg.gate_rel_tol, abs_tol=cfg.gate_abs_tol,
                epsilon=cfg.epsilon, min_items=cfg.gate_min_items, basis=cfg.gate_basis,
                recall_tol=cfg.gate_recall_tol, fpr_tol=cfg.gate_fpr_tol,
                flip_alpha=cfg.gate_flip_alpha),
            recall=now.get("recall_before"), fpr=now.get("fpr_before"),
            recall_tol=cfg.gate_recall_tol, fpr_tol=cfg.gate_fpr_tol,
            n_gate=len(self.gate_ids))

    # ------------------------------------------------------------------
    # One boosting round

    def _attempt_round(self, k: int, fit_seen: Sequence[str],
                       samples: Sequence[growth.Sample],
                       decisions: Mapping[tuple[str, str], boost.BoostDecision],
                       carried: list[tuple[str, str]]) -> dict[str, Any]:
        cfg = self.config
        pos = self.task.positive_class
        margins = {pair: d.margin for pair, d in decisions.items()}
        grads = boost.gradients(margins, self.truth, positive_class=pos, fp_cost=cfg.fp_cost)
        hard = boost.hard_items(grads, self.truth, margins, n=cfg.hard_n)
        contrast_pairs: list[dict[str, Any]] = []
        easy: list[dict[str, Any]] = []
        if cfg.examples_mode == "contrast":
            # The easy slot holds the hardest images' partners: an image of
            # the other class that the rules score about the same.
            easy = boost.contrast_items(grads, self.truth, margins, hard, n=cfg.easy_n)
            contrast_pairs = [{"pair": e["pair"], "a": e["partner_of"], "b": e["image_id"]}
                              for e in easy]
        if not contrast_pairs:
            easy = boost.easy_items(grads, self.truth, margins, n=cfg.easy_n,
                                    seed=f"{cfg.seed}:{k}",
                                    exclude=[h["image_id"] for h in hard])
        feedback = cfg.drafter_feedback == "on"
        record: dict[str, Any] = {
            "status": "open",
            "model_before": self.model.version,
            "loss_before": boost.log_loss(margins, self.truth, positive_class=pos,
                                          fp_cost=cfg.fp_cost),
            "G": round(sum(g for g, _ in grads.values()), 6),
            "H": round(sum(h for _, h in grads.values()), 6),
            "hard": hard, "easy": easy,
            "contrast_pairs": contrast_pairs,
            "carried_questions": [q for q, _ in carried],
            "drafter": [], "rejected_questions": [],
        }
        examples = [{"image_id": e["image_id"], "truth": e["truth"]} for e in [*hard, *easy]]
        images = self._example_images(examples)
        tried_now = [*self._tried, *(q for q, _ in carried)]
        messages = boost.build_boost_messages(
            model=self.model, hard=hard, easy=easy, max_candidates=cfg.candidates, k=k,
            tried=tried_now, images=images or None, provider=self.drafter_provider,
            gate_context=self._boost_gate_context() if feedback else None,
            tried_questions=(drafter_quality.tried_table(self._tried_rows) or None
                             if feedback else None),
            contrast_pairs=contrast_pairs or None)

        def _parse(raw: str) -> Any:
            return boost.parse_boost_candidates(
                raw, model=self.model, max_candidates=cfg.candidates,
                allow_label_questions=cfg.allow_label_questions, already_tried=tried_now,
                forbidden_terms=[e["image_id"] for e in examples],
                reject_format_cues=feedback)

        parsed, meta = self._draft(messages, _parse, k=k, tag="boost-drafter")
        record["drafter"].append(meta)
        candidates = list(carried)
        if parsed is not None:
            new, rejected = parsed
            record["rejected_questions"] = rejected
            candidates.extend(new)
            self._tried.extend(q for q, _ in new)
        if not candidates:
            record["status"] = "no_valid_split"
            record["reason"] = "the drafter returned no usable question"
            return record
        qs = [(question_id(normalize_question(q)), normalize_question(q)) for q, _ in candidates]
        self._phase(f"cycle {k}/{cfg.k_max}: asking {len(qs)} candidate rule question(s) on "
                    f"{len(fit_seen)} training images")
        self._ask_all(qs, fit_seen, phase="candidates", k=k)
        pairs = [s.pair for s in samples]
        by_q: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
        for image_id, model_id in pairs:
            known = self.store.answers_for(self.images[image_id].key, model_id)
            for qid, _ in qs:
                if qid in known:
                    by_q[qid][(image_id, model_id)] = known[qid]
        settings = boost.GrowSettings(
            max_depth=cfg.boost_depth, reg_lambda=cfg.reg_lambda, gamma=cfg.min_split_loss,
            learning_rate=cfg.learning_rate, min_child_weight=cfg.min_child_weight,
            min_leaf=cfg.min_leaf, alpha=cfg.chance_alpha, n_permutations=cfg.permutations,
            screen_min_yes=cfg.screen_min_yes, screen_min_agreement=cfg.screen_min_agreement)
        n_accepted = int(self.state.get("n_accepted", 0))
        version = f"b{n_accepted + 1}"
        rnd, grown = boost.grow_round(
            candidates, pairs, by_q, grads, area=cfg.area, classes=self.task.classes,
            positive_class=pos, n_models=len(cfg.models), settings=settings,
            seed=f"{cfg.seed}:{k}", version=version, truth=self.truth)
        record["growth"] = grown
        carried_texts = {q for q, _ in carried}
        root_q = (rnd.tree.node("r").question if rnd is not None else None)
        chosen_rows: list[dict[str, Any]] = []
        for row in grown["candidates"]:
            row["carried"] = row["question"] in carried_texts
            quality = drafter_quality.candidate_quality(
                row.get("counts_yes"), row.get("counts_no"), positive_class=pos,
                router_agreement=row.get("router_agreement"))
            row["quality"] = quality
            self._qualities.append(quality)
            tried_row = {
                "question": row["question"], "cycle_k": k, "where": "root",
                "separation": quality["separation"], "n_yes": quality["n_yes"],
                "router_agreement": quality["router_agreement"],
                "outcome": ("chosen, validation gate pending" if row["question"] == root_q
                            else f"rejected: {row.get('reject_reason')}"
                            if not row.get("valid") else "not chosen"),
            }
            self._tried_rows.append(tried_row)
            if row["question"] == root_q:
                chosen_rows.append(tried_row)
        self.state["drafter_quality"] = drafter_quality.hit_rate(self._qualities)
        near = sorted((c for c in grown["candidates"]
                       if not c["valid"] and c["gain"] > 0 and c["n_yes"] and c["n_no"]),
                      key=lambda c: (-c["gain"], c["question_id"]))[: cfg.carry_over]
        rationale_of = dict(candidates)
        carried[:] = [(c["question"], rationale_of.get(c["question"], "")) for c in near]
        record["carry_next"] = [c["question"] for c in near]
        if rnd is None:
            record["status"] = "no_valid_split"
            record["reason"] = "no candidate passed the split guards"
            return record
        rnd.meta.update({"cycle": k, "experiment_id": self.experiment_id})
        candidate = self.model.with_round(rnd, version=version)
        _, after_fit = self._decide_model(candidate, fit_seen)
        record["loss_after"] = boost.log_loss(
            {p: d.margin for p, d in after_fit.items()}, self.truth, positive_class=pos,
            fp_cost=cfg.fp_cost)
        record["round"] = rnd.to_dict()
        candidate.save(self.out_dir / "boost" / f"k{k}.candidate.json")
        self._phase(f"cycle {k}/{cfg.k_max}: gate eval of candidate rule {version}")
        gate = self._gate(self.model, candidate, k=k)
        record.update({key: gate[key] for key in ("gate", "gate_reask") if key in gate})
        record["learned"] = [{
            "kind": "rule", "questions": grown.get("questions", []),
            "weights": grown.get("weights"), "accepted": bool(gate["accept"]),
        }]
        for tried_row in chosen_rows:
            tried_row["outcome"] = ("kept" if gate["accept"]
                                    else "rejected: the validation gate did not accept it")
        if gate["accept"]:
            carried.clear()
            record["carry_next"] = []
            self.model = candidate
            self.model_versions.append((k, candidate))
            self.state["n_accepted"] = n_accepted + 1
            candidate.save(self.out_dir / "boost" / f"{version}.json")
            record["status"] = "accepted"
            record["new_version"] = version
            record["gate_metrics_after"] = gate["gate_metrics_after"]
        else:
            record["status"] = "skipped"
        return record

    # ------------------------------------------------------------------
    # Readouts

    def _validation_readout(self) -> None:  # noqa: D401 - overrides the tree one
        self._validation_open = True
        ids = self.validation_ids
        block: dict[str, Any] = {"n": len(ids), "split": self.plan["validation_split"]}
        self.state["benchmark"] = block
        for tag, model in (("start", self.base_model), ("final", self.model)):
            if tag == "final" and model.fingerprint() == self.base_model.fingerprint():
                block["final"] = block["start"]
                continue
            self._phase(f"benchmark readout: {model.version} on locked "
                        f"{self.plan['validation_split']} ({len(ids)})")
            before = json.loads(json.dumps(self.ledger))
            self._ensure_model_answered(model, ids, phase="validation", k=None,
                                        store=self.validation_store)
            _, decisions = self._decide_model(model, ids, self.validation_store)
            block[tag] = {
                "version": model.version, "fingerprint": model.fingerprint(),
                "n_rounds": model.n_rounds, "n_questions": model.n_questions,
                "metrics": self._model_metrics(decisions, ids),
                "ledger": _ledger_delta(self.ledger, before),
                "traces": self._record_boost_traces(model, ids, self.validation_store,
                                                    role="validation"),
            }
            self._write()
        # Every accepted version is a prefix of the final model, so its
        # benchmark decisions come from answers already paid for.
        trajectory = []
        for k, model in self.model_versions:
            _, decisions = self._decide_model(model, ids, self.validation_store)
            system = self._metrics(decisions, ids).get(exp.SYSTEM_SCORER) or {}
            trajectory.append({"version": model.version, "accepted_at_cycle": k,
                               "n_rounds": model.n_rounds,
                               "system_macro_f1": system.get("macro_f1"),
                               "system_accuracy": system.get("accuracy")})
        block["trajectory"] = trajectory
        self._write()

    # ------------------------------------------------------------------
    # The run

    def _model_info(self, model: boost.BoostedTrees) -> dict[str, Any]:
        return {"version": model.version, "fingerprint": model.fingerprint(),
                "n_rounds": model.n_rounds, "n_questions": model.n_questions,
                "base_score": model.base_score, "threshold": model.threshold}

    def _init_state(self) -> None:
        super()._init_state()
        self.state["schema"] = BOOST_SCHEMA_RUN
        self.state["policy_kind"] = "boosted_trees"
        self.state["base_model"] = self._model_info(self.base_model)
        self.state["current_model"] = self._model_info(self.model)
        self.base_model.save(self.out_dir / "boost" / f"{self.base_model.version}.json")

    def run(self) -> dict[str, Any]:
        cfg = self.config
        self._init_state()
        self._write()
        carried: list[tuple[str, str]] = []
        fit_seen: list[str] = []
        try:
            t_cycle = time.monotonic()
            before = json.loads(json.dumps(self.ledger))
            self._phase(f"cycle 0/{cfg.k_max}: baseline of {self.model.version} on gate "
                        f"({len(self.gate_ids)})")
            self._ensure_model_answered(self.model, self.gate_ids, phase="gate", k=0)
            _, gate_decisions = self._decide_model(self.model, self.gate_ids)
            gate_metrics = self._model_metrics(gate_decisions, self.gate_ids)
            self._record_boost_traces(self.model, self.gate_ids, self.store, role="gate")
            self.state["cycles"].append({
                "k": 0, "kind": "baseline", "status": "baseline",
                "model_before": self.model.version, "model_after": self.model.version,
                "metrics": {"test": gate_metrics},
                "ledger": _ledger_delta(self.ledger, before),
                "wall_s": round(time.monotonic() - t_cycle, 3), "closed_at": _utcnow_iso(),
            })
            self._write()
            for k in range(1, cfg.k_max + 1):
                t_cycle = time.monotonic()
                before = json.loads(json.dumps(self.ledger))
                fresh = sorted(set(self.fit_pool) - set(fit_seen))
                batch = (exp.sample_train_batch(self.fit_pool, set(fit_seen), seed=cfg.seed,
                                                k=k, batch_n=min(cfg.batch_n, len(fresh)))
                         if fresh else [])
                fit_seen.extend(batch)
                cycle: dict[str, Any] = {
                    "k": k, "status": "open", "model_before": self.model.version,
                    "train_ids": batch, "n_fit_seen": len(fit_seen), "metrics": {},
                    "started_at": _utcnow_iso(),
                }
                self.state["cycles"].append(cycle)
                self._phase(f"cycle {k}/{cfg.k_max}: answering {self.model.n_questions} rule "
                            f"question(s) on {len(fit_seen)} training images")
                self._ensure_model_answered(self.model, fit_seen, phase="fit", k=k)
                samples, decisions = self._decide_model(self.model, fit_seen)
                cycle["metrics"]["train"] = self._model_metrics(decisions, fit_seen)
                attempt = self._attempt_round(k, fit_seen, samples, decisions, carried)
                cycle["round"] = attempt
                if attempt["status"] == "accepted":
                    gate_metrics = attempt.pop("gate_metrics_after")
                    cycle["status"] = "accepted"
                    cycle["n_accepted"] = 1
                    self._phase(f"cycle {k}/{cfg.k_max}: ACCEPTED rule -> {self.model.version}")
                else:
                    cycle["status"] = ("skipped" if attempt["status"] == "skipped"
                                       else "no_split_candidate")
                    cycle["n_accepted"] = 0
                    self._phase(f"cycle {k}/{cfg.k_max}: no rule added "
                                f"({attempt.get('reason') or attempt['status']})")
                cycle["model_after"] = self.model.version
                cycle["metrics"]["test"] = gate_metrics
                cycle["ledger"] = _ledger_delta(self.ledger, before)
                cycle["cost_usd"] = cycle["ledger"]["cost_usd"]
                cycle["wall_s"] = round(time.monotonic() - t_cycle, 3)
                cycle["closed_at"] = _utcnow_iso()
                self.state["current_model"] = self._model_info(self.model)
                self._write()
            self.state["growth_finished_at"] = _utcnow_iso()
            if self.model.fingerprint() != self.base_model.fingerprint():
                self._record_boost_traces(self.model, self.gate_ids, self.store, role="gate")
            if cfg.validation_final:
                self._validation_readout()
            self.state["status"] = "completed"
        except BudgetExceeded as exc:
            self.state["status"] = "stopped_budget"
            self.state["error"] = str(exc)
            self._log(str(exc))
        except RouterFailing as exc:
            self.state["status"] = "stopped_router_errors"
            self.state["error"] = str(exc)
            self._log(str(exc))
        except Exception as exc:  # noqa: BLE001 - finalize state, keep artifacts
            self.state["status"] = "failed"
            self.state["error"] = f"{type(exc).__name__}: {exc}"[:600]
            self._log(f"FAILED: {self.state['error']}")
        if self.state["cycles"] and self.state["cycles"][-1].get("status") == "open":
            self.state["cycles"][-1]["status"] = self.state["status"]
            self.state["cycles"][-1]["closed_at"] = _utcnow_iso()
        self.state["finished_at"] = _utcnow_iso()
        self.state["wall_s"] = round(time.monotonic() - self._t0, 3)
        self.state["current_model"] = self._model_info(self.model)
        self.model.save(self.out_dir / "boost.final.json")
        policy = self.out_dir / "policy"
        policy.mkdir(parents=True, exist_ok=True)
        (policy / f"{cfg.area}.boost.md").write_text(self.model.render_markdown() + "\n",
                                                     encoding="utf-8")
        self.state["summary"] = self._summary()
        self.state["phase"] = (
            f"{self.state['status']}: {self.state['summary']['n_accepted']} accepted rule(s) "
            f"in {max(0, len(self.state['cycles']) - 1)} cycle(s), "
            f"{self.base_model.version} -> {self.model.version}")
        self._write()
        return self.state

    def _summary(self) -> dict[str, Any]:
        cycles = self.state.get("cycles", [])

        def _system(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
            return dict((metrics or {}).get(exp.SYSTEM_SCORER) or {})

        start = _system(cycles[0]["metrics"].get("test")) if cycles else {}
        final = _system(cycles[-1]["metrics"].get("test")) if cycles else {}
        return {
            "policy_kind": "boosted_trees",
            "n_cycles": max(0, len(cycles) - 1),
            "n_accepted": sum(c.get("n_accepted", 0) for c in cycles[1:]),
            "base_model": self._model_info(self.base_model),
            "final_model": self._model_info(self.model),
            "gate_macro_f1_start": start.get("macro_f1"),
            "gate_macro_f1_final": final.get("macro_f1"),
            "gate_accuracy_start": start.get("accuracy"),
            "gate_accuracy_final": final.get("accuracy"),
            "cost_usd_total": self.cost_total,
            "ledger": _ledger_delta(self.ledger, _blank_ledger()),
            "wall_s": self.state.get("wall_s"),
        }


def _auc(scored: Sequence[tuple[bool, float]]) -> float | None:
    """Area under the ROC curve of the margins (ties count half)."""
    pos = [s for y, s in scored if y]
    neg = [s for y, s in scored if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return round(wins / (len(pos) * len(neg)), 6)


def boost_experiment_root(repo_root: Path | str) -> Path:
    """Boost runs sit next to tree runs; ``policy_kind`` tells them apart."""
    return Path(repo_root) / "data" / "tree-experiments"


__all__ = ["BOOST_SCHEMA_RUN", "BoostConfig", "BoostCrank", "boost_experiment_root"]

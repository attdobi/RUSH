"""The soft gate: a drop in validation log loss, beyond chance, with recall and
FPR kept as guardrails. An OPTION for the boosted tree arm only.

Attila decided on 2026-12-20 (14:08 UTC, "Hard gate for sure. Only allow
regression in one dimension", then "Both tree and Kg"): the hard recall/FPR
rule (``pipeline.experiment.recall_fpr_rule``) is the gate for the tree, the
boosted tree and the knowledge graph. Under it recall or FPR must strictly
improve and only the other may get worse, within its tolerance.

``--boost-gate soft`` stays available for comparison. It reads the same
validation (gate) images through a per-image score:

* **guardrails**: recall and FPR each within their tolerance of the current
  model and of the run's start (the hard rule's ``recall_ok``, ``fpr_ok`` and
  anchor), at most one of the two worse than before the round (his
  one-dimension rule), and no more images right-to-wrong than wrong-to-right;
* **improvement**: the mean per-image log loss falls, and the images whose
  loss fell outnumber those whose loss rose with a one-sided sign test
  p <= ``alpha`` (images that did not move are left out).

The knowledge graph loop has no soft option. The design note is
``docs/DESIGN-impurity-guided-growth.md``.
"""
from __future__ import annotations

from typing import Any, Mapping

from pipeline.experiment import sign_test_p

GATE_STYLES = ("hard", "soft")  # soft: --boost-gate only
DEFAULT_GATE_STYLE = "hard"     # every arm, since 2026-12-20 14:08 UTC


def loss_drop_check(
    loss_before: Mapping[str, float],
    loss_after: Mapping[str, float],
    *,
    alpha: float,
    min_loss_gain: float = 0.0,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Did the per-image loss fall beyond chance on the images both sides scored?

    ``weights`` (per image, default 1) turn the means into weighted means,
    so a weighted loss stays comparable with the boosted arm's ``log_loss``.
    """
    common = sorted(set(loss_before) & set(loss_after))
    better = [i for i in common if loss_after[i] < loss_before[i] - 1e-9]
    worse = [i for i in common if loss_after[i] > loss_before[i] + 1e-9]
    w = {i: float((weights or {}).get(i, 1.0)) for i in common}
    total_w = sum(w.values())
    lb = sum(loss_before[i] * w[i] for i in common) / total_w if total_w else None
    la = sum(loss_after[i] * w[i] for i in common) / total_w if total_w else None
    p = sign_test_p(len(better), len(worse))
    gain = (lb - la) if lb is not None and la is not None else None
    ok = gain is not None and gain > min_loss_gain and p <= alpha + 1e-9
    return {
        "loss_before": None if lb is None else round(lb, 6),
        "loss_after": None if la is None else round(la, 6),
        "loss_gain": None if gain is None else round(gain, 6),
        "n_common": len(common),
        "n_better": len(better), "n_worse": len(worse), "sign_p": round(p, 6),
        "alpha": alpha, "min_loss_gain": min_loss_gain, "pass": ok,
        "better_ids": better, "worse_ids": worse,
    }


def combine_with_guardrails(soft: dict[str, Any], rule: Mapping[str, Any] | None,
                            comparison: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    """The soft gate's verdict: loss drop AND recall/FPR guardrails AND no net
    bad flips. Returns ``(pass, soft)`` with the reason written into ``soft``."""
    rule = rule or {}
    flips = comparison.get("flips") or {}
    no_net_bad = int(flips.get("bad") or 0) <= int(flips.get("good") or 0)
    guards = bool(rule.get("recall_ok") and rule.get("fpr_ok")
                  and (rule.get("anchor") or {}).get("ok", True))
    one_dim = not both_rates_worse(comparison)
    reasons = []
    if not soft.get("pass"):
        reasons.append(
            f"gate log loss {soft.get('loss_before')} -> {soft.get('loss_after')} "
            f"({soft.get('n_better')} images better, {soft.get('n_worse')} worse, "
            f"sign test p {float(soft.get('sign_p') or 1.0):.3f})")
    if not guards:
        reasons.append("recall or FPR past its tolerance (now or against the start)")
    if not one_dim:
        reasons.append("recall fell and FPR rose in the same round (only one may get worse)")
    if not no_net_bad:
        reasons.append(f"more images went right to wrong ({flips.get('bad')}) "
                       f"than wrong to right ({flips.get('good')})")
    soft["guardrails_ok"] = guards
    soft["one_rate_worse_at_most"] = one_dim
    soft["no_net_bad_flips"] = no_net_bad
    soft["reason"] = ("; ".join(reasons) if reasons else
                      "gate log loss fell beyond chance with recall and FPR "
                      "within their tolerances, at most one of them worse")
    return bool(guards and one_dim and no_net_bad and soft.get("pass")), soft


def both_rates_worse(comparison: Mapping[str, Any], eps: float = 1e-9) -> bool:
    """Recall fell AND FPR rose between the two versions (rates as compared)."""
    try:
        rb, ra = float(comparison["recall_before"]), float(comparison["recall_after"])
        fb, fa = float(comparison["fpr_before"]), float(comparison["fpr_after"])
    except (KeyError, TypeError, ValueError):
        return False
    return ra < rb - eps and fa > fb + eps


__all__ = [
    "DEFAULT_GATE_STYLE",
    "both_rates_worse",
    "GATE_STYLES",
    "combine_with_guardrails",
    "loss_drop_check",
]

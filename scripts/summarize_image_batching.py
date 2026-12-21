"""Reconstruct aggregate measurements from the four local GenAI KG runs.

No providers or writes. Use a directory with design.json, gate-only.jsonl and
pass-0.json through pass-3.json (run_id, size, repeat, seconds, index),
and probe.json for the separate cache check.
The design pins the model IDs, policy digest, sample order and split fingerprint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR, DEFAULT_RUNS_ROOT, is_valid_run_id
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.runner import _mixed_order
from pipeline.web import study

MODELS = (study.LUNA, study.GEMINI, study.HAIKU)
ORDER = (10, 20, 20, 10)
POS, NEG = "gen_ai", "not_gen_ai"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def counts(truth, guesses):
    return dict(
        correct=sum(guesses.get(k) == y for k, y in truth.items()),
        caught=sum(guesses.get(k) == POS and y == POS for k, y in truth.items()),
        false_alarms=sum(guesses.get(k) == POS and y == NEG for k, y in truth.items()),
        unanswered=sum(guesses.get(k) not in (POS, NEG) for k in truth),
    )


def majority(truth, votes):
    result = {}
    for key in truth:
        for label in (POS, NEG):
            if sum(row.get(key) == label for row in votes.values()) >= 2:
                result[key] = label
    return result


def paired(truth, a, b):
    both = [k for k in truth if a.get(k) in (POS, NEG) and b.get(k) in (POS, NEG)]
    return dict(
        both_answered=len(both),
        fixed=sum(a[k] != truth[k] == b[k] for k in both),
        broken=sum(a[k] == truth[k] != b[k] for k in both),
    )


def sensitivity(truth, a, b):
    shared = {k: y for k, y in truth.items() if a.get(k) in (POS, NEG) and b.get(k) in (POS, NEG)}
    return dict(positives=sum(v == POS for v in shared.values()),
                negatives=sum(v == NEG for v in shared.values()),
                at_10=counts(shared, a), at_20=counts(shared, b))


def uncertainty(truth, pairs, draws=10000):
    """Resample whole 20-image groups. Preserve each pair and both readings.

    These descriptive percentile ranges use only ten blocks. They do not
    establish equivalence, independence by source or population performance.
    """
    ids = list(truth)
    require(len(ids) == 200, "expected ten matched blocks")
    blocks = []
    for i in range(0, len(ids), 20):
        block = ids[i:i + 20]
        def terms(label):
            keys = [k for k in block if truth[k] == label]
            delta = sum(int(b.get(k) == POS) - int(a.get(k) == POS)
                        for k in keys for a, b in pairs)
            return delta, len(keys) * len(pairs)
        blocks.append((terms(POS), terms(NEG)))
    rng = random.Random(42)
    results = [[], []]
    for _ in range(draws):
        sample = rng.choices(blocks, k=len(blocks))
        for j in (0, 1):
            denom = sum(x[j][1] for x in sample)
            if denom:
                results[j].append(100 * sum(x[j][0] for x in sample) / denom)
    def interval(values):
        values.sort()
        return [round(values[int(p * (len(values) - 1))], 2) for p in (0.025, 0.975)]
    return {"recall_points": interval(results[0]), "fpr_points": interval(results[1])}


def read_pass(meta, truth, hashes, runs_root=DEFAULT_RUNS_ROOT):
    rid, width = meta["run_id"], meta["size"]
    require(is_valid_run_id(rid), "invalid run ID")
    path = runs_root / rid
    m = json.loads((path / "run_manifest.json").read_text())
    require(m["run_id"] == rid and m["area"] == "Generative_AI" and m["split"] == "dev_golden"
            and m["policy_version"] == "v0.1" and m["batch_order"] == "mixed"
            and m["batch_size"] == width and not m.get("batch_size_overrides")
            and m["concurrency"] == 4 and not m["dry_run"] and not m.get("label_cache")
            and m["finished_at"] and not m.get("compressed_policy_models")
            and len(m["sample_ids"]) == len(truth) and set(m["sample_ids"]) == set(truth)
            and {x["model_id"] for x in m["models"]} == set(MODELS), "incompatible pass")
    votes = {model: {} for model in MODELS}
    for row in map(json.loads, (path / "label_votes.jsonl").read_text().splitlines()):
        key, model = row["image_id"], row["model_id"]
        require(key in truth and key not in votes[model] and row["label"] in (POS, NEG)
                and not row.get("label_cache"), "invalid or repeated vote")
        actual = row["prepared_image_sha256"]
        require(actual and hashes.setdefault(key, actual) == actual, "input image changed")
        votes[model][key] = row["label"]
    votes["panel"] = majority(truth, votes)
    batches = defaultdict(lambda: defaultdict(set))
    costs = Counter()
    reported = defaultdict(set)
    for row in map(json.loads, (path / "costs.jsonl").read_text().splitlines()):
        model, key = row["model_id"], row["image_id"]
        require(key in truth and model in MODELS and row["run_id"] == rid, "foreign cost")
        require(all(isinstance(row.get(k), int) and row[k] >= 0
                    for k in ("input_tokens", "output_tokens"))
                and math.isfinite(row["cost_usd"]) and row["cost_usd"] >= 0, "incomplete cost")
        batches[model][row["batch_index"]].add(key)
        costs[model] += row["cost_usd"]
        for name in ("cached_input_tokens", "cache_creation_input_tokens"):
            if row.get(name) is not None:
                reported[model].add(name)
    ids = list(truth)
    expected = [set(ids[i:i + width]) for i in range(0, len(ids), width)]
    timing = {v["model_id"]: v for v in m["per_model_timing"]["per_model"]}
    rows = []
    for model, labels in votes.items():
        result = dict(model=model, **counts(truth, labels))
        result["unanswered_ai"] = sum(t == POS and k not in labels for k, t in truth.items())
        result["unanswered_real"] = sum(t == NEG and k not in labels for k, t in truth.items())
        if model == "panel":
            result.update(requests=None, cached_tokens=None, write_tokens=None,
                          cost_usd=None, seconds=None)
        else:
            c = m["cost"]["per_model"][model]
            require([g for _, g in sorted(batches[model].items())] == expected,
                    "different grouping or missing charges")
            require(c["request_size_histogram"] == {str(width): c["physical_requests"]}
                    and c["physical_requests"] >= len(expected) and c["priced_images"] == len(ids)
                    and math.isclose(costs[model], c["total_cost_usd"]), "request audit mismatch")
            result.update(
                requests=c["physical_requests"], seconds=timing[model]["active_elapsed_s"],
                cached_tokens=(c["total_cached_input_tokens"]
                               if "cached_input_tokens" in reported[model] else None),
                write_tokens=(c["total_cache_write_tokens"]
                              if "cache_creation_input_tokens" in reported[model] else None),
                cost_usd=round(costs[model], 9),
                input_tokens=c["total_input_tokens"], output_tokens=c["total_output_tokens"],
            )
        rows.append(result)
    require(math.isclose(sum(costs.values()), m["cost"]["total_cost_usd"]), "cost mismatch")
    public = dict(run_id=rid, size=width, repeat=meta["repeat"], seconds=meta["seconds"],
                  cost_usd=round(sum(costs.values()), 9), rows=rows)
    return public, votes, (m["models"], m["prompt_version"], m["image_prep"])


def cache_check(path, truth):
    """The follow-up uses fresh groups, is sequential and contributes no quality scores."""
    probe = json.loads(path.read_text())
    rid = probe["run_id"]
    require(is_valid_run_id(rid) and probe["model"] == study.LUNA
            and probe["mode"] == "explicit", "unexpected probe")
    folder = DEFAULT_RUNS_ROOT / rid
    manifest = json.loads((folder / "run_manifest.json").read_text())
    ids = set(manifest["sample_ids"])
    require(len(ids) == 30 and ids <= truth.keys() and manifest["split"] == "dev_golden"
            and manifest["batch_size"] == 10 and manifest["concurrency"] == 1
            and not manifest["dry_run"] and not manifest.get("label_cache")
            and manifest["totals"]["completed_calls"] == 30
            and manifest["cost"]["per_model"][study.LUNA]["request_size_histogram"] == {"10": 3},
            "unexpected scope of cache check")
    groups = defaultdict(Counter)
    images = defaultdict(set)
    keys = ("input_tokens", "cached_input_tokens", "cache_creation_input_tokens", "output_tokens", "cost_usd")
    for row in map(json.loads, (folder / "costs.jsonl").read_text().splitlines()):
        require(row["model_id"] == study.LUNA and row["image_id"] in ids, "unknown source")
        i = row["batch_index"]
        images[i].add(row["image_id"])
        groups[i].update({k: row[k] for k in keys})
    require(len(groups) == 3 and all(len(g) == 10 for g in images.values())
            and set.union(*images.values()) == ids, "expected three distinct groups")
    for group in groups.values():
        group["cost_usd"] = round(group["cost_usd"], 9)
    return dict(run_id=rid, model=study.LUNA, n=30, request_size=10, mode="explicit",
                concurrency=1, cost_usd=round(manifest["cost"]["total_cost_usd"], 9),
                groups=[dict(groups[k]) for k in sorted(groups)])


def summarize(directory):
    design = json.loads((directory / "design.json").read_text())
    records = _mixed_order(load_records(directory / "gate-only.jsonl"))
    truth = {r.sample_id: r.sme_label for r in records}
    split = study.load_split_plan(study.PLAN)
    require(len(records) == 200 and Counter(truth.values()) == {POS: 100, NEG: 100}
            and all(r.split == "dev_golden" for r in records)
            and split["development_only"] and set(split["gate_ids"]) == set(truth)
            and not (set(truth) & set(split["fit_ids"] + split["validation_ids"]))
            and split["fingerprint"] == design["plan"] == study.FINGERPRINT
            and design["order"] == digest("\n".join(truth))
            and design["policy"] == digest(load_policy_markdown(DEFAULT_POLICY_GRAPH_DIR))
            and design["models"] == list(MODELS) and design["sequence"] == list(ORDER),
            "wrong split, policy, models or order")
    passes, predictions, hashes = [], {}, {}
    settings = None
    for i, size in enumerate(ORDER):
        r = 1 + i // 2
        meta = json.loads((directory / f"pass-{i}.json").read_text())
        require((meta["repeat"], meta["size"], meta["index"]) == (r, size, i)
                and math.isfinite(meta["seconds"]) and meta["seconds"] > 0, "wrong schedule")
        item, preds, runtime = read_pass(meta, truth, hashes)
        require(settings is None or settings == runtime, "judge settings changed")
        settings = runtime
        predictions[r, size] = preds
        passes.append(item)
    require(len({p["run_id"] for p in passes}) == 4 and len(set(hashes.values())) == 200,
            "duplicate run or prepared image")
    models = (*MODELS, "panel")
    pairs = [dict(repeat=r, rows=[dict(model=m, **paired(truth, predictions[r, 10][m],
                                                         predictions[r, 20][m])) for m in models])
             for r in (1, 2)]
    for pair in pairs:
        idx = pair["repeat"]
        for row in pair["rows"]:
            model = row["model"]
            row["common"] = sensitivity(truth, predictions[idx, 10][model], predictions[idx, 20][model])
    variability = {str(n): {m: paired(truth, predictions[1, n][m], predictions[2, n][m])
                            for m in models} for n in (10, 20)}
    intervals = {m: uncertainty(truth, [(predictions[r, 10][m], predictions[r, 20][m])
                                        for r in (1, 2)]) for m in models}
    return dict(schema="rush.image-batching/1", area="Generative_AI", policy="v0.1",
                n=200, positives=100, negatives=100, passes=passes, paired=pairs,
                same_size_repeat=variability, uncertainty_95=intervals,
                cache_check=cache_check(directory / "probe.json", truth),
                rates="All scheduled positives and negatives. For incomplete panels see paired.common.",
                panel="At least two matching votes from the fixed three. No tie fallback.",
                seconds="Whole pass by wall clock. Per judge from first request start to last reply.",
                cache="The four passes used the implicit Luna cache. The sequential cache check "
                "used the new explicit policy boundary. No answer reuse.",
                uncertainty_method="20 minus 10, percentage points. Paired bootstrap of ten "
                "20-image blocks with nested groups and both repeats intact. 10,000 draws, seed 42.",
                study={k: design[k] for k in ("revision", "plan", "order", "prefix", "concurrency", "rule")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--takeaway", default="")
    args = parser.parse_args()
    print(json.dumps(dict(summarize(args.directory), takeaway=args.takeaway),
                     indent=2, allow_nan=False))

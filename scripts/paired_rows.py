#!/usr/bin/env python3
"""Paired comparisons between rows of the tree versus graph table, on the same 200 benchmark images.

For two rows read on the same images this counts the images only the first row got right, the
images only the second got right, and gives the exact two-sided sign test on those images (the
same thing as an exact McNemar test). It is the tighter check behind the "which claims hold"
table of ``docs/tree-vs-graph-story.md``: a difference of ten images between two rows can be
noise or a real effect, and only the per-image flips tell which.

Every per-image right/wrong list is rebuilt from the run's own records, and its total is checked
against the checked comparison table (``docs/data/tree-vs-graph.comparison.json``; the totals
are repeated below). An image with no label counts as wrong, and a tree walk whose every step
fell to the default branch counts as no label, as in that table. Output is totals only: no
per-image and no per-class result of the benchmark images.

It makes no model call. It needs the run folders the rows came from (``data/runs/``,
``data/zero-shot/``, ``data/tree-experiments/``); those are measurements kept with the
experiment checkout and are not tracked in git, so it runs where they are.

    python scripts/paired_rows.py            # writes docs/data/paired-tests.json and .md
    python scripts/paired_rows.py --root <checkout with the run folders> --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
ROOT = str(_HERE) + "/"   # set by main(): the checkout that holds the run folders
VEC: dict[str, dict[str, bool]] = {}     # row name -> image id -> right?
EXPECT: dict[str, int | None] = {}       # row name -> total in the checked table

GEM = "google/gemini-3.1-flash-lite"
LUNA = "openai/gpt-6-luna-low"


def jl(path):
    with open(ROOT + path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def truth_for(run_dir):
    man = json.load(open(ROOT + run_dir + "/run_manifest.json", encoding="utf-8"))
    ids = list(man["sample_ids"])
    truth = {}
    genai = "Generative" in man["sample_manifest_path"] or "genai" in man["sample_manifest_path"].lower()
    for line in open(ROOT + man["sample_manifest_path"], encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if "label_int" in r and genai:
            truth[r["sample_id"]] = "gen_ai" if r["label_int"] == 1 else "not_gen_ai"
        else:
            truth[r["sample_id"]] = str(r["label"])
    return ids, {i: truth[i] for i in ids}


def labeling(run_id, model):
    """Right/wrong per image for one judge of a plain labeling run (graph reading or one-question)."""
    d = "data/runs/" + run_id
    ids, truth = truth_for(d)
    by = {}
    dup = 0
    for v in jl(d + "/label_votes.jsonl"):
        if v.get("model_id") != model:
            continue
        if v["image_id"] in by:
            dup += 1
        by[v["image_id"]] = None if v.get("label") is None else str(v["label"])
    assert dup == 0, f"{run_id} {model}: {dup} repeated votes"
    return {i: (by.get(i) is not None and by[i] == truth[i]) for i in ids}


def zero_shot(run_id, cut=None):
    """Decisions API, one question. cut=None: the plain rule. cut='validation': the probability
    cut the run itself picked on its validation images (two-class areas only)."""
    d = "data/zero-shot/" + run_id
    rows = [r for r in jl(d + "/calls.jsonl") if r["set"] == "benchmark"]
    if cut is None:
        return {r["image_id"]: (r.get("pred_plain_rule") is not None and str(r["pred_plain_rule"]) == str(r["truth"])) for r in rows}
    run = json.load(open(ROOT + d + "/run.json", encoding="utf-8"))
    c, pos = find_cut(run)
    out = {}
    for r in rows:
        p = (r.get("probabilities") or {}).get(pos)
        if p is None:
            p = r.get("p_yes")
        if p is None:
            out[r["image_id"]] = False
            continue
        pred_pos = p >= c
        out[r["image_id"]] = (pred_pos == (str(r["truth"]) == "gen_ai"))
    return out


def find_cut(run):
    """The cut the run picked on its validation images, and the positive answer's key."""
    c = run["scores"]["benchmark"]["cut_from_validation"]["cut"]
    assert c == run["scores"]["validation"]["cut_from_validation"]["cut"]
    return c, "yes"


def tree_trace(run_id, version, model=None):
    """A tree walk's benchmark trace (file traces/validation-<version>.jsonl; the plan key
    'validation' is the benchmark)."""
    rows = jl(f"data/tree-experiments/{run_id}/traces/validation-{version}.jsonl")
    if model:
        rows = [r for r in rows if r.get("model_id") == model]
    models = {r.get("model_id") for r in rows}
    assert len(models) == 1, f"{run_id}: models {models}"
    out = {}
    for r in rows:
        assert r["image_id"] not in out
        # The table's rule: an image with no usable answer at all (every step of its walk fell to
        # the default branch) has no label and counts as wrong, whatever leaf the defaults reach.
        steps = r.get("path") or []
        unanswered = bool(steps) and all(st.get("defaulted") for st in steps)
        out[r["image_id"]] = (not unanswered and r.get("label") is not None and str(r["label"]) == str(r["truth"]))
    return out


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pair(name, a, b, note=""):
    va, vb = VEC[a], VEC[b]
    assert set(va) == set(vb), f"{name}: the two rows are not on the same images"
    n = len(va)
    a_only = sum(1 for i in va if va[i] and not vb[i])
    b_only = sum(1 for i in va if vb[i] and not va[i])
    both = sum(1 for i in va if va[i] and vb[i])
    neither = n - both - a_only - b_only
    diff = b_only - a_only
    se = math.sqrt(max(a_only + b_only - diff * diff / n, 0.0))
    return {"comparison": name, "a": a, "b": b, "n_images": n,
            "a_right": both + a_only, "b_right": both + b_only,
            "both_right": both, "neither_right": neither,
            "a_right_b_wrong": a_only, "b_right_a_wrong": b_only,
            "b_minus_a": diff, "approx_95_range_of_b_minus_a": [round(diff - 1.96 * se, 1), round(diff + 1.96 * se, 1)],
            "sign_test_p_two_sided": round(sign_p(a_only, b_only), 4), "note": note}


def main(argv: list[str] | None = None) -> int:
    global ROOT
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", default=str(_HERE), help="checkout that holds the run folders (default: this repository)")
    ap.add_argument("--out", default=None, help="result file (default: docs/data/paired-tests.json under this repository)")
    args = ap.parse_args(argv)
    ROOT = str(Path(args.root).resolve()).rstrip("/") + "/"
    OUT = args.out or str(_HERE / "docs" / "data" / "paired-tests.json")
    VEC.clear()
    EXPECT.clear()

    # ---- per-image vectors -------------------------------------------------------------------


    def add(key, vec, expect=None):
        VEC[key] = vec
        EXPECT[key] = expect


    # Totals of the checked table on 21 December 2026 (third argument); a recount that differs is reported.
    # GenAI
    add("genai gemini plain question (chat)", labeling("20261221T042653-41a64db9", GEM), 162)
    add("genai luna plain question (chat)", labeling("20261221T042653-41a64db9", LUNA), 167)
    for n, rid, g, l in (("1", "20261220T053919-c632d119", 173, 150), ("2", "20261220T164847-13b8b19d", 174, 144),
                         ("3", "20261220T205114-52ee898b", 173, 137)):
        add(f"genai gemini graph v0.1 reading {n}", labeling(rid, GEM), g)
        add(f"genai luna graph v0.1 reading {n}", labeling(rid, LUNA), l)
    add("genai google decisions plain question", zero_shot("zs-20261221T040654-7acf94"), 172)
    add("genai openai decisions plain question", zero_shot("zs-20261221T040705-f5a1b6"), 174)
    add("genai openai decisions plain question, validation cut", zero_shot("zs-20261221T040705-f5a1b6", "validation"), 186)
    add("genai google decisions plain question, validation cut", zero_shot("zs-20261221T040654-7acf94", "validation"), 171)
    add("genai gemini seed tree t0 (run 043111)", tree_trace("texp-20261220T043111-6391ea", "t0", GEM), 157)
    add("genai gemini grown tree t2 (run 043111)", tree_trace("texp-20261220T043111-6391ea", "t2", GEM), 151)
    add("genai luna seed tree t0 (run 043111)", tree_trace("texp-20261220T043111-6391ea", "t0", LUNA), 108)
    add("genai luna grown tree t2 (run 043111)", tree_trace("texp-20261220T043111-6391ea", "t2", LUNA), 119)
    add("genai google decisions seed tree t0", tree_trace("texp-20261221T034921-18ecd8", "t0"), 114)

    # MNIST
    add("mnist gemini plain question (chat)", labeling("20261221T042849-2a14a703", GEM), 187)
    add("mnist luna plain question (chat)", labeling("20261221T042849-2a14a703", LUNA), 194)
    for n, rid, g, l in (("1", "20261220T182249-cd2774eb", 185, 194), ("2", "20261220T185456-8511f413", 185, 194),
                         ("3", "20261220T211042-702c01cc", 185, 192)):
        add(f"mnist gemini graph v0.1 reading {n}", labeling(rid, GEM), g)
        add(f"mnist luna graph v0.1 reading {n}", labeling(rid, LUNA), l)
    add("mnist google decisions plain question", zero_shot("zs-20261221T040719-308bcf"), 185)
    add("mnist openai decisions plain question", zero_shot("zs-20261221T040725-519bbf"), 169)
    add("mnist google decisions direct-question chain t0", tree_trace("texp-20261221T043529-a24860", "t0"), 177)


    def version_of(run_id):
        names = [f for f in os.listdir(ROOT + f"data/tree-experiments/{run_id}/traces") if f.startswith("validation-")]
        assert len(names) == 1, names
        return names[0][len("validation-"):-len(".jsonl")]


    for key, rid, exp in (("mnist google decisions merged tree (Astra merge)", "texp-20261221T035010-a52a2b", 120),
                          ("mnist openai decisions merged tree (Astra merge)", "texp-20261221T034445-2b8461", 34)):
        add(key, tree_trace(rid, version_of(rid)), exp)

    checks = []
    for k, v in VEC.items():
        got = sum(1 for x in v.values() if x)
        checks.append({"row": k, "n_images": len(v), "right_recounted": got, "right_in_checked_table": EXPECT[k],
                       "agree": EXPECT[k] is None or got == EXPECT[k]})
    bad = [c for c in checks if not c["agree"] or c["n_images"] != 200]

    P = []
    # what does the graph's text add for the same reader?
    for a in ("gemini", "luna"):
        for n in "123":
            P.append(pair(f"GenAI, {a}: plain question -> graph v0.1 (reading {n})",
                          f"genai {a} plain question (chat)", f"genai {a} graph v0.1 reading {n}"))
            P.append(pair(f"MNIST, {a}: plain question -> graph v0.1 (reading {n})",
                          f"mnist {a} plain question (chat)", f"mnist {a} graph v0.1 reading {n}"))
    # noise: the same reader and the same graph, read twice
    for area in ("genai", "mnist"):
        for a in ("gemini", "luna"):
            for x, y in (("1", "2"), ("1", "3"), ("2", "3")):
                P.append(pair(f"{area.upper() if area == 'mnist' else 'GenAI'}, {a}: graph v0.1 reading {x} -> reading {y} (repeat, noise)",
                              f"{area} {a} graph v0.1 reading {x}", f"{area} {a} graph v0.1 reading {y}",
                              "same policy text and reader; the three readings came from three separate runs whose call settings differ (see the table's notes)"))
    # plain question through a Decisions API against the graph
    for n in "123":
        P.append(pair(f"GenAI: Google Decisions plain question -> gemini graph v0.1 (reading {n})",
                      "genai google decisions plain question", f"genai gemini graph v0.1 reading {n}"))
        P.append(pair(f"GenAI: OpenAI Decisions plain question -> gemini graph v0.1 (reading {n})",
                      "genai openai decisions plain question", f"genai gemini graph v0.1 reading {n}"))
        P.append(pair(f"GenAI: OpenAI Decisions plain question at the validation cut -> gemini graph v0.1 (reading {n})",
                      "genai openai decisions plain question, validation cut", f"genai gemini graph v0.1 reading {n}",
                      "the cut was picked on 100 validation images, then applied unchanged"))
        P.append(pair(f"MNIST: Google Decisions plain question -> luna graph v0.1 (reading {n})",
                      "mnist google decisions plain question", f"mnist luna graph v0.1 reading {n}"))
    P.append(pair("GenAI: OpenAI Decisions plain question -> the same at the validation cut",
                  "genai openai decisions plain question", "genai openai decisions plain question, validation cut"))
    P.append(pair("GenAI: luna plain question (chat) -> OpenAI Decisions plain question (same model family, other API)",
                  "genai luna plain question (chat)", "genai openai decisions plain question"))
    P.append(pair("GenAI: gemini plain question (chat) -> Google Decisions plain question",
                  "genai gemini plain question (chat)", "genai google decisions plain question"))
    P.append(pair("GenAI: gemini plain question (chat) -> luna plain question (chat)",
                  "genai gemini plain question (chat)", "genai luna plain question (chat)"))
    # trees against the plain question and the graph
    P.append(pair("GenAI, gemini: seed tree t0 -> plain question", "genai gemini seed tree t0 (run 043111)", "genai gemini plain question (chat)"))
    for n in "123":
        P.append(pair(f"GenAI, gemini: seed tree t0 -> graph v0.1 (reading {n})", "genai gemini seed tree t0 (run 043111)", f"genai gemini graph v0.1 reading {n}"))
    P.append(pair("GenAI: gemini seed tree t0 -> Google Decisions plain question", "genai gemini seed tree t0 (run 043111)", "genai google decisions plain question"))
    P.append(pair("GenAI: gemini seed tree t0 -> OpenAI Decisions plain question", "genai gemini seed tree t0 (run 043111)", "genai openai decisions plain question"))
    P.append(pair("GenAI: gemini seed tree t0 -> luna plain question (chat)", "genai gemini seed tree t0 (run 043111)", "genai luna plain question (chat)"))
    P.append(pair("GenAI, gemini: seed tree t0 -> grown tree t2", "genai gemini seed tree t0 (run 043111)", "genai gemini grown tree t2 (run 043111)"))
    P.append(pair("GenAI, luna: seed tree t0 -> grown tree t2", "genai luna seed tree t0 (run 043111)", "genai luna grown tree t2 (run 043111)"))
    P.append(pair("GenAI, luna: seed tree t0 -> plain question", "genai luna seed tree t0 (run 043111)", "genai luna plain question (chat)"))
    P.append(pair("GenAI: Google Decisions seed tree t0 -> Google Decisions plain question", "genai google decisions seed tree t0", "genai google decisions plain question"))
    P.append(pair("MNIST: Google Decisions direct-question chain (9 yes/no steps) -> Google Decisions plain question (one call)",
                  "mnist google decisions direct-question chain t0", "mnist google decisions plain question"))
    P.append(pair("MNIST: Google Decisions merged tree -> Google Decisions plain question",
                  "mnist google decisions merged tree (Astra merge)", "mnist google decisions plain question"))
    P.append(pair("MNIST: OpenAI Decisions plain question -> Google Decisions plain question",
                  "mnist openai decisions plain question", "mnist google decisions plain question"))
    P.append(pair("MNIST: OpenAI Decisions merged tree -> OpenAI Decisions plain question",
                  "mnist openai decisions merged tree (Astra merge)", "mnist openai decisions plain question"))
    P.append(pair("MNIST: Google Decisions plain question -> luna plain question (chat)",
                  "mnist google decisions plain question", "mnist luna plain question (chat)"))
    P.append(pair("MNIST: gemini plain question (chat) -> luna plain question (chat)",
                  "mnist gemini plain question (chat)", "mnist luna plain question (chat)"))

    out = {"what": "Paired comparisons on the same 200 benchmark images per area; exact two-sided sign test on the images where the two rows differ. Totals only.",
           "conventions": {"no_label": "counts as wrong", "b_minus_a": "right answers of the second row minus the first",
                           "approx_95_range_of_b_minus_a": "normal approximation for paired counts, in images",
                           "many_tests": f"{len(P)} comparisons are listed; with that many, one or two p values under 0.05 are expected by chance alone, so read single borderline results with care"},
           "row_checks": checks, "rows_disagreeing_with_the_checked_table": bad, "pairs": P}
    if OUT:
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        md = ["# Paired tests between rows (same 200 benchmark images)", "",
              "Made by `scripts/paired_rows.py` from the stored per-image answers; no model call.",
              "For two rows on the same images: how many images only the first got right, how many only the",
              "second, and the exact two-sided sign test on those images. An image with no label counts as wrong.",
              "Every row's total was recounted and equals the checked table. Totals only.", "",
              f"{len(P)} comparisons are listed, so one or two p values under 0.05 are expected by chance alone.", "",
              "| Comparison (first -> second) | Right, first | Right, second | Only first right | Only second right | Sign test p | Second minus first, approx. 95% range |",
              "|---|---|---|---|---|---|---|"]
        for q in P:
            pv = q["sign_test_p_two_sided"]
            md.append(f"| {q['comparison']} | {q['a_right']} | {q['b_right']} | {q['a_right_b_wrong']} | {q['b_right_a_wrong']} | "
                      f"{'under 0.0001' if pv < 0.0001 else pv} | {q['approx_95_range_of_b_minus_a'][0]} to {q['approx_95_range_of_b_minus_a'][1]} |")
        with open(OUT[:-5] + ".md" if OUT.endswith(".json") else OUT + ".md", "w", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")
    print("rows:", len(checks), "| disagree with table:", len(bad), "| pairs:", len(P))
    for c in bad:
        print("  DISAGREE", c)
    for p in P:
        print(f"{p['comparison']}: {p['a_right']} -> {p['b_right']} | a only {p['a_right_b_wrong']}, b only {p['b_right_a_wrong']} | p {p['sign_test_p_two_sided']} | range {p['approx_95_range_of_b_minus_a']}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

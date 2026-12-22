#!/usr/bin/env python3
"""Recompute the tables and figures in docs/RESULTS-2026-12-22.md.

Reads only the public aggregates in ``web/*.json``. No model calls, no private
records, no benchmark labels. Every table in the report sits between
``<!-- table:NAME -->`` and ``<!-- /table -->`` and is written by this script,
as are the two SVG figures beside it::

    python scripts/summarize_december_results.py            # print the tables
    python scripts/summarize_december_results.py --write     # update report and figures
    python scripts/summarize_december_results.py --check     # fail if any is stale
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment import sign_test_p  # noqa: E402

REPORT = ROOT / "docs" / "RESULTS-2026-12-22.md"
LUNA, HAIKU, PANEL = "openai/gpt-6-luna-low", "anthropic/claude-haiku-5-5-low", "panel"
GEMINI = "google/gemini-3.5-flash-lite"
FLIP_ALPHA = 0.10


def load(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "web" / f"{name}.json").read_text(encoding="utf-8"))


def row(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    return next(r for r in rows if r["model"] == model)


# ---- learning runs ---------------------------------------------------------


def graph_runs() -> list[dict[str, Any]]:
    """The twelve knowledge graph runs of 21 and 22 December (UTC), in order."""
    schedules, focused, brief = load("kg-schedules"), load("focused-batches"), load("brief-study")
    runs = [("GenAI", "v0.1, long prompt", r) for r in schedules["runs"]]
    runs.append(("GenAI", "v0.1, long prompt", load("kg-growth")))
    runs += [("GenAI", "v0.1, long prompt", r) for r in focused["arms"]]
    runs += [("GenAI", "v0.1, short prompt", brief["growth"]),
             ("GenAI", "v0.1, short prompt", brief["labels_growth"])]
    runs += [("GenAI", "question only", load(n)) for n in ("cold-start", "cold-wide", "cold-expanded")]
    runs += [("MNIST", "question only", load(n)) for n in ("digit-start", "digit-expanded")]
    return [{"area": area, "start": start, **run_counts(data)} for area, start, data in runs]


def run_counts(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "run": data["run_number"], "id": data["experiment_id"], "cost": data["cost_usd"],
        "stopped": data.get("status") == "stopped", "steps": len(data["steps"]),
        "correct": row(data["start"], PANEL)["correct"],
        "drafts": 0, "scored": 0, "passed": 0, "kept": 0, "edits": [],
    }
    for step in data["steps"]:
        screens = step.get("screens") or [step["training"]]
        out["drafts"] += step.get("attempts", 1)
        out["scored"] += len(screens)
        out["passed"] += sum(bool(s["passed"]) for s in screens)
        out["kept"] += bool(step["kept"])
        if step.get("rows"):
            check = step.get("validation") or {}
            fixed = check.get("fixed", step.get("fixed"))
            lost = check.get("lost", step.get("newly_wrong"))
            out["edits"].append({"step": step["iteration"], "fixed": fixed, "lost": lost,
                                 "p": sign_test_p(fixed, lost)})
    return out


def table_funnel() -> str:
    lines = ["| Dataset · run | Started from | Panel right of 200 at step 0 | Steps | Drafts written | "
             "Passed training | Reached validation | Kept | Cost |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    runs = graph_runs()
    for r in runs:
        note = " (stopped early)" if r["stopped"] else ""
        lines.append(f"| {r['area']} {r['run']}{note} | {r['start']} | {r['correct']} | {r['steps']} | "
                     f"{r['drafts']} | {r['passed']} | {len(r['edits'])} | {r['kept']} | ${r['cost']:.2f} |")
    total = {k: sum(r[k] for r in runs) for k in ("steps", "drafts", "passed", "kept", "cost")}
    lines.append(f"| **Total** | | | **{total['steps']}** | **{total['drafts']}** | **{total['passed']}** | "
                 f"**{sum(len(r['edits']) for r in runs)}** | **{total['kept']}** | **${total['cost']:.2f}** |")
    return "\n".join(lines)


def table_edits() -> str:
    lines = ["| Dataset · run · step | Fixed | Broken | Net | Sign test p |", "|---|---:|---:|---:|---:|"]
    fixed = lost = 0
    for r in graph_runs():
        for e in r["edits"]:
            fixed, lost = fixed + e["fixed"], lost + e["lost"]
            lines.append(f"| {r['area']} {r['run']} · {e['step']} | {e['fixed']} | {e['lost']} | "
                         f"{e['fixed'] - e['lost']:+d} | {e['p']:.2f} |")
    lines.append(f"| **All** | **{fixed}** | **{lost}** | **{fixed - lost:+d}** | |")
    return "\n".join(lines)


# ---- prompts and readers ---------------------------------------------------


PROMPTS = {"standard": "Round-one graph, detailed instructions", "apply": "Round-one graph, short instructions",
           "compact_kg": "Question first, graph attached", "evidence": "Round-one graph, short, with evidence",
           "plain": "The question alone"}


def table_prompt() -> str:
    """The 21 December prompt audit. Its panel used Gemini 3.1 Flash-Lite."""
    audit = load("luna-audit")
    rows = {r["key"]: r for r in audit["panel"]}
    lines = ["| What the judges read | Right of 200 | Recall | False alarms | Against the detailed prompt, fixed / broken |",
             "|---|---:|---:|---:|---:|"]
    for key, name in PROMPTS.items():
        r = rows[key]
        pair = "" if key == "standard" else f"{r['fixed']} / {r['broken']}"
        lines.append(f"| {name} | {r['correct']} | {r['caught']}% | {r['false_alarms']}% | {pair} |")
    repeat = row(audit["release"]["rows"], PANEL)
    lines.append(f"| Round-one graph, short instructions, repeated | {repeat['correct']} | {repeat['caught']}% | "
                 f"{repeat['false_alarms']}% | |")
    return "\n".join(lines)


def table_graph_vs_question() -> str:
    brief = load("brief-study")
    names = {"label": "Graph, label only", "brief": "Graph, label with a short reason",
             "attached": "Question first, graph attached"}
    passes = {(p["arm"], p["repeat"]): row(p["rows"], PANEL) for p in brief["passes"] if p["arm"] != "old"}
    lines = ["| With the graph | Reading | Question alone, right of 200 | With the graph, right of 200 | Fixed / broken by the graph |",
             "|---|---:|---:|---:|---:|"]
    for c in brief["comparisons"]:
        r = row(c["rows"], PANEL)
        lines.append(f"| {names[c['after']]} | {c['repeat']} | {passes[c['before'], c['repeat']]['correct']} | "
                     f"{passes[c['after'], c['repeat']]['correct']} | {r['fixed']} / {r['lost']} |")
    return "\n".join(lines)


def question_readings() -> list[tuple[str, str, list[dict[str, Any]]]]:
    """Every full reading of the bare question by the current three judges."""
    brief, start = load("brief-study"), load("cold-start")
    out = [("GenAI", f"Control, {'label only' if p['arm'] == 'plain' else 'with a reason'}, reading {p['repeat']}",
            p["rows"]) for p in brief["passes"] if p["arm"] in ("plain", "bare")]
    out.append(("GenAI", "Run 19, step 0", start["start"]))
    out += [("GenAI", f"Run 19 follow-up, reading {p['repeat']}", p["rows"])
            for p in start["replay"]["passes"] if p["arm"] == "question"]
    out.append(("GenAI", "Run 20, step 0", load("cold-wide")["start"]))
    out.append(("GenAI", "Run 21, step 0 (new split)", load("cold-expanded")["start"]))
    out.append(("MNIST", "Run 14, step 0", load("digit-start")["start"]))
    out.append(("MNIST", "Run 15, step 0 (new split)", load("digit-expanded")["start"]))
    return out


def table_readers() -> str:
    lines = ["| Reading of the question alone | Panel | Haiku 5.5 | Gemini 3.5 Flash-Lite | Luna |",
             "|---|---:|---:|---:|---:|"]
    for area, name, rows in question_readings():
        cells = []
        for model in (PANEL, HAIKU, GEMINI, LUNA):
            r = row(rows, model)
            extra = f" ({r['caught']} / {r['false_alarms']})" if area == "GenAI" else ""
            cells.append(f"{r['correct']}{extra}")
        lines.append(f"| {area} · {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def reader_means(area: str = "GenAI") -> dict[str, dict[str, float]]:
    readings = [rows for a, _name, rows in question_readings() if a == area]
    out = {}
    for model in (PANEL, HAIKU, GEMINI, LUNA):
        rs = [row(rows, model) for rows in readings]
        priced = [r["cost_usd"] for r in rs if r.get("cost_usd")]
        out[model] = {"n": len(rs), "correct": sum(r["correct"] for r in rs) / len(rs),
                      "cost_per_1000": 5 * sum(priced) / len(priced)}
        if area == "GenAI":
            out[model].update(recall=sum(r["caught"] for r in rs) / len(rs),
                              fpr=sum(r["false_alarms"] for r in rs) / len(rs))
    return out


def table_reader_means() -> str:
    names = {PANEL: "Three-judge majority", HAIKU: "Haiku 5.5 alone", GEMINI: "Gemini 3.5 Flash-Lite alone",
             LUNA: "Luna alone"}
    lines = ["| Reader | GenAI right of 200 | GenAI recall | GenAI false alarms | GenAI cost per 1,000 | "
             "MNIST right of 200 | MNIST cost per 1,000 |", "|---|---:|---:|---:|---:|---:|---:|"]
    genai, mnist = reader_means("GenAI"), reader_means("MNIST")
    for model, name in names.items():
        g, m = genai[model], mnist[model]
        lines.append(f"| {name} | {g['correct']:.1f} | {g['recall']:.1f}% | {g['fpr']:.1f}% | "
                     f"${g['cost_per_1000']:.2f} | {m['correct']:.1f} | ${m['cost_per_1000']:.2f} |")
    return "\n".join(lines)


# ---- trees, headroom, cost -------------------------------------------------


def table_trees() -> str:
    study = load("tree-study")["studies"][0]
    names = {"decisions/gpt-6-luna": "Luna (Decisions)", "decisions/gemini-decision-2": "Gemini Decision 2"}
    lines = ["| Reader | Direct question | Grown tree | Tree against direct, fixed / broken |", "|---|---:|---:|---:|"]
    for r in study["runs"]:
        def cell(x: dict[str, Any]) -> str:
            return f"{x['correct']} ({x['recall']:.0%} / {x['fpr']:.0%})"
        lines.append(f"| {names[r['model']]} | {cell(r['direct'])} | {cell(r['final'])} | {r['fixed']} / {r['lost']} |")
    return "\n".join(lines)


def min_fixes(broken: int, alpha: float = FLIP_ALPHA) -> int:
    """Fewest corrected images that pass the gate's sign test with ``broken`` losses."""
    fixed = broken
    while sign_test_p(fixed, broken) > alpha + 1e-9:
        fixed += 1
    return fixed


def _binomial(n: int, p: float) -> list[float]:
    if p <= 0 or n == 0:
        return [1.0] + [0.0] * n
    return [math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                     + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(n + 1)]


def pass_chance(images: int, error_rate: float, fixes: float, breaks: float) -> float:
    """Chance that an edit passes the sign test when it corrects each error with
    probability ``fixes`` and spoils each right answer with probability ``breaks``.
    Ignores reading noise and the rate limits, so it is an upper bound."""
    errors = round(images * error_rate)
    good, bad = _binomial(errors, fixes), _binomial(images - errors, breaks)
    return sum(pg * pb for g, pg in enumerate(good) if pg > 1e-12
               for b, pb in enumerate(bad[:g]) if pb > 1e-12 and sign_test_p(g, b) <= FLIP_ALPHA + 1e-9)


def table_headroom() -> str:
    lines = ["| The edit fixes / breaks | 200 images | 500 images | 1,000 images | 2,000 images |",
             "|---|---:|---:|---:|---:|"]
    for fixes, breaks, name in ((0.3, 0.0, "30% of errors / nothing"),
                                (0.5, 0.0, "50% of errors / nothing"),
                                (0.3, 0.0025, "30% of errors / 1 in 400 right answers"),
                                (0.5, 0.0025, "50% of errors / 1 in 400 right answers")):
        cells = [f"{pass_chance(n, 0.03, fixes, breaks):.0%}" for n in (200, 500, 1000, 2000)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def study_costs() -> list[tuple[str, float]]:
    batching, schedules, runs = load("image-batching"), load("kg-schedules"), load("apo-comparison")
    audit, growth, start = load("luna-audit"), load("kg-growth"), load("cold-start")
    batch_cost = sum(p["cost_usd"] for p in batching["passes"]) + batching["cache_check"]["cost_usd"]
    # The two tree pilots and the interrupted run 11 are in EXPERIMENTS-AND-LEARNINGS.md only.
    tree_pilots, run_11 = 0.8401 + 0.7984, 0.4458
    return [
        ("Direct questions against fixed trees, both datasets", load("decisions-audit")["total_cost_usd"]),
        ("Graph run 8, two tree pilots and interrupted run 11", runs["development"][0]["cost_usd"] + tree_pilots + run_11),
        ("Images per request", batch_cost),
        ("Runs 12 and 13 and the Haiku reply check",
         sum(r["cost_usd"] for r in schedules["runs"]) + schedules["haiku"]["cost_usd"]),
        ("Drafter images and rechecks", load("repeatability")["cost_usd"]),
        ("Fewer images for the drafter", load("anchor-study")["cost_usd"]),
        ("One rule per draft", load("rule-study")["cost_usd"]),
        ("Run 14 and its cumulative replay", growth["cost_usd"] + growth["replay"]["cost_usd"]),
        ("Runs 15 and 16, mixed against focused batches", load("focused-batches")["cost_usd"]),
        ("Judge prompt audit", audit["cost_usd"] + audit["release"]["cost_usd"]),
        ("Graph and question controls, runs 17 and 18", load("brief-study")["cost_usd"]),
        ("Run 19, its two-rule check, Gemini versions and feedback pilot",
         start["cost_usd"] + start["replay"]["cost_usd"] + load("cold-gemini")["cost_usd"]
         + load("drafter-memory")["cost_usd"]),
        ("GenAI run 20 and MNIST run 14", load("cold-wide")["cost_usd"] + load("digit-start")["cost_usd"]),
        ("Tree growth from the question", load("tree-study")["studies"][0]["cost_usd"]),
        ("GenAI run 21 and MNIST run 15", load("cold-expanded")["cost_usd"] + load("digit-expanded")["cost_usd"]),
    ]


def table_costs() -> str:
    costs = study_costs()
    lines = ["| Study | Estimated cost |", "|---|---:|"] + [f"| {name} | ${cost:.2f} |" for name, cost in costs]
    return "\n".join(lines + [f"| **Total** | **${sum(c for _n, c in costs):.2f}** |"])


# ---- figures ---------------------------------------------------------------

SURFACE, INK, MUTED, GRID = "#f9f8f4", "#222435", "#5c6072", "#d5d5d2"
BLUE, RED = "#257de0", "#ec4647"


def _svg(height: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>', f'<desc id="desc">{desc}</desc>',
        f'<rect width="800" height="{height}" fill="{SURFACE}" rx="14"/>',
        f'<g font-family="system-ui,sans-serif" fill="{INK}">',
        f'<text x="30" y="42" font-size="22" font-weight="700">{title}</text>', *body, "</g>", "</svg>", ""])


def _bar(x: float, y: float, width: float, height: float, color: str) -> str:
    """A bar from the baseline at ``x``; negative widths grow left. Rounded at the data end."""
    if not width:
        return ""
    r = min(4.0, abs(width)) * (1 if width > 0 else -1)
    sweep = 1 if width > 0 else 0
    return (f'<path d="M{x:g} {y:g}h{width - r:g}a{abs(r):g} {abs(r):g} 0 0 {sweep} {r:g} {abs(r):g}'
            f'v{height - 2 * abs(r):g}a{abs(r):g} {abs(r):g} 0 0 {sweep} {-r:g} {abs(r):g}h{r - width:g}z" fill="{color}"/>')


def figure_edits() -> str:
    """Fixed against broken decisions for every edit that reached validation."""
    edits = [(r["area"], r["run"], e) for r in graph_runs() for e in r["edits"]]
    fixed, broken = (sum(e[k] for _a, _r, e in edits) for k in ("fixed", "lost"))
    zero, unit, y = 440, 40, 122
    out = [f'<text x="30" y="68" font-size="15" fill="{MUTED}">Panel decisions on 200 validation images that each edit '
           f'changed, after rechecks. None was kept.</text>',
           f'<rect x="{zero - 176}" y="89" width="12" height="12" rx="3" fill="{RED}"/>'
           f'<text x="{zero - 158}" y="100" font-size="15" font-weight="650">Broken, {broken} in all</text>',
           f'<rect x="{zero + 8}" y="89" width="12" height="12" rx="3" fill="{BLUE}"/>'
           f'<text x="{zero + 26}" y="100" font-size="15" font-weight="650">Fixed, {fixed} in all</text>']
    top, last = y - 4, None
    for area, run, e in edits:
        if last and area != last:
            y += 12
        last = area
        out.append(f'<text x="30" y="{y + 14}" font-size="14">{area} run {run}, step {e["step"]}</text>')
        out.append(_bar(zero - 1, y + 1, -unit * e["lost"], 16, RED))
        out.append(_bar(zero + 1, y + 1, unit * e["fixed"], 16, BLUE))
        out.append(f'<text x="{zero - 8 - unit * e["lost"]}" y="{y + 14}" font-size="14" text-anchor="end">{e["lost"]}</text>')
        out.append(f'<text x="{zero + 8 + unit * e["fixed"]}" y="{y + 14}" font-size="14">{e["fixed"]}</text>')
        y += 24
    out.append(f'<path d="M{zero} {top}V{y}" stroke="{MUTED}"/>')
    return _svg(y + 20, "Edits that passed training broke more than they fixed",
                f"{len(edits)} edits reached validation. Together they fixed {fixed} panel decisions and broke {broken}. "
                "Every value is in the table under the figure.", out)


def figure_prompt() -> str:
    """Panel recall and false alarms for five versions of the judge instructions."""
    rows = {r["key"]: r for r in load("luna-audit")["panel"]}
    out = [f'<text x="30" y="68" font-size="15" fill="{MUTED}">Majority of three judges on the same 100 AI images and '
           '100 real photos, one reading each.</text>',
           '<text x="306" y="106" font-size="15" font-weight="650">Recall, higher is better</text>',
           '<text x="572" y="106" font-size="15" font-weight="650">False alarms, lower is better</text>']
    bottom = 128 + 40 * len(PROMPTS)
    for x0, scale, ticks in ((306, 2.0, (0, 50, 100)), (572, 15.0, (0, 5, 10))):
        for tick in ticks:
            x = x0 + scale * tick
            out.append(f'<path d="M{x:g} 122V{bottom}" stroke="{GRID}"/>'
                       f'<text x="{x:g}" y="{bottom + 20}" font-size="13" fill="{MUTED}" text-anchor="middle">{tick}%</text>')
    for i, (key, name) in enumerate(PROMPTS.items()):
        y, r = 130 + 40 * i, rows[key]
        out.append(f'<text x="30" y="{y + 16}" font-size="14">{name}</text>')
        for x0, scale, value in ((306, 2.0, r["caught"]), (572, 15.0, r["false_alarms"])):
            width = scale * value
            out.append(_bar(x0, y + 2, width, 20, BLUE))
            out.append(f'<text x="{x0 + width + 7:g}" y="{y + 17}" font-size="14" stroke="{SURFACE}" stroke-width="4" '
                       f'paint-order="stroke">{value}%</text>')
    return _svg(bottom + 40, "Shorter instructions raised recall on the same images",
                "; ".join(f"{name}: {rows[key]['caught']} percent recall, {rows[key]['false_alarms']} percent false alarms"
                          for key, name in PROMPTS.items()) + ".", out)


FIGURES = {"results-2026-12-22-edits.svg": figure_edits, "results-2026-12-22-prompt.svg": figure_prompt}
TABLES = {"funnel": table_funnel, "edits": table_edits, "prompt": table_prompt,
          "graph-vs-question": table_graph_vs_question, "readers": table_readers,
          "reader-means": table_reader_means, "trees": table_trees, "headroom": table_headroom,
          "costs": table_costs}
_BLOCK = re.compile(r"(<!-- table:([a-z-]+) -->\n).*?(<!-- /table -->)", re.S)


def render(text: str) -> str:
    return _BLOCK.sub(lambda m: m[1] + TABLES[m[2]]() + "\n" + m[3], text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Update the report in place.")
    mode.add_argument("--check", action="store_true", help="Exit 1 if the report differs from the data.")
    args = ap.parse_args(argv)
    if not (args.write or args.check):
        for name, table in TABLES.items():
            print(f"\n## {name}\n\n{table()}")
        return 0
    wanted = {REPORT: render(REPORT.read_text(encoding="utf-8")),
              **{REPORT.parent / name: figure() for name, figure in FIGURES.items()}}
    if args.write:
        for path, text in wanted.items():
            path.write_text(text, encoding="utf-8")
        return 0
    stale = [p.name for p, text in wanted.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if stale:
        print("Stale: " + ", ".join(stale) + ". Run with --write.", file=sys.stderr)
    return int(bool(stale))


if __name__ == "__main__":
    raise SystemExit(main())

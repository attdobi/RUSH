#!/usr/bin/env python3
"""Plots for the tree versus knowledge graph versus one-question comparison.

Reads the checked comparison table (``docs/data/tree-vs-graph.comparison.json``,
built from the stored run records) and writes two PNG figures:

* ``tree-vs-graph-labeling.png``: for each area, right of 200 benchmark
  images, labeling cost per 1,000 images and wall time for the 200 images,
  per method and reader;
* ``tree-vs-graph-growing.png``: what each learning run cost and how long it
  took, with its cycles and accepted edits.

Needs matplotlib (not a RUSH dependency): ``pip install matplotlib``.

    python scripts/plot_tree_vs_graph.py --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE = ROOT / "docs" / "data" / "tree-vs-graph.comparison.json"

# Validated categorical slots (light surface): one question, graph, tree.
COLOR = {"one_question": "#257de0", "graph": "#f47230", "tree": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

# (label, family, reader kind, key of the plain row, key of the cut row or None)
ROWS: dict[str, list[tuple[str, str, str, str, str | None]]] = {
    "Generative_AI": [
        ("One question, gemini-decision-2", "one_question", "decisions",
         "zero_shot_google_decisions", "zero_shot_google_decisions_at_validation_cut"),
        ("One question, gpt-6-luna (Decisions)", "one_question", "decisions",
         "zero_shot_openai_decisions", "zero_shot_openai_decisions_at_validation_cut"),
        ("One question, gemini-3.1-flash-lite", "one_question", "chat", "zero_shot_chat_gemini", None),
        ("One question, gpt-6-luna low", "one_question", "chat", "zero_shot_chat_luna", None),
        ("Graph v0.1, gemini-3.1-flash-lite", "graph", "chat", "graph_v01_gemini", None),
        ("Graph v0.1, gpt-6-luna low", "graph", "chat", "graph_v01_luna", None),
        ("Tree (seed), gemini-3.1-flash-lite", "tree", "chat", "tree_seed_walked_by_gemini", None),
        ("Tree (grown), gpt-6-luna low", "tree", "chat", "tree_grown_walked_by_luna", None),
        ("Tree (seed), gemini-decision-2", "tree", "decisions",
         "tree_seed_walked_by_google_decisions",
         "tree_seed_walked_by_google_decisions_at_validation_cut"),
        ("Tree (seed), gpt-6-luna (Decisions)", "tree", "decisions",
         "tree_seed_walked_by_openai_decisions",
         "tree_seed_walked_by_openai_decisions_at_validation_cut"),
    ],
    "MNIST_Digits": [
        ("One question, gemini-decision-2", "one_question", "decisions",
         "zero_shot_google_decisions", None),
        ("One question, gpt-6-luna (Decisions)", "one_question", "decisions",
         "zero_shot_openai_decisions", None),
        ("One question, gemini-3.1-flash-lite", "one_question", "chat", "zero_shot_chat_gemini", None),
        ("One question, gpt-6-luna low", "one_question", "chat", "zero_shot_chat_luna", None),
        ("Graph v0.1, gemini-3.1-flash-lite", "graph", "chat", "graph_v01_gemini", None),
        ("Graph v0.1, gpt-6-luna low", "graph", "chat", "graph_v01_luna", None),
        ("Tree (model merge), gemini-3.1-flash-lite", "tree", "chat",
         "forest_llm_merge_walked_by_gemini", None),
        ("Tree (model merge), gpt-6-luna low", "tree", "chat",
         "forest_llm_merge_walked_by_luna", None),
        ("Tree (model merge), gemini-decision-2", "tree", "decisions",
         "forest_llm_merge_walked_by_google_decisions", None),
        ("Tree (fitted merge), gpt-6-luna (Decisions)", "tree", "decisions",
         "forest_fitted_merge_walked_by_openai_decisions", None),
        ("Tree (plain question as 9 steps), gemini-decision-2", "tree", "decisions",
         "tree_direct_question_walked_by_google_decisions", None),
    ],
}
AREA_TITLE = {"Generative_AI": "GenAI images (AI-generated or real)",
              "MNIST_Digits": "MNIST digits (0 to 9)"}


def _style(plt: Any) -> None:
    plt.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def _fmt_money(v: float) -> str:
    return f"${v:.2f}" if v >= 0.1 else f"${v:.3f}"


def _fmt_time(v: float) -> str:
    return f"{v:.0f} s" if v >= 10 else f"{v:.1f} s"


def plot_labeling(table: dict[str, Any], out: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style(plt)
    areas = list(ROWS)
    n_rows = max(len(r) for r in ROWS.values())
    fig, axes = plt.subplots(len(areas), 3, figsize=(13.5, 9.6),
                             gridspec_kw={"width_ratios": [1.25, 1, 1], "hspace": 0.5,
                                          "wspace": 0.08})
    for ai, area in enumerate(areas):
        rows_by_key = {r["key"]: r for r in table["areas"][area]["rows"]}
        specs = ROWS[area]
        ys = list(range(len(specs)))[::-1]
        for col, (field, title) in enumerate((
                ("right_of_200", "Right of 200 benchmark images"),
                ("usd_per_1000_images", "Labeling cost per 1,000 images (log)"),
                ("wall_s_200_images", "Wall time for the 200 images (log)"))):
            ax = axes[ai][col]
            for y, (label, family, kind, key, cut_key) in zip(ys, specs):
                row = rows_by_key.get(key) or {}
                value = row.get(field)
                marker = "o" if kind == "chat" else "D"
                size = 70 if kind == "chat" else 58
                if value is None:
                    if col == 0 or row.get("right_of_200") is None:
                        if col == 0:
                            ax.text(2, y, "not run yet", va="center", ha="left",
                                    color=INK_2, fontsize=8, style="italic")
                    elif col == 2:
                        ax.text(2.2, y, "not timed alone", va="center", ha="left",
                                color=INK_2, fontsize=8, style="italic")
                    continue
                estimated = field in (row.get("estimated") or [])
                ax.scatter([value], [y], s=size, marker=marker, color=COLOR[family],
                           edgecolors="white", linewidths=1.5, zorder=3)
                if col == 0:
                    text = f"{value}"
                    cut = rows_by_key.get(cut_key) if cut_key else None
                    if cut and cut.get("right_of_200") is not None and \
                            cut["right_of_200"] != value:
                        cv = cut["right_of_200"]
                        ax.plot([value, cv], [y, y], color=COLOR[family], lw=1.2, alpha=0.6,
                                zorder=2)
                        ax.scatter([cv], [y], s=size, marker=marker, facecolors="white",
                                   edgecolors=COLOR[family], linewidths=1.8, zorder=3)
                        text = f"{value}, {cv} at the cut"
                        anchor = max(value, cv)
                    else:
                        anchor = value
                    ax.text(anchor + 4, y, text, va="center", ha="left", fontsize=8,
                            color=INK)
                else:
                    shown = _fmt_money(value) if col == 1 else _fmt_time(value)
                    if col == 2 and row.get("calls_in_flight"):
                        shown += f" ({row['calls_in_flight']} at once)"
                    if estimated:
                        shown = "≈ " + shown + ", estimated"
                    ax.text(value * 1.18, y, shown, va="center", ha="left", fontsize=8,
                            color=INK)
            ax.set_yticks(ys)
            ax.set_yticklabels([s[0] for s in specs] if col == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.7, n_rows - 0.3)
            if col == 0:
                ax.set_xlim(0, 235)
                ax.set_xticks([0, 50, 100, 150, 200])
            elif col == 1:
                ax.set_xscale("log")
                ax.set_xlim(0.015, 12)
                ax.set_xticks([0.02, 0.1, 0.5, 2])
                ax.set_xticklabels(["$0.02", "$0.10", "$0.50", "$2"])
            else:
                ax.set_xscale("log")
                ax.set_xlim(2, 9000)
                ax.set_xticks([3, 10, 60, 300, 1200])
                ax.set_xticklabels(["3 s", "10 s", "1 min", "5 min", "20 min"])
            ax.grid(axis="y", visible=False)
            ax.set_title(title, loc="left", fontsize=9.5, color=INK_2, pad=6)
        axes[ai][0].annotate(AREA_TITLE[area], xy=(-0.78, 1.13), xycoords="axes fraction",
                             fontsize=11.5, fontweight="bold", color=INK, ha="left")
    handles = [
        Line2D([], [], marker="s", ls="", color=COLOR["one_question"], markersize=8,
               label="One question, no policy"),
        Line2D([], [], marker="s", ls="", color=COLOR["graph"], markersize=8,
               label="Knowledge graph v0.1 (AI-drafted policy)"),
        Line2D([], [], marker="s", ls="", color=COLOR["tree"], markersize=8,
               label="Decision tree (best built so far)"),
        Line2D([], [], marker="o", ls="", color=INK_2, markersize=7, label="Chat model (reads the policy text)"),
        Line2D([], [], marker="D", ls="", color=INK_2, markersize=6, label="Decisions API (probability per question)"),
        Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=INK_2,
               markersize=6, label="At the cut picked on validation"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.995), ncol=6,
               frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.4)
    fig.text(0.02, 0.012,
             "Same 200 benchmark images per area for every row (100 AI and 100 real; 20 "
             "per digit). Cost at list prices on the usage the APIs returned. Tree rows "
             "show the best tree for each reader, picked on the benchmark itself, which "
             "flatters the trees. Wall time as run, with the calls in flight shown. "
             "Models: gemini-decision-2 (Google Decisions API, 15 Dec 2026); gpt-6-luna (OpenAI; "
             "its Decisions API, or chat at reasoning low); gemini-3.1-flash-lite (chat; 3.5 "
             "Flash-Lite is newer and the standard judge since 22 December). "
             "Source: docs/data/tree-vs-graph.comparison.json.",
             fontsize=7.5, color=INK_2, ha="left", wrap=True)
    path = out / "tree-vs-graph-labeling.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


GROW_LABEL = {
    "exp-20261220T162612-9bb68d": "Graph, 5 cycles",
    "exp-20261220T203715-1b5796": "Graph, 6 cycles, stacked drafts",
    "exp-20261220T053027-ae3254": "Graph, 5 cycles (100 validation)",
    "texp-20261220T063458-d47958": "Tree, 5 cycles",
    "texp-20261220T043111-6391ea": "Tree, 5 cycles (100 validation)",
    "exp-20261220T182042-03c0a1": "Graph, 5 cycles",
    "exp-20261220T184803-5751ee": "Graph, 2 cycles of 100",
    "exp-20261220T210144-9cc0f1": "Graph, 3 cycles, stacked drafts",
    "fexp-mnist5-20261220T234013": "Tree forest: 5 trees + 2 merges",
    "fexp-mnist5-20261220T212354": "Tree forest, first try (stopped)",
    "texp-20261221T043529-a24860": "Tree from the plain question, 15 cycles (1,000 validation)",
}


def plot_growing(table: dict[str, Any], out: Path) -> Path:
    import matplotlib.pyplot as plt

    _style(plt)
    runs = [r for r in table["growing"] if r["run_id"] in GROW_LABEL]
    order = {"Generative_AI": 0, "MNIST_Digits": 1}
    runs.sort(key=lambda r: (order[r["area"]], r["arm"] != "graph", -r["cost_usd"]))
    labels = [f"{'GenAI' if r['area'] == 'Generative_AI' else 'MNIST'}: "
              f"{GROW_LABEL[r['run_id']]}" for r in runs]
    ys = list(range(len(runs)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"wspace": 0.06})
    for col, (field, title, scale) in enumerate((
            ("cost_usd", "Cost of the learning run", 1.0),
            ("wall_s", "Wall time of the learning run", 1 / 60))):
        ax = axes[col]
        for y, r in zip(ys, runs):
            v = r[field] * scale
            fam = "graph" if r["arm"] == "graph" else "tree"
            ax.barh(y, v, height=0.56, color=COLOR[fam], edgecolor="white", linewidth=2,
                    zorder=3)
            text = f"${v:.2f}" if col == 0 else f"{v:.0f} min"
            if col == 1:
                kept = r.get("accepted_edits")
                cyc = r.get("cycles")
                if kept is not None:
                    unit = "split" if r["arm"] == "tree" else "edit"
                    unit += "" if kept == 1 else "s"
                    text += f"   {kept} {unit} kept in {cyc} cycles"
                else:
                    text += "   stopped before any result"
            ax.text(v + (0.15 if col == 0 else 3), y, text, va="center", ha="left",
                    fontsize=8, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels if col == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=10)
        if col == 0:
            ax.set_xlim(0, 12)
            ax.set_xticks([0, 2, 4, 6, 8, 10])
            ax.set_xticklabels(["$0", "$2", "$4", "$6", "$8", "$10"])
        else:
            ax.set_xlim(0, 330)
            ax.set_xticks([0, 60, 120, 180, 240])
            ax.set_xticklabels(["0", "1 h", "2 h", "3 h", "4 h"])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLOR["graph"], label="Growing the knowledge graph"),
                        Patch(color=COLOR["tree"], label="Growing decision trees")],
               loc="upper left", bbox_to_anchor=(0.01, 1.04), ncol=2, frameon=False,
               fontsize=8.5)
    fig.text(0.01, -0.04,
             "Each run includes its own benchmark reading. Graph runs read 100 or 200 "
             "validation images per cycle with Gemini and Luna; tree runs ask yes/no "
             "questions one image per call, 4 calls in flight (the run from the plain question: "
             "Gemini Decision 2, 16 in flight). Source: "
             "docs/data/tree-vs-graph.comparison.json (growing).",
             fontsize=7.5, color=INK_2, ha="left")
    path = out / "tree-vs-graph-growing.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = ap.parse_args(argv)
    table = json.loads(args.table.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for path in (plot_labeling(table, args.out), plot_growing(table, args.out)):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

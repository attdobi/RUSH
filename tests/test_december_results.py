"""The 20 to 22 December report has to match the public aggregates it cites."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from scripts import summarize_december_results as report


def test_report_tables_and_figures_match_the_aggregates():
    assert report.main(["--check"]) == 0


def test_every_table_is_used_once_and_filled():
    text = report.REPORT.read_text(encoding="utf-8")
    blocks = {m[2]: m[0] for m in report._BLOCK.finditer(text)}
    assert set(blocks) == set(report.TABLES)
    assert len(re.findall(r"<!-- table:", text)) == len(report.TABLES)
    assert all(block.count("\n|") > 2 for block in blocks.values())


def test_headline_counts():
    runs = report.graph_runs()
    edits = [e for r in runs for e in r["edits"]]
    assert (len(runs), sum(r["steps"] for r in runs), sum(r["drafts"] for r in runs)) == (12, 46, 75)
    assert (len(edits), sum(r["passed"] for r in runs), sum(r["kept"] for r in runs)) == (17, 17, 0)
    assert (sum(e["fixed"] for e in edits), sum(e["lost"] for e in edits)) == (28, 50)
    assert min(e["p"] for e in edits) > report.FLIP_ALPHA


def test_sign_test_needs_four_clean_fixes():
    assert [report.min_fixes(broken) for broken in range(4)] == [4, 6, 7, 9]


def test_pass_chance_is_a_probability_that_grows_with_the_sample():
    chances = [report.pass_chance(n, 0.03, 0.3, 0.0025) for n in (200, 500, 1000, 2000)]
    assert all(0 <= c <= 1 for c in chances)
    assert chances == sorted(chances)


def test_figures_are_valid_svg():
    for figure in report.FIGURES.values():
        root = ET.fromstring(figure())
        assert root.find("{http://www.w3.org/2000/svg}title").text
        assert "nan" not in figure().lower()

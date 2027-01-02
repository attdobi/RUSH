"""Keep docs/GROWTH-ALGORITHM.md in step with the code that grows a graph and a tree for pairs of labels."""
import re
from pathlib import Path

from pipeline import experiment as exp
from pipeline.experiment import look_again, pair_growth, pair_records, pair_writer
from pipeline.providers.kg_label import MNIST_QUESTION
from pipeline.tree.drafter import MAX_QUESTION_CHARS

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs/GROWTH-ALGORITHM.md").read_text(encoding="utf-8")
WORDS = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight")


def test_the_page_names_the_numbers_of_the_code():
    said = [
        f'"{MNIST_QUESTION}"',
        f"the {WORDS[look_again.EACH]} most similar ones of each of the two labels",
        f"where the {WORDS[look_again.VOTERS]} most similar digits all have the same label",
        "for round in " + ", ".join(str(k + 1) for k in range(pair_growth.ROUNDS)),
        f"those with {pair_growth.ENOUGH} or more mistakes in reach in writing",
        f"the writer gives up to {pair_growth.TEXTS} texts",
        f"up to {WORDS[pair_growth.WRONG]} of the mistakes and up to {WORDS[pair_growth.RIGHT]} right answers",
        f"at least {WORDS[pair_growth.ENOUGH]} times, the other label counts",
        f"a text of more than {pair_writer.MAX_WORDS} words",
        f"has at most {MAX_QUESTION_CHARS} characters",
        f"with p of {pair_records.ALPHA} or less in the exact sign test, one-sided",
        f"may get worse by at most {exp.DEFAULT_GATE_RECALL_TOL}, or by one digit",
    ]
    assert exp.DEFAULT_GATE_RECALL_TOL == exp.DEFAULT_GATE_FPR_TOL and exp.DEFAULT_GATE_MIN_ITEMS == 1
    assert [one for one in said if one not in DOC] == []


def test_the_page_names_the_least_that_passes():
    rows = [(int(spoiled), int(repaired), float(p))
            for spoiled, repaired, p in re.findall(r"^\| (\d+) \| (\d+) \| (0\.\d+) \|$", DOC, re.M)]
    assert [spoiled for spoiled, _, _ in rows] == [0, 1, 2, 3, 4, 5]
    for spoiled, repaired, p in rows:
        assert abs(exp.sign_test_p(repaired, spoiled) - p) <= 0.0005 + 1e-9
        assert exp.sign_test_p(repaired, spoiled) <= pair_records.ALPHA < exp.sign_test_p(repaired - 1, spoiled)

import pytest

from scripts.score_graph_ties import JUDGES, NEG, POS, pairs_for, summarize


def test_only_valid_disagreements_use_a_third_vote():
    truth = {"p": POS, "n": NEG, "both": POS, "invalid": NEG, "unresolved": POS}
    source = {"p": (POS, NEG), "n": (NEG, POS), "both": (POS, POS),
              "invalid": (None, NEG), "unresolved": (NEG, POS)}
    rows = [dict(image_id=i, truth=truth[i], judge=j, label=label, arm="full")
            for i in truth for j, label in zip(JUDGES, source[i])]
    pairs = pairs_for(rows[::-1], truth)
    assert source == pairs
    report = summarize(pairs, truth, {"p": POS, "n": POS, "both": NEG, "invalid": POS})
    assert report["before"]["right"] == report["after"]["right"] == 3
    assert report["ties"] == 3 and report["invalid_primary"] == report["unresolved_ties"] == 1
    assert report["gained"] == report["lost"] == 1
    with pytest.raises(ValueError):
        pairs_for(rows + [rows[-1]], truth)
    with pytest.raises(ValueError):
        pairs_for(rows[:-1], truth)

"""One graph drafter for every area. No paid calls."""
import json
from pathlib import Path

import pytest

from pipeline.draft_validation import sync_declared_edges, validate_candidate
from pipeline.experiment import rule_writer
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
from pipeline.scoring.tasks import task_for_area

SEEDS = Path(__file__).resolve().parents[1] / "policy-graph"
AREAS = sorted(rule_writer.ROOTS)


def reply(**changes):
    return json.dumps({"summary": "Compare the two ends of the main line.", "title": "Line ends",
                       "rule": "Two ends that meet change the label, unless something hides the gap.",
                       "favors": "several", **changes})


@pytest.mark.parametrize("area", AREAS)
def test_any_area_grows_one_rule_after_another(area, tmp_path):
    writer, graph = RuleWriter(area), SEEDS / area / "v0.0"
    assert {p.name: p.read_text() for p in graph.glob("*.md")} == writer.start_nodes
    first, second = task_for_area(area).classes[:2]
    said = ["Two ends that meet change the label.", "A line that crosses itself decides."]
    for i, (rule, favors) in enumerate(zip(said, (first, second)), 1):
        files, removed, meta = writer.parse(reply(rule=rule, favors=favors), base_dir=graph)
        name = f"{writer.prefix}.learned.rule_{i:03d}"
        assert list(files) == [name + ".md"] and meta["node"] == name and removed == []
        assert validate_candidate(base_dir=graph, files=files, removed=removed) == []
        grown = tmp_path / str(i)
        grown.mkdir()
        for path in graph.glob("*.md"):
            (grown / path.name).write_bytes(path.read_bytes())
        (grown / (name + ".md")).write_text(files[name + ".md"])
        sync_declared_edges(base_dir=graph, out_dir=grown, files=files)
        graph = grown
    policy = load_policy_markdown(graph)
    assert kg_label.learned_rules(policy, area) == said
    question = kg_label.brief_prompt(policy, area=area)[1]
    assert question.endswith("Rules\n- " + "\n- ".join(said))
    assert question.partition("\n")[0] in writer.system


@pytest.mark.parametrize("area, favors, polarity", [
    ("Generative_AI", "gen_ai", "positive"), ("Generative_AI", "not_gen_ai", "negative"),
    ("Generative_AI", "several", "mixed"), ("MNIST_Digits", "7", "mixed"),
])
def test_the_program_writes_what_a_rule_speaks_for(area, favors, polarity):
    files, _, _ = RuleWriter(area).parse(reply(favors=favors), base_dir=SEEDS / area / "v0.0")
    assert f"\npolarity: {polarity}\n" in next(iter(files.values()))


@pytest.mark.parametrize("changes, why", [
    (dict(favors="7"), "favors must be several or one of gen_ai, not_gen_ai"),
    (dict(rule="word " * 61), "61 words"),
    (dict(rule="Trust secret-photo."), "names a single image"),
    (dict(title="- Lines"), "start with a letter or a digit"),
    (dict(extra="x"), rule_writer.REPAIR),
])
def test_a_refused_reply_says_why_and_echoes_no_image_id(changes, why):
    with pytest.raises(ValueError) as refused:
        RuleWriter("Generative_AI").parse(reply(**changes), base_dir=SEEDS / "Generative_AI/v0.0",
                                          reserved=["secret-photo"])
    assert why in str(refused.value) and "secret-photo" not in str(refused.value)


@pytest.mark.parametrize("area, favors, read", [
    ("MNIST_Digits", "8, 9", "several"), ("MNIST_Digits", "2/7", "several"), ("MNIST_Digits", "8 or 9", "several"),
    ("MNIST_Digits", "8 and 9", "several"), ("Generative_AI", "gen_ai, not_gen_ai", "several"),
    ("MNIST_Digits", "8", "8"), ("MNIST_Digits", "8, x", None), ("MNIST_Digits", "89", None),
])
def test_two_labels_in_one_reply_mean_several(area, favors, read):
    if read:
        assert RuleWriter(area).read(reply(favors=favors))["favors"] == read
    else:
        with pytest.raises(ValueError, match="favors must be several or one of"):
            RuleWriter(area).read(reply(favors=favors))


def test_a_graph_with_nodes_from_elsewhere_gets_no_rule(tmp_path):
    (tmp_path / "MD.root.md").write_text(RuleWriter("MNIST_Digits").start_nodes["MD.root.md"])
    (tmp_path / "MD.digit.4.md").write_text("seed")
    with pytest.raises(ValueError, match="only rules learned from that root"):
        RuleWriter("MNIST_Digits").parse(reply(), base_dir=tmp_path)

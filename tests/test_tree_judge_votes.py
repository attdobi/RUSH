"""Judge votes as drafter evidence and as the tree's first answers. No paid calls."""
import json

import pytest

from pipeline.experiment.grown_graph import GrownGraph
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.tree import judge_votes as jv
from pipeline.tree.drafter import JUDGE_OUTPUT_NOTE
from pipeline.tree.model import DecisionTree
from scripts import run_tree_experiment as cli
from tests.test_tree_cli import manifest, plan  # noqa: F401 (shared synthetic fixtures)

LUNA, HAIKU, OPUS = "openai/gpt-6-luna-low", "anthropic/claude-haiku-5-5-low", "anthropic/claude-opus-5-6-low"
QWEN = "local/qwen4-35b-a3b-low"


def vote(image_id, model=LUNA, label="gen_ai", **extra):
    return {"image_id": image_id, "labeler_id": model, "model_id": model, "label": label,
            "confidence": .8, "justification": f"cue seen in {image_id}",
            "prompt_version": "kg-brief-v1", "policy_graph_version": "Generative_AI.v0.0", **extra}


def save(folder, rows):
    folder.mkdir(parents=True)
    path = folder / "label_votes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_only_the_simple_question_counts(tmp_path):
    good = save(tmp_path / "good", [vote("a")])
    assert len(jv.read_votes([good], live=True)) == 1
    # GenAI passes of the bulk worker name the version without the area.
    short = save(tmp_path / "short", [vote("a", policy_graph_version="v0.0")])
    assert len(jv.read_votes([short], live=True)) == 1
    for name, changed in (("prompt", {"prompt_version": "legacy"}),
                          ("policy", {"policy_graph_version": "Generative_AI.v7.1"}),
                          ("ten", {"policy_graph_version": "v10.0"}),
                          ("dry", {"justification": "Deterministic dry-run response: none"})):
        with pytest.raises(ValueError):
            jv.read_votes([save(tmp_path / name, [vote("a", **changed)])], live=True)
    with pytest.raises(ValueError, match="two answers"):
        jv.read_votes([good, save(tmp_path / "again", [vote("a")])], live=True)


def test_a_rehearsal_is_known_by_its_run_when_the_judge_gives_no_reasons(tmp_path):
    path = save(tmp_path / "run", [vote("a", justification="")])
    for rehearsed in (False, True):
        (path.parent / "run_manifest.json").write_text(json.dumps({"dry_run": rehearsed}))
        assert len(jv.read_votes([path], live=False)) == 1
        if not rehearsed:
            assert len(jv.read_votes([path], live=True)) == 1
    with pytest.raises(ValueError, match="is a rehearsal"):
        jv.read_votes([path], live=True)


def test_evidence_is_complete_and_from_training_only():
    rows = [vote("a"), vote("a", HAIKU, "not_gen_ai"), vote("b")]
    out = jv.drafter_evidence(rows, ["a", "b"])
    assert [j["model"] for j in out["a"]] == [HAIKU, LUNA]
    assert out["b"] == [{"model": LUNA, "label": "gen_ai", "confidence": .8,
                         "justification": "cue seen in b"}]
    with pytest.raises(ValueError, match="training"):
        jv.drafter_evidence(rows, ["a"])
    with pytest.raises(ValueError, match="1 training"):
        jv.drafter_evidence(rows, ["a", "b", "c"])


def test_a_few_missing_answers_are_allowed():
    ids = [f"i{n}" for n in range(100)]
    rows = [vote(i) for i in ids[:98]]
    assert len(jv.drafter_evidence(rows, ids)) == 98
    assert len(jv.root_answers(rows, image_ids=ids, models=[LUNA], task=GENAI_BINARY)) == 98
    for read in (lambda: jv.drafter_evidence(rows[1:], ids),
                 lambda: jv.root_answers(rows[1:], image_ids=ids, models=[LUNA], task=GENAI_BINARY)):
        with pytest.raises(ValueError, match="3 "):
            read()


def test_first_answers_turn_confidence_into_probability_of_yes():
    rows = [vote("a"), vote("b", label="not_gen_ai", confidence=.9), vote("b", HAIKU)]
    out = jv.root_answers(rows, image_ids=["a", "b"], models=[LUNA], task=GENAI_BINARY)
    assert out == {("a", LUNA): ("yes", .8, "cue seen in a"), ("b", LUNA): ("no", .1, "cue seen in b")}
    with pytest.raises(ValueError, match="lack"):
        jv.root_answers(rows, image_ids=["a", "b"], models=[HAIKU], task=GENAI_BINARY)


def test_a_digit_is_its_own_first_answer():
    rows = [vote("a", label="7", confidence=.6), vote("b", label="0", confidence=2), vote("c", label="ten")]
    out = jv.root_answers(rows, image_ids="abc", models=[LUNA], task=MNIST_MULTICLASS, max_missing=.5)
    assert out == {("a", LUNA): ("7", .6, "cue seen in a"), ("b", LUNA): ("0", None, "cue seen in b")}


def test_a_digit_that_was_cut_off_on_our_own_card_is_an_answer_and_no_photo_is(tmp_path):
    ids = [f"i{n}" for n in range(10)]
    votes = {QWEN: save(tmp_path / "own", [vote(i, QWEN, "7") for i in ids[4:]]),
             LUNA: save(tmp_path / "hosted", [vote(i, LUNA, "7") for i in ids[4:]])}
    for model, path in votes.items():
        (path.parent / "errors.jsonl").write_text("".join(json.dumps(dict(
            image_id=i, model_id=model, reason="parse_failed", record=dict(batch_parse_failure="max_tokens"))) + "\n"
            for i in ids[:4]))

    def both(model, task):
        rows, cut = jv.read_votes([votes[model]], live=False), jv.cut_digits([votes[model]], task)
        return (jv.root_answers(rows, image_ids=ids, models=[model], task=task, cut=cut),
                jv.drafter_evidence(rows, ids, cut))

    first, evidence = both(QWEN, MNIST_MULTICLASS)
    assert {i for (i, _), said in first.items() if said == ("unknown", None, None)} == set(ids[:4])
    assert {said[0] for (i, _), said in first.items() if i in ids[4:]} == {"7"} and set(evidence) == set(ids[4:])
    # A hosted judge was asked twice, and a photo without an answer is missing.
    for model, task in ((LUNA, MNIST_MULTICLASS), (QWEN, GENAI_BINARY)):
        assert jv.cut_digits([votes[model]], task) == set()
        with pytest.raises(ValueError, match="lack a first answer"):
            both(model, task)


def test_tree_starts_from_the_votes_and_shows_them_to_the_drafter(tmp_path, manifest, plan):  # noqa: F811
    doc = json.loads(plan.read_text())
    truth = {r["sample_id"]: "gen_ai" if r["label_int"] else "not_gen_ai"
             for r in map(json.loads, manifest.read_text().splitlines())}
    # Luna misses every third AI image and is right on everything else.
    def answer(i):
        return "not_gen_ai" if int(i[-3:]) % 3 == 0 else truth[i]

    fit = save(tmp_path / "fit-pass", [vote(i, label=answer(i)) for i in doc["fit_ids"]])
    gate = save(tmp_path / "gate-pass", [vote(i, label=answer(i)) for i in doc["gate_ids"]])
    code = cli.main(["--area", "Generative_AI", "--models", LUNA, "--split-plan", str(plan),
                     "--manifest", str(manifest), "--k-max", "1", "--batch-n", "30",
                     "--examples-mode", "contrast", "--drafter-context", "text_only",
                     "--judge-evidence", str(fit), "--root-answers", str(fit),
                     "--root-answers", str(gate), "--experiment-id", "seeded",
                     "--out-root", str(tmp_path / "out")])
    assert code == 0
    run = tmp_path / "out/seeded"
    state = json.loads((run / "experiment.json").read_text())
    assert not state["cycles"][0]["ledger"].get("gate", {}).get("calls")
    missed = sum(truth[i] == "gen_ai" and answer(i) != truth[i] for i in doc["gate_ids"])
    positives = sum(truth[i] == "gen_ai" for i in doc["gate_ids"])
    recall = state["cycles"][0]["metrics"]["test"]["system"]["per_class"]["gen_ai"]["recall"]
    assert missed and recall == pytest.approx(1 - missed / positives)
    assert state["notes"]["judge_evidence_runs"] == ["fit-pass"]
    assert state["notes"]["root_answer_runs"] == ["fit-pass", "gate-pass"]
    packet = json.loads(json.loads(next((run / "agents").glob("k1-*.json")).read_text())["messages"][1]["content"])
    assert packet["judge_output"] == JUDGE_OUTPUT_NOTE
    assert all(e["judges"][0]["justification"] == f"cue seen in {e['image_id']}" for e in packet["examples"])
    assert {e["image_id"] for e in packet["examples"]} <= set(doc["fit_ids"])


def test_a_tree_names_the_graph_whose_answers_it_starts_from(tmp_path, manifest, plan, capsys, monkeypatch):  # noqa: F811
    doc = json.loads(plan.read_text())
    votes = {version: save(tmp_path / version, [
        vote(i, policy_graph_version=version) for i in [*doc["fit_ids"], *doc["gate_ids"]]]) for version in ("v0.0", "v1.1")}
    argv = ["--area", "Generative_AI", "--models", LUNA, "--split-plan", str(plan), "--manifest", str(manifest),
            "--k-max", "0", "--out-root", str(tmp_path / "out"), "--experiment-id", "below",
            "--start-policy", "exp-20261223T000000-aaaaaa"]
    assert cli.main(argv) == 2
    assert "needs the graph's answers" in capsys.readouterr().err
    argv += ["--root-answers", str(votes["v1.1"])]
    assert cli.main(argv) == 2                      # There is no such graph here.
    graph = GrownGraph({}, "v1.1", tmp_path, ["Look at both eyes."])
    monkeypatch.setattr(cli.grown_graph, "load_start", lambda *_: graph)
    assert cli.main([*argv[:-1], str(votes["v0.0"])]) == 2
    assert "with the rules of v1.1" in capsys.readouterr().err
    assert cli.main(argv) == 0
    state = json.loads((tmp_path / "out/below/experiment.json").read_text())
    noted = {"record": "exp-20261223T000000-aaaaaa", "version": "v1.1", "rules": ["Look at both eyes."]}
    assert state["notes"]["start_policy"] == noted
    # Which labeled pictures the graph shows is noted by label. Their files are on the graph's own record.
    graph = GrownGraph({}, "v1.1", tmp_path, ["Look at both eyes."], (("gen_ai", "b"), ("gen_ai", "a"), ("not_gen_ai", "c")))
    assert cli.main(["shows" if a == "below" else a for a in argv]) == 0
    state = json.loads((tmp_path / "out/shows/experiment.json").read_text())
    assert state["notes"]["start_policy"] == {**noted, "example_pictures": {"gen_ai": 2, "not_gen_ai": 1}}


def test_refuses_votes_that_do_not_cover_the_run(tmp_path, manifest, plan, capsys):  # noqa: F811
    doc = json.loads(plan.read_text())
    fit = save(tmp_path / "fit-pass", [vote(i) for i in doc["fit_ids"]])
    argv = ["--area", "Generative_AI", "--models", LUNA, "--split-plan", str(plan),
            "--manifest", str(manifest), "--out-root", str(tmp_path / "out")]
    assert cli.main([*argv, "--root-answers", str(fit)]) == 2
    assert "20 image(s) lack a first answer" in capsys.readouterr().err
    assert cli.main([*argv, "--stump-label", "gen_ai", "--judge-evidence", str(fit)]) == 2
    assert not (tmp_path / "out").exists()


def test_the_tree_worker_takes_the_votes_of_a_second_reader(tmp_path, manifest, plan, capsys):  # noqa: F811
    doc = json.loads(plan.read_text())
    truth = {r["sample_id"]: "gen_ai" if r["label_int"] else "not_gen_ai"
             for r in map(json.loads, manifest.read_text().splitlines())}
    ids = [*doc["fit_ids"], *doc["gate_ids"]]
    # Luna is sure of every answer and misses every third AI image. The second reader is right about all of them.
    own = save(tmp_path / "own", [vote(i, label="not_gen_ai" if int(i[-3:]) % 3 == 0 else truth[i], confidence=.95)
                                  for i in ids])
    second = [save(tmp_path / part, [vote(i, OPUS, label=truth[i], confidence=.9) for i in some])
              for part, some in (("second-fit", doc["fit_ids"]), ("second-gate", doc["gate_ids"]))]
    walk = ["--area", "Generative_AI", "--models", LUNA, "--split-plan", str(plan), "--manifest", str(manifest),
            "--question-shape", "alone", "--short-answers", "--out-root", str(tmp_path / "out")]
    argv = [*walk, "--k-max", "4", "--writers", "2", "--idle-rounds", "0", "--split-on-confidence", "--candidates", "1",
            "--carry-over", "0", "--training-screen", "on", "--screen-alpha", "0.05", "--sum-readings"]
    votes = [option for path in second for option in ("--second-reader-votes", str(path))]
    assert cli.main([*argv, *votes]) == 2
    assert "needs the judge's own answers" in capsys.readouterr().err
    argv += ["--root-answers", str(own), *["--root-answers-again", str(own)] * 2]
    assert cli.main([*argv, *votes[:2], "--experiment-id", "half"]) == 2        # Nothing about the validation images.
    assert "lack" in capsys.readouterr().err
    assert cli.main([*argv, *votes, "--experiment-id", "both"]) == 0
    state = json.loads((tmp_path / "out/both/experiment.json").read_text())
    assert state["notes"]["second_reader"] == {"model": OPUS, "runs": ["second-fit", "second-gate"]}
    question = "Is Claude Opus 5.6 at least 50% sure that the image is gen_ai?"
    assert question in {row["question"] for row in state["pool"]}
    # A finished tree of this kind is read with the second reader's answers, or not at all.
    DecisionTree.load(tmp_path / "out/both/tree.final.json").split_leaf(
        "r.n", question=question, yes_label="gen_ai", no_label="not_gen_ai").save(tmp_path / "tree.json")
    walk += ["--k-max", "0", "--init-tree", str(tmp_path / "tree.json"), "--root-answers", str(own)]
    with pytest.raises(ValueError, match="needs the answers of a second reader"):
        cli.main([*walk, "--experiment-id", "blind"])
    assert cli.main([*walk, *votes, "--experiment-id", "walk"]) == 0
    seen = json.loads((tmp_path / "out/walk/experiment.json").read_text())["cycles"][0]["metrics"]["test"]["system"]
    assert seen["accuracy"] == 1

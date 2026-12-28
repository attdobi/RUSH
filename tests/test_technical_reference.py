"""Keep docs/TECHNICAL-REFERENCE.md in step with the code it describes."""
import re
from pathlib import Path

from pipeline import experiment as exp
from pipeline.experiment import pair_growth, pair_records, pair_writer
from pipeline.providers import kg_label
from pipeline.providers.pricing import price_for
from pipeline.tree.crank import TreeConfig
from pipeline.web import study
from scripts import run_experiment

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/TECHNICAL-REFERENCE.md"


def _defaults(area):
    args = run_experiment.parse_args(["--area", area, "--models", ",".join(study.PANEL)])
    run_experiment._start_defaults(args)
    return args


def _joined(values):
    return ", ".join(str(value) for value in values)


def test_settings_table_matches_the_code():
    block = re.search(r"<!-- settings -->\n(.*?)<!-- /settings -->", DOC.read_text(encoding="utf-8"), re.S)
    documented = dict(re.findall(r"^\| ([^|]+?) \| `([^`]+)` \|", block[1], re.M))
    tree = TreeConfig(area="Generative_AI", models=[study.LUNA], seed=42)
    args = _defaults("Generative_AI")
    expected = {
        "Judge 1": study.PANEL[0],
        "Judge 2": study.PANEL[1],
        "Judge 3": study.PANEL[2],
        "Drafter": args.drafter_model,
        "Judge prompt": kg_label.BRIEF,
        "Starting policy": args.policy_version,
        "GenAI images per step": _joined(study.SCHEDULES),
        "MNIST images per step": _joined(study.DIGIT_SCHEDULES),
        "Images per request": study.worker_options(16)["batch_size"],
        "Mistakes shown to the drafter": exp.DEFAULT_MAX_MISALIGNED_ANCHORS,
        "Correct images shown to the drafter": exp.DEFAULT_MAX_ALIGNED_ANCHORS,
        "Drafts per step": exp.DEFAULT_DRAFT_ATTEMPTS,
        "Recall tolerance": exp.DEFAULT_GATE_RECALL_TOL,
        "FPR tolerance": exp.DEFAULT_GATE_FPR_TOL,
        "Sign test level": exp.DEFAULT_GATE_FLIP_ALPHA,
        "Extra readings of changed images": exp.DEFAULT_GATE_REASK,
        "Reason length, tokens": kg_label.MAX_REASON_TOKENS,
        "Tree depth": tree.max_depth,
        "Tree leaves": tree.max_leaves,
        "Smallest tree branch, images": tree.min_leaf,
        "Tree chance level": tree.chance_alpha,
        "Pairs: rounds": pair_growth.ROUNDS,
        "Pairs: texts for a place": pair_growth.TEXTS,
        "Pairs: mistakes in reach that a place needs": pair_growth.ENOUGH,
        "Pairs: mistakes, right answers of each label shown": _joined((pair_growth.WRONG, pair_growth.RIGHT)),
        "Pairs: writer": pair_writer.MODEL,
        "Pairs: words in a text": pair_writer.MAX_WORDS,
        "Pairs: chance level": pair_records.ALPHA,
    }
    assert documented == {name: str(value) for name, value in expected.items()}


def test_questions_are_quoted_exactly():
    text = DOC.read_text(encoding="utf-8")
    seed = ROOT / "policy-graph/Generative_AI/v0.0/GA.root.md"
    question = kg_label.empty_start_prompt("<!-- GA.root.md -->\n" + seed.read_text(encoding="utf-8"))
    assert f"| GenAI | {question} |" in text
    assert f"| MNIST | {kg_label.MNIST_QUESTION} |" in text


def test_sign_test_table_gives_the_smallest_passing_count():
    text = DOC.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| (\d+) \| (0\.\d+) \|$", text, re.M)
    assert [int(broken) for broken, _, _ in rows] == [0, 1, 2, 3, 4]
    for broken, fixed, p in rows:
        broken, fixed = int(broken), int(fixed)
        assert abs(exp.sign_test_p(fixed, broken) - float(p)) <= 0.0005 + 1e-9
        assert exp.sign_test_p(fixed, broken) <= exp.DEFAULT_GATE_FLIP_ALPHA
        assert exp.sign_test_p(fixed - 1, broken) > exp.DEFAULT_GATE_FLIP_ALPHA


def test_prices_match_the_registry():
    text = DOC.read_text(encoding="utf-8")
    for name, model in (("GPT-6 Luna", study.LUNA), ("Claude Haiku 5.5", study.HAIKU),
                        ("Gemini 3.5 Flash-Lite", study.GEMINI_35),
                        ("GPT-6.3 Astra", "openai/gpt-6.3-astra-medium")):
        row = re.search(rf"^\| {re.escape(name)} \| \w+ \| ([\d.]+) \| ([\d.]+) \|$", text, re.M)
        rate = price_for(model)
        assert (float(row[1]), float(row[2])) == (rate["input_per_mtok"], rate["output_per_mtok"])


def test_repository_links_resolve():
    for target in re.findall(r"\]\(([^)#][^)]*)\)", DOC.read_text(encoding="utf-8")):
        if "://" not in target:
            assert (DOC.parent / target.split("#")[0]).exists(), target

"""Frozen prompt contrasts for the GenAI development audit. No provider calls."""
from pipeline.providers.batch_results import batch_prompt
from pipeline.providers.decisions import zero_shot_question
from pipeline.providers.ontology import GENAI_ONTOLOGY
from pipeline.providers.kg_label import COMPACT, prompt as kg_label_prompt

QUESTION = zero_shot_question(("gen_ai", "not_gen_ai"), "gen_ai")
ARMS = ("direct", "plain", "compact_kg", "standard", "priors", "balanced")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("The source prompt changed. Review the comparison first.")
    return text.replace(old, new)


def prompts(arm, policy):
    if arm == "apply":
        return kg_label_prompt(policy)
    if arm == "plain":
        return COMPACT, QUESTION.instructions
    if arm == "compact_kg":
        return COMPACT, QUESTION.instructions + "\n\n[POLICY DOCUMENT]\n" + policy + "\n"
    system, user = batch_prompt(GENAI_ONTOLOGY, policy)
    if arm == "standard":
        return system, user
    if arm not in ("priors", "balanced"):
        raise ValueError("Unknown Chat Completions arm")
    system = replace_once(system, "using ONLY the supplied policy", "using the supplied policy")
    system = replace_once(system, "do not import outside priors about generative imagery",
                          "use your learned visual knowledge of generative imagery to interpret the evidence")
    if arm == "balanced":
        user = replace_once(user, "compression artifact, or when evidence is insufficient.",
                            "or compression artifact. For uncertain cases, choose the more likely origin "
                            "and lower confidence. Uncertainty alone favors neither class.")
        user = replace_once(user, "The default for images that land here is `not_gen_ai` "
                            "(evidence insufficient to establish generative provenance)",
                            "For images that land here choose the more likely origin without a default class")
    return system, user

# Round two. Keep the same image order. Move the compact question in the last arm.
REMINDER = QUESTION.instructions + " Choose the more likely origin for every image. Never default to either class."
EVIDENCE = (
    "Classify each image independently using visual knowledge and the supplied policy as a guide. "
    "Never infer class balance or use other images as examples. First choose gen_ai for yes or "
    "not_gen_ai for no. Never abstain or answer unknown. Low confidence does not imply a real photo. "
    "Return only JSON with an items array in input order. Each item must include image_id (exact copy), "
    "label, l2_label (most applicable policy node ID), justification (one short sentence on visible "
    "evidence), policy_citations (array including that ID), policy_quotes (array with a short exact "
    "quote from that node), confidence (0 to 1), difficulty (low, medium or high), is_boundary (boolean)."
)
FOLLOW_UP = ("warm", "cold", "short_again", "kg_again", "evidence", "reminder", "last")


def follow_up(arm, policy):
    if arm in ("warm", "cold"):
        return prompts("standard", policy)
    if arm in ("short_again", "kg_again"):
        return prompts("plain" if arm == "short_again" else "compact_kg", policy)
    if arm == "last":
        return COMPACT, "[POLICY DOCUMENT]\n" + policy + "\n\n" + QUESTION.instructions + "\n"
    if arm == "evidence":
        return EVIDENCE, REMINDER + "\n\n[POLICY DOCUMENT]\n" + policy + "\n"
    if arm == "reminder":
        system, user = prompts("standard", policy)
        return system, user + "\n" + REMINDER
    raise ValueError("Unknown second round arm")


def templates():
    """Publish the fixed text and captions, never per-image inputs or model replies."""
    from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR
    from pipeline.manifest import load_policy_markdown
    from pipeline.providers.batch_results import batch_caption
    from pipeline.providers.decisions import INPUT_TEXT
    from pipeline.providers.ontology import MNIST_ONTOLOGY

    policy = load_policy_markdown(DEFAULT_POLICY_GRAPH_DIR)
    placeholder = "⟦v0.1⟧"
    variant = "⟦v0.1 edited⟧"
    data = {}
    for key in (*ARMS[1:], "apply", "evidence", "reminder", "last"):
        system, user = (prompts if key in (*ARMS, "apply") else follow_up)(key, policy)
        if key == "balanced":
            prefix = prompts("priors", "")[1].removesuffix("\n")
            if not user.startswith(prefix) or not user.endswith("\n"):
                raise ValueError("Changed policy framing")
            edited = user[len(prefix):-1]
            user = prefix + variant + "\n"
        else:
            user = user.replace(policy, placeholder)
        data[key] = dict(system=system, user=user)
    data["direct"] = dict(system="", user=INPUT_TEXT, question=QUESTION.instructions)
    system, user = batch_prompt(MNIST_ONTOLOGY, "⟦selected digit policy⟧")
    return dict(schema="rush.judge-prompts/1", genai=data,
                captions=[batch_caption(i) for i in range(1, 11)],
                mnist=dict(system=system, user=user), policies={placeholder: policy, variant: edited})


if __name__ == "__main__":
    import json
    from pathlib import Path

    (Path(__file__).resolve().parents[1] / "web" / "judge-prompts.json").write_text(
        json.dumps(templates(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

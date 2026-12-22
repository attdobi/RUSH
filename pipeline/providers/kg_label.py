"""Opt-in GenAI label-only bulk prompt. Preserve the audited message bytes."""
import json

VERSION = "kg-label-v1"
COMPACT = (
    'Classify each image independently. Return only JSON {"items":[{"image_id":"img001",'
    '"label":"gen_ai"}]}. Give one item per image in input order, echoing its exact image_id. '
    'Use gen_ai for yes and not_gen_ai for no. Never infer class balance or use other images '
    'as examples.'
)


def prompt(policy: str) -> tuple[str, str]:
    return COMPACT, ("Analyze this image and the knowledge graph. Assign a label, gen_ai or not_gen_ai."
                     "\n\n[POLICY DOCUMENT]\n" + policy + "\n")


def restrict_schema(item: dict) -> None:
    """Narrow a per-request Gemini or Anthropic schema, preserving dialect and label enum."""
    fields = ["image_id", "label"]
    item["properties"] = {key: item["properties"][key] for key in fields}
    item["required"] = fields
    if "property_ordering" in item:
        item["property_ordering"] = fields


def parse(text: str) -> dict | None:
    """Accept only a complete JSON reply. A duplicate key is ambiguous."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    body = json.loads(text, object_pairs_hook=unique)
    return body if isinstance(body, dict) and set(body) == {"items"} else None


def label_fields(item: dict | None) -> dict:
    """Malformed answers must not acquire a default class or invented evidence."""
    if item is None or set(item) != {"image_id", "label"}:
        return {}
    return dict(label=item["label"], l2_label="", justification="", confidence=None,
                difficulty=None, is_boundary=None, is_boundary_between=[],
                policy_citations=[], policy_quotes=[], justification_too_long=False)


def finished(response, sequence: str) -> bool:
    """Discard interrupted OpenAI/Gemini replies, even when a partial array parses."""
    def get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    candidates = get(response, sequence)
    if candidates is None and sequence == "candidates":
        # Some Gemini SDK replies carry only text or parsed output.
        return True
    if not candidates or len(candidates) != 1:
        return False
    choice = candidates[0]
    reason = get(choice, "finish_reason")
    if reason is not None and str(getattr(reason, "value", reason)).lower() != "stop":
        return False
    if sequence == "choices":
        message = get(choice, "message")
        return bool(get(message, "content")) and not get(message, "refusal")
    return True

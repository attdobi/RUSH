"""Validate a shared prompt, then join multi-image replies by ID with exact usage totals."""
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from pipeline.providers import kg_label
from pipeline.providers.base import LabelRequest, LabelResponse, abstain_response, coerce_label_fields
from pipeline.providers.decisions import gives_reasons
from pipeline.providers.pricing import CACHE_WRITE_FACTOR, compute_call_cost
from pipeline.providers.registry import on_our_own_card

# Replies that reached us without a usable label for an image.
NO_USABLE_ANSWER = frozenset({"parse_failed", "batch_id_mismatch", "invalid_batch_label"})


def image_alias(position: int) -> str:
    """A one-based, request-local ID independent of source names and labels."""
    return f"img{position:03d}"


def batch_caption(position: int) -> str:
    """Shared by all transports. Manifest IDs can encode the correct answer."""
    return f"IMAGE {position} image_id={image_alias(position)}"


def example_pieces(first: LabelRequest, text: Callable[[str], Any], picture: Callable[[LabelRequest], Any]
                   ) -> list[Any]:
    """The labeled pictures that come with a policy or a question, in the format of one provider.

    ``text`` and ``picture`` make one piece of its request. The last picture is the last but one piece.
    """
    if not first.examples:
        return []
    pieces = [text(kg_label.BEFORE_EXAMPLES)]
    for answer, path in first.examples:
        pieces += [text(kg_label.example_caption(answer, first.area)), picture(replace(first, image_path=path))]
    return [*pieces, text(kg_label.AFTER_EXAMPLES)]


def in_order(first: LabelRequest, words: Callable[[str], Any], text: str, examples: Sequence[Any],
             pictures: Sequence[Any]) -> list[Any]:
    """The examples stand right before the pictures. ``text`` is the question with a policy's rules.

    ``words`` makes one piece of the request out of a text.
    """
    if not first.pictures_first:
        return [words(text), *examples, *pictures]
    rules = ""
    if kg_label.one_image_order(first.area) == kg_label.RULES_FIRST:
        text, rules = kg_label.around_photos(text, first.area)
    return [*([words(rules)] if rules else []), *examples, *pictures, words(text)]


def batch_prompt(ontology, policy, prompt_version=None, *, images=None, examples=False):
    """Retain the area-specific rubric and describe the same envelope to all judges.

    ``images`` is how many the request holds. Only a tree's question names the number.
    """
    if prompt_version in kg_label.VERSIONS:
        if prompt_version != kg_label.VERSION:
            if images and ontology.area == "Tree_Question":
                policy = kg_label.question_for_each(policy, images)
            return kg_label.brief_prompt(policy, area=ontology.area, examples=examples,
                                         label_only=prompt_version == kg_label.LABEL_ONLY)
        if ontology.area != "Generative_AI":
            raise ValueError(f"{prompt_version} requires Generative_AI")
        return kg_label.prompt(policy)
    labels = ", ".join(ontology.l1_classes)
    lines = []
    for line in ontology.system_prompt.splitlines():
        if line.startswith("Return EXACTLY one JSON object."):
            line = ('Return EXACTLY one JSON object {"items": [...]} with no prose or markdown. '
                    'Give one object per image in input order. Each object must contain these keys:\n'
                    '  image_id          copy the exact identifier supplied beside this image')
        elif line.startswith("  label "):
            line = f"  label             exactly one string per image, chosen from {labels}"
        lines.append(line.replace("classify a single image", "classify each image independently")
                     .replace("ALWAYS return exactly one decisive label.", "Return one decisive label per image.")
                     .replace("ALWAYS return exactly one digit.", "Return one digit per image."))
    instructions = ontology.user_instructions.replace("this image", "each image").replace(
        "Return ONE JSON object matching the schema in the system prompt.",
        "Follow the item schema for each image independently.")
    return "\n".join(lines), (
        f'BATCH MODE. {instructions}\n\n'
        'Return one items array. Echo every image_id exactly once. Never use the other images '
        'as examples or infer a class balance.\n\n'
        f'[POLICY DOCUMENT]\n{policy}\n'
    )


def validate_group(requests):
    first = requests[0]
    if first.prompt_version == kg_label.BRIEF and gives_reasons([first.model_id]):
        kg_label.encoding()
    if len({r.image_id for r in requests}) != len(requests):
        raise ValueError("Duplicate image ID in request")
    if any((r.model_id, r.area, r.policy_markdown, r.policy_graph_version, r.prompt_version, r.examples,
            r.pictures_first) != (first.model_id, first.area, first.policy_markdown,
                                  first.policy_graph_version, first.prompt_version, first.examples,
                                  first.pictures_first) for r in requests):
        raise ValueError("A batch must share one reader, task and policy")
    if (first.examples or first.pictures_first) and first.prompt_version not in (
            kg_label.BRIEF, kg_label.LABEL_ONLY):
        raise ValueError(f"{first.prompt_version} has no place for example pictures or another order")


def share(value: int | None, index: int, size: int) -> int | None:
    """What one of ``size`` images carries of a request's tokens. All shares add up to the whole."""
    if value is None:
        return None
    unit, extra = divmod(value, size)
    return unit + int(index < extra)


def batch_results(requests, prepared_images, ontology, items, raw, *, elapsed, attempts, inputs, outputs, cached,
                  written=None, thought=None, write_factor=CACHE_WRITE_FACTOR, price_factor=1.0):
    """Join only by echoed alias. Restore the original ID on the local response.

    ``thought`` is the part of ``outputs`` that went into hidden thinking. ``price_factor`` is the
    share of the usual price that this request cost.
    """
    size = len(requests)
    raw = {**raw, "request_image_count": size}
    price = compute_call_cost(requests[0].model_id, inputs, outputs, image_count=size,
                              cached_input_tokens=cached, cache_creation_input_tokens=written,
                              write_factor=write_factor)
    if price is not None:
        price *= price_factor
    valid = isinstance(items, list)
    rows = [r for r in items if isinstance(r, dict) and isinstance(r.get("image_id"), str)] if valid else []
    ids = Counter(r["image_id"] for r in rows)
    by_id = {r["image_id"]: r for r in rows if ids[r["image_id"]] == 1}

    results = []
    for idx, (req, image) in enumerate(zip(requests, prepared_images, strict=True)):
        usage = dict(input_tokens=share(inputs, idx, size), output_tokens=share(outputs, idx, size),
                     cached_input_tokens=share(cached, idx, size),
                     cache_creation_input_tokens=share(written, idx, size),
                     reasoning_tokens=share(thought, idx, size),
                     request_input_tokens=inputs, cost_usd=None if price is None else price / size)
        item = by_id.get(image_alias(idx + 1))
        compact = req.prompt_version in kg_label.VERSIONS
        if compact:
            fields = kg_label.label_fields(item, req.prompt_version)
        else:
            fields = coerce_label_fields(item, ontology) if item is not None else {}
        if fields.get("label") not in ontology.l1_classes:
            error = ("parse_failed" if not valid else "batch_id_mismatch" if item is None
                     else "invalid_batch_label")
            results.append(abstain_response(
                image_id=req.image_id, model_id=req.model_id, error=error, latency_ms=elapsed,
                attempts=attempts, prepared=image, raw_payload=raw,
                justification="No unique valid prediction for this image in the batch.", usage=usage))
            continue
        results.append(LabelResponse(
            image_id=req.image_id, model_id=req.model_id,
            label=fields["label"], l2_label=fields["l2_label"],
            justification=fields["justification"] or ("" if compact else "no justification provided"),
            confidence=fields["confidence"], difficulty=fields["difficulty"],
            is_boundary=fields["is_boundary"], is_boundary_between=fields["is_boundary_between"],
            policy_citations=fields["policy_citations"], policy_quotes=fields["policy_quotes"],
            justification_too_long=fields["justification_too_long"],
            raw_provider_payload=raw, error=None, latency_ms=elapsed, attempts=attempts,
            prepared_image_sha256=image.sha256, prepared_image_width=image.width,
            prepared_image_height=image.height, prepared_image_mime_type=image.mime_type,
            prepared_image_byte_size=image.byte_size, **usage))
    return results


def refused(response: LabelResponse) -> bool:
    """The provider answered nothing at all, because of something in the request."""
    return (response.raw_provider_payload or {}).get("batch_parse_failure") in {"blocked", "refusal"}


def ran_too_long(response: LabelResponse) -> bool:
    """A model on a card of our own used every token it may. It reads one image per request, so none shares them.

    There is no second try. Otherwise the policy that makes it think longest would get the most tries.
    """
    return (on_our_own_card(response.model_id)
            and (response.raw_provider_payload or {}).get("batch_parse_failure") == "max_tokens")


def ask_again(client: Any, requests: list[LabelRequest], responses: list[LabelResponse], *,
              observe: Callable[[str, list[LabelResponse]], None] = lambda model, got: None,
              ) -> tuple[list[LabelResponse], list[LabelResponse]]:
    """Ask once more when an image got no usable answer.

    The second try holds the same images in the same order, so the judge
    sees what it saw before. Answers it already gave stand.

    A provider can refuse a whole request because of one image, and does so
    on every try. Such a group is split in halves until the refused image is
    alone, so that its neighbors still get an answer. They land in the same
    smaller group in every pass. A reply that is only unreadable is never
    split: that would change the judge's context and multiply the cost.

    An answer that ``ran_too_long`` stays as it is.

    Returns the answers, and every response they replaced, which was billed.
    ``observe`` hears of every further request.
    """
    replaced: list[LabelResponse] = []

    def ask(group: list[LabelRequest], before: list[LabelResponse]) -> list[LabelResponse]:
        try:
            after = [client.label(group[0])] if len(group) == 1 else list(client.batch_label(group))
        except Exception:
            after = []
        arrived = len(after) == len(group)
        observe(before[0].model_id, after if arrived else [])
        out = []
        for i, old in enumerate(before):
            attempts = max(1, old.attempts) + (max(1, after[i].attempts) if arrived else 1)
            keep = after[i] if arrived and old.error is not None else old
            if arrived:
                replaced.append(old if keep is not old else after[i])
            keep.attempts = attempts
            out.append(keep)
        return out

    def settle(group: list[LabelRequest], got: list[LabelResponse]) -> list[LabelResponse]:
        if len(group) == 1 or not all(refused(r) for r in got):
            return got
        half = len(group) // 2
        return [r for part in (slice(None, half), slice(half, None))
                for r in settle(group[part], ask(group[part], got[part]))]

    if (not any(r.error in NO_USABLE_ANSWER and not ran_too_long(r) for r in responses)
            or len(requests) > 1 and not callable(getattr(client, "batch_label", None))):
        return responses, []
    everything = all(refused(r) for r in responses)
    return settle(requests, responses if everything else ask(requests, responses)), replaced

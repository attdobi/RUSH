"""Validate a shared prompt, then join multi-image replies by ID with exact usage totals."""
from collections import Counter

from pipeline.providers import kg_label
from pipeline.providers.base import LabelResponse, abstain_response, coerce_label_fields
from pipeline.providers.pricing import compute_call_cost


def _image_alias(position: int) -> str:
    """A one-based, request-local ID independent of source names and labels."""
    return f"img{position:03d}"


def batch_caption(position: int) -> str:
    """Shared by all transports. Manifest IDs can encode the correct answer."""
    return f"IMAGE {position} image_id={_image_alias(position)}"


def batch_prompt(ontology, policy, prompt_version=None):
    """Retain the area-specific rubric and describe the same envelope to all judges."""
    if prompt_version in kg_label.VERSIONS:
        if prompt_version == kg_label.BRIEF:
            return kg_label.brief_prompt(policy, area=ontology.area)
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
    if first.prompt_version == kg_label.BRIEF:
        kg_label.encoding()
    if len({r.image_id for r in requests}) != len(requests):
        raise ValueError("Duplicate image ID in request")
    if any((r.model_id, r.area, r.policy_markdown, r.policy_graph_version, r.prompt_version)
           != (first.model_id, first.area, first.policy_markdown, first.policy_graph_version,
               first.prompt_version) for r in requests):
        raise ValueError("A batch must share one reader, task and policy")


def batch_results(requests, prepared_images, ontology, items, raw, *, elapsed, attempts,
                  inputs, outputs, cached, written=None):
    """Join only by echoed alias. Restore the original ID on the local response."""
    size = len(requests)
    raw = {**raw, "request_image_count": size}
    price = compute_call_cost(requests[0].model_id, inputs, outputs, image_count=size,
                              cached_input_tokens=cached, cache_creation_input_tokens=written)
    valid = isinstance(items, list)
    rows = [r for r in items if isinstance(r, dict) and isinstance(r.get("image_id"), str)] if valid else []
    ids = Counter(r["image_id"] for r in rows)
    by_id = {r["image_id"]: r for r in rows if ids[r["image_id"]] == 1}

    def share(value, index):
        if value is None:
            return None
        unit, extra = divmod(value, size)
        return unit + int(index < extra)

    results = []
    for idx, (req, image) in enumerate(zip(requests, prepared_images, strict=True)):
        usage = dict(input_tokens=share(inputs, idx), output_tokens=share(outputs, idx),
                     cached_input_tokens=share(cached, idx),
                     cache_creation_input_tokens=share(written, idx),
                     request_input_tokens=inputs, cost_usd=None if price is None else price / size)
        item = by_id.get(_image_alias(idx + 1))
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

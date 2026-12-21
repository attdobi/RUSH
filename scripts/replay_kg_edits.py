"""Combine one proposal per training batch offline, with no writes to the policy registry."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from pipeline import experiment
from pipeline.draft_validation import validate_candidate
from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR
from scripts.build_apo_comparison import check, read

RUN = "exp-20261221T220340-71cdfd"


def content(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def digest(folder):
    h = sha256()
    for key, data in sorted(content(folder).items()):
        h.update(key.encode() + b"\0" + sha256(data).digest())
    return h.hexdigest()


def changes(base, screen):
    """Every eligible screen changed one file and optionally added graph links."""
    old, new = content(base), content(screen)
    check(old.keys() <= new.keys(), "deleted file")
    delta = [k for k in new if old.get(k) != new[k] and k != "edges.json"]
    check(len(delta) == 1 and delta[0].endswith(".md"), "unexpected draft structure")
    key = delta[0]
    return key, old[key].decode() if key in old else None, new[key].decode()


def overlay(before, after, working):
    """Match the exact edited line only. A conflict never overwrites another edit."""
    if before is None:
        return after if working is None else None
    if working is None:
        return None
    a, b = before.splitlines(keepends=True), after.splitlines(keepends=True)
    check(len(a) == len(b), "unexpected multiline edit")
    different = [i for i in range(len(a)) if a[i] != b[i]]
    check(len(different) == 1, "expected one changed line")
    i = different[0]
    lines = working.splitlines(keepends=True)
    if lines.count(a[i]) != 1:
        return None
    lines[lines.index(a[i])] = b[i]
    return "".join(lines)


def replay(folder: Path, output: Path):
    """Freeze prefixes using draft order only. Call from a private workspace."""
    state = read(folder / "experiment.json")
    check(state["experiment_id"] == RUN and state["status"] == "completed"
          and state["single_rule"] and state["base_version"] == "v0.1"
          and len(state["cycles"]) == 6, "unexpected source run")
    base = working = DEFAULT_POLICY_GRAPH_DIR
    check(not output.exists() and not output.resolve().is_relative_to(base.parent),
          "use a new directory outside the policy registry")
    output.mkdir(mode=0o700, parents=True)
    result = []
    for k, c in enumerate(state["cycles"][1:], 1):
        check(c["k"] == k and c["generator_before"] == base.name, "unexpected policy lineage")
        screens = (c.get("draft_screen") or {}).get("screens") or []
        attempt = min((s["attempt"] for s in screens), default=None)
        applied = False
        if attempt is not None:
            screen = folder / "candidates" / f"k{k}-screen{attempt}"
            name, before, after = changes(base, screen)
            source = working / name
            new = overlay(before, after, source.read_text() if source.exists() else None)
            if new is not None and not validate_candidate(base_dir=working, files={name: new}, removed=[]):
                working = experiment.materialize_candidate(base_dir=working, out_dir=output / f"k{k}",
                                                           files={name: new}, removed=[])
                applied = True
        result.append(dict(iteration=k, attempt=attempt, applied=applied, folder=working.name,
                           fingerprint=digest(working)))
        if c["status"] == "accepted":
            check(c["new_version"] == f"v14.{k}", "unexpected accepted version")
            base = base.parent / c["new_version"]
    return result

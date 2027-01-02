"""A graph that grows in several places at once (``--clusters N``).

Without this setting a step keeps one rule at most, and every rule hangs on the root. With it, a step
sorts the lasting mistakes into up to N clusters. A cluster is one kind of mistake: images with one true
label that the judges give another. If there are fewer kinds than N, as in a yes/no question with two of
them, the largest cluster is divided by a word of the judges' own short reasons, again and again.

Every cluster gets drafts of its own, with its own mistakes as examples, and a node in the graph as soon
as one of its rules is kept. A divided cluster is a node below the one it was a part of, so the graph gets
wider and deeper: the task, a kind of mistake, a part of it, its rules. The nodes say what a group of rules
is there for. The judges read the rules alone, in the order in which they came.

Up to N drafts that set different mistakes right are then checked at the same time, each by itself, on the
training images no writer has seen (``rule_pool.for_different_mistakes``). Those that pass are read
together, and go to validation as one change if they do better together than the best of them alone.

What this trades away: validation says whether the rules help together, not which of them does. A rule that
does nothing can come along with good ones. Its own check is all that keeps it out, and among the rules that
pass there, up to ``--screen-alpha`` may be there by chance (``shared_level``).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import re

from pipeline.draft_validation import _DIAGNOSTICS
from pipeline.experiment.start_empty import wording_problem
from pipeline.tree.question_pool import SHOWN, Kind

# Both parts of a divided cluster have at least as many mistakes as one writer sees. A rule for fewer could
# hardly show more than chance in its check.
LEAST = SHOWN
# Words of four letters and more that do not say what is in an image: small ones, and those that only judge.
SMALL_WORDS = frozenset("""
    about above across after again against almost along also although among another around artificial authentic
    because been before behind being below beneath beside between both cannot clearly coherent consistent
    consistently convincing could does down each either enough especially every fairly from fully further genuine
    have having here high highly however inside instead into itself just large least less like likely little look
    looking looks mainly many mere more most mostly much natural naturally near nearly neither none normal only
    onto ordinary other others over overall overly partly perhaps plausible possible possibly quite rather seem
    seems several should show showing shown shows since slight slightly small some somewhat still strange strongly
    such suggest suggesting suggests synthetic than that their them then there these they this those though
    through throughout together toward towards typical typically under unnatural until unusual upon usual usually
    very visible visibly well were what when where whether which while whole with within without would yet your
""".split())
# A node that groups rules, here and in ``graph_themes``.
HEADING = """---
id: {id}
version: {area}.v0.0
title: {title}
area: {area}
node_type: category
parent: {above}
polarity: mixed
status: draft
coverage_target: {{}}
source_anchors: []
edges:
  - {{type: subtype_of, to: {above}}}
canonical_examples: []
---
# {title}
"""
NODE = HEADING + "\n## Boundary\n\n{text}\n"


@dataclass(frozen=True)
class Cluster(Kind):
    """A kind of mistake, or the part of it in which the judges' reasons have certain words."""

    words: tuple[str, ...] = ()

    @property
    def pair(self) -> tuple[str, ...]:
        return self.label, self.true, *self.words

    @property
    def nodes(self) -> tuple[tuple[str, str], ...]:
        """Title and text of the graph nodes that lead to it, the widest first."""
        title = f"{self.true} read as {self.label}"
        text = f"The correct label is {self.true}, and the judges answered {self.label}."
        return (title, text), *(
            (f"{title} ({', '.join(self.words[:n])})", f"{text} Their reason says {' and '.join(self.words[:n])}.")
            for n in range(1, len(self.words) + 1))

    @property
    def title(self) -> str:
        return self.nodes[-1][0]


def _words(reason: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", reason.lower())) - SMALL_WORDS


def _dividing_word(one: Cluster, reasons: Mapping[str, str], known: tuple[str, ...],
                   used: Collection[tuple[str, ...]]) -> str | None:
    """The word that divides a cluster most evenly. One that the graph already has a node for goes first."""
    n = len(one.mistakes)
    found = Counter(word for i in one.mistakes for word in _words(reasons.get(i, "")))
    fits = [word for word, times in found.items() if LEAST <= times <= n - LEAST and not word.startswith(known)
            and not wording_problem(word) and not _DIAGNOSTICS.search(word)]
    return min(fits, key=lambda word: ((*one.pair, word) not in used, abs(2 * found[word] - n), word), default=None)


def clusters(kinds: Sequence[Kind], reasons: Mapping[str, str], most: int, *, task: str = "",
             used: Collection[tuple[str, ...]] = (), had: Counter[tuple[str, ...]] = Counter()) -> list[Cluster]:
    """Up to ``most`` clusters, the largest first. ``kinds`` come in that order.

    With more kinds of mistakes than that, those with the most mistakes for each draft they ``had`` come
    first, so the smaller ones get their turn in a later round. With fewer, a cluster is divided: the
    mistakes whose reason has one word are a new cluster below it, and it keeps the others. The words of the
    ``task`` divide nothing, in no form of theirs. ``used`` names the clusters that have a rule already.
    """
    known = tuple(word[:5] for word in _words(task))
    turn = sorted(kinds, key=lambda kind: -len(kind.mistakes) / (1 + had[kind.pair]))
    found = [Cluster(kind.leaf_id, kind.label, kind.true, kind.mistakes) for kind in turn[:most]]
    while len(found) < most:
        by_size = sorted(found, key=lambda one: -len(one.mistakes))
        one, word = next(((one, word) for one in by_size if (word := _dividing_word(one, reasons, known, used))),
                         (None, None))
        if one is None:
            break
        part = tuple(i for i in one.mistakes if word in _words(reasons.get(i, "")))
        found[found.index(one)] = replace(one, mistakes=tuple(i for i in one.mistakes if i not in part))
        found.append(replace(one, mistakes=part, words=(*one.words, word)))
    return sorted(found, key=lambda one: -len(one.mistakes))


def placed_below(node: str, *, root: str, above: str, links: Sequence[tuple[str, str]] = ()) -> str:
    """The file of a rule that stands below the question, moved below another node, with more links."""
    edges = "".join(f"  - {{type: {kind}, to: {target}}}\n" for kind, target in (("subtype_of", above), *links))
    return node.replace(f"\nparent: {root}\n", f"\nparent: {above}\n", 1).replace(
        f"\n  - {{type: subtype_of, to: {root}}}\n", f"\n{edges}", 1)


def under_its_cluster(files: Mapping[str, str], cluster: Cluster, *, base_dir: Path, prefix: str, area: str
                      ) -> dict[str, str]:
    """A new rule below the node of its cluster. Nodes that the graph does not have yet join with it."""
    root = above = f"{prefix}.root"
    known = {}
    for path in sorted(base_dir.glob(f"{prefix}.learned.cluster_*.md")):
        known[re.search(r"^title: (.+)$", path.read_text(encoding="utf-8"), re.M)[1]] = path.stem
    out = {}
    for title, text in cluster.nodes:
        if title not in known:
            known[title] = f"{prefix}.learned.cluster_{len(known) + 1:03d}"
            out[known[title] + ".md"] = NODE.format(id=known[title], area=area, title=title, above=above, text=text)
        above = known[title]
    return out | {name: placed_below(node, root=root, above=above) for name, node in files.items()}


def shared_level(chances: Sequence[float], alpha: float) -> float:
    """The limit for the p values of rules that are checked at the same time (Benjamini and Hochberg, 1995).

    Of the rules that pass, a share of ``alpha`` at most is there by chance, on average. A limit that lets
    no such rule through at all would be ``alpha`` divided by their number, and would refuse more good ones.
    """
    n = len(chances)
    return max((alpha * place / n for place, p in enumerate(sorted(chances), start=1) if p <= alpha * place / n),
               default=alpha / max(1, n))

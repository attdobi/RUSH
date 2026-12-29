"""A graph with themes, findings and links (``--themes``).

Without this setting every rule hangs on the question, and the judges read all of them as one list. With it
a step still makes one change, and the writer says which of three it is:

* ``finding``: a new rule under a theme,
* ``exception``: a case in which a rule of the graph misleads, linked to that rule,
* ``split``: a rule that mixes two things becomes narrower, and a new rule beside it takes the other part.

So every change is a node, a link, or a split into a new node. A theme is a heading for the rules below it.
Digits have ten themes from the start, one for each label, and a finding there also links to the digit that
it tells its own apart from. A yes/no question starts without themes, and the writer names them. A theme
gets its file together with its first rule, because an empty one has nothing to say.

The judges read the question and then the whole graph, theme by theme, with each exception right below its
rule (``kg_label.task_with_rules``). Nothing tells them how to use it, so a graph without rules is exactly
the simple question. Every check and limit is the same as in a run without themes.
"""
from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import re

from pipeline import rule_focus
from pipeline.experiment import rule_writer, start_empty
from pipeline.experiment.rule_clusters import HEADING, placed_below
from pipeline.experiment.rule_writer import LIMITS, RuleWriter

# Areas whose labels are the themes, and the heading of each. In every other area the writer names them.
GIVEN = {"MNIST_Digits": {label: f"Digit {label}" for label in "0123456789"}}
# What a change of each kind has beside the fields of every rule.
KINDS = {"finding": ("theme",), "exception": ("to",), "split": ("to", "narrowed")}
LONGEST_THEME = 40
CHANGES = (
    "The policy is a graph. A theme is a heading for the rules below it. The judges read their question and "
    "then the whole graph, theme by theme, and decide themselves. Make one change to the graph, and never "
    "modify the root. It is one of these three:\n"
    "- finding: a new rule under a theme, for what no rule of the graph covers yet. {where}\n"
    "- exception: a case in which one rule of the graph misleads. The judges read it right below that rule.\n"
    "- split: one rule of the graph mixes two things. It gets a narrower text, and a new rule beside it takes "
    "the other part.\n\n"
    "Respond only with a JSON object of strings. Use change for finding, exception or split, summary for one "
    "sentence describing the change (140 characters maximum), title for a short plain name of the new rule "
    "(80 characters maximum), rule for its text in one paragraph (60 words maximum), and favors for the label "
    "the new rule speaks for, or several if it tells more than one label apart. A finding also has {fields}. "
    "An exception also has to, the number at the end of the ID of the rule that it limits. A split also has "
    "to, the number of the rule that gets narrower, and narrowed, its new text (60 words maximum). Keep each "
    "field on one line. Apart from that number, omit identifiers, examples, scores, metadata, file format, "
    "dimensions, batch composition, markup and model names. No file or header."
)
OPEN_THEMES = (
    "Use a theme of the graph if one fits. Otherwise name a new one, in one to four plain words that say what "
    "its rules are about."
)
LABEL_THEMES = (
    "Each label is a theme. Take the label that the rule is most about, and name the one that it is mixed up "
    "with."
)
REPAIR = (
    "Return only one JSON object with change, summary, title, rule and favors. A finding also has {fields}, an "
    "exception to, a split to and narrowed. Provide one short visual rule, without metadata, identifiers, "
    "filenames, scores, markup or formatting cues."
)


class ThemeWriter(RuleWriter):
    """Drafts one change of a graph that has themes and links."""

    def __init__(self, area: str, *, reasons: bool = True):
        self.given = GIVEN.get(area, {})
        self.own = {**KINDS, "finding": ("theme", "mixed_up_with")} if self.given else KINDS
        texts = dict(where=LABEL_THEMES if self.given else OPEN_THEMES, fields=" and ".join(self.own["finding"]))
        self.form = rule_writer.EVIDENCE + CHANGES.format(**texts)
        self.repair = REPAIR.format(**texts)
        super().__init__(area, reasons=reasons)

    def read(self, raw: str, *, reserved: Iterable[str] = ()) -> dict[str, str]:
        """The fields of a reply, or a ``ValueError`` in words its writer can act on."""
        try:
            doc = json.loads(raw, object_pairs_hook=rule_focus._object)
        except (TypeError, ValueError, RecursionError):
            raise ValueError(self.repair) from None
        kind = doc.get("change") if isinstance(doc, dict) else None
        if not isinstance(kind, str) or kind not in self.own:
            raise ValueError(f"change must be one of {', '.join(self.own)}. {self.repair}")
        if doc.keys() != {"change", *LIMITS, *self.own[kind]}:
            raise ValueError(f"the fields do not fit the change {kind}. {self.repair}")
        ids = {i for i in reserved if isinstance(i, str) and i}
        rule = super().read(json.dumps({key: doc[key] for key in LIMITS}), reserved=ids)
        try:
            own = {key: self._own(key, doc[key], rule, ids) for key in self.own[kind]}
            if own.get("theme") == own.get("mixed_up_with", ""):
                raise ValueError("mixed_up_with must be another label than theme")
        except ValueError as problem:
            raise ValueError(f"{problem}. {self.repair}") from None
        return {**rule, "change": kind, **own}

    def _own(self, key: str, value: object, rule: dict[str, str], ids: set[str]) -> str:
        """The value of a field that only one kind of change has."""
        if key == "narrowed":
            if why := start_empty.reply_problem({**rule, "rule": value}, {"rule": LIMITS["rule"]}, reserved=ids):
                raise ValueError(f"narrowed is the new text of a rule, and {why}")
            return value.strip()
        if not rule_focus._line(value, LONGEST_THEME):
            raise ValueError(f"{key} must be one line of {LONGEST_THEME} characters at most")
        value = value.strip()
        if key == "to":
            if not (number := re.fullmatch(r"(?:[\w.]*_)?(\d+)", value)):
                raise ValueError("to must be the number of a rule, such as 001")
            return number[1]
        if self.given:
            if (label := value.split()[-1]) not in self.given:
                raise ValueError(f"{key} must be one of the labels {', '.join(self.given)}")
            return label
        if len(value.split()) > 4 or ":" in value or not value[0].isalnum():
            raise ValueError("theme must be a name of one to four plain words")
        if any(i.casefold() in value.casefold() for i in ids):
            raise ValueError("theme names a single image")
        if why := start_empty.wording_problem(value):
            raise ValueError(f"in the theme, {why}")
        return value

    def place(self, doc: dict[str, str], *, base_dir: Path, reserved: Iterable[str] = (),
              examples: Iterable[tuple[str, str]] = ()) -> tuple[dict[str, str], list[str], dict]:
        """The files of one change to the policy in ``base_dir``: the new rule last, before it what changes with it."""
        flat, removed, about = super().place({key: doc[key] for key in LIMITS}, base_dir=base_dir,
                                             reserved=reserved, examples=examples)
        ((name, node),) = flat.items()
        kind, files = doc["change"], {}
        if kind == "finding":
            above, *others = (self._theme(doc[key], base_dir, files) for key in self.own[kind])
            links = [("confused_with", other) for other in others]
        else:
            old, text = self._rule(doc["to"], base_dir)
            above = re.search(r"^parent: (\S+)$", text, re.M)[1]
            about["of"] = old
            if kind == "exception":
                links = [("exception_to", old)]
                node = node.replace("\nnode_type: category\n", "\nnode_type: exception\n", 1)
            else:
                # Both halves tell the same labels apart, and a link keeps them together.
                pair = re.findall(r"^  - \{type: confused_with, to: (\S+)\}$", text, re.M)
                links = [*(("confused_with", other) for other in pair), ("boundary_with", old)]
                head, title, said = text.partition("\n## Decision rule\n")
                if said.strip() == doc["narrowed"]:
                    raise ValueError(f"narrowed must differ from the rule that it narrows. {self.repair}")
                files[old + ".md"] = f"{head}{title}\n{doc['narrowed']}\n"
        files[name] = placed_below(node, root=f"{self.prefix}.root", above=above, links=links)
        about.update(kind=kind, theme=above)
        return files, removed, about

    def _theme(self, said: str, base_dir: Path, files: dict[str, str]) -> str:
        """The node of a theme. One that the graph does not have yet joins ``files``."""
        title = self.given.get(said, said)
        known = {re.search(r"^title: (.+)$", path.read_text(encoding="utf-8"), re.M)[1].casefold(): path.stem
                 for path in base_dir.glob(f"{self.prefix}.learned.theme_*.md")}
        if title.casefold() in known:
            return known[title.casefold()]
        number = list(self.given).index(said) if self.given else 1 + len(known)
        key = f"{self.prefix}.learned.theme_{number:03d}"
        files[key + ".md"] = HEADING.format(id=key, area=self.area, title=title, above=f"{self.prefix}.root")
        return key

    def _rule(self, number: str, base_dir: Path) -> tuple[str, str]:
        """The rule of the graph with this number, and its file. An exception has no exceptions of its own."""
        rules = {path.stem: path.read_text(encoding="utf-8")
                 for path in sorted(base_dir.glob(f"{self.prefix}.learned.rule_*.md"))}
        rules = {key: text for key, text in rules.items() if "\nnode_type: exception\n" not in text}
        key = f"{self.prefix}.learned.rule_{int(number):03d}"
        if key not in rules:
            raise ValueError((f"to must be one of {', '.join(name.rpartition('_')[2] for name in rules)}" if rules
                              else "the graph has no rule yet, so the change must be a finding") + f". {self.repair}")
        return key, rules[key]


def fake_reply(area: str, base_dir: Path) -> str:
    """What the made-up writer of a dry run says: each kind of change once, then more findings."""
    n = len(list(base_dir.glob("*.learned.rule_*.md")))
    theme = dict(theme="3", mixed_up_with="8") if area in GIVEN else dict(theme="Main shape")
    own = {1: dict(change="exception", to="001"),
           2: dict(change="split", to="001", narrowed="Two sides that do not match change the label.")}
    return json.dumps({"summary": "Compare the two sides of the main shape.", "title": f"Matching sides {n + 1}",
                       "favors": rule_writer.SEVERAL,
                       "rule": "Two sides that do not match change the label, unless the angle of view explains it.",
                       **own.get(n, dict(change="finding", **theme))})

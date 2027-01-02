"""GenAI label-only and brief bulk prompts for every area. Keep the original prompt bytes stable."""
import json
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache

VERSION = "kg-label-v1"
BRIEF = "kg-brief-v1"
# The brief prompt without the score and the reason. An answer is a quarter as long, and a model's
# output limit sets the pace of a growth run. Only for readings that rank drafts, never for a check.
LABEL_ONLY = "kg-brief-label-v1"
VERSIONS = (VERSION, BRIEF, LABEL_ONLY)
MAX_REASON_TOKENS = 25
# What every run starts from: the judges, a graph before its first rule, the first
# step of a tree, and the Decisions models (``decisions.zero_shot_question``).
MNIST_QUESTION = "Review the image and return the digit in the image (0–9)."
GENAI_QUESTION = ("Is this image AI-generated (made by a generative image model) "
                  "rather than a real photograph?")
# How the judges of each area name their answer.
LABELS = {
    "Generative_AI": "Use gen_ai for yes and not_gen_ai for no.",
    "MNIST_Digits": 'Use a single digit string "0" through "9" as the label.',
    "Flagged_Digits": "Use flag for yes and no_flag for no.",
    "Tree_Question": "Use yes or no as the label.",
}
# Labeled training images in front of the ones to judge. Without them a judge must not learn from
# the other images of its request.
NO_EXAMPLES = "Never infer class balance or use other images as examples."
ONLY_MARKED = "Never infer class balance. Use only the images marked EXAMPLE as examples."
BEFORE_EXAMPLES = "Examples that people have labeled. Do not return items for them."
AFTER_EXAMPLES = "Now the images to classify:"
# The parts of a request with one image, in another order than image, question, rules. A study sets it for
# all of its runs, so that a policy is tried out, checked and read in the form it grew in.
ORDER_VAR = "RUSH_ONE_IMAGE_ORDER"
RULES_FIRST, QUESTION_FIRST = "rules, image, question", "question, rules, image"
# The whole text of a rule that only shows. Its pictures are in the prompt, so this line is not.
BY_EXAMPLE = "Compare the image with the labeled examples of this rule."
# With ``--clusters`` a graph sorts its rules under nodes of their own. They name the mistakes that a
# group of rules is there for. The judges read the rules and not these.
CLUSTER = re.compile(r"[A-Z]{2}\.learned\.cluster_\d{3,}")
# With ``--themes`` a graph sorts its rules under themes and links them. This order the judges do read.
THEME = re.compile(r"[A-Z]{2}\.learned\.theme_\d{3,}")
_MNIST_ROOT = "<!-- MD.root.md -->\n---\nid: MD.root\nversion: MNIST_Digits.v0.0\n"
COMPACT = (
    'Classify each image independently. Return only JSON {"items":[{"image_id":"img001",'
    '"label":"gen_ai"}]}. Give one item per image in input order, echoing its exact image_id. '
    'Use gen_ai for yes and not_gen_ai for no. Never infer class balance or use other images '
    'as examples.'
)


class Finding(str):
    """The text of a rule that stands under a theme, with what its links say to the judges."""

    theme = ""
    lead = ""       # The labels that it tells apart, or that it is an exception.
    below = False   # An exception stands right below the rule that it limits.


def task_of(area: str) -> str:
    """All that the judges, and the drafters of both arms, are told about an area."""
    if area == "Flagged_Digits":
        from pipeline.experiment.start_flag import QUESTION
    else:
        QUESTION = MNIST_QUESTION if area == "MNIST_Digits" else GENAI_QUESTION
    return f"{QUESTION} {LABELS[area]}"


def task_with_rules(question: str, rules: list[str]) -> str:
    """The initial user prompt is the question alone. Preserve it across additions."""
    told = [rule for rule in rules if rule != BY_EXAMPLE]
    return question if not told else question + "\n\nRules\n" + "\n".join(_lines(told))


def _lines(rules: list[str]) -> Iterator[str]:
    """One line for each rule. In a graph with themes each theme is a heading over its own."""
    heading = ""
    for rule in rules:
        if not isinstance(rule, Finding):
            yield "- " + rule
            continue
        if rule.theme != heading:
            heading = rule.theme
            yield heading + ":"
        yield ("  - " if rule.below else "- ") + rule.lead + rule


def one_image_order(area: str) -> str | None:
    """How this study lays out a request with one image, if not as image, question, rules.

    A tree's own questions keep their place: they are what grows, not what the images are read with.
    """
    order = os.environ.get(ORDER_VAR) or None
    if order not in (None, RULES_FIRST, QUESTION_FIRST):
        raise ValueError(f"{ORDER_VAR} is {RULES_FIRST!r} or {QUESTION_FIRST!r}, not {order!r}")
    return None if area == "Tree_Question" else order


def order_on_record() -> dict[str, str]:
    """What the record of a run says about it. Nothing for the usual order."""
    return {"one_image_order": order} if (order := one_image_order("")) else {}


def around_photos(text: str, area: str) -> tuple[str, str]:
    """What comes before the pictures and what comes after them, when the pictures are kept in a cache.

    A graph's question is always the same and its rules are not. A tree's question changes each time.
    """
    if area == "Tree_Question":
        return "", text
    question, rules, learned = text.partition("\n\nRules\n")
    return question, "Rules\n" + learned if rules else ""


def example_pictures(policy: str) -> tuple[tuple[str, str], ...]:
    """The labeled training images that a graph's rules come with, in reading order.

    A rule lists them in its header under ``canonical_examples``, each as the correct label and the
    file, seen from the repository. An image of two rules is shown once.
    """
    found: dict[str, str] = {}
    for listed in re.findall(r"^canonical_examples:\n((?:  - .+\n)+)", policy, re.M):
        for line in listed.splitlines():
            label, _, path = line.removeprefix("  - ").partition(" ")
            if not path or found.setdefault(path, label) != label:
                raise ValueError("Every example picture needs one label and its file")
    return tuple((label, path) for path, label in found.items())


def name_examples_by_label(policy: str) -> str:
    """The policy as a drafter sees it: how many pictures of which label a rule has, and no file."""
    return re.sub(r"^canonical_examples:\n((?:  - .+\n)+)", lambda listed: "canonical_examples: [" + ", ".join(
        line.split()[1] for line in listed[1].splitlines()) + "]\n", policy, flags=re.M)


def with_examples(node: str, examples: Iterable[tuple[str, str]]) -> str:
    """The Markdown of a rule, with these labels and files as its example pictures."""
    listed = "".join(f"\n  - {label} {path}" for label, path in examples)
    if node.count("\ncanonical_examples: []\n") != 1:
        raise ValueError("The rule has no empty list of examples")
    return node.replace("\ncanonical_examples: []\n", f"\ncanonical_examples:{listed}\n") if listed else node


def with_lines(policy: str, lines: Iterable[str]) -> str:
    """The policy as one image gets it: with these lines behind the rules of the graph. No graph holds them."""
    prefix = re.search(r"<!-- ([A-Z]{2})\.root\.md -->", policy)
    if lines and not prefix:
        raise ValueError("Only a graph grown from zero takes lines of its own for an image")
    return policy + "".join(f"\n<!-- {prefix[1]}.learned.rule_{n}.md -->\n\n## Decision rule\n{line}\n"
                            for n, line in enumerate(lines, 10_000))


def example_caption(answer: str, area: str) -> str:
    """What stands above an example picture. With a tree's question, ``answer`` can also be a label of the area."""
    if area != "Tree_Question":
        return f"EXAMPLE, correct label {answer}:"
    return f"EXAMPLE, {'the correct answer is' if answer in ('yes', 'no') else 'an image of label'} {answer}:"


def question_for_each(question: str, images: int) -> str:
    """A tree's question for a request with so many images.

    The question often fits only one of ten photos ("In a person's smile, ..."). Without the
    line below it, Haiku then answered for that photo alone and left out the other nine.
    """
    if images == 1:
        return question + "\n\nIf this does not apply to the image, the answer is no."
    return question + (f"\n\nAnswer this for each of the {images} images, img001 to img{images:03d}, one item "
                       "per image. If it does not apply to an image, the answer is no.")


def learned_rules(policy: str, area: str) -> list[str]:
    """The decision text of every rule in a graph grown from ``v0.0``, in reading order."""
    if area == "MNIST_Digits":
        return _mnist_rules(policy)
    if area == "Flagged_Digits":
        from pipeline.experiment.start_flag import PREFIX, ROOT
    else:
        from pipeline.experiment.start_empty import ROOT

        PREFIX = "GA"
    return _grown_rules(policy, prefix=PREFIX, root=ROOT)


def empty_start_prompt(policy: str) -> str:
    """Render only decision text, never graph headers, votes, labels or draft notes."""
    return task_with_rules(GENAI_QUESTION, learned_rules(policy, "Generative_AI"))


def flag_start_prompt(policy: str) -> str:
    """The hidden-rule test: its question, then the learned rules."""
    from pipeline.experiment.start_flag import QUESTION

    return task_with_rules(QUESTION, learned_rules(policy, "Flagged_Digits"))


def _under_themes(rules: list[tuple[str, str, str]], themes: dict[str, str]) -> list[str]:
    """The texts in the order in which the judges read them. ``rules`` are the name, file and text of each.

    Without themes that is the order in which they came. With them it is theme by theme, and an exception
    follows the rule that it limits, whatever joined the graph in between.
    """
    if not themes:
        return [text for _, _, text in rules]
    out, of_theme, exceptions = [], defaultdict(list), defaultdict(list)
    for name, node, text in rules:
        above = re.search(r"^parent: (\S+)$", node, re.M)
        if not above or above[1] not in themes:
            out.append(text)
            continue
        one = Finding(text)
        one.theme = themes[above[1]]
        links = dict(re.findall(r"^  - \{type: (\w+), to: (\S+)\}$", node, re.M))
        if "exception_to" in links:
            one.lead, one.below = "Exception: ", True
            exceptions[links["exception_to"]].append(one)
            continue
        if (other := themes.get(links.get("confused_with"))):
            one.lead = f"{one.theme.split()[-1]} or {other.split()[-1]}: "
        of_theme[above[1]].append((name, one))
    for theme in sorted(of_theme):
        for name, one in of_theme[theme]:
            out += [one, *exceptions.pop(name, ())]
    if exceptions:
        raise ValueError("An exception needs the rule that it limits")
    return out


def _title(node: str) -> str:
    return re.search(r"^title: (.+)$", node, re.M)[1].strip()


def _grown_rules(policy: str, *, prefix: str, root: str) -> list[str]:
    """The rules a graph for a yes/no question learned under its one root."""
    rules, themes = [], {}
    roots = 0
    for node in policy.strip().split("<!-- ")[1:]:
        name, _, body = node.partition(" -->\n")
        if name == f"{prefix}.root.md" and body.strip() == root.strip():
            roots += 1
            continue
        key = name.removesuffix(".md")
        if CLUSTER.fullmatch(key):
            continue
        if THEME.fullmatch(key):
            themes[key] = _title(body)
            continue
        if not re.fullmatch(rf"{prefix}\.learned\.rule_\d{{3,}}\.md", name):
            raise ValueError("Unexpected node in a graph grown from zero")
        rule = body.partition("\n## Decision rule\n")[2].strip()
        if not rule or "\n" in rule:
            raise ValueError("Expected one short rule per learned node")
        rules.append((key, body, rule))
    if roots != 1:
        raise ValueError("Missing task root")
    return _under_themes(rules, themes)


def prompt(policy: str) -> tuple[str, str]:
    if "<!-- GA.root.md -->\n---\nid: GA.root\nversion: Generative_AI.v0.0\n" in policy:
        return COMPACT, empty_start_prompt(policy)
    return COMPACT, ("Analyze this image and the knowledge graph. Assign a label, gen_ai or not_gen_ai."
                     "\n\n[POLICY DOCUMENT]\n" + policy + "\n")


def mnist_start_prompt(policy: str) -> str:
    """Keep the task and learned boundaries. Digit labels live in the output schema."""
    return task_with_rules(MNIST_QUESTION, learned_rules(policy, "MNIST_Digits"))


def _mnist_rules(policy: str) -> list[str]:
    from pipeline.experiment.start_digits import SEED

    if _MNIST_ROOT not in policy:
        raise ValueError("MNIST brief judgments require a v0.0 task root")
    seen, rules, themes = set(), [], {}
    for node in policy.strip().split("<!-- ")[1:]:
        name, _, body = node.partition(" -->\n")
        if name in seen:
            raise ValueError("Duplicate MNIST node")
        seen.add(name)
        key = name.removesuffix(".md")
        if name in SEED and body.strip() == SEED[name].strip() or CLUSTER.fullmatch(key):
            continue
        if THEME.fullmatch(key):
            themes[key] = _title(body)
            continue
        # Graphs grown before 22 December 2026 name the two digits of each rule.
        pair = re.fullmatch(r"MD\.boundary\.([0-9])_vs_([0-9])\.md", name)
        if (not (pair and pair[1] < pair[2])
                and not re.fullmatch(r"MD\.learned\.rule_\d{3,}\.md", name)):
            raise ValueError("Unexpected node in the MNIST graph grown from zero")
        rule = body.partition("\n## Decision rule\n")[2].strip()
        if not rule or "\n" in rule:
            raise ValueError("Expected one short rule per learned node")
        rules.append((key, body, rule))
    if "MD.root.md" not in seen:
        raise ValueError("Missing MNIST task root")
    return _under_themes(rules, themes)


def brief_prompt(policy: str, *, area: str | None = None, label_only: bool = False,
                 examples: bool = False) -> tuple[str, str]:
    """Ask for one short piece of visible evidence after the chosen class, or for the class alone.

    ``examples``: the request also holds pictures marked as examples.
    """
    digits = area == "MNIST_Digits" or (area is None and _MNIST_ROOT in policy)
    if not digits and _MNIST_ROOT in policy:
        raise ValueError("MNIST policy requires the MNIST_Digits area")
    question = area == "Tree_Question"
    labels = LABELS.get("MNIST_Digits" if digits else area, LABELS["Generative_AI"])
    system = (
        f'Classify each image independently. Choose the label first. {labels} '
        f'{ONLY_MARKED if examples else NO_EXAMPLES} '
        'Return only JSON with an items array in input order. Each item has exactly four fields. '
        'Copy image_id exactly. Return label, then conf_score (a number from 0 to 1 giving your '
        'confidence in the chosen label), then reasoning (one brief observable cue supporting '
        'the label, linked to a relevant knowledge graph rule when applicable). '
        'Use 8 to 12 plain English words, at most 25 tokens for reasoning alone. '
        'No reasoning steps, quotes or node IDs are needed.'
    )
    if label_only:
        start, _, _ = system.partition('Each item has exactly')
        system = start + 'Each item has exactly two fields. Copy image_id exactly. Return label.'
    if question:
        # A tree has no graph rules. The rest is the wording every judge gets.
        return system.replace(', linked to a relevant knowledge graph rule when applicable', ''), policy
    if area == "Flagged_Digits":
        return system, flag_start_prompt(policy)
    return system, mnist_start_prompt(policy) if digits else prompt(policy)[1]


def check_start(policy: str, area: str) -> None:
    """Refuse a graph the brief prompt cannot render, before any judge call."""
    if area == "MNIST_Digits":
        mnist_start_prompt(policy)
    elif area == "Flagged_Digits":
        flag_start_prompt(policy)


def restrict_schema(item: dict, version: str = VERSION) -> None:
    """Narrow a per-request Gemini or Anthropic schema, preserving dialect and label enum."""
    fields = ["image_id", "label"]
    if version == BRIEF:
        fields += ["conf_score", "reasoning"]
        item["properties"].update(conf_score={"type": "number"}, reasoning={"type": "string"})
    item["properties"] = {key: item["properties"][key] for key in fields}
    item["required"] = fields
    if "property_ordering" in item:
        item["property_ordering"] = fields


def load(text: str) -> object:
    """The JSON of a complete reply. A duplicate key is ambiguous."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    return json.loads(text, object_pairs_hook=unique)


def parse(text: str) -> dict | None:
    """Accept only a complete JSON reply."""
    body = load(text)
    return body if isinstance(body, dict) and set(body) == {"items"} else None


@lru_cache(maxsize=1)
def encoding():
    """Fail before calling a judge if the common evidence tokenizer cannot load."""
    try:
        import tiktoken
        return tiktoken.get_encoding("o200k_base")
    except Exception as exc:
        raise RuntimeError(f"{BRIEF} requires tiktoken and its o200k_base encoding") from exc


def short_reason(reason: str) -> tuple[str, bool]:
    """Keep the longest complete-word prefix within the shared token allowance."""
    encode = encoding().encode_ordinary
    text = reason.strip()
    tokens = encode(text)
    if len(tokens) <= MAX_REASON_TOKENS:
        return text, False
    # Start at a UTF-8-safe prefix and retreat to a word boundary. Re-encode
    # the substring because a different suffix can change token merges.
    prefix = encoding().decode(tokens[:MAX_REASON_TOKENS], errors="ignore")
    for match in reversed(list(re.finditer(r"\S+(?=\s|$)", text, flags=re.UNICODE))):
        if match.end() <= len(prefix) and len(encode(text[:match.end()])) <= MAX_REASON_TOKENS:
            return text[:match.end()], True
    return "", True


def label_fields(item: dict | None, version: str = VERSION) -> dict:
    """Malformed answers must not acquire a default class or invented evidence."""
    required = {"image_id", "label"}
    if version == BRIEF:
        required.update(("conf_score", "reasoning"))
    if item is None or set(item) != required:
        return {}
    score, cue, shortened = None, "", False
    if version == BRIEF:
        score = item["conf_score"]
        raw = item["reasoning"]
        if (type(score) not in (int, float) or not 0 <= score <= 1
                or not isinstance(raw, str) or not raw.strip()):
            return {}
        cue, shortened = short_reason(raw)
    return dict(label=item["label"], l2_label="", justification=cue, confidence=score,
                difficulty=None, is_boundary=None, is_boundary_between=[],
                policy_citations=[], policy_quotes=[], justification_too_long=shortened)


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

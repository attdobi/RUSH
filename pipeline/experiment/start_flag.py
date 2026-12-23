"""The hidden-rule test on handwritten digits, stopped on 22 December 2026.

The judges were asked whether a digit should be flagged and were never told the rule. No run
starts from this question any more. The area stays so that the stopped runs can be read, and
as a third area for the offline tests.
"""
from __future__ import annotations

AREA = "Flagged_Digits"
PREFIX = "FD"
QUESTION = "Should this handwritten digit be flagged?"
ROOT = f"""---
id: {PREFIX}.root
version: {AREA}.v0.0
title: {QUESTION}
area: {AREA}
node_type: root
parent: null
polarity: mixed
status: draft
coverage_target: {{}}
source_anchors: []
edges: []
canonical_examples: []
---
# {QUESTION}
"""
# The rules behind the labels (scripts/build_hidden_rule.py). Only a finished run's final reading
# uses them, to show how well a judge does once it is told. No judge or drafter sees them before.
TRUE_RULES = {
    "simple": "Flag the image if the digit is a 3, a 5 or an 8. Do not flag any other digit.",
    "exception": "Flag the image if the digit is a 3, a 5 or an 8 drawn with thin strokes. Do not "
                 "flag a 3, a 5 or an 8 drawn with thick strokes. Do not flag any other digit.",
}


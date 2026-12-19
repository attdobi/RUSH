"""Decision-tree policies for RUSH (the "tree arm").

The knowledge-graph arm writes its policy as Markdown nodes that a judge
re-reads on every call. The tree arm writes the policy as a binary decision
tree: each internal node asks one yes/no question about observable evidence,
a router model answers the questions, and CODE turns the answers into the
label. Given the same answers the decision is always the same.

Modules
-------
``model``     the tree itself: deciding, splitting, rendering (no model calls)
``answers``   routers (registry models, OpenAI Decisions, offline fake) and
              the append-only answer log that doubles as the cache
``growth``    impurity, split scoring, the chance guard, leaf selection
``drafter``   the prompt that proposes candidate questions for one leaf
``compiler``  rewrite an existing policy bundle as a seed tree
``crank``     the growth loop (mirrors ``scripts/run_experiment.py``)
``simulate``  offline stand-in routers for dry runs and tests
``compare``   tree run vs knowledge-graph run: quality, cost, iterations

Entry points: ``scripts/build_split_plan.py``,
``scripts/run_tree_experiment.py``, ``scripts/compile_policy_tree.py`` and
``scripts/compare_policy_arms.py``. Notes for the next agent are in
``docs/ai-handoff/HANDOFF-decision-trees.md``.

Only the dependency-free tree model is re-exported here, so importing the
package never pulls in a provider SDK.
"""
from pipeline.tree.model import (
    NO,
    UNKNOWN,
    YES,
    Decision,
    DecisionTree,
    TreeNode,
    question_id,
)

__all__ = [
    "NO",
    "UNKNOWN",
    "YES",
    "Decision",
    "DecisionTree",
    "TreeNode",
    "question_id",
]

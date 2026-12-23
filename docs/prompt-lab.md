# Prompt Lab review guide

> Updated on 2026-12-19, when the prototype was merged into the Prompt lab of pull request 4. The control names below follow the merged page: the prototype's tree is the lab's **Learning sandbox** part, and its graph gave way to the lab's **Knowledge graph** part. The prototype's own wording is on the branch `explore/prompt-lab`. The sections from "What the tree learned" on are unchanged.

**Which fact changed the outcome, and which guideline should I check?** The Prompt lab puts both questions in one tab. **Learning sandbox** lets you change a case or a training label. **Knowledge graph** lets you read versioned guidelines and inspect changes through a selected run cycle. The sandbox uses synthetic examples only. Its edits stay in the current page and cannot change a policy or launch a run.

## Try a disputed label

1. Select **GenAI images → Prompt lab → Details → Sandbox** (address `#lab-sandbox`). Start with the original examples and **Max depth 2**. Answer **No** to verified AI disclosure and **Yes** to documented retouching. The highlighted path ends at **Camera photo**. All four synthetic examples there have that label.
2. Open **Training examples**. In the **No / Yes** row, change the AI-generated count from 0 to 1. The tree refits. Select the changed answer pair to replay it. The same facts now lead to **Review** because one label conflicts with three others.
3. Choose **Restore training examples**. Set disclosure to **Unknown**. This also yields **Review**, this time because a required fact is missing. The lab treats an unknown answer separately from **No**.
4. Open **Photo editing** under related guidelines if the selected policy version contains it. Check the original clause and its version before deciding whether the label, the question or the policy needs another look.

## Investigate a relationship

Open **Knowledge graph** and search for `photo_editing`. Select the guideline to open its record beside the map. **Connection records** lists the recorded relationships, one row per edge, and marks a parent that is only inferred from the file. **Coverage and sources** shows the coverage targets and source anchors, and ends with the file's front matter as written. The version of a file may predate the selected bundle. Coverage targets describe desired sampling. **Back** in the record returns to the guideline you looked at before.

Choose AI disclosure under **Trace a path to…** in the record, or shift-click it on the map. The highlighted path uses the fewest links among those switched on in the legend, following either direction. Each step in the path bar names the recorded relationship, and its arrow preserves the recorded direction. When several paths are equally short, links that do not touch the root are tried first, then the first in the graph data wins. **Avoid the root** looks for a path that does not pass through the root guideline. A connection is a clue to investigate. It establishes neither causality nor decision precedence. The map puts the root in the center and groups guidelines by family for readability, so distance carries no score.

## What the tree learned

People wrote the two yes/no questions and supplied the labels. The [learner](../web/decision-tree.js) chooses which question to ask first and whether to split again. At each step it picks the question that most reduces label mixing, weighting each child’s Gini impurity by its size. Ties follow question order. The depth limit and minimum of two examples per child constrain complexity. [Scikit-learn’s tree guide](https://scikit-learn.org/stable/modules/tree.html) explains these choices and the risk of overfitting.

The lab adds its own abstention rule. A leaf needs at least two examples and unanimous labels. A missing answer matters only along the chosen path. Identical inputs and a fixed tree yield the same result. Neither the reliability of those inputs nor performance on new cases follows from that repeatability. The [four-pair comparison](../web/prompt-lab.js) measures changed behavior against the original tree. It counts each answer pair once, regardless of frequency. This cannot establish accuracy on new cases.

## Where the design came from

At d-ai-trader revision `88ae1fb6`, the [policy graph](https://github.com/attdobi/d-ai-trader/blob/88ae1fb671ad027b7838856e41151155d44dd40f/docs/POLICY_GRAPH.md) preserves guideline identity and source text across versions. Its [explorer](https://github.com/attdobi/d-ai-trader/blob/88ae1fb671ad027b7838856e41151155d44dd40f/static/js/policy-graph.js#L918-L993) focuses on immediate neighbors. Some [links](https://github.com/attdobi/d-ai-trader/blob/88ae1fb671ad027b7838856e41151155d44dd40f/policy_graph/edges.py) come from shared tags or word overlap. In RUSH, graph links help reviewers find related clauses. Only the fitted tree chooses the path. The [ICIJ network guide](https://www.icij.org/inside-icij/2018/01/how-to-explore-networks-and-entity-metadata-in-the-offshore-leaks-database/) inspired the searchable records and the ability to follow relationships back to source metadata.

## Proposed checks before production use

- **Specify rule behavior.** Have Policy define evidence, exceptions and precedence. Where a single rule should match, reject overlaps and explicitly handle gaps. [Camunda’s hit policies](https://docs.camunda.io/docs/components/modeler/dmn/decision-table-hit-policy/) distinguish uniqueness from first-match ordering. Test each branch, conflict, missing fact and fallback. [OPA coverage reports](https://www.openpolicyagent.org/docs/policy-testing#coverage) help locate untested rules.
- **Protect evaluation.** Assign each family of related cases to a single split. Freeze the evaluation set with independent expert labels. Keep protected cases out of prompt drafting, feature selection, fitting and threshold tuning to [avoid leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). Compare the candidate and incumbent on the same frozen inputs. Set acceptable recall, false positive rate, automatic coverage and critical-harm limits before scoring.
- **Audit every exit.** Sample representatively across automated positives, easy negatives, reused decisions and escalations. Weight results back to production traffic. Separately count independently confirmed new challenge patterns, grouping variants. Track stability on fixed checks.
- **Make decisions traceable.** Record a decision ID, rule and policy versions, evidence references, path, outcome and review reason. Mask sensitive fields as in [OPA decision logs](https://www.openpolicyagent.org/docs/management-decision-logs#masking-sensitive-data). Keep the previous version available for rollback. Approval and release remain separate decisions.

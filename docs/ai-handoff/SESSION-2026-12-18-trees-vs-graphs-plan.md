# Session note: trees versus knowledge graphs research plan (2026-12-18)

Written by a Claude cloud thread ("Write trees versus graphs research plan") for the next agent or reviewer. Read `HANDOFF.md` and the README first; this note only covers the research plan.

## What was done

- Literature search on tree and graph policies for LLM judges, with a focus on the second half of 2026 (SemTree, MYOPIA, LEDGER, Jev-Guard, Graph-Structured Rubrics, decision models such as Jev and the OpenAI Decisions API, judge reproducibility, prompt overfitting).
- Wrote the research plan "RUSH trees versus knowledge graphs from binary labels | KDD 2027 research plan" as a Google Doc in Attila's Drive, next to "RUSH and the cost of a wrong label | KDD 2027 research plan". The HTML source and the script that builds it are in the project's shared files under `trees-vs-graphs-plan/`.
- No code in this repository was changed by this thread apart from this note. No paid model call was made.

## Branch

- `claude/project-thread-sm1qim`, created from `main` at `760841f`. It holds this note only.
- Tree growth itself is implemented by a separate thread ("Add decision tree growth") on its own branch. Check that thread's handoff note for the code.

## What the plan fixes (all proposals until Attila confirms)

- Two golden sets: ai_gen_image (the `Generative_AI` area) and MNIST (`MNIST_Digits`).
- Three image roles from one frozen split plan: fit (drafter may see), gate (accept or reject edits; the UI calls it "test"), validation (locked until every policy is frozen). Pilot sizes: 100 fit, 100 gate, 200 validation per dataset. The rest of `holdout` and `validation` stays in reserve.
- Judges: `openai/gpt-6-luna-low`, `anthropic/claude-haiku-5-5-low`, `google/gemini-3.5-flash-lite`. Drafter for both arms: `openai/gpt-6.2-sol-medium`. Gate: metric only.
- Six arms: direct prompt, graph v0.1, tree v0.1 (seed tree compiled from v0.1), graph grown, tree grown as program, tree grown as document.
- Measures: panel macro F1 on validation, ledger cost (learning, serving, update), cycles to target, and flip rate across three uncached reruns.
- Spend stages with hard caps: smoke test $2, pilot seed one $40, seeds two and three $60. Nothing runs without Attila's approval.

## What is left

- Attila to review the plan and answer its six open decisions (starting point of both arms, MNIST as ten classes or binary, router choice, Gemini judge, margin and caps, which plan goes to the KDD January cycle).
- Freeze split plans and the analysis plan before the first paid call.
- The plan could not be reconciled with the earlier tree study specification mentioned in the December handoff notes, because that branch is not on GitHub.

## Update 2026-12-19 01:05 UTC, from the tree growth thread (not verified by this thread)

- The tree arm is on branch `claude/project-thread-3uzc1s` (pull request 3). Its how-to is `docs/ai-handoff/HANDOFF-decision-trees.md` on that branch.
- Scripts the plan maps to: `scripts/build_split_plan.py` (defaults 100 fit, 100 gate, 200 validation), `scripts/run_tree_experiment.py`, `scripts/compile_policy_tree.py` (v0.1 seed tree), `scripts/run_experiment.py --split-plan` (graph arm), `scripts/compare_policy_arms.py` (report).
- Controls from the plan that now exist there: validation lock in the tree arm, rejection of drafted questions that ask for the label or name a training item, sha256 and near duplicate checks in the split plan, flip rate on a seeded subset, the all questions per request variant, and the tree read as a document.
- Plan items still not built: the direct two line prompt arm, a flip rate driver for the graph arm, multi seed aggregation, and refusing cache lookups for validation images in the graph arm.
- Findings to keep in mind: a MNIST tree needs at least nine accepted splits, so use the seed tree, more splits per cycle or more cycles; the graph arm scored 0.96 to 1.00 gate macro F1 at cycle 0 in the six July MNIST runs, so MNIST has little headroom; the near duplicate check found none for ai_gen_image and 7 look-alike digits for MNIST.

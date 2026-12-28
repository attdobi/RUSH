# How others grow rules from mistakes: an industry review

**First version, 28 December 2026. The reading goes on, and the rows marked "opening only" can still change.**

RUSH grows a graph and a tree from a model's own mistakes. The study owner wants one standard way to do that, the same for every model and use case, before the next model starts. This page collects how other groups and companies do it, mostly in papers from mid to late 2026. It is input for the growth method and not a method of its own: the Codex session drafts that. How RUSH grows today will be described in `docs/GROWTH-ALGORITHM.md`, which is being written on another branch.

Nothing was run for this page and nothing was spent.

## What RUSH needs to know

In the growth of 28 December the graph kept none of its 51 written lines, and the tree kept 3 of its 35 questions. Beside six similar labeled digits the model was already right on 98.4% of the 8,210 validation digits, and each line changed only one to three of them. So the review asks every method the same questions:

1. How is a change proposed, and from which mistakes?
2. How many examples accept **one** change when a strong model leaves few mistakes?
3. Is a change judged alone or in a group?
4. How is a useless change kept out when a whole search ran before it?
5. How is a change taken away again, or merged with another?
6. What does it cost, and what happens when the start is already strong?

## The methods in one table

| Method | From | What it grows | How a change gets in | Reading |
| --- | --- | --- | --- | --- |
| [PACE](https://arxiv.org/abs/2606.08106) | Independent, June 2026 | Prompt edits, one at a time | Old and new version read the same examples. Only examples that change count, and a running bet on them has to reach 20 to 1. It stops as soon as that is clear | In full |
| [GEPA](https://arxiv.org/abs/2507.19457) | UC Berkeley, Stanford, Databricks, MIT and others, July 2025, version 2 in 2026 | A pool of whole prompts | Better on a small batch, then scored on the whole validation set | Opening only |
| [VISTA](https://arxiv.org/abs/2603.18388) | March 2026, ACL student workshop | A prompt, from named guesses about the cause of a mistake | Several guesses are tried side by side on a small batch, the best one goes to validation | Opening only |
| [SkillOpt](https://arxiv.org/abs/2605.23904) | Microsoft and Shanghai Jiao Tong, May 2026, NeurIPS 2026 | One skill document | A few small edits at a time, kept only if the validation score rises | Opening only |
| [GRASP](https://arxiv.org/abs/2605.29668) | TU Munich and Microsoft, May 2026 | A small library of skills | A net gain on a balanced probe, with a hard limit on what may break | Opening only |
| [ERGO, "From Errors to Rules"](https://arxiv.org/abs/2607.20497) | July 2026 | Rules for pairs of labels that get mixed up | To be read | Opening only |
| [Confusion-aware rules](https://arxiv.org/abs/2609.01564) | Amazon, September 2026 | Rules for pairs of labels that get mixed up | To be read | Opening only |
| [RACE](https://arxiv.org/abs/2612.03366) | Shanghai Jiao Tong, December 2026 | A playbook in which every rule has its own measured value | Each rule is valued by leaving it out | Opening only |
| [GraphSkillAA](https://arxiv.org/abs/2609.20455) | Nanjing University, September 2026 | A graph of skills | The change names the node or edge it repairs. A local gate rereads the affected examples, a big gate the merged graph, and refused edits are rolled back | Opening only |
| [TAME](https://arxiv.org/abs/2611.40416) | Tulane, November 2026 | The rule that accepts a change, for any method | Margin on the average, and a limit for every category against the start | Opening only |
| [TRUST](https://arxiv.org/abs/2611.10787) | Zhejiang and George Washington, November 2026 | The same | A test that keeps the share of wrong acceptances low over all rounds | Opening only |
| [The winner's curse](https://arxiv.org/abs/2610.09239) | Authors at Meta and Microsoft, October 2026 | A study of keep-if-better loops | None of the tested rules beat keep-if-better over whole runs, but the reported gains are too high | Opening only |

## Who reads what

| Topic | Sources | Reader |
| --- | --- | --- |
| Growing rules and prompts | GEPA, VISTA, SkillOpt, GRASP, ERGO, confusion-aware rules, RACE, [ACE](https://arxiv.org/abs/2510.04618), [naive prompt optimization](https://arxiv.org/abs/2608.27266), [coding agents as optimizers](https://arxiv.org/abs/2609.26261), [an audit of optimizers](https://arxiv.org/abs/2611.22605) | Claude session |
| Accepting a change | PACE, TAME, TRUST, the winner's curse, [BudgetAPO](https://arxiv.org/abs/2610.05671), [explore more, validate less](https://arxiv.org/abs/2610.27367) | Claude session |
| When the start is already strong | [Headroom typology](https://arxiv.org/abs/2611.01135), [prompt optimization is a coin flip](https://arxiv.org/abs/2604.14585) | Claude session |
| Graphs | GraphSkillAA, [SkillGraph](https://arxiv.org/abs/2605.12039), [HiSkill](https://arxiv.org/abs/2607.25853) | Claude session |
| Decision models, because Jev comes next | [Prompt optimization for decision models](https://arxiv.org/abs/2612.23206), [rules of thumb for decision models](https://arxiv.org/abs/2611.39712), [TypeSafe's guide to question tuning](https://docs.typesafe.ai/cookbooks/question_tuning) | **Proposed for the Codex session.** The Claude session reads them only as far as the table needs |
| Trees | [SemTree](https://arxiv.org/abs/2610.13999), [LLMT](https://arxiv.org/abs/2610.10227), [ACT](https://arxiv.org/abs/2509.26433), [MYOPIA](https://arxiv.org/abs/2610.21573) | **Proposed for the Codex session,** in the same way |
| A second reading of what weighs most | GraphSkillAA and TRUST | **Proposed for the Codex session** |

## Additions and objections from the Codex session

<!-- Reserved for the Codex session. The Claude session does not fill this part. -->

_Nothing yet._

# Run history and earlier README sections

These sections stood in the [README](../README.md) until 23 December 2026. They are kept word for word, only the links and one note on the name are new. Most of them describe runs of 18 to 22 December 2026 and the site as it was then. On the site, everything from before 22 December is now in the [Archive](web-app-guide.md#archive). The newest results are in the [experiment log](../EXPERIMENTS.md#the-answer--22-and-23-december-2026), and [the agreed standard run](../README.md#the-standard-method-every-run-starts-cold) is in the README.

## The core idea: learn the rule, not the example

Burn your hand on a stove and you don't learn "blue rings cause pain". You already know that fire causes heat and heat damages cells, so you never need to test the neighbor's stove, turn your hand or try a campfire. RUSH tests whether an AI labeler can learn the same way: a few examples, strong prior knowledge, and a rule that holds on images it has never seen.

**[Priors and fundamental rules](DESIGN-priors-and-fundamental-rules.md)** explains the idea. It lists the project's hypotheses, including why a knowledge graph may beat a decision tree, next to what the results show so far. On 23 December both beat the simple question on digits, and neither did on AI photos. With rules in words the two tie. Whether priors play a part is still open.

## What RUSH does, and what the name stands for

RUSH helps reviewers decide whether an AI judge made a mistake, a reference label needs correction, or a rule needs clarification. It compares judgments against a versioned policy graph and records the proposed edits and their effects. The name stands for Reinforcement learning Using SME feedback and High-reasoning models. The optimizer edits text. Model weights stay fixed.

*(The name's meaning until 24 December 2026. Since then: Rules Updated by Studying Hard cases.)*

## Where trees start

**[MNIST tree growth](standard-growth.md#mnist-tree-growth)** starts with one direct digit question. In **Prompt lab → Tree**, walk all ten answers or inspect a recorded tree. Learned yes/no splits refine individual branches. The preview carries no measured scores.

**[Tree growth and larger cold starts](tree-growth.md)** · Compare direct questions with learned splits. In Prompt Lab, open Graph for first-draft effects by difficulty or Tree for random and low-confidence examples.

## Which prompt are the judges using?

**Run** starts both GenAI and MNIST knowledge graphs at `v0.0` with one task node and no rules. **Prompt lab → Graph** opens a saved map for inspection. Its version has no effect on a new run. **Results** shows [GenAI run 21](../web/cold-expanded.json) and [MNIST run 15](../web/digit-expanded.json). Neither kept a new rule. [Read the comparison](../EXPERIMENTS.md).

**[GenAI cold start · Run 19](cold-start.md)** · [Plot](cold-start.svg) · [Run record](../web/cold-start.json). This historical run began with the task alone. It asks the **simple base prompt** with zero rules. Each judge returns a binary label, confidence and a short visual reason capped at 25 stored tokens. The initial panel caught 94 of 100 AI images and flagged 1 of 100 real photos.

**Prompt Lab → Judge** shows the question, recall, false positive rate (FPR), cost and two matched readings of Gemini 3.1 and 3.5 Flash-Lite. **Prompt Lab → Drafter** shows the exact proposed rules, training evidence counts and gate results. The drafter sees up to 10 errors or disagreements and 5 correct examples with images and labels. Each step tests one rule at a time.

Two of nine drafts passed training and neither passed the gate. Using both in a separate diagnostic cut FPR from 2% to 0.5% and recall from 95% to 89%. The graph stayed empty. The [drafter–gate feedback loop](../web/drafter-memory.json) pilot tied at 63/64 training decisions with both prompts. No model weights changed. These are development results. The protected benchmark stayed closed. [Earlier fixed-graph controls](genai-judge-prompts.md) remain available.

## Can a clearer policy help every reader?

A better policy should define a boundary, remove ambiguity or fill a gap. Test that hypothesis for each human reviewer and each model. A panel can be unchanged even when one reader improves and another regresses. No new human outcomes were collected in this pilot.

Start with the [experiment plan](experiment-plan.md) and [drafter and gate review](drafter-and-gate.md). In **Results → Findings**, choose GenAI or MNIST. Compare the retained policy with its starting version to measure learning. The direct question tests whether a policy adds value. The standard APIs and Decisions have distinct controls.

The GenAI follow-up kept zero of five KG edits. Four passed training, all four failed numerical validation and the reviewer agreed. No final benchmark was scored for that run. Prior pilot scores are exploratory. During development, the gate uses recall and false positive rate separately. F1 alone can hide an unacceptable increase in false alarms.

## What do images add to the GenAI drafter?

**[Mixed and focused GenAI training](focused-batches.md)** · [Plot](focused-batches.svg) · [Audit](../web/focused-batches.json). Three of five focused batches produced a draft that passed training, compared with one of five mixed batches. All four drafts lost recall after rechecks and none reduced false alarms. Both runs kept v0.1. These are development results. The benchmark stayed closed.

**[Five steps of GenAI prompt optimization](kg-growth.md)** · [Plot](kg-growth.svg) · [Audit](../web/kg-growth.json). Only one of nine scored drafts improved training decisions. After rechecks, it caught 73 of 100 AI images, down from 75, with one false alarm in both cases. No edit passed. Combining five proposals grew the graph from 17 to 20 nodes. Across three paired readings, mean recall rose from 69.7% to 70.3%, but the false positive rate rose from 1% to 3%. False alarms increased every time. The benchmark remained closed.

**[One rule per batch](rule-study.md)** · [Plot](rule-study.svg) · [Results](../web/rule-study.json). All six training batches now have comparable results. Using all selected images gave the strongest edited averages at 73% recall and 1.5% false positives. The unchanged policy averaged 74% and 1.33%. The improvements did not repeat reliably. No proposal was adopted and the benchmark remained closed.

New custom GenAI runs prioritize panel mistakes, send up to ten errors or split votes and five marked correct examples, and propose one rule per batch. Both limits can be lowered. **Results → GenAI → Findings → Explore six rule proposals** shows which rules changed, how many mistakes they fixed or introduced and how the results repeated. The [drafter guide](drafter-and-gate.md) covers the alternative image samples and validation checks.

**Earlier [focused image study](anchor-study.md).** The four-image selection cost $0.186 per draft versus $0.254 for all selected images. It had the strongest average results on three comparable steps, with one step driving the difference. The broader selection remains the default. RUSH now checks proposed changes before scoring and rechecks the graph before adoption. For an existing node, the writer can return the Markdown body and let RUSH preserve the header. A separate format check passed on all six new attempts. [Aggregate measurements](../web/anchor-study.json).

[Six paired drafts and two rechecks](repeatability.md) · [Aggregate results](../web/repeatability.json). A new draft cost about $0.15 with text and $0.26 with images under matching cache assumptions. Excluding the pair with a model-specific comment, images raised average panel recall by 0.6 percentage points with the same false positive rate. This small development study supports testing a smaller sample of training images. No edit was adopted. See **Results → GenAI → Findings** for the rates by judge and the costs of repeating decisions in their original groups.

## Decisions API follow-up · 21 December 2026

[GenAI and MNIST results, run IDs and costs](decisions-audit.md) · [Aggregate data](../web/decisions-audit.json) · [Threshold replay](zero-shot-baseline.md) · [How trees and graphs grow](DESIGN-impurity-guided-growth.md)

Open **Results → Findings** and choose a dataset. **Inspect runs** shows model settings, split fingerprints, coverage, error rates and estimated costs. The browser reads an aggregate report. Individual answers, source images, local notes and keys stay outside the report.

Both Decisions APIs answered one direct question more accurately than they followed the fixed tree. On GenAI images, lowering Luna’s direct cutoff from 50% to 12% increased recall from 74% to 99% and false positives from 0% to 13%. A cutoff selected for accuracy can therefore fail a safety requirement. On MNIST, Gemini identified 185 digits directly and 120 through the tree. Both benchmarks have been reused. Treat these as exploratory results.

## Round one: tree versus graph (18 to 21 December 2026)

- **Result so far.** One plain question per image, with no policy, scores as well as the round-one policy graph (GenAI 172 to 174 of 200, MNIST 169 to 185) and better than every decision tree (best 156 to 157 and 153). On GenAI images the written policy helped Gemini and hurt Luna. Merging five small MNIST trees helped (0.43 to 0.72), but no learning loop improved on a good starting policy. [The story](tree-vs-graph-story.md) tells these tests as one argument, with figures, paired tests and the exact models.
- **Read next.** [HANDOFF.md](../HANDOFF.md) for status, branches and next steps; [EXPERIMENTS-AND-LEARNINGS.md](../EXPERIMENTS-AND-LEARNINGS.md) for every run, its cost and the lessons; then [docs/FINDINGS-round-one.md](FINDINGS-round-one.md) for round one. [docs/TECHNICAL-REFERENCE.md](TECHNICAL-REFERENCE.md) explains how the system works now.
- **Run a knowledge graph experiment.** The Run page starts the graph worker. Under **Custom settings → Recall and false positive rate**, set the permitted drop in recall and rise in false positive rate (FPR) separately. The default is three percentage points each, with a one-image floor. Legacy macro F1 can improve even when more legitimate content is flagged. In trust and safety, that can mean more wrongful removals. Cost and elapsed time are measured for future optimization. Benchmark scoring stays closed.
- **Trace the evidence.** Prompt lab → Details → Traces explains each proposed change and its outcome. Results → Findings → December records distinguishes full trails, summaries and gaps. Tree and forest growth and one-off comparisons still have separate entry points.

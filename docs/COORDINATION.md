# RUSH research coordination

**Updated 26 December 2026.** Use this page to divide current work. The [shared handoff](../HANDOFF.md#notes-log) records completed work, checks and decisions.

The goal is to get the most accurate decisions per dollar at a tested quality threshold. We measure recall, false alarms and coverage before comparing cost.

- **Learning** improves a judge with rules and labeled examples drawn from earlier mistakes.
- **Graduation & Escalation** tests which cases inexpensive judges can decide and when to ask a stronger judge.

## Current work

| Work | Owner | Status | Next action |
| --- | --- | --- | --- |
| **Knowledge graph test** | Codex session | Running since 26 December with GPT-6 Luna Decisions. Approved by the study owner, at most $5 | Choose one version on development images, then read the final images once. |
| Knowledge graph test | Claude session | Plan and code reviewed before the final reading | Check the result from the stored answers. No paid run. See [the next steps](#knowledge-graph-the-next-steps) below. |
| Escalation on photos | Claude session | Photo comparison done from stored answers, corrected on 25 December | No paid test is planned. See [AI photos](#ai-photos-what-the-stored-answers-show) below. |
| Escalation on photos | Codex session | Decisions comparison checked | After the Haiku comparison, independently check the image sets, shared errors, baselines and cost estimates. |
| Escalation on photos | Study owner | Pending review | Choose one candidate and approve its quality limits and spending cap before any new paid test. Review any publication separately. |

## Knowledge graph: the next steps

The study owner put the knowledge graph first on 26 December. The decision tree is its comparison. **Only step 1 is approved.**

### 1. Now: does a growing graph help a Decisions API?

GPT-6 Luna reads the same images with the plain question, with four versions of a graph and with random labeled examples. On digits the versions are:

| Version | What it holds |
| --- | --- |
| 1 | Ten labeled examples, one for the most frequent confusion of each digit |
| 2 | Two more: another example of the strongest confusion, and a counterexample |
| 3 | The same twelve and a rule |
| 4 | The same twelve, the rule and an exception to it |

- **Fair comparison.** All arms get the same question and the same requests. Each version has a random control with as many examples, and is also compared with the version before it.
- **Images.** The version is chosen on 1,300 digits and 600 photos that were read before. The final digits are 5,000 from [QMNIST](https://github.com/facebookresearch/qmnist) that no model here has read, because [MNIST has too few left](../HANDOFF.md#unread-images). 5,000 older photos are set aside as well. They go out whole, not cropped.
- **What it can show.** On 1,300 digits two versions have to differ by about 10 mistakes per 1,000 before chance is ruled out, on 5,000 by about 5. The graph's choice of examples has shown its worth only if it clearly beats random ones too. [Any labeled digits help](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026), that is known.
- **Two choices for the study owner, before the final reading.** Only the chosen version is read at the end so far. Reading all four versions and four random sets would show what each step of the growth adds, for about $1 more. And if no version passes on the development photos, the final photos could stay unread for step 2.

### 2. Next: a graph that really grows, on the two RTX 3090s

- **First the same test with open decision models:** the same images, graph versions and random examples. That shows whether the result holds for them too.
- **Then one of them grows its own graph** with [`--clusters 8`](TECHNICAL-REFERENCE.md#clusters), which keeps up to eight rules in one step, each for another kind of mistake. The setting is built, and no run has used it. It needs about 1.8 times as many answers per step, and on our own cards answers cost only electricity.
- **Digits first.** Haiku's mistakes on them fell into [14 or 15 clusters, those on the older photos into 3 to 5](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026).
- **Code that is missing.** Growth works with chat models only ([`build_client`](../pipeline/providers/registry.py) knows no `decisions/` model). A decision model has to be able to learn, whether it runs on our cards or at OpenAI or Google. Writing and testing this costs nothing.
- About 45,000 more QMNIST digits are unread, enough for the final readings.

### 3. Later: each image gets only its part of the graph

Until now the whole graph goes along with every image. So [every new rule makes all answers dearer and can spoil answers that were right](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026), which limits how large a graph can get. The links could change that. The first answer, for example a 6, selects the confusions linked to it, and only their examples go along when the question is asked again.

The nearest result: Haiku got [9,822 instead of 9,708 of 10,000 training digits right](../EXPERIMENTS.md#examples-chosen-for-each-digit) when its graph came with the six labeled digits most like the one to read. The test needs two controls: as many random examples, and the plain question asked twice.

### 4. The tree as the comparison

The same rules, once as a graph with all questions in one request, and once as a fixed path ([H8, test E6](DESIGN-priors-and-fundamental-rules.md#experiments)). A few dollars. It can wait, because on digits [a tree helped neither Decisions API](../EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree).

## Escalation on photos

The [Decisions comparison](../HANDOFF.md#decisions-models-on-400-photos) is the baseline. The next question is whether a different pair catches more mistakes at a lower cost while meeting the same quality limits.

## AI photos: what the stored answers show

No model was called for this. [All tables and ranges](../HANDOFF.md#haiku-pairings-on-ai-photos).

**Correction of 25 December.** Haiku, then Sonnet, then Opus was first reported as 64% cheaper than Opus on newer photos. It is, but it raises 2.9 points more false alarms than Opus. The limit stays at 0.5 points. Designs that keep it cost about $3.00 per 1,000 photos instead of $4.04, so the saving there is **about 25%**. The result for older photos stands: Haiku with Luna Decisions is the cheapest pair.

| Photos | Best without Anthropic models | Haiku alone |
| --- | --- | --- |
| Older | 95.4% right, $0.29 per 1,000 | 98% right, $0.20 per 1,000 |
| Newer | 83% right, $1.06 per 1,000 | 87% right, $0.14 per 1,000 |

- **Escalation between cheap judges works on digits, but not on photos yet.**
- **Target for a local model:** beat Haiku alone on photos, and be wrong on at most about 1% of the half it is surest about.
- **The $25 test with Sonnet and Opus was not run.** The owner wants no more paid tests with Anthropic models, unless they matter for the original work or are very cheap.
- **Still open:** no newer photos were read by both Haiku and a Decisions model.

## Haiku pairings

Use the [handoff notes log](../HANDOFF.md#notes-log) for verified results. Compare only matched photos. Report the model versions, prompt and request format, shared image count, agreement by answer, shared misses and false alarms, unanswered cases, referral volume and estimated cost. The earlier three-judge comparison used different photos and Gemini Flash-Lite. Keep it separate from Gemini Decision 2.

## Next comparison

1. Use previously scored development photos to compare Haiku with each Decisions model. Include two readings by Haiku as a control where available. Report older and newer photo sets separately.
2. Compare each judge alone, Opus on disagreements or missing answers, Opus on the same number of randomly chosen cases and Opus alone. Keep the same first judge on unreviewed cases. Replay the options from the same saved answers.
3. Compare cost per 1,000 correct decisions at fixed recall and false alarm limits. Include both initial judges, escalations and unanswered cases. Keep challenge cases separate from protected evaluation.
4. Before a paid confirmation, check the source pairs and image hashes for prior use. Freeze the candidate, prompts, cutoffs, pass rules, sample and budget. Report paired 95% intervals by dataset. Keep the Sonnet and Opus replay as a separate reference.

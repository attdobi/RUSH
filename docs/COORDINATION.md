# RUSH research coordination

**Updated 25 December 2026.** Use this page to divide current work. The [shared handoff](../HANDOFF.md#notes-log) records completed work, checks and decisions.

The goal is to get the most accurate decisions per dollar at a tested quality threshold. We measure recall, false alarms and coverage before comparing cost.

- **Learning** improves a judge with rules and labeled examples drawn from earlier mistakes.
- **Graduation & Escalation** tests which cases inexpensive judges can decide and when to ask a stronger judge.

## Current work

| Owner | Status | Next action |
| --- | --- | --- |
| Claude session | Photo comparison done from stored answers, corrected on 25 December | No paid test is planned. See [AI photos](#ai-photos-what-the-stored-answers-show) below. |
| Codex session | Decisions comparison checked | After the Haiku comparison, independently check the image sets, shared errors, baselines and cost estimates. |
| Study owner | Pending review | Choose one candidate and approve its quality limits and spending cap before any new paid test. Review any publication separately. |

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

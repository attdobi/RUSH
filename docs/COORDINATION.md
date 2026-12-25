# RUSH research coordination

**Updated 25 December 2026.** Use this page to divide current work. The [shared handoff](../HANDOFF.md#notes-log) records completed work, checks and decisions.

The goal is to get the most accurate decisions per dollar at a tested quality threshold. We measure recall, false alarms and coverage before comparing cost.

- **Learning** improves a judge with rules and labeled examples drawn from earlier mistakes.
- **Graduation & Escalation** tests which cases inexpensive judges can decide and when to ask a stronger judge.

## Current work

| Owner | Status | Next action |
| --- | --- | --- |
| Claude session | Pair comparison done from stored answers | [Haiku pairings on AI photos](../HANDOFF.md#haiku-pairings-on-ai-photos). Haiku with Luna Decisions is the cheapest pair on older photos. On newer photos a cheap first judge saves almost nothing within 0.5 points of Opus. Without Anthropic models the cheap judges stay below Haiku alone. No newer photos were read by both Haiku and a Decisions model yet. The paid test proposed earlier was not run. |
| Codex session | Decisions comparison checked | After the Haiku comparison, independently check the image sets, shared errors, baselines and cost estimates. |
| Study owner | Pending review | Choose one candidate and approve its quality limits and spending cap before any new paid test. Review any publication separately. |

The [Decisions comparison](../HANDOFF.md#decisions-models-on-400-photos) is the baseline. The next question is whether a different pair catches more mistakes at a lower cost while meeting the same quality limits.

## Haiku pairings

Use the [handoff notes log](../HANDOFF.md#notes-log) for verified results. Compare only matched photos. Report the model versions, prompt and request format, shared image count, agreement by answer, shared misses and false alarms, unanswered cases, referral volume and estimated cost. The earlier three-judge comparison used different photos and Gemini Flash-Lite. Keep it separate from Gemini Decision 2.

## Next comparison

1. Use previously scored development photos to compare Haiku with each Decisions model. Include two readings by Haiku as a control where available. Report older and newer photo sets separately.
2. Compare each judge alone, Opus on disagreements or missing answers, Opus on the same number of randomly chosen cases and Opus alone. Keep the same first judge on unreviewed cases. Replay the options from the same saved answers.
3. Compare cost per 1,000 correct decisions at fixed recall and false alarm limits. Include both initial judges, escalations and unanswered cases. Keep challenge cases separate from protected evaluation.
4. Before a paid confirmation, check the source pairs and image hashes for prior use. Freeze the candidate, prompts, cutoffs, pass rules, sample and budget. Report paired 95% intervals by dataset. Keep the Sonnet and Opus replay as a separate reference.

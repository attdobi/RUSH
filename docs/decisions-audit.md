# Decisions audit · 21 December 2026

On both datasets, **asking directly beat following a fixed tree** for each Decisions model. The best GenAI score came with a tradeoff. Lowering the cutoff on Luna’s direct score from 50% to 12% caught 25 more AI images and wrongly flagged 13 more real photos. On MNIST, Gemini named 185 digits correctly but reached only 120 correct leaves in the tree.

Each dataset used 100 validation images and 200 separate benchmark images, balanced by class. The same images and reference labels were checked across methods within each dataset. These are repeated comparisons on a working benchmark. Small differences need confirmation on fresh data.

## Zero-shot questions used in the four direct runs

Each [Decisions request](../pipeline/providers/decisions.py) sent one image and the shared text “Look at the image and answer the question.” It supplied one typed question, with no policy, examples, tree, router or graph.

| Dataset | Exact question | How the default answer was scored |
| --- | --- | --- |
| GenAI images | Is this image AI-generated (made by a generative image model) rather than a real photograph? | Count as 1 for yes when the yes probability is at least 0.50, otherwise 0. The API returned a probability. |
| MNIST digits | Which handwritten digit, 0 to 9, does the image show? | Choose one of the ten digit options, each described by its numeral and name. Score the chosen digit. |

Since 22 December the Decisions models get the judges' words for digits too: “Review the image and return the digit in the image (0–9).” Do not pool digit scores from the two questions.

The separate direct **chat** comparisons from round one replaced policy text with a single question inside the usual labeling instructions. They are distinct controls for the graph runs. Gemini 3.1 Flash-Lite and GPT-6 Luna low scored 162 and 167 on GenAI images (`20261221T042653-41a64db9`) and 187 and 194 on MNIST (`20261221T042849-2a14a703`). Their costs sit outside this follow-up.

## Cutoff tuning and policy optimization

**Cutoff tuned** means we reused the model answers and picked the score threshold on 100 separate validation images. For the tree, we also switched from taking one path to combining probabilities across paths. Both replays held the prompt, tree questions and rules fixed. [Policy or prompt optimization (APO)](ARCHITECTURE-apo.md) changes the instructions or questions themselves. Neither comparison measures a gain from APO.

A direct score of 0.20 means the estimated probability of AI generation is 20%. With the rule `score >= cutoff`, a 50% cutoff leaves that image unflagged and a 12% cutoff flags it. Confidence in the preferred answer can be 80% for “real” in either case. Cutoffs apply to any comparable binary score. Choose them separately by model, prompt and question batch. For safety decisions, compare recall at a prespecified false positive limit. These exploratory cutoffs maximize accuracy.

## Decisions models and question types

| Provider | Model in these runs | Yes or no | Digit |
| --- | --- | --- | --- |
| [OpenAI](https://developers.openai.com/api/docs/guides/decisions) | `gpt-6-luna` | `predicate` | `choice` |
| [Google](https://aistudio.google.com/docs/decisions-api) | `gemini-decision-2` | `noul` | `choice` |

As of 21 December 2026, OpenAI lists one supported Decisions model. Google lists Decision 1 and Decision 2. We used the newer [Decision 2](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) and did not measure Decision 1. Both providers also support ordered rubric scoring, which we did not use. The chat judges in the graph comparison are separate from these Decisions calls.

## GenAI images

The benchmark contained 100 AI images and 100 real photos. Recall counts AI images caught. The false positive rate counts real photos wrongly flagged. Costs are estimates per 1,000 images from recorded benchmark usage.

| Decisions model | Method | Cutoff | Right of 200 | Recall | False positive rate | USD per 1,000 |
|---|---|---|---|---|---|---|
| GPT-6 Luna | Direct | 0.5 | 174 | 74% | 0% | 0.1082 |
| GPT-6 Luna | Direct, tuned cutoff | 0.12 | 186 | 99% | 13% | 0.1082 |
| GPT-6 Luna | Tree path | 0.5 | 105 | 5% | 0% | 0.1643 |
| GPT-6 Luna | Tree probability, tuned cutoff | 0.0397 | 154 | 81% | 27% | 0.1643 |
| Gemini Decision 2 | Direct | 0.5 | 172 | 79% | 7% | 0.1180 |
| Gemini Decision 2 | Direct, tuned cutoff | 0.261240… | 171 | 85% | 14% | 0.1180 |
| Gemini Decision 2 | Tree path | 0.5 | 114 | 16% | 2% | 0.1407 |
| Gemini Decision 2 | Tree probability, tuned cutoff | 0.134121 | 156 | 64% | 8% | 0.1407 |

All eight readings covered 200 images. A direct call asked one question. A tree call asked all four questions together. The path followed yes at 0.5 or higher. The tuned tree combined the probabilities of paths leading to AI leaves. For each tuned row, the cutoff maximized validation accuracy over observed scores, breaking ties at the upper midpoint of the first longest stretch of maxima. The benchmark reused that exact cutoff and the original replies.

### Policy graph and third vote

The chat judges used different API calls and prompts from the Decisions comparison. Each read the full policy or a subset selected by Gemini Decision 2. Routing kept nodes at probability 0.2 or higher, unanswered nodes and required context.

| Judge and policy | Answered of 200 | Right of 200 | Recall | False positive rate | USD per 1,000 |
|---|---|---|---|---|---|
| GPT-6 Luna Low, full | 200 | 126 | 28% | 2% | 1.1261 |
| GPT-6 Luna Low, routed | 200 | 133 | 33% | 0% | 1.1127 |
| Gemini 3.1 Flash Lite, full | 199 | 173 | 83% | 9% | 1.3247 |
| Gemini 3.1 Flash Lite, routed | 199 | 174 | 83% | 8% | 1.4269 |
| Both full judges agree | 133 | 128 | 28% | 0% | 2.4508 |
| Full judges with Haiku 5.5 | 197 | 156 | 57% | 1% | 2.6957 |

Flash Lite returned an unreadable answer on the same photo in both arms. Missing answers counted as wrong for individual judges. The two voting policies left unresolved cases unflagged, so an unresolved real photo counted as correct. Among resolved cases alone the scores were 116/133 and 155/197.

Haiku voted on 66 disagreements between valid full-policy answers. Median response times were 3.68 seconds per Haiku call, 2.97 for Luna and 2.01 for Gemini. The latter two each read all 200 full-policy inputs. Haiku read only disagreements. These timings include invalid answers and do not measure end-to-end throughput. It added 29 correct flags and one false flag. Two third votes and one primary vote remained invalid. Each routed judge’s standalone cost includes the router. The router kept an average of 12.2 of 17 nodes per image and cut judge input tokens by about 21%. Sharing it once across both judges reduced the pair’s cost for 200 images from $0.49016025 to $0.47332920, a 3.43% saving.

## MNIST digits

Direct scoring used the provider’s chosen digit, including probability ties. The fixed tree asked nine questions together and used the same 0.5 branch rule. Recall and false positive rates average the ten digits equally, comparing each digit with all others.

| Decisions model | Method | Answered of 200 | Right of 200 | Recall | False positive rate | USD per 1,000 |
|---|---|---|---|---|---|---|
| GPT-6 Luna | Direct | 200 | 169 | 84.5% | 1.72% | 0.0239 |
| GPT-6 Luna | Tree path | 196 | 33 | 16.5% | 9.06% | 0.1484 |
| Gemini Decision 2 | Direct | 200 | 185 | 92.5% | 0.83% | 0.1307 |
| Gemini Decision 2 | Tree path | 200 | 120 | 60% | 4.44% | 0.1612 |

Luna refused the root question once in validation and four times on the benchmark. A refusal invalidates a path only when the path reaches that question. All four benchmark paths counted as wrong, including one whose default leaf happened to match the reference.

## Run ledger

The eight runs recorded **3,466 calls and $1.3100284** in estimated usage costs. The ledger counts each call once, including validation calls. Tuning and voting reuse earlier replies. The third-vote row charges only the additional calls. Earlier tree construction is outside this total.

| Dataset | Run | Run ID | Calls | USD |
|---|---|---|---|---|
| GenAI | Luna direct | `zs-20261221T070153-1c0ba9` | 300 | 0.031952875 |
| GenAI | Gemini direct | `zs-20261221T070209-d3ff2a` | 300 | 0.035392300 |
| GenAI | Both tree models | `texp-20261221T070352-9c08b2` | 600 | 0.090957900 |
| GenAI | Router and both graph arms | `kgs-20261221T070335` | 1,000 | 0.963489450 |
| GenAI | Third votes | `tie-kgs-20261221T070335` | 66 | 0.048970875 |
| MNIST | Luna direct | `zs-20261221T070242-8d5577` | 300 | 0.007170000 |
| MNIST | Gemini direct | `zs-20261221T070250-8b74af` | 300 | 0.039210000 |
| MNIST | Both tree models | `texp-20261221T070425-a45fac` | 600 | 0.092885000 |

## Trace and rebuild

Public code revision `c016b1c071fe6836ffc21e82d9f789a9c185ee7c` includes the sanitized runners, offline replay and tests. The following local identifiers describe provenance only. The direct runs recorded local revision `178e5a76` in their metadata. The tree and graph runs share that batch origin. Local revision `9601d698` identifies the exact third-vote runner.

The [public aggregate](../web/decisions-audit.json) includes split and tree fingerprints, exact cutoffs, counts, settings and costs. The [offline generator](../scripts/build_decisions_audit.py) checks image sets and reference labels, replays predictions and reconciles costs. It requires the private logs for all eight runs. From the repository root with those logs available, run

```sh
python scripts/build_decisions_audit.py
```

The generator uses the Python standard library and makes no model calls. The public file contains aggregates only. Independent item-level replay requires the private inputs.

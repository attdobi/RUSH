# RUSH model selection and cost check

> **22 December update.** The standard Gemini judge is now 3.5 Flash-Lite. On the same 200 development images, read twice, it flagged 9.5% of real photos against 19.5% for 3.1 Flash-Lite, with recall of 82% against 84.5% ([measurements](cold-start.md#gemini-flash-lite-on-the-simple-base-prompt)). The drafter is GPT-6.3 Astra at medium. The recommendations below are the record from 18 and 19 December. The price table is still current.

18 December 2026, default panel updated 19 December · Catalog and default recommendation · No live model or GPU results

**Use the cheapest judge from each provider as the default panel, and draft with GPT 6.2 Sol.** The picker starts with `openai/gpt-6-luna-low`, `anthropic/claude-haiku-5-5-low` and `google/gemini-3.1-flash-lite`. Three votes cost about $4.28 per 1,000 images at list rates, against about $9.98 for the two hosted judges in the July panel. Prices and model names below were read from the provider pages on 18 December 2026. No call has been made to any of the December additions from this checkout, so treat request settings as unverified until the smoke test in the [handoff](ai-handoff/HANDOFF.md) passes.

## What changed in the catalog

| Provider | Added on 18 December 2026 | Role in RUSH |
| --- | --- | --- |
| OpenAI | `gpt-6.1-terra` (low), `gpt-6.2-sol` (medium), `gpt-6.3-astra` (medium). `gpt-6-luna` was added earlier the same day. | Luna is the default judge. Terra is the first escalation step. Sol is the default drafter. Astra is the flagship for arbitration. |
| Anthropic | `claude-fable-5-2` (high). Haiku, Sonnet and Opus 5.5 were added earlier the same day. | Haiku 5.5 is the default judge. Sonnet 5.5 and Opus 5.5 are escalation and drafting options. Fable 5.2 is the top tier. |
| Google | `gemini-3.8-flash` (low), `gemini-helium` (low), `gemini-4-neon` (medium), `gemini-4-carbon` (medium). | 3.1 Flash Lite, already in the catalog since July, is the default judge. 3.5 Flash Lite and Helium are the first Gemini judges to benchmark against it. Neon and Carbon are escalation and critic options. |

**Added on 31 December 2026:** `claude-fable-5-2-low`, `gpt-6.3-astra-low` and `gemini-4-carbon-low`, beside `claude-opus-5-6-low`. That is the strongest model of each provider at its lowest level of thinking, to read single images beside the cheap and the local judges. None of them can switch thinking off. They are not in the pickers. The prices of GPT-6.3 Astra and Carbon were read again on that day and are unchanged.

**Added on 1 January 2027:** `claude-haiku-5-5-none`, Haiku with thinking switched off, like `gpt-6-luna-none`. Every [baseline](COORDINATION.md#baseline-request) asks a model without thinking if it can do so. It is not in the pickers either.

Earlier models stay in the registry and the picker so July and August runs can be replayed and compared. GPT 5.5 and GPT 5.4 mini still have current model pages. The OpenAI pricing page no longer lists them, so their rates come from those model pages. Gemini 3.1 Flash Lite shuts down on 7 May 2027 and Google names 3.5 Flash Lite as its replacement. Google now routes `gemini-4-argon` to Carbon, so Argon was never added. Gemini 4 Hydrogen remains in the API. Helium was released on 18 December at the same price for the same high-volume work, so only Helium is wired.

## Recommended defaults

| Setting | July | Now | Reason |
| --- | --- | --- | --- |
| OpenAI judge | `gpt-5.4-mini-low` | `gpt-6-luna-low` | $0.975 against $7.65 per 1,000 calls. |
| Anthropic judge | none | `claude-haiku-5-5-low` | Haiku 4.5 left the defaults in July at $9.75 per 1,000 calls. Haiku 5.5 costs $0.975. |
| Gemini judge | `gemini-3.1-flash-lite` | `gemini-3.1-flash-lite` | Unchanged at Attila's request on 19 December 2026: the bare minimum to start testing, $2.33 per 1,000 calls, and directly comparable with the July runs. Google shuts it down on 7 May 2027 and names `gemini-3.5-flash-lite` ($3.00 per 1,000 calls) as the successor, so move the default before then. |
| Local judges | Qwen2.5 VL 7B and Gemma 4 | opt-in | They need LM Studio. The Qwen3.8 and Qwen4 comparison below is still open. |
| Drafter in the experiment form | `gpt-5.5` | `gpt-6.2-sol-medium` | Same transport, $2 and $10 against $5 and $30 per million tokens. |
| Gate | metric rule only | metric rule only | Unchanged. |

Helium at low thinking costs $14.63 per 1,000 calls at list rates, about six times 3.1 Flash Lite and more than the Haiku 4.5 rate that was judged too expensive in July. It was the default Gemini judge in the build that went live on rush.attiladobi.com on 18 December 2026. Attila called it far too pricey for a default. He first chose 3.5 Flash Lite, the newest Flash Lite, and on 19 December asked for 3.1 Flash Lite as the site default. Google's pages list no 3.8 or 4 Flash Lite as of that day. 3.5 Flash Lite and Helium stay in the picker and in the Model costs comparison. The Gemini slot comparison below decides whether either earns the slot later. To switch, swap the `checked` flags in `web/run-trigger.js` and update the tests that pin the default. The commit named "Make Gemini 3.1 Flash-Lite the default Gemini judge" shows every file involved.

The Run page and the Model costs calculator give slightly different totals for the default panel. The Run page adds each judge's own estimate, which counts 300 output tokens for Flash Lite because it runs without a thinking level, and shows $4.275 per 1,000 images. The calculator applies one output size to every row, 450 tokens by default, and shows $4.50.

The policy propose button, the PDF build, the command line tools and API requests that name no model still use GPT 5.5. Those paths have no model selector, so they move after a live Sol call succeeds.

## What to benchmark next

Run each comparison on the same seeded split, policy version and prompt render, with the July panel as the control.

1. **Cheap panel.** July panel against Luna, Haiku 5.5 and 3.1 Flash Lite. The Gemini judge is the same in both, so this isolates the OpenAI and Anthropic slots. Report macro F1, false positive rate, recall, invalid replies and joint mistakes. In July Haiku 4.5 at low effort voted one class on 99 of 99 GenAI images in one failed run, so check Haiku 5.5 for the same collapse first.
2. **Gemini slot.** 3.1 Flash Lite against 3.5 Flash Lite, Helium at low thinking and 3.8 Flash at low thinking. This decides what replaces 3.1 Flash Lite before its shutdown.
3. **Escalation judge.** Terra low, Sonnet 5.5 medium and Helium low on the images where the cheap panel splits.
4. **Drafter.** GPT 5.5 against Sol medium, Opus 5.5 medium and Fable 5.2 high, scored by accepted edits and the change in held-out macro F1 per dollar.
5. **Top tier arbitration.** Astra medium, Opus 5.5 medium and Carbon medium on unresolved cases only.

## Two RTX 3090 cards

Each [RTX 3090](https://www.nvidia.com/en-eu/geforce/graphics-cards/30-series/rtx-3090/) has 24 GB of VRAM. Check the named GGUF files. Download sizes exclude the cache, runtime allocations and other active applications.

| Trial | LM Studio identifier | Model and vision projector files |
| --- | --- | --- |
| First card | `qwen/qwen3.8-27b` | [Q4_K_M, 16.8 GB plus 931 MB](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/tree/main) |
| Second card | `google/gemma-4-26b-a4b-qat` | [QAT Q4_0, 14.4 GB plus 1.19 GB](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/tree/main) |
| Second card, alternative | `thinkingmachines/inkling-2-mini` | [Q4_K_M, about 17.5 GB plus 0.64 GB](https://lmstudio.ai/models/thinkingmachines/inkling-2-mini). Thinking Machines Lab, 20 November 2026, 26.4B MoE with 3.4B active. Reasoning may not switch fully off. |
| Separate trial across both cards | `qwen/qwen4-35b-a3b` | [Q4_K_M, 36.1 GB plus 903 MB](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF/tree/main) |

The [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B), [Gemma](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) and [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) source cards list Apache 2.0. Record the downloaded build, file hash, projector, runtime and template. [Qwen4](https://lmstudio.ai/models/qwen4) can offload embedding lookups. Its active parameter count understates storage. [LM Studio 0.4.30](https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.30) improves its memory estimates.

1. On the GPU host, try [`lms load --estimate-only <model_key> --context-length 16384 --gpu max`](https://lmstudio.ai/docs/cli/local-models/load) after selecting the file. Start with one concurrent request per model. Check actual device placement and peak memory. Stop the first pair before loading Qwen4.
2. Verify [`/v1/models`](https://lmstudio.ai/docs/developer/openai-compat/models), image decoding, a valid JSON label, the reasoning toggle and the longest input. Reserve space for the response. Record any truncation, host offload or unsupported settings. The RUSH OpenAI compatible client requests `none` when reasoning is off. Confirm that the loaded template honors it.
3. Hold the policy, cases, image encoding and decoding settings fixed. Compare full policy first. Test compression separately, including the historical Qwen 7B configuration. Use the same approved references and a separate evaluation set. Report paired change in false positive rate and recall, critical misses, invalid or missing replies, joint mistakes with Gemma, p95 latency, completed items per hour and wall energy per thousand. Preserve sampling weights. A model earns the slot only after meeting agreed quality and capacity limits.

## Hosted rates

Standard direct API rates in USD per million tokens, for short prompts with text or image input and text output. The last column is a constructed 1,000 call scenario, each with 7,500 uncached input and 450 output tokens including billed reasoning. It excludes cache writes, paid tools, storage, batch and regional adjustments, retries, human review and infrastructure.

| API name | Input / output / cache read | Scenario cost |
| --- | --- | --- |
| [gpt-6-luna](https://developers.openai.com/api/docs/models/gpt-6-luna) | $0.10 / $0.50 / $0.01 | $0.975 |
| [claude-haiku-5-5](https://platform.claude.com/docs/en/models/haiku-5-5/overview) | $0.10 / $0.50 / $0.01 | $0.975 |
| [gemini-3.1-flash-lite](https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite) | $0.25 / $1.50 / $0.025 | $2.550 |
| [gemini-3.5-flash-lite](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) | $0.30 / $2.50 / $0.03 | $3.375 |
| [gemini-3.6-flash](https://aistudio.google.com/docs/pricing#gemini-3.6-flash) | $0.75 / $3.75 / $0.075 | $7.313 |
| [gemini-3.8-flash](https://aistudio.google.com/docs/pricing) | $0.75 / $3.75 / $0.075 | $7.313 |
| [gpt-5.4-mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) | $0.75 / $4.50 / $0.075 | $7.650 |
| [gpt-6.1-terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) | $1 / $5 / $0.05 | $9.750 |
| [gemini-helium](https://aistudio.google.com/docs/pricing) | $1.50 / $7.50 / $0.075 | $14.625 |
| [claude-sonnet-5-5](https://platform.claude.com/docs/en/about-claude/pricing) | $2 / $10 / $0.10 | $19.500 |
| [claude-sonnet-5-6](https://platform.claude.com/docs/en/about-claude/pricing) | $2 / $10 / $0.10 | $19.500 |
| [gpt-6.2-sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) | $2 / $10 / $0.10 | $19.500 |
| [gemini-4-neon](https://aistudio.google.com/docs/pricing) | $3 / $15 / $0.15 | $29.250 |
| [claude-opus-5-5](https://platform.claude.com/docs/en/about-claude/pricing) | $4 / $20 / $0.20 | $39.000 |
| [claude-opus-5-6](https://platform.claude.com/docs/en/about-claude/pricing) | $4 / $20 / $0.20 | $39.000 |
| [gemini-4-carbon](https://aistudio.google.com/docs/pricing) | $4 / $20 / $0.20 | $39.000 |
| [gpt-5.5](https://developers.openai.com/api/docs/models/gpt-5.5) | $5 / $30 / $0.50 | $51.000 |
| [claude-fable-5-2](https://platform.claude.com/docs/en/about-claude/pricing) | $8 / $40 / $0.20 | $78.000 |
| [gpt-6.3-astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | $8 / $40 / $0.40 | $78.000 |

**Rate changes.** [Google](https://aistudio.google.com/docs/deprecations) routes 3.5 Flash to 3.6 Flash. [Gemini 3.6 Flash and 3.8 Flash](https://aistudio.google.com/docs/pricing) rise to $1.50 / $7.50 / $0.15 on 1 January 2027. Refresh the browser and restart long running workers at that boundary. RUSH selects the schedule in UTC. From 12 January 2027 [Gemini 4 cache writes](https://aistudio.google.com/docs/caching?generate-content=true) cost 1.25 times the input rate. Helium, Neon and Carbon requests send `cacheControl` with mode `OFF`, Google's opt-out for `generateContent`, so RUSH pays no write charge and the ledger needs no Gemini write rate. Those calls then create no cache entries either, so nothing is read at the 5% rate. If bulk runs share a long policy prefix, measure writes at 1.25 times plus reads at 0.05 times against the opt-out before removing it. The [Claude table](https://platform.claude.com/docs/en/about-claude/pricing) still lists Sonnet 5 at $2 / $10 with $0.20 reads. Do not apply the July code comment’s predicted price increase.

**Long prompts and caching.** Use whole request counts. Above 272,000 input tokens [GPT-5.5 and every GPT-6 tier](https://developers.openai.com/api/docs/pricing) double input rates and multiply output by 1.5. Above 100,000 [Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview) uses $0.50 / $2.50 / $0.05. Above 200,000 [Gemini 3.1 Pro Preview](https://aistudio.google.com/docs/pricing#gemini-3.1-pro-preview) uses $4 / $18 / $0.40. Claude counts separate read and write tokens as input for tiers. Its five minute writes and the [default 30 minute writes on every GPT-6 tier](https://developers.openai.com/api/docs/guides/prompt-caching) cost 1.25 times the input rate. OpenAI and Google report cache reads inside the input total. Cache reads cost 10% of input unless noted, 5% on Sonnet 5.5 and 5.6, Opus 5.5 and 5.6, Terra, Sol, Astra, Helium, Neon and Carbon, and 2.5% on Fable 5.2.

**Request settings to confirm on the first live call.** Sol and Astra reject `reasoning_effort` `none`, so every GPT-6 entry names an effort. Gemini 3.8 Flash, Helium, Neon and Carbon take a thinking level in place of a token budget, set as `thinking_config` in the registry. Helium, Neon and Carbon count thinking toward `max_output_tokens`, and a level guides effort without bounding it, so the registry gives them 32,768, the minimum [Google staff recommend](https://discuss.ai.google.dev/t/gemini-4-argon-thought-only-max-tokens-with-preserved-signatures-including-thinkinglevel-low/198148) and the most one non-streaming response returns. The build that went live on 18 December used 4,000 and 8,000. Gemini 4 ignores sampling controls and rejects explicit context caches. These settings come from Google's Gemini 4 pages, which were written for Argon, so confirm them on Helium. Fable 5.2 needs 30 day data retention on the Anthropic account and can stop with a refusal. RUSH records a refusal as an abstention and sends no fallback model, so each vote comes from the judge it names.

## Engineering handoff

From the RUSH checkout, rehearse the local pairing without provider calls.

```sh
RUSH_PORTABLE=1 python scripts/run_bulk_labeling.py --plan-only --batch-size 1 --limit 2 --models local/qwen3.8-27b,local/gemma-4-26b-a4b-qat
```

Add a model to `pipeline/providers/registry.py`, update the vendor rate and review date in `pipeline/providers/pricing.py`, then run `python -m scripts.sync_model_prices`. Add unchecked judge options in `web/run-trigger.js`. For hosted drafting, check `pipeline/policy_diff.py` and the experiment selectors. Gemini drafting takes text only. Local judges have no policy drafting transport. Compare historic runs using their stored pricing version. Keep fresh estimates separate.

Run `python -m pytest -q tests/test_pricing.py tests/test_cost_model.py tests/test_cost_ledger.py tests/test_prompt_caching.py tests/test_providers_smoke.py tests/test_web_server.py`. Provider fakes exercise request shape and arithmetic. Live availability, billing reconciliation and 3090 fit still require separate verification.

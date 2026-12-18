# RUSH model selection and cost check

18 December 2026 · Benchmark recommendation · No live model or GPU results

**Test Qwen3.8 27B in the Qwen2.5 VL 7B slot. Keep Gemma 4 on the second card.** The July GenAI run recorded 49 of 50 anchor votes in one class for the older Qwen with the full policy. That makes responsiveness to policy changes worth testing. Preserve the four existing panel defaults until the comparison is complete.

## Two RTX 3090 cards

Each [RTX 3090](https://www.nvidia.com/en-eu/geforce/graphics-cards/30-series/rtx-3090/) has 24 GB of VRAM. Check the named GGUF files. Download sizes exclude the cache, runtime allocations and other active applications.

| Trial | LM Studio identifier | Model and vision projector files |
| --- | --- | --- |
| First card | `qwen/qwen3.8-27b` | [Q4_K_M, 16.8 GB plus 931 MB](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/tree/main) |
| Second card | `google/gemma-4-26b-a4b-qat` | [QAT Q4_0, 14.4 GB plus 1.19 GB](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/tree/main) |
| Separate trial across both cards | `qwen/qwen4-35b-a3b` | [Q4_K_M, 36.1 GB plus 903 MB](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF/tree/main) |

The [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B), [Gemma](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) and [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) source cards list Apache 2.0. Record the downloaded build, file hash, projector, runtime and template. [Qwen4](https://lmstudio.ai/models/qwen4) can offload embedding lookups. Its active parameter count understates storage. [LM Studio 0.4.30](https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.30) improves its memory estimates.

1. On the GPU host, try [`lms load --estimate-only <model_key> --context-length 16384 --gpu max`](https://lmstudio.ai/docs/cli/local-models/load) after selecting the file. Start with one concurrent request per model. Check actual device placement and peak memory. Stop the first pair before loading Qwen4.
2. Verify [`/v1/models`](https://lmstudio.ai/docs/developer/openai-compat/models), image decoding, a valid JSON label, the reasoning toggle and the longest input. Reserve space for the response. Record any truncation, host offload or unsupported settings. The RUSH OpenAI compatible client requests `none` when reasoning is off. Confirm that the loaded template honors it.
3. Hold the policy, cases, image encoding and decoding settings fixed. Compare full policy first. Test compression separately, including the historical Qwen 7B configuration. Use the same approved references and a separate evaluation set. Report paired change in false positive rate and recall, critical misses, invalid or missing replies, joint mistakes with Gemma, p95 latency, completed items per hour and wall energy per thousand. Preserve sampling weights. A model earns the slot only after meeting agreed quality and capacity limits.

## Hosted benchmarks

Standard direct API rates in USD per million tokens, for short prompts with text or image input and text output. The last column is a constructed 1,000 call scenario, each with 7,500 uncached input and 450 output tokens including billed reasoning. It excludes cache writes, paid tools, storage, batch and regional adjustments, retries, human review and infrastructure.

| API name | Input / output / cache read | Scenario cost |
| --- | --- | --- |
| [gpt-6-luna](https://developers.openai.com/api/docs/models/gpt-6-luna) | $0.10 / $0.50 / $0.01 | $0.975 |
| [claude-haiku-5-5](https://platform.claude.com/docs/en/models/haiku-5-5/overview) | $0.10 / $0.50 / $0.01 | $0.975 |
| [gemini-3.1-flash-lite](https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite) | $0.25 / $1.50 / $0.025 | $2.550 |
| [gemini-3.5-flash-lite](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) | $0.30 / $2.50 / $0.03 | $3.375 |
| [gemini-3.6-flash](https://aistudio.google.com/docs/pricing#gemini-3.6-flash) | $0.75 / $3.75 / $0.075 | $7.313 |
| [gpt-5.4-mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) | $0.75 / $4.50 / $0.075 | $7.650 |
| [claude-sonnet-5-5](https://platform.claude.com/docs/en/about-claude/pricing) | $2 / $10 / $0.10 | $19.500 |
| [claude-opus-5-5](https://platform.claude.com/docs/en/about-claude/pricing) | $4 / $20 / $0.20 | $39.000 |
| [gpt-5.5](https://developers.openai.com/api/docs/models/gpt-5.5) | $5 / $30 / $0.50 | $51.000 |

**Rate changes.** [Google](https://aistudio.google.com/docs/deprecations) routes 3.5 Flash to 3.6 Flash. [The scheduled 3.6 rate](https://aistudio.google.com/docs/pricing#gemini-3.6-flash) rises to $1.50 / $7.50 / $0.15 on 1 January 2027. Refresh the browser and restart long running workers at that boundary. RUSH selects the schedule in UTC. The [Claude table](https://platform.claude.com/docs/en/about-claude/pricing) still lists Sonnet 5 at $2 / $10 with $0.20 reads. Do not apply the July code comment’s predicted price increase.

**Long prompts and caching.** Use whole request counts. Above 272,000 input tokens [GPT-5.5 and Luna](https://developers.openai.com/api/docs/pricing.md) double input rates and multiply output by 1.5. Above 100,000 [Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview) uses $0.50 / $2.50 / $0.05. Above 200,000 [Gemini 3.1 Pro Preview](https://aistudio.google.com/docs/pricing#gemini-3.1-pro-preview) uses $4 / $18 / $0.40. Claude counts separate read and write tokens as input for tiers. Its five minute writes and [Luna’s default 30 minute writes](https://developers.openai.com/api/docs/guides/prompt-caching) cost 1.25 times the input rate. OpenAI and Google report cache reads inside the input total.

## Engineering handoff

From the RUSH checkout, rehearse the local pairing without provider calls.

```sh
RUSH_PORTABLE=1 python scripts/run_bulk_labeling.py --plan-only --batch-size 1 --limit 2 --models local/qwen3.8-27b,local/gemma-4-26b-a4b-qat
```

Add a model to `pipeline/providers/registry.py`, update the vendor rate and review date in `pipeline/providers/pricing.py`, then run `python -m scripts.sync_model_prices`. Add unchecked judge options in `web/run-trigger.js`. For hosted drafting, check `pipeline/policy_diff.py` and the experiment selectors. Gemini drafting takes text only. Local judges have no policy drafting transport. Compare historic runs using their stored pricing version. Keep fresh estimates separate.

Run `python -m pytest -q tests/test_pricing.py tests/test_cost_model.py tests/test_cost_ledger.py tests/test_prompt_caching.py tests/test_providers_smoke.py tests/test_web_server.py`. Provider fakes exercise request shape and arithmetic. Live availability, billing reconciliation and 3090 fit still require separate verification.

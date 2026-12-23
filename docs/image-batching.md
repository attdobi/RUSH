# How many images should share one policy?

**Keep 10 per API request for the three GenAI judges.** With 20, the majority caught fewer AI images in both rounds. Twenty cost 22% less across the four passes and gave no consistent speed advantage. This is a development result with a fixed knowledge graph (KG). It measures request size. It cannot tell us whether optimizing the policy helps.

![Panel comparisons on the images answered at both sizes. In round 1, 10 caught 77 of 100 versus 65, with two false alarms each. In round 2, 10 caught 71 of 91 versus 64, with two versus three false alarms.](image-batching.svg)

## What changed

RUSH puts one copy of the instructions and policy in a standard synchronous API request, followed by a temporary ID and the full image for each item. Each item needs its own answer. With three judges, 200 images take 60 calls at 10 per call or 30 at 20. In both cases that is 600 attempted judgments. This study used the standard model APIs. It involved no asynchronous batch jobs or Decisions calls.

We ran the validation worker directly so neither the writer nor training could start. The frozen GenAI development plan supplied 100 generated images and 100 real photos. The 80 training images and protected benchmark stayed out. We verified the split, policy, mixed order and image content, then used KG v0.1 for all four passes. Each group of 20 combined two consecutive groups of 10. The sequence was 10, 20, 20, 10 with concurrency four and fresh judgments every time. The second round reversed the comparison order. There were 200 unique images across the study.

Before starting, we required the following to replace 10 with 20 in the shared configuration.

* For **each judge and the majority in both rounds**, at most three percentage points of recall loss and at most three points of additional false positive rate.
* No increase in missing answers.
* Consistently lower cost or elapsed time.

## What the judges did

Each cell shows **AI images caught / real photos falsely flagged / unanswered**. The denominators for catches and false alarms are all 100 scheduled images of the corresponding class. An unanswered image contributes to neither numerator and earns no correct answer. Two matching votes decide the majority.

| Judge | Round 1 at 10 | Round 1 at 20 | Round 2 at 10 | Round 2 at 20 |
| --- | ---: | ---: | ---: | ---: |
| GPT-6 Luna (low) | 36 / 1 / 0 | 43 / 2 / 0 | 40 / 1 / 0 | 47 / 2 / 0 |
| Gemini 3.1 Flash-Lite | 77 / 23 / 0 | 67 / 14 / 0 | 78 / 19 / 0 | 67 / 14 / 0 |
| Claude Haiku 5.5 (low) | 88 / 5 / 0 | 74 / 4 / 0 | 74 / 3 / 30 | 79 / 4 / 0 |
| **Majority** | **77 / 2 / 0** | **65 / 2 / 0** | **71 / 2 / 12** | **68 / 3 / 0** |

**The missing answers matter.** In round 2 at 10, three Haiku responses failed parsing. That lost 30 votes on 13 AI images and 17 photos. The other judges disagreed on 12 of them. The logs do not establish why parsing failed. No retry replaced the failed responses. All charges are included.

* In round 1 all 200 had a majority. Moving to 20 corrected five decisions and introduced 17 new errors.
* In round 2, 188 had a majority at both sizes. Moving to 20 corrected five and introduced 13 new errors. On these same images the majority caught 71 versus 64 of 91 and raised two versus three false alarms on 97 photos.
* Luna caught seven more at 20 with one extra false alarm in **each** round. Gemini traded lower recall for fewer false alarms. For Haiku, restricting round 2 to the same 170 answered images gives 74 versus 72 catches and three versus four false alarms.

Across all scheduled images the average change from 10 to 20 was −7.5 percentage points of majority recall and +0.5 points of false positive rate. Exploratory 95% intervals were −15.62 to +1.36 and −1.89 to +3.30 points, respectively. We resampled ten paired blocks of 20, keeping the nested groups and both repeats together (10,000 draws, seed 42). With only ten blocks and one incomplete pass, the size of the effect is uncertain. These results do not establish a universal best size.

## Request costs and prompt caching

Two passes at 10 cost an estimated $0.4344 in total and averaged 91.2 seconds per pass. Two at 20 cost $0.3389 and averaged 95.3 seconds. Repeated groups can warm caches. The measured savings apply to these runs, including failed replies and the cache behavior then in use.

**Prompt caching** can reuse the work of processing an identical beginning of a request. Keep stable instructions and the policy first, put changing IDs and images after them, and check provider usage. A cache hit still requires a fresh answer. Each new image still consumes input. The providers expose different controls.

* [OpenAI image inputs](https://developers.openai.com/api/docs/guides/images-vision) support multiple images. A [prompt cache key](https://developers.openai.com/api/docs/guides/prompt-caching) helps route matching requests. In the four passes, Luna reported zero reads on the first pass of each size, then read 249,992 and 318,372 tokens when whole groups repeated. That observation alone could not verify reuse across different groups.
* After those passes, grouped hosted Luna calls began using the [Chat Completions explicit cache options](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create). Set `prompt_cache_options.mode` and `prompt_cache_breakpoint.mode` to `explicit`, with the breakpoint on the final shared text block. **Separate check** with three sequential calls of ten different images each from the same development set. Call one wrote 6,838 tokens. Calls two and three each read 6,838 with no additional writes. All 30 answers arrived. The check cost $0.00744. It establishes reuse, without measuring the new cost at production concurrency. Since 23 December 2026 every hosted GPT-6 judge sends this mark, not only Luna. OpenAI offers it from GPT-5.6 on.
* [Gemini image inputs](https://ai.google.dev/gemini-api/docs/image-understanding) follow the shared prefix. RUSH relies on [implicit caching](https://ai.google.dev/gemini-api/docs/caching) and logs reported reads.
* [Claude image inputs](https://platform.claude.com/docs/en/build-with-claude/vision) share a policy with an [ephemeral cache breakpoint](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) by default. The CLI can omit it with `--anthropic-prompt-cache off`. Gemini and Haiku both reported reads in the first pass.

## Audit and next step

See the [five run IDs](../EXPERIMENTS-AND-LEARNINGS.md#images-per-api-request-on-21-december-2026) and the [aggregate measurements](../web/image-batching.json) for counts, costs, timing, cache reads and writes, comparison pairs and study fingerprints. On the site, select GenAI, open Findings and choose the round. Missing token fields mean the provider did not report them.

The local validation-only input to `scripts/run_bulk_labeling.py` used `--area Generative_AI --policy-version v0.1 --split dev_golden --batch-order mixed --concurrency 4 --no-score` and the models, sequence and request sizes recorded in the report. To audit without provider calls, `scripts/summarize_image_batching.py` reads the private design, gate manifest, four pass manifests, cache check and local run logs. The optional `--takeaway` supplies the displayed summary. Raw records and images stay private.

**Follow-up.** The [Haiku check and training comparison](kg-schedules.md) added a required response format and repeated all 20 groups of ten. Haiku returned 200 usable votes. The earlier incomplete pass remains unchanged. Both learning schedules kept the request limit at ten. Any experiment with 20 for Luna alone belongs in a separate development comparison.

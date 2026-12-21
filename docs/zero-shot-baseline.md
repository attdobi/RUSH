# Zero-shot baseline: one question to a Decisions API, no policy, no tree

*Added 21 December 2026. Asked for by the project owner on reading the Decisions API tree walks: "How does it compare to a baseline of: Is this gen ai image or not? Output the digit 0-9 with confidence scores. Does the tree actually help, or the KG? Document this simple out of the box 0 shot baseline test and measure it on a run", for both OpenAI and Gemini.*

How this test fits the other tree and graph tests: [tree-vs-graph-story.md](tree-vs-graph-story.md) (chapter 4).

## What it is

The smallest thing that could work. Each image is sent once to a Decisions API with a single question and nothing else: no policy text, no knowledge graph, no tree, no examples.

| Area | Question | Answer |
| --- | --- | --- |
| Generative_AI | yes/no: "Is this image AI-generated (made by a generative image model) rather than a real photograph?" | P(yes) |
| MNIST_Digits | choice over 0 to 9: "Which handwritten digit, 0 to 9, does the image show?", each option described as "The digit 3 (three)" | a probability per digit and a confidence (the winning probability) |

Both Decisions APIs are run: OpenAI `decisions/gpt-6-luna` (`predicate` and `choice` questions) and Google `decisions/gemini-decision-2` (`noul` and `choice`). The input is the image plus one line, "Look at the image and answer the question." The image goes through the same preparation as a judge call or a tree walk (`prepare_image_for_labeling` with the area's size cap: 1024 px for GenAI, MNIST digits at their native 28 px). One call per image.

## Method

- **Images.** The frozen split plans `Generative_AI.seed42.fit100.gate100.val200` and `MNIST_Digits.seed42.fit100.gate100.val200`: the 100 validation images (the plan's gate set) and the 200 benchmark images, the same images every tree walk and graph read in [speed-tree-vs-graph.md](speed-tree-vs-graph.md) and the runbook was scored on. The held-out `test200` plans are not read.
- **Plain rule.** GenAI: AI when P(yes) is 0.5 or more. MNIST: the digit with the highest probability.
- **Cut from validation (GenAI).** The P(yes) cut with the best accuracy on the 100 validation images (the middle of a tied run), then applied unchanged to the benchmark. The same procedure as the Decisions tree walks' probability cut, so the two are comparable. Also reported: the rank AUC.
- **Rates.** GenAI: recall and false-positive rate on the AI class. MNIST: each digit against the rest, averaged over the ten digits (macro). An image without a usable answer counts as wrong.
- **Cost and time.** Priced from the usage each API returned, at list rates ($0.10 per 1M input tokens, output free, OpenAI cache reads at 0.1 times and cache writes at 1.25 times input, an assumption; Google has no cache). The providers' billing pages are the invoice. Wall time is the whole run at 16 calls in flight per API.
- **Records.** `scripts/run_zero_shot_baseline.py` writes `data/zero-shot/<run id>/run.json` (settings, question, scores per set, cost, time, status, commit) and `calls.jsonl` (one line per image with the truth, the probabilities, the answer, tokens, cost, time and any error). It stops sending at the `--max-cost-usd` cap (exit 3) and at once on a billing or access refusal (exit 4).

```sh
# Free rehearsal (hash-noise answers, no call)
python scripts/run_zero_shot_baseline.py --area MNIST_Digits \
    --split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json \
    --apis decisions/gemini-decision-2,decisions/gpt-6-luna --dry-run
# Paid: about $0.05 per API per 300 images
python scripts/run_zero_shot_baseline.py --area MNIST_Digits \
    --split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json \
    --apis decisions/gemini-decision-2,decisions/gpt-6-luna \
    --live --allow-spend --max-cost-usd 0.20
```

## How to read it against the tree and the graph

- Zero-shot Decisions against **Decisions walking the tree** (same API, same images): does the tree's set of questions help the Decisions API, or does it do better asked directly?
- Zero-shot Decisions against **a judge reading the knowledge graph** (graph v0.1): does the policy help, or would one direct question do as well?
- Checks of the OpenAI Decisions call on 21 December: `gpt-6-luna` is still the only Decisions model (OpenAI changelog and guide, checked 21 December 2026; the last Decisions change was general availability on 22 October); the request matches the guide (the image as an `input_image` base64 data URL inside a user message on every call, `predicate` questions with a unique `name`). One open suspect for its weak MNIST tree walks (34 of 200 against Google's 120): the digits go out at their native 28 px, as everywhere in RUSH. The zero-shot MNIST run shows whether OpenAI's Decisions can read a 28 px digit at all.

## Results (21 December 2026, 04:06 to 04:07 UTC)

Branch `claude/project-thread-8i5h30` at `94f373c`. Four runs, 300 calls each (100 validation + 200 benchmark images), 16 in flight, 0 errors, 0 retries. Spend $0.113 for the four (plus $0.0008 for a two-image smoke test per API and area), list rates on the returned usage. Every right count, rate, AUC and cut was recounted from `calls.jsonl` by a second reader and the image ids checked against the plan.

**Generative_AI**, one yes/no question, benchmark 200 (100 AI, 100 real):

| Run | API | Plain rule 0.5: right (recall / FPR) | Cut picked on validation | Benchmark at that cut (recall / FPR) | AUC validation / benchmark | $ per 1,000 images | Mean input tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zs-20261221T040654-7acf94` | Google `gemini-decision-2` | 172 (0.79 / 0.07) | 0.2612 | 171 (0.85 / 0.14) | 0.974 / 0.944 | 0.118 | 1,180 |
| `zs-20261221T040705-f5a1b6` | OpenAI `gpt-6-luna` | 174 (0.74 / 0.00) | 0.12 | 186 (0.99 / 0.13) | 0.985 / 0.991 | 0.106 | about 900 |

For OpenAI four validation cuts from 0.11 to 0.21 tie at 94 of 100; the rule takes 0.12, and the tied cuts give 186 to 189 on the benchmark, so 186 is the low end. OpenAI returns probabilities rounded to two decimals.

**MNIST_Digits**, one choice question over 0 to 9, benchmark 200 (20 per digit):

| Run | API | Right (macro recall / macro FPR) | Validation right of 100 | Mean confidence | Right by confidence: 0.9 and up, 0.7 to 0.9, under 0.7 | $ per 1,000 images | Input tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zs-20261221T040719-308bcf` | Google `gemini-decision-2` | 185 (0.925 / 0.008) | 91 | 0.91 | 160 of 162, 19 of 24, 6 of 14 | 0.131 | 1,307 |
| `zs-20261221T040725-519bbf` | OpenAI `gpt-6-luna` | 169 (0.845 / 0.017) | 80 | 0.54 | 22 of 22, 36 of 36, 111 of 142 | 0.024 | 239 |

**Against the tree and the graph, same 200 benchmark images (right of 200):**

| Method | GenAI | MNIST |
| --- | --- | --- |
| One question, Google Decisions | 172 | 185 |
| One question, OpenAI Decisions | 174 (186 at the validation cut) | 169 |
| Graph v0.1 read by Gemini 3.1 Flash-Lite | 173 to 174 | 185 |
| Graph v0.1 read by Luna low | 137 to 150 | 192 to 194 |
| Best tree walked by the chat judges | 158 | 153 |
| Best tree walked by a Decisions API | 152 (validation cut) | 120 |

What it says:

- **The trees built so far do not help.** One direct question beats every tree walk, by 14 to 65 images, in both areas and with both APIs. The trees are shallow (1 to 4 splits) and their yes/no questions lose information a direct question keeps.
- **The graph does not beat the direct question on GenAI** (173 to 174 against 172 to 174, within the noise of 200 images). On MNIST Luna reading the graph is ahead (192 to 194 against 185), but that compares different readers; the fair test (the same chat judges asked the one question with no policy) is the next step.
- **OpenAI's Decisions call works.** Asked directly, the same endpoint on the same images gets 174 (AUC 0.99) and 169, so the image arrives and is read. Its weak tree walks (34, 48 and 12 of 200 on the MNIST trees) come from how it answers the tree's questions, not from the call. Its MNIST confidence is flat (mean 0.54) and its MNIST calls bill 239 input tokens with the image, against 1,307 at Google, so the 28 px digit is still a suspect.
- **Cost:** $0.02 to $0.13 per 1,000 images for the direct question, against $0.14 (Luna, 10 images a call) to $1.31 (Gemini) per 1,000 for the graph.

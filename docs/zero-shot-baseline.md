# Zero-shot baseline: one question to a Decisions API, no policy, no tree

*Added 21 December 2026. Asked for by the project owner on reading the Decisions API tree walks: "How does it compare to a baseline of: Is this gen ai image or not? Output the digit 0-9 with confidence scores. Does the tree actually help, or the KG? Document this simple out of the box 0 shot baseline test and measure it on a run", for both OpenAI and Gemini.*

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

## Results

To be filled in from the run records.

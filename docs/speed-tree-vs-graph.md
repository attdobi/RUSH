# Speed and calls: growing a tree versus growing the graph

*Measured 21 December 2026 from the stored records of the 20 December runs and the five-tree MNIST forest `fexp-mnist5-20261220T234013` while it ran. Every table was recounted by a second reader with a different method. Prices are list rates applied to the usage the APIs returned; the providers' billing pages are the invoice. Simulated timings are marked as such.*

Attila asked on 21 December (00:46 to 00:52 UTC) why a five-tree forest takes about three hours ("It should be wayyyy faster ... If not, explain the latency in terms of individual components"), said tree building "sounds like ... a pain compared to the KG", and noted that walking a tree also takes more calls. This note answers all three, and records what was changed.

## Short answer

- Nothing was broken. The tree runner kept **4 calls in flight, shared by both judges**, and **Luna at low reasoning takes 5.3 s a call** because it writes about 725 output tokens, 72% of them reasoning. About 1,900 judge calls per tree at about 60 a minute is 32 minutes per tree.
- No time is lost in RUSH's own code: the time measured around each router call equals the API time. No input was cached, default service tier.
- The tree needs **more calls than the graph** for the same job, because it asks yes/no questions of one image per call along a path, where the graph gives a whole-policy label to 10 images per Luna call. On the 200 GenAI benchmark images: graph 221 calls, 1.9 min, $0.32; tree 1,561 calls (about 4 per image per judge, one per node on the path), 8.8 min, $0.48.
- Per cycle the tree is **2 to 4 times cheaper** but **slower**: its drafter exchange is small and it reads only the images at one leaf, but every read is one image per call through a pool of 4.
- Fixed on PR 10 (`5eefd1d`): one pool per judge, no batch barrier, `--concurrency` = calls in flight per judge. A timed dry run is 4.8 times faster at 16 per judge.
- Turning Luna's reasoning off is 3.6 times faster on tree questions but changes its answers too much to swap in as it is (below).

## How each arm calls the judges

| | Graph arm (`scripts/run_experiment.py`) | Tree arm (`scripts/run_tree_experiment.py`, `run_tree_forest.py`) |
| --- | --- | --- |
| What a call asks | the whole policy, one label and written reasons per image | 8 or 9 yes/no questions about one image (the shared shape, since 20 December evening) |
| Images per call | Luna 10, Gemini 1 | 1 |
| Calls in flight | 4 per judge (per-provider lanes in `pipeline/runner.py`) | before `5eefd1d`: 4 shared by both judges; now `--concurrency` per judge |
| Steps | one after another (training read, drafter, screen, gate, re-asks) | one after another; trees one after another in the forest |
| Validation reads per gate | every validation image, once per judge, plus 4 more reads of each flipped image | only images that reach the leaf being split (41 to 100 of 100), once per judge, plus 2 more readings of each flipped image down the whole path, one call per node |

Several images per tree call would cut calls by up to 10 times, but it changes the call shape, and the shape already moved Luna's answers once (one question alone versus 8 in one call: yes rate 0.45 against 0.34, same answer only 70% of the time). It needs its own check before use.

## Time per call (forest `fexp-mnist5-20261220T234013`, 4,200 calls)

| Judge | Median s | What the time is |
| --- | --- | --- |
| Luna low, 8 or 9 questions | 5.3 | all writing: 725 output tokens at about 136 a second, 72% reasoning |
| Gemini 3.1 Flash-Lite | 1.6 | 1.1 s fixed plus 0.5 s for about 350 output tokens, no thinking |
| Astra medium (drafter) | about 10 per exchange | 1 to 2 minutes per tree |

Luna held 76% of the pool's time. In the graph arm a Luna call of 10 images takes 9 to 15 s and Gemini 1.7 to 2.1 s per image.

## Per iteration (one cycle), from stored records

**Graph arm**

| Run | Wall | Cost | Luna / Gemini / Astra calls |
| --- | --- | --- | --- |
| GenAI, 5 cycles (`exp-20261220T162612-9bb68d`) | 24.5 min | $5.02 | 222 / 2,121 / 8 |
| GenAI stacked (`exp-20261220T203715-1b5796`) | 15.9 min | $3.87 | 132 / 1,317 / 10 |
| MNIST (`exp-20261220T184803-5751ee`) | 8.3 min | $1.55 | 98 / 916 / 2 |
| MNIST stacked (`exp-20261220T210144-9cc0f1`) | 10.5 min | $2.22 | 124 / 1,204 / 5 |

- A gated GenAI cycle (200 validation images): 3.6 to 4.4 min, $0.80 to $1.00. Inside it: training read 0.25 min ($0.03), drafter 0.2 to 0.5 min ($0.23 to $0.35), screen 0.25 to 0.5 min ($0.03 to $0.08), gate first reading 1.6 to 1.7 min ($0.33 to $0.35), re-asks about 1.1 min ($0.15).
- A stacked cycle with no gate: 0.7 to 1.2 min, $0.31 to $0.39, mostly the drafter. A gated MNIST cycle (100 validation images): 3.0 to 3.7 min, $0.56 to $0.76.
- Shares over the GenAI 5-cycle run: gate first readings 42% of wall and 40% of cost, re-asks 23% and 15%, drafter 8% and 30%, screen 8% and 6%, benchmark 8% and 6%, training reads 5% and 3%, idle between steps 5%.
- What limits it: Gemini's one-image calls four at a time (Gemini sits at its cap 69 to 81% of the wall), and each small step costs one 14-second Luna call.

**Tree arm**

| Run | Wall | Cost | Luna / Gemini / Astra calls | Questions per call |
| --- | --- | --- | --- | --- |
| GenAI gate200 (`texp-20261220T063458-d47958`) | 49.1 min | $2.80 | 4,335 / 3,821 / 5 | 1 |
| MNIST first forest, tree 1 | 25.3 min | $1.48 | 1,156 / 1,163 / 9 | screen 8 or 9, rest 1 |
| MNIST forest rerun, tree 1 | 31.9 min | $1.82 | 954 / 960 / 8 | 8 or 9 |
| MNIST forest rerun, tree 2 | 31.7 min | $1.65 | 930 / 957 / 6 | 7 to 9 |

- A gated cycle (new shape, 100 validation images): 3.2 to 8.7 min, $0.18 to $0.40, 170 to 490 judge calls, one drafter exchange ($0.03 to $0.07). A cycle with no gate: 0.7 to 2.2 min, $0.08 to $0.16.
- Shares in rerun tree 1: screen 30% of wall, gate first reading 29%, re-asks 30%, routing new training images 7%, drafter 4% of wall and 27% of cost.
- The GenAI tree's start alone read all 200 validation images down the start tree, 2 to 4 one-question calls per image per judge (1,564 calls, 9.4 min, $0.48). Its one gated cycle took 19 min and $0.92, because 61% of the validation images flipped and were re-read at 5 calls per reading.

**Why the two differ.** A graph cycle pays a large drafter exchange with images (30 to 43% of a run's cost) and re-reads the whole validation set with a written label per image. A tree cycle pays a small drafter exchange and yes/no calls only on the images at one leaf, so it costs 2 to 4 times less per cycle, but every call carries one image through the pool and Luna-low needs 5 s for it. Per image read today: graph about 0.5 s, tree about 1.7 s; at 16 calls per judge the tree should reach about 0.4 s.

**Walking a finished tree.** With one call per node (`--ask-scope path`, the default above), a depth-4 path is about 4 calls per image per judge, each waiting for the last. The Decisions API readout with `--ask-scope tree` asks every tree question in one call per image instead (measured on the GenAI seed tree: $0.15 to $0.18 per 1,000 images), at the cost of answering questions that are off the image's path. The graph needs one call per 10 images with Luna.

## What changed (PR 10, `5eefd1d`, merged with PR 7 in `e7b2572`)

1. `ask_stream` in `pipeline/tree/answers.py` gives every hosted judge its own pool; `--concurrency` is now calls in flight per judge (a local model is still 1).
2. No barrier: a pool sends its next call as soon as one returns. Budget and router health are checked before every call, so the cap is passed by at most the calls in flight. Calls are logged as they return.
3. Each image's path asks its next question as soon as its own answer is back, and the gate's two re-ask readings run together.

Timed dry run (simulated judges as slow as the real ones, two trees and the readout, scaled to real time; trees, answers and `forest.json` identical to the old code's):

| | Wall | Screen | Gate first reading | Re-asks | Routing | Readout and rest |
| --- | --- | --- | --- | --- | --- | --- |
| old code, 4 shared | 102 min | 14.6 | 23.8 | 31.0 | 7.8 | 24.6 |
| new code, 4 per judge | 73 min | 10.7 | 16.9 | 21.0 | 5.5 | 18.6 |
| new code, 16 per judge | 21 min | 3.5 | 4.9 | 6.3 | 2.0 | 4.6 |

Only the ratio carries over: simulated trees accept more splits, and simulated calls never slow down or fail. A live check at 16 per judge ran 15.6 calls in flight on average, 891 Luna calls a minute, 0 errors.

**Rate limits.** Luna (from response headers): 30,000 requests and 180 million tokens a minute, so 16 in flight uses under 1%. Gemini returns no limit headers; Google's paid tiers cap spend per rolling 10 minutes ($10 on Tier 1, $200 on Tiers 2 and 3). 16 Gemini calls in flight is about $6 per 10 minutes. The project's tier shows in AI Studio (Projects page, Billing Tier); its per-model limits on the Rate limit page read 4,000 requests and 4 million input tokens a minute for Gemini 3.1 Flash-Lite (21 December). Start at 16 and watch for 429 or `RESOURCE_EXHAUSTED`; a call that still fails after its retries is stored as unknown.

## Reasoning off (`openai/gpt-6-luna-none`, PR 7 `9edb45b`)

Attila (01:16 UTC): "for image classification turn off the reasoning or set to minimum". Luna's model page lists `none`, `low`, `medium` (default), `high`, `xhigh` and `max`, with no `minimal`. Two checks, $0.095 in all.

**A. The forest's 13 MNIST questions on 40 training images** (same groupings as the 20 December shape check):

| | Luna none | Luna low | Gemini |
| --- | --- | --- | --- |
| yes rate alone / shared | 0.167 / 0.089 | 0.454 / 0.342 | 0.258 / 0.246 |
| same answer in both shapes | 0.829 | 0.696 | 0.915 |
| median abs separation alone / shared | 0.75 / 0.47 | 0.69 / 0.69 | 0.76 / 0.82 |
| questions with 6+ yes of 40, alone / shared | 6 / 4 | 12 / 12 | 10 / 11 |
| s per shared call, median (p90) | 1.47 (1.78) | 5.30 (6.49) | 1.32 (1.64) |
| output tokens per call, alone / shared | 34 / 160 | 286 / 740 | 41 / 275 |
| cost per shared call | $0.00014 | $0.00043 | $0.00083 |

Reasoning off makes a shared call 3.6 times faster and 3 times cheaper, on a par with Gemini. But it moves answers one way (low yes, none no: 140 of 148 changes in shared calls) well past Luna-low's own repeat noise (90% same answer on identical re-asks), answers no to nearly everything on 7 of 13 questions in shared calls, and separation drops from 0.69 to 0.47; only 4 of the 13 questions would pass `--screen-min-yes 6`. Agreement with Gemini rises (0.81 against 0.77) only because both say no: agreement beyond chance (kappa) falls (0.34 against 0.46). **Not a drop-in for the tree panel.** Keep Luna-low for trees and take the speed from 16 calls in flight, or test a prompt change for reasoning-off shared calls first.

**B. GenAI labels, 200 development images, v0.1, 10 per call** (same groups and order as the 20 December Luna-low pass): Luna none 155 right (57 AI found, 2 real flagged), Luna low 153 (53, 0); same label on 178 of 200, no accuracy difference (sign test p 0.83). Only 17% faster (12.2 s against 14.6 s a call), because reasoning was only 16% of the output there: about 175 tokens per image are the written label and reasons. In the graph arm the length of the written answer is the bigger lever, not reasoning. MNIST whole-image labels with reasoning off were not tested.

## Next

1. Tree and forest runs: `--concurrency 16` once the review of the new pool (thread safety, cap overshoot) is back and the Gemini tier is known; then make it the default.
2. Graph arm: `--concurrency` default raised from 4 to 8 on 21 December for the round-one runs; runs that start from the question use 4 unless told otherwise. The account's Gemini 3.1 Flash-Lite limits (AI Studio, Rate limit page) are 4,000 requests and 4 million input tokens a minute; its peak use over 28 days was 134 requests a minute. A graph read sends about 6,700 tokens per image to Gemini, so 16 at once would come near the token line, while tree calls (about 1,700 tokens) are safe at 16. Next: a shorter written answer per image.
3. Several images per tree call: design note and a shape check first.
4. Luna none in the tree panel only after a prompt change and a new check like A.

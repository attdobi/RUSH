# Runbook: decision tree versus knowledge graph

Written 19 December 2026. Read the [decision tree handoff](ai-handoff/HANDOFF-decision-trees.md) for the design. This page is the order of operations for one run of the comparison, with the commands.

Nothing below spends money until a command carries `--live --allow-spend`. Every paid step is marked **paid**. Dollar figures are estimates from assumed token counts. None is a measurement yet.

## What gets compared

Two ways of holding a labeling policy, taught on the same images with the same judges, drafter and accept rule:

- **Knowledge graph arm** (`scripts/run_experiment.py`): the judges read the policy graph and label the image. A drafter edits the graph. An edit is kept only if it passes the recall and FPR gate on the gate images (below).
- **Decision tree arm** (`scripts/run_tree_experiment.py`): the judges answer one yes or no question per call and code turns the answers into the label. A drafter proposes the next question. A split is kept under the same rule.

Both arms read one frozen split plan: 100 fit images, 100 gate images and 200 benchmark images per golden set. The benchmark is scored once, after both policies are frozen.

**Names (20 December 2026, Attila: fix the terminology everywhere; held-out set renamed benchmark the same night).** This runbook uses the README's names ("Names for the image sets"). Labeled images fall into two pools, *development* and *benchmark (test)*. Development holds the *training* set (the fit images, a batch per cycle) and the *validation* set (the gate images, read by every accept or reject, the same images every cycle). The *benchmark (test)* set is the plan's locked images: never seen until the end of the whole job, after all iterations, and read once per frozen policy. "Validation" never means the benchmark. Flags and data keys keep the old names: `--validation-final`, `validation_ids` and the plan file names `val200` / `test200` all refer to benchmark sets, and the run records and older site pages call the gate partition "test". The gate cannot be the benchmark: dozens of accept/reject decisions would tune the policy to it. `val200`'s benchmark images have been read by several runs and compared across arms, so they now act as a working benchmark; the frozen `test200` images are the final, read-once benchmark.

**The accept rule (both arms, since 20 December 2026).** Recall and false positive rate are two separate gates; F1 is recorded but no longer decides, because it can rise while FPR slips. Counted over every gate item (an item the panel leaves undecided counts as not flagged; `--gate-basis common` counts only items both versions decided, as the F1 rule did), FPR may rise by at most 0.03 while recall improves and recall may fall by at most 0.03 while FPR improves (Attila, 05:56 UTC: "a fixed FPR and recall amount is ideal. Like 0.03 regression in FPR is ok as long as a gain in recall is observed"), never less than one image's worth; at least one of them must strictly improve; the same tolerance holds against the run's starting policy so small regressions cannot add up, and against the start only one of the two may be worse ("Only allow regression in one dimension", 20 December 2026); and the gate images the edit changed must lean right (paired flip check: good flips, wrong to right, against bad flips, right to wrong, one-sided sign test p at most `--gate-flip-alpha` 0.10, so 4 good and 0 bad pass and 3 and 0 do not). Before the rule decides, the flipped gate images are read twice more under both versions (`--gate-reask 2`; in the tree arm every question on their paths is asked again in a fresh answer store) and each judge's or router's answer is its majority over the three readings. Defaults: `--gate-objective recall_fpr --gate-basis all --gate-fpr-tol 0.03 --gate-recall-tol 0.03 --gate-min-items 1 --gate-rel-tol 0 --gate-abs-tol 0 --gate-flip-alpha 0.10 --gate-reask 2`. The first setting (04:40 UTC) was 5% relative; on the gate sets used so far the two agree on every decision replayed. In the graph loop the judges the gate counts are fixed at the baseline. The rates are the gen_ai class's on ai_gen_image and macro averages on MNIST. With about 30 to 50 negatives among the compared gate items one false positive is 0.02 to 0.03 of FPR, so 5% relative alone allows no extra false positive (and none at all from a start at FPR 0); `--gate-min-items 1` gives one image of room per step and one over the whole run. Replay of the first grown tree (`texp-20261220T043111-6391ea`, free, from its cached answers): both splits the F1 gate accepted fail this rule, the first on FPR 0 to 0.31 on 49 compared images, the second against the start (FPR 0 to 0.26). `--gate-objective macro_f1` restores the old rule (F1 must rise by more than `--epsilon`). Runs started before this change used the F1 rule; their records have no `gate.objective`.

## Roles and models

| Role | Model id | Notes |
| --- | --- | --- |
| Judge, OpenAI | `openai/gpt-6-luna-low` | $0.10 in, $0.50 out per million tokens. Luna is the smallest GPT 6 tier. There is no mini. |
| Judge, Gemini | `google/gemini-3.1-flash-lite` for test runs, `google/gemini-3.5-flash-lite` for runs that will be reported | 3.1 costs $0.25 and $1.50, 3.5 costs $0.30 and $2.50. 3.5 is the newest Flash-Lite. 3.1 shuts down on 7 May 2027, so a result measured on it cannot be rerun after that. |
| Judge, third vote | `local/qwen3.8-27b` | Free. Needs LM Studio (below). Two voters tie on every disagreement and a tie counts as no decision, so use three. |
| Judge, optional | `anthropic/claude-haiku-5-5-low` | Same price as Luna. Use it as the third vote when no local model is up. |
| Drafter | `openai/gpt-6.3-astra-medium` | $8 in, $40 out. A run makes 5 to 15 drafter calls per arm. |
| Accept rule | metric only, both arms | The tree arm has no gate agent. A graph run with `--gate-mode agent --gate-model openai/gpt-6.3-astra-medium` is a separate arm, not part of the head to head. |

Reasoning effort. The judges run at low. A tree question is a narrow yes or no about what is visible, which suits low. A graph judge also has to read the policy, so watch each judge's class balance in the first run: a judge that answers one class for almost every image is not reading the policy. Raise that judge one level before dropping it. Both arms must use the same ids, since the effort is part of the id.

## 0. Prepare the checkout

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q tests          # 964 passed, 3 skipped on this branch
export RUSH_PORTABLE=1                        # the committed 900 image GenAI set, the same on every machine
```

Keys are read from the environment or from a `.env` file in the working directory: `OPENAI_API_KEY`, `GEMINI_API_KEY`, and `ANTHROPIC_API_KEY` only if Haiku joins. Keep `.env` out of git. Every variable in a `.env` file is loaded into the run, so give the experiment a file, or an environment, that holds only these keys.

`RUSH_PORTABLE=1` matters. The frozen GenAI plan below was drawn from the committed portable manifest. On a machine that also holds the full source images the default manifest is a different one, and the plan is then refused on load.

## 1. Local judges in LM Studio (two RTX 3090 cards)

| Card | Model | LM Studio identifier | Files |
| --- | --- | --- | --- |
| First | Qwen3.8 27B, Q4_K_M | `qwen/qwen3.8-27b` | 16.8 GB plus a 931 MB vision projector |
| Second | Gemma 4 26B A4B QAT, Q4_0 | `google/gemma-4-26b-a4b-qat` | 14.4 GB plus a 1.19 GB vision projector |

Qwen3.8 27B (August 2026) replaces Qwen3.6 27B and Qwen2.5 VL 7B. Gemma 4 26B A4B stays: it is the current Gemma, it is fast, and a second model family makes the panel's mistakes less alike. Qwen4 35B A3B (December 2026) is faster than Qwen3.8, but its Q4_K_M download is 36.1 GB with the embedding table, so it needs both cards, and support for it in the runtimes is about two weeks old. Try it alone, after the first run.

Settings per model: context length 16,384, GPU offload at maximum, and "Limit Model Offload to Dedicated GPU Memory" on, so a model that does not fit cannot spill into shared memory and slow down unnoticed. RUSH sends each local model one request at a time. Load one model per card with the GPU controls: switch the second card off, load Qwen, then switch the first card off and the second on and load Gemma. Check with `nvidia-smi` that each card holds one model and that no layer sits on the CPU. Turn on "Serve on Local Network" in the server settings so another machine can reach port 1234.

From the machine that runs RUSH:

```sh
export RUSH_LOCAL_BASE_URL=http://<workstation-address>:1234/v1
curl -s $RUSH_LOCAL_BASE_URL/models          # must list both identifiers exactly as in the table
.venv/bin/python scripts/run_bulk_labeling.py --area Generative_AI --split dev_golden --limit 2 \
    --models local/qwen3.8-27b,local/gemma-4-26b-a4b-qat --live --allow-spend     # free: local calls cost $0
```

`--live --allow-spend` is needed even for local models, because it is the switch for real clients. The local server is never sent a hosted provider's key: it gets a placeholder, or the value of `RUSH_LOCAL_API_KEY` if the LM Studio server is set to require a token. If an identifier differs, load the model under the registry's name (`lms load <key> --identifier qwen/qwen3.8-27b`).

Measured on 19 December 2026, LM Studio 0.4.31 on the GPU workstation, reached through LM Studio on the RUSH machine (`http://127.0.0.1:1234`), one request at a time, 10 dev_golden images per row unless noted. No cost.

| Model | Task | Seconds per image | Output tokens per second | Correct |
| --- | --- | --- | --- | --- |
| `local/qwen3.8-27b` | Generative_AI, reasoning off | 12.1 (slowest 14.4) | 41.6 | 7 of 10 |
| `local/qwen3.8-27b` | Generative_AI, reasoning on | 22.3 (slowest 27.5) | 56.0 | 6 of 10 |
| `local/qwen3.8-27b` | MNIST_Digits, reasoning off | 6.2 (slowest 9.5) | 64 | 9 of 10 |
| `local/inkling-2-mini` | Generative_AI, 7 images, reasoning cannot be switched off | 204.5 (slowest 278.5) | 5.6 | 3 of 7 |

Both models answered `not_gen_ai` for nearly every Generative_AI image. Inkling produced reasoning tokens under every setting tried (`none`, `minimal`, `low`, `off` and others) and ran at 10 to 11 tokens per second, against about 50 to 90 published for one 3090. Qwen fell from 59 to 15 tokens per second whenever Inkling generated, so the two models most likely shared both cards. Load each model with the other card switched off and confirm placement before comparing speeds. With LM Studio's parallel 4, two RUSH-sized prompts to one model overflowed the shared 16K context (HTTP 400), so keep one request at a time per model.

Local calls have a 600 second limit (`RUSH_LOCAL_TIMEOUT_S`) where hosted calls have 120, and a local call that times out is not retried. Two local models run side by side in `scripts/run_bulk_labeling.py` even at its default `--concurrency 1`, which limits each card to one call.

Reasoning for local judges (Attila, 20 December): thinking off by default, with a level picker. The Run page shows a Reasoning menu on each local model. Qwen and the other local models offer Off (the default), Low, Medium and High. Inkling 2 Mini cannot switch reasoning fully off, so it offers None, Minimal, Low, Medium and High and starts at Low. The levels and defaults live in `pipeline/providers/registry.py` (`local_reasoning_choices`, `local_reasoning_default`, the default being each entry's own `reasoning_effort`) and are mirrored in `web/run-trigger.js` between the `local-reasoning-levels` markers; `tests/test_local_reasoning_levels.py` keeps the two in step. The API (`local_reasoning` in the start payload) takes a level the model offers, or the older on/off boolean. `scripts/run_bulk_labeling.py --local-reasoning` takes `on`, `off` or any effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`), for example `--local-reasoning local/qwen3.8-27b=off,local/inkling-2-mini=minimal`. The experiment drivers have no switch yet and use the registry default.

On 20 December 2026 the workstation was set to load models in priority order, one per card. Measured in RUSH afterwards, 10 Generative_AI dev_golden images per row (5 AI, 5 real), both models side by side unless noted, no errors or parse failures. Tokens per second here is output over the whole request; RUSH sends about 8,300 input tokens per Generative_AI image and 5,500 per MNIST image, so LM Studio's own generation speed is higher: Qwen 60 to 66 (any level), Inkling 77 to 79 alone and 71 to 74 while Qwen generates (a lower bound on the slowdown: Qwen ran for only part of some Inkling calls; the labeling runs suggest 8% to 18%). RUSH records no time to first token, so where Qwen's 12 to 15 seconds go is not measured.

| Model, reasoning | Seconds per image (slowest) | Output tokens per second | Reasoning tokens per image | Correct |
| --- | --- | --- | --- | --- |
| `local/qwen3.8-27b`, off | 14.1 (16.0); alone 14.6 | 35.6 | 0 | 5 of 10; alone 6 |
| `local/qwen3.8-27b`, low | 25.1 (36.6) | 46.5 | 701 | 6 of 10 |
| `local/inkling-2-mini`, none | 18.0 (24.4) | 59.9 | 683 | 5 of 10 |
| `local/inkling-2-mini`, minimal | 11.5 (16.8) | 55.1 | 338 | 5 of 10 |
| `local/inkling-2-mini`, low, alone | 10.3 (14.7) | 67.3 | 364 | 5 of 10 |
| MNIST_Digits: Qwen off / Inkling minimal | 7.0 / 11.1 | 58.3 / 65.0 | 0 / 427 | 10 / 10 of 10 |

Inkling's `none` is not off: it reasons about twice as much as on minimal or low and is its slowest setting, so the default is low and the picker labels None accordingly. On Generative_AI neither local model separates the classes yet (Inkling called all 10 images real at every level, Qwen 9 or 10 of 10), so accuracy there says nothing about the reasoning level. The older measurements below were taken with both models spread over both cards.

## 2. Smoke test the hosted models (**paid**, well under $1)

Two images per judge, then one text call to the drafter. First run on 19 December 2026: Luna at low, Gemini 3.1 Flash-Lite and Astra at medium answered with no request error, and the three jobs came to $0.10 at list rates. A graph judge call measured 4,696 input tokens for Luna and 8,694 for Gemini 3.1 Flash-Lite on the same prompt and image. Astra's first reply did not parse and the re-ask did.

```sh
.venv/bin/python scripts/run_bulk_labeling.py --area Generative_AI --split dev_golden --limit 2 \
    --models openai/gpt-6-luna-low,google/gemini-3.1-flash-lite,google/gemini-3.5-flash-lite \
    --live --allow-spend
.venv/bin/python scripts/compile_policy_tree.py --area Generative_AI --policy-version v0.1 \
    --model openai/gpt-6.3-astra-medium --live --allow-spend
```

Read the run folder under `data/runs/` for `errors.jsonl`, `parse_failed`, a 400 on `reasoning_effort` and token counts. The second command sends the v0.1 policy text (about 6,700 tokens, no image, no label) and writes `data/seed-trees/Generative_AI.v0.1.tree.json`, which step 5 can start from.

## 3. The frozen split plans (done, committed)

```sh
.venv/bin/python scripts/build_split_plan.py --area Generative_AI --seed 42   # fingerprint b57732cd59de
.venv/bin/python scripts/build_split_plan.py --area MNIST_Digits  --seed 42   # fingerprint 73bca514285b
```

Both files are in `data/split-plans/`. Rerunning the command on an unchanged manifest reproduces the same file. The script refuses to overwrite a plan whose fingerprint would change.

**Final test set (20 December 2026).** The small test run's 40/40/80 plan (built on the RUSH machine, fingerprint `e121804c2470`) draws its 80 benchmark images from the same seed, so all 80 sit inside the 200 of `val200`, and their scores were read several times that night. To keep one locked set that nobody has looked at, a second plan holds the same fit and gate items and 200 different `holdout` images (100 per class):

```sh
.venv/bin/python scripts/build_split_plan.py --area Generative_AI --seed 42 --validation-n 200 \
    --exclude-validation-of data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json \
    --out data/split-plans/Generative_AI.seed42.fit100.gate100.test200.json   # fingerprint 2aafa0b62101
```

Use `val200` as the working benchmark. Pick every threshold and setting on gate items. Score `test200` once, at the end, with each frozen policy (tree: `--k-max 0 --init-tree <run>/tree.final.json --split-plan ...test200.json --validation-final`). The GenAI holdout has 454 images, so these two sets use 400 of them; a larger benchmark needs more labeled images. `tests/test_split_plan.py` checks the two plans share no locked item and touch no development item.

**What the drafter sees (20 December 2026, Attila: "By default the drafter agent should also see the images (anchor points / misalignments and a few correct examples). A setting: the ratio … up to 10 misalignment and 5-10 correct for the learning").** Defaults are now `--drafter-context text_and_images --max-anchors 10 --max-aligned-anchors 5` in the graph loop (was text only with 15 and 5) and `text_and_images` in the tree arm; the web validator uses the same defaults, and a Gemini drafter falls back to text only. Ratio test for the next paid runs, on the gate200 plan with Gemini at one image per call and Luna at 10: misaligned and aligned of 10 and 0, 10 and 5 (default), 10 and 10, and 5 and 5, five cycles each, about $3.3 per run, compared on accepted edits, flips at the gate and the working benchmark.

**200-image validation (gate) set (20 December 2026, Attila: "Let's increase the gate set").** On 100 gate images one image moves recall or FPR by 2 points, so an edit's gain can be two or three images flipping by chance. Two plans grow the gate to 200 (100 per class) and keep everything else: the same 100 training images, the same 100 gate images plus 100 more from the development images neither plan used (seeded, stratified), and the same benchmark (test) images. Runs on them read the same training batches as tonight's runs, and every old gate image is still in the gate, so the two gate sizes compare pair by pair.

```sh
.venv/bin/python scripts/build_split_plan.py --area Generative_AI --seed 42 --gate-n 200 \
    --extend-gate-of data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json \
    --out data/split-plans/Generative_AI.seed42.fit100.gate200.val200.json    # fingerprint f7eebc34890a
.venv/bin/python scripts/build_split_plan.py --area Generative_AI --seed 42 --gate-n 200 \
    --extend-gate-of data/split-plans/Generative_AI.seed42.fit100.gate100.test200.json \
    --out data/split-plans/Generative_AI.seed42.fit100.gate200.test200.json   # fingerprint 34fc2b813b86
```

The development pool has 446 images, so 300 are now in use and 146 remain. A gate of 500 or more needs new labeled images (see the 500 or 1,000 options in the handoff). Reading the gate costs about twice as much per edit; with images batched 10 per call and the re-ask of flipped images, a five-cycle graph run on the 200 gate is estimated at about $3.3 (Gemini about $1.6, Luna about $0.5, Astra drafter about $0.7, re-asks about $0.5), against $2.53 measured on the 100 gate with Gemini one image per call.

## 4. Estimate and rehearse (free)

```sh
M=openai/gpt-6-luna-low,google/gemini-3.1-flash-lite,local/qwen3.8-27b
D=openai/gpt-6.3-astra-medium
PLAN=data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json

# Worst-case calls and a cost bound for the tree arm
.venv/bin/python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --validation-final --flip-repeats 3 --flip-n 100 --document-final --estimate

# Offline rehearsal of both arms on the same plan, then the report
.venv/bin/python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --validation-final --simulate-accuracy 0.9
.venv/bin/python scripts/run_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --gate-mode metric_only --validation-final
.venv/bin/python scripts/compare_policy_arms.py --tree <texp-id> --graph <exp-id>
```

The graph rehearsal writes a run folder into the tracked `data/experiments/` folder and the tree rehearsal into `data/tree-experiments/`, which the site's decision tree view lists. Delete both run folders afterwards. A graph rehearsal also leaves its child run folders under `data/runs/` and archived proposals under `data/policy_proposals/`. Git ignores both, so `git status` does not show them. The report opens with "NOT A MEASUREMENT" for a rehearsal.

Estimated cost per golden set, both arms, with a free local third vote:

| | Gemini 3.1 Flash-Lite | Gemini 3.5 Flash-Lite |
| --- | --- | --- |
| Tree arm, assumed | $7.70 | $9.20 |
| Tree arm, upper bound | $14.80 | $17.30 |
| Graph arm, judges (1,100 calls per judge) | $3.60 | $4.40 |
| Graph arm, drafter (5 calls, up to 15 with re-asks) | $1.80 to $5.40 | $1.80 to $5.40 |
| Both arms, assumed | about $13 | about $15 |
| Both arms, upper bound | about $24 | about $27 |

Haiku 5.5 as a fourth or replacement vote adds about $3 assumed and $5 upper bound per golden set. The tree figures are worst-case call counts (10,800 router calls) at assumed token sizes. The offline rehearsal made 3,739. The MNIST tree arm is about $1.50 lower. A local judge adds no dollars but sets the wall time: plan for hours.

## 5. The live pair (**paid**), ai_gen_image first

Start with a small test run to replace the assumed token counts with measured ones. Estimate for both arms together: about $3.30 assumed, about $5 upper bound.

```sh
.venv/bin/python scripts/build_split_plan.py --area Generative_AI --seed 42 --fit-n 40 --gate-n 40 --validation-n 80
SMALL=data/split-plans/Generative_AI.seed42.fit40.gate40.val80.json

.venv/bin/python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $SMALL \
    --drafter-model $D --k-max 2 --batch-n 20 --validation-final \
    --live --allow-spend --max-cost-usd 3
.venv/bin/python scripts/run_experiment.py --area Generative_AI --models $M --split-plan $SMALL \
    --drafter-model $D --k-max 2 --batch-n 20 --gate-mode metric_only --validation-final \
    --live --allow-spend
```

Then the pilot on the 100, 100 and 200 plan:

```sh
# Tree arm. Add --init-tree data/seed-trees/Generative_AI.v0.1.tree.json to start from the same
# v0.1 text as the graph arm. Without it the tree starts from one leaf and labels alone.
.venv/bin/python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --k-max 5 --batch-n 20 --validation-final --flip-repeats 3 --flip-n 100 \
    --document-final --live --allow-spend --max-cost-usd 15

# Graph arm on the same items
.venv/bin/python scripts/run_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --drafter-model $D --k-max 5 --batch-n 20 --gate-mode metric_only --validation-final \
    --live --allow-spend
```

The tree run checks `--max-cost-usd` before each batch of router calls and before each drafter call, stops there and keeps what it has, so it can pass the cap by one batch. The graph driver has no cap flag. Its judge spend is bounded by its fixed call count, and its drafter can be re-asked on a reply that does not parse, so watch the drafter call count in a live run. Since `ce956c2` the graph drafter's draft is first read on the cycle's training images (`--draft-screen on`, `--draft-attempts 2`). Each screen is one read of the 20 training images, about $0.03 with Luna at 10 per call and Gemini at 1. A failed screen adds one redraft call, about $0.35 with images. So a cycle costs about $0.8 without a redraft and $1.2 at most, and a five-cycle graph arm on gate200 comes to about $5, with $7 as the cap. A cycle whose drafts all fail the screen skips the gate read.

Stacked drafts (`--stack-size 3`, since 20 December 2026 evening; README, "The graph drafter"): screened drafts wait in a working candidate and the gate reads them together, so a run with `--k-max 6 --stack-size 3` reads the gate set twice instead of six times. The drafter and screen calls stay the same per cycle, so such a GenAI run on gate200 comes to about $4 to $5; cap it at $6. Use it on MNIST the same way (`--split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json --area MNIST_Digits`).

**Measured, graph arm of the small test run (20 December 2026, 40/40/80, v0.1, two cycles):** $0.74 in 4 min 53 s with no request error. Luna low: 84 calls, 862,638 input tokens (all written to the cache, none read), 65,325 output tokens of which 24,615 reasoning, $0.14. Gemini 3.1 Flash-Lite: 240 calls, 2,099,657 input tokens (1,362,243 cached), 68,263 output, $0.32. Astra medium drafter: 2 calls, 22,499 input (21,305 cache writes), 1,611 output with 0 reasoning tokens reported, $0.28. Neither drafted edit passed the gate, so the policy stayed at v0.1. On the 80 benchmark images Gemini was right 86% of the time and Luna 68% (Luna answered `not_gen_ai` 77% of the time on a balanced set); the two agreed on 57 images, 88% of them right.

Found in that run and fixed afterwards: Luna batches of 10 hit the 2,000 token output cap on 6 of 24 calls (all reasoning, no JSON), so 60 images were re-asked one at a time, and the six cut-off calls were billed but missing from RUSH's ledger. A batched OpenAI call now gets the per-image cap times the batch size (at most 32,000), and a billed call with no usable reply is booked in `costs.jsonl` with an `error` field. Not fixed: on Chat Completions GPT-6 models write the whole prompt to the cache by default (1.25 times input) and a batch's images make every prompt different, so nothing is read back; an explicit cache breakpoint is documented only for the Responses API.

**Measured, tree arm of the small test run (20 December 2026, 40/40/80):**

| Run | What it did | Cost | Result |
| --- | --- | --- | --- |
| `texp-20261220T035330-3801b1` | from one leaf, drafter `text_only` | $0.14 | no split (the drafter saw neither images nor policy), one leaf, 0.50 |
| `texp-20261220T040007-19172d` | from the v0.1 seed tree (4 questions) | $0.39 | could not grow: its one mixed leaf sits at depth 4 = default `--max-depth 4`. Benchmark: Gemini 0.76, Luna 0.53 (Luna said yes 5 times in 636), graph arm 0.86 and 0.68 |
| `texp-20261220T040957-619515` | Decisions readout of that tree, `--k-max 0`, ask scope `tree` | $0.034 | 0.51 (yes 5 times in 1,120), no answer changed on two repeats, $0.17 per 1,000 decisions |
| `texp-20261220T041240-865e4a` | regrow, `--max-depth 6`, drafter sees images | $0.60 | no split: best question gain 0.124, chance test p 0.030 against 0.017; seed tree rescored within 1 to 2 labels of 80 |

**Measured, tree arm on the 100/100/200 plan (20 December 2026, seed tree, `--max-depth 6`, `--carry-over 1`, old F1 gate):** `texp-20261220T043111-6391ea`, $2.04 in 33 minutes (Luna $0.51, Gemini $1.05, Astra drafter $0.48; 5 unparsable Gemini replies, billed). Two splits accepted in cycles 4 and 5: "thin bright outline along the subject's edge" (yes means gen_ai; the routers agreed on 53% of images) and "eyeglasses or sunglasses" (yes means not_gen_ai, from 6 yes readings on 6 different images, each seen by one router; gate F1 0.7609 to 0.7617). On the 200 benchmark images, seed tree to grown tree: Gemini 158 to 152 right, AI found 61% to 88%, real flagged 3% to 36%; Luna 108 to 119, real flagged 2% to 23%; system F1 0.58 to 0.78. This is the case the recall and FPR gate exists for, and that gate rejects both splits (section on the accept rule above).

**Decisions readouts of the same two trees (`--k-max 0`, ask scope `tree`, 300 images each):** seed tree `texp-20261220T051030-63c5f0` $0.049, grown tree `texp-20261220T051113-6eec67` $0.036 (it read the image cache the first wrote; $0.15 to $0.18 per 1,000 images without cache). Seed tree: 105 of 200 at the 0.5 rule; with soft P(gen_ai) and a cut picked on gate (0.03, the same as on the small plan) 152 of 200, finding 81% of AI images while flagging 29% of real ones; at about 4% flagged it finds 19% (Gemini as router: 61% at 3%). Ranking quality (AUC) 0.79 for the seed tree, 0.68 for the grown tree; the outline question gets yes on 74 of 100 AI and 60 of 100 real images. The four seed questions got identical answers and probabilities in both runs (1,200 of 1,200).

Cascade on the Decisions traces (threshold picked on gate, read on the benchmark): with Gemini reading the full policy as the second source, 64% escalated, 0.850 accuracy at $1.00 per 1,000 decisions, against Gemini alone at 0.863 and $1.30. The tree contributed only the not_gen_ai images it was sure of. Since then the best rejected question is carried to the next try at the same leaf (`--carry-over`, default 1).

A live graph run also mirrors its state to Postgres when `RUSH_DB_URL` or the default database answers. Point `RUSH_DB_URL` at a scratch database for a test run that should stay out of a shared one. The files under `data/experiments/` are complete either way.

## 6. Report

```sh
.venv/bin/python scripts/compare_policy_arms.py --tree <texp-id> --graph <exp-id> --out report.md
```

Check the fairness block first: same split plan fingerprint, same gate items, same panel, same drafter, both live. With two judges the system score skips every item they disagree on, so read it with the coverage row and the accuracy over all items (no majority counts as wrong); in the small test run the graph's system covered 57 of 80 benchmark images. A one-leaf tree scores macro F1 0.667 on a balanced set, so read accuracy for it. Then read macro F1 and accuracy on the benchmark side by side, total spend, serving cost per 1,000 decisions, cycles and accepted changes, and the tree's flip rate.

## 7. Decisions API on the grown tree, traces and the cascade (**paid**, pennies)

Every tree run now writes one trace per (item, router) to `traces/<role>-<version>.jsonl` in its folder: the gate items under the starting and final trees, and the benchmark items under both. A trace holds each step on the path (question, answer, P(yes), the confidence of the branch taken, whether the default branch was used), the leaf, the label, the truth and the cost. With ask scope `tree` every question has a probability, so the trace also carries a soft decision: each branch's probability multiplied down the tree gives a probability per label. `experiment.json` lists the files under `traces` with an aggregate per router (accuracy and macro F1, hard and soft, accuracy per confidence band, the least sure questions and leaves, cost per 1,000 decisions), and the benchmark block carries a short digest under `confidence`. The LLM routers report their own probability; the Decisions API returns a model probability for each predicate.

Score the grown tree with the Decisions API, with no more growth (`--k-max 0`). Ask scope `tree` sends every question in one call per image, and output is free, so a call costs about the image plus the question text at $0.10 per million input tokens:

```sh
TREE=data/tree-experiments/<texp-id of the grown tree>
.venv/bin/python scripts/run_tree_experiment.py --area Generative_AI --models decisions/gpt-6-luna \
    --ask-scope tree --k-max 0 --init-tree $TREE/tree.final.json --split-plan $SMALL \
    --validation-final --flip-repeats 2 --estimate
.venv/bin/python scripts/run_tree_experiment.py --area Generative_AI --models decisions/gpt-6-luna \
    --ask-scope tree --k-max 0 --init-tree $TREE/tree.final.json --split-plan $SMALL \
    --validation-final --flip-repeats 2 --live --allow-spend --max-cost-usd 0.25
```

The Decisions router has not been called live before this step, so read the first lines of its `calls.jsonl` for `error` fields and token counts before trusting the numbers. The installed openai SDK (1.x) has no typed `decisions` resource, so the router uses the SDK's generic POST; before this fix it cast the reply to a bare `dict`, which made the SDK raise after the billed request had returned, logging an unknown answer at $0 (found in a loopback check before any paid call, now covered by `test_decisions_router_through_the_real_sdk_on_loopback`). As a guard, a tree run now stops with status `stopped_router_errors` once a router has made 8 live calls that all failed with no usage reported, since such calls may be billed where `--max-cost-usd` cannot see them. Since general availability the API caches the shared input by default and charges for cache writes; RUSH prices them at 1.25 times input, an assumption the docs do not confirm.

**Google's Decisions API** (`decisions/gemini-decision-2`, added 21 December 2026 at the project owner's ask) is the same kind of service: one `noul` (yes/no) question per tree node, a probability of yes per question over the full 0 to 1 range, no written output, input billed at $0.10 per 1M tokens, up to 1,000 questions per call, images accepted. It has no caching, so the image is billed in full on every call. Swap the model id in the two commands above; the router posts to `https://generativelanguage.googleapis.com/v1beta/decisions` with httpx and the Gemini key (the installed google-genai 1.x has no `decisions` resource). Errors carry the HTTP status and Google's status name, so the run's provider guard pauses on 429, counts 5xx and lost connections as an outage, and stops at once on 401/402/403, PERMISSION_DENIED or billing text; a safety block is logged as `safety_block:<code>`. Smoke test it on two images first and read `usage` in `calls.jsonl` for the image tokens (the API's default image resolution is used unless the spec sets `image_resolution`).

Then the cascade: the tree decides first and an item whose confidence is under a threshold goes to a judge with the full policy prompt. Both sources' answers on these items are already paid for, so the curve for every threshold is free. The threshold is picked on the gate items and read off the benchmark curve:

```sh
# Escalate to the graph arm's judges reading the full knowledge-graph prompt
.venv/bin/python scripts/tree_cascade_report.py --tree-run <decisions texp-id> --escalate graph:<exp-id>
# Or to the judges reading the tree itself as a prompt (a tree run with --document-final;
# validation only, so the threshold is then tuned on validation and the report says so)
.venv/bin/python scripts/tree_cascade_report.py --tree-run <decisions texp-id> --escalate document:<texp-id>
```

Options: `--escalate-model <judge id>` takes one judge's label instead of the panel majority (a two judge tie is no decision, and the tree's label stands), and `--confidence soft|path|min_step` picks the number compared with the threshold. The report is written to `cascade.json` and `cascade.md` in the tree run's folder.

The report also reads the tree alone through its probabilities (binary tasks, ask scope `tree`): label `gen_ai` when the tree's soft P(gen_ai) is above a cut, picked on gate items (best accuracy, the middle of a tied run), with the rank AUC on gate and benchmark (`probability_cut` in `cascade.json`, `--positive` to name the class). On the seed tree the Decisions API gave real photos mostly 0.00 and AI images about 0.05, so the 0.5 yes rule called nearly everything real (41 of 80) while the gate-picked cut 0.03 got 65 of 80 at the same $0.17 per 1,000 decisions (Gemini with the full policy: 69 of 80 at $1.30). The window is narrow (0.02 to 0.04), so confirm it on `val200`, then once on `test200`.

Comparison for the write-up, on the same benchmark items: Decisions on the tree, Luna and Gemini on the tree (`compare_policy_arms.py`), the tree as a full prompt (`--document-final`), the knowledge graph as a full prompt (graph arm), and the cascade at the picked threshold.

## 8. Knowledge graph with a router (**paid**, about $1.30 for 200 images)

Attila's step 4: a cheap router picks which policy nodes the judge sees, so the judge reads fewer input tokens. `data/policy-routing/Generative_AI.v0.1.json` lists the always-on nodes (root, the negative class, the generic boundaries, about 40% of the policy's characters) and one applicability question per other node ("Are any hands visible?", "Is there any text?"); the questions ask whether a node's subject is present, never whether the image is generated. The Decisions API answers all ten in one call per image. A node is kept at P(yes) of at least 0.2, or when unanswered, and the selection pulls in parents, exception children and boundary or confusion neighbours (`pipeline/policy_graph/subgraph.py`). A node without a question stays in, so nodes the graph loop adds are never silently dropped.

```sh
RUSH_PORTABLE=1 .venv/bin/python scripts/run_kg_subgraph.py \
    --split-plan data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json --estimate
RUSH_PORTABLE=1 .venv/bin/python scripts/run_kg_subgraph.py \
    --split-plan data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json \
    --arms full,subgraph --live --allow-spend --max-cost-usd 1.5
```

Every arm sends one image per judge call, so the arms compare like for like; a batched full-policy run (the graph arm) shares one prompt over several images and pays less per image than this script's full arm. The summary reports per judge and arm: accuracy, macro F1, input tokens, judge cost and cost with the router per 1,000 images, how often the label matches the full arm, and how many of the nodes the judge cited under the full policy the router kept. `--arms` also takes `compressed` and `subgraph_compressed` (the deterministic compressed render). Without `--live` it is a dry run with a simulated router and judges.

**Measured (20 December 2026, `kgs-20261220T051836`, val200 benchmark, 200 images, $0.98):** the router kept 12.9 of 17 nodes on average (7 to 17) and cut judge input by about 17%. Right of 200 (AI found / real flagged): Gemini full 173 (83% / 9%), sub-graph 177 (87% / 9%); Luna full 131 (31% / 0%), sub-graph 138 (39% / 1%). Differences are within noise (Gemini 10 images better, 6 worse). Cost per 1,000 with the router: Gemini $1.31 full, $1.48 sub-graph; Luna $1.13 and $1.16. The router ($0.185 per 1,000 here, $0.245 without a warm image cache) costs more than the judge saves, partly because a prompt that changes per image loses Gemini's cache reads. The router kept 94% (Gemini) and 98% (Luna) of the nodes the judge cited under the full policy; most often dropped: hands, plastic skin, medical or prosthetic. Gemini returned an empty reply for one real photo in every arm; `summary.json` reports accuracy over answered images, so 173 of 199 there is 0.8693. On the same 200 images the hand-written v0.1 graph in one Gemini call (173) beats Gemini on the seed tree (158), the grown tree (152) and Decisions on the seed tree (152), at a lower cost than either Gemini tree arm. Luna judge calls wrote nearly all input to the cache and read none (the GPT-6 Chat Completions issue above).

**Measured, graph arm on the 100/100/200 plan under the recall and FPR gate (20 December 2026, `exp-20261220T053027-ae3254`, commit `f3cb790`, five cycles):** $2.53 in 12 minutes (Gemini $1.53 over 1,102 single-image calls, Luna $0.32 over 110 batched calls, Astra drafter $0.68). One of five edits accepted (cycle 3, authentic photo and repeated-details nodes; one gate image each way); cycles 4 and 5 were refused for raising FPR (0.12 to 0.16 and to 0.22), cycles 1 and 2 for changing nothing on the compared items. Benchmark, right of 200 (AI found / real flagged): Gemini 173 (83 / 9) at v0.1, 170 (78 / 7) after; Luna 150 (50 / 0) and 146 (46 / 0); within noise. Two flaws in that run's gate, fixed afterwards: a 20-image training batch with 12 real images flagged Luna as one-sided (18 of 20 "not AI") and the sticky flag dropped it from the gate's vote from cycle 3 on, so the gate compared Gemini alone; and counting only images both versions decided hid edits 1 and 5, which made the judges agree on 7 and 9 more of the 50 AI gate images with no new false alarm. Now the gate counts every gate item and keeps the baseline's judges. Luna read 150 of 200 right batched 10 to a call against 131 one image per call (sub-graph run), at $0.29 against $1.13 per 1,000.

**Measured, tree arm on gate200.val200 under today's gate (20 December 2026, `texp-20261220T063458-d47958`, commit `858fa5d`, drafter with images):** $2.80 in 49 minutes, 0 of 5 splits kept. Every attempt was on the leaf reached after four no answers (68 AI and 99 real training images by cycle 5). In cycles 1 to 4 no candidate passed the split checks on training images: 5 gave both children the same label, 6 gained under 0.01, and 4 failed the chance test. The 15 tests covered 12 distinct questions, scored on 33 to 134 samples at the leaf. One question (hair, fur or feather strands) was tested in four cycles, and its gain fell as samples grew: 0.091, 0.051, 0.017, 0.004. Cycle 5's "Are the image's width and height equal?" passed them (62 of 68 training AI images square against 55 of 99 real), and the gate refused it: recall 0.07 to 0.87, FPR 0.00 to 0.41. Validation, both judges must flag: recall 0.07, FPR 0.00. Gemini alone found 60 of 100 AI images and flagged 4 of 100 real; Luna found 7 and flagged 2. Benchmark val200: Gemini 157 right, Luna 112. The tree did not change.

**Measured, graph arm with the drafter fixes on gate200.val200 (20 December 2026, `exp-20261220T162612-9bb68d`, commit `8bf2505`, five cycles, training screen and one redraft):** $5.01 in 25 minutes. Gemini cost $2.93 (2,121 calls), Luna $0.60 (222 calls) and the Astra drafter $1.49 (8 calls, 70 reasoning tokens in all). By role: candidate reads $1.70, drafter $1.49, gate re-asks $0.74, baseline $0.32, benchmark $0.32, screens $0.29, training $0.16. No API error. 0 of 5 edits kept, all five as chance (`drafter_funnel`: chance 5).
- The screen stopped 3 of 8 drafts. In 3 of 5 cycles the redraft passed after the first draft failed.
- At the gate every edit held or raised recall (by 0.02, 0.04, 0, 0.05 and 0.03) with FPR flat.
- After the re-asks the net was 0 to 5 images of 200. First readings had 115 flips, and the re-asks removed 69 of them, so most flips were reading noise. Four of the five would have passed the flip check on first readings alone.
- Validation at the start, both judges must flag: recall 0.36, FPR 0.00. Gemini alone 170 right (84 found, 14 flagged), Luna 142 (43, 1).
- Benchmark val200, unchanged policy: Gemini 174 (84, 9; one image without a label), Luna 144 (45, 1), both must flag 143 (43, 0).
- Reading: the drafts are no longer bad, they are too small. At 200 gate images an edit needs about 8 good flips against 2 bad to pass; these are worth 2 to 5.

**Measured, third judge on the 200 development images (20 December 2026, v0.1, mixed order, $0.70):** right of 200 (AI found, real flagged). Each judge alone:
- Gemini 3.1 Flash-Lite at 1 per call: 168 (78, 10)
- Luna low at 10 per call: 153 (53, 0)
- Haiku 5.5 low at 1 per call: 142 (43, 1). Four answers used the label "violative", which RUSH refuses; counted as flags it is 146 (47, 1).
- Terra low at 10 per call: 140 (44, 4)

Panels:
- Gemini + Luna, both must flag: 146 (46, 0)
- Gemini + Luna + Haiku, majority: 162 (62, 0), or 163 (63, 0) with the four "violative" answers as flags
- Gemini + Luna + Terra, majority: 160 (60, 0)

Of the 54 images the two-judge panel gets wrong, Haiku is right on 20 and Terra on 17. Cost per 1,000 images: Haiku $0.66, Terra $2.65. Gemini 3.5 Flash-Lite was not tested: Attila wants 3.1 Flash-Lite as the default and in all tests, and 3.5 only later. The panel was picked on development images, so read it on validation before trusting it.

**Measured, MNIST graph arm (20 December 2026 evening, MNIST_Digits fit100.gate100.val200, Gemini 1 per call, Luna 10 per call, Astra medium drafter, v0.1):**

- Run #11 (`exp-20261220T182042-03c0a1`, `ca10340`, `--batch-n 20 --k-max 5`): $0.79 in 4 minutes, no edit. Training batches of 20 held 0 or 1 misaligned digit, and the drafter, still given the GenAI advice to base a rule on three shared samples, returned an empty edit all three times it was called. Fixed for MNIST in `56d8777`.
- Run #12 (`exp-20261220T184803-5751ee`, `56d8777`, `--batch-n 100 --k-max 2`): $1.55 in 8 minutes (about $0.57 a cycle: training read $0.13, drafter $0.14, screen $0.15, gate read $0.14, re-asks under $0.02; baseline $0.13, benchmark $0.27). Both drafts were real edits (a new "8 versus 6" node, a looped-2 cue against 6) and both passed the screen, but the gate kept neither: cycle 1 had 3 good flips and 0 bad on first reading, 1 and 0 after re-asks (chance); cycle 2 had 0 and 1. Over 100 training images Luna was right on all, Gemini on 97 (three ties where Gemini answered 6).
- Validation v0.1 (100): Gemini 94, Luna 92 to 94, agreed and right 89, ties 9 to 10. Benchmark v0.1 (200, read once per run): Gemini 185, Luna 194, agreed and right 180, agreed and wrong 0, ties 20. With two judges on ten classes every disagreement is a tie, so the panel loses to Luna alone; RUSH's "system" line drops ties (0.978 to 1.0). One wrong digit moves macro FPR by about 0.001, so the 0.03 FPR tolerance cannot bind and the gate is accuracy plus the flip check (at least 4 good and 0 bad flips), with only about 11 of 100 validation digits not already agreed and right. Reading noise: Gemini gave the same label on 500 of 500 repeated reads, Luna changed 6 of 400.
- Run #13, stacked (`exp-20261220T210144-9cc0f1`, `97083a9`, `--batch-n 100 --k-max 3 --stack-size 3`): $2.22 in 10 minutes (screens $0.75, training reads $0.43, drafter $0.47, one gate read $0.15). Cycles 1 and 2 stacked (a new 8-versus-6 node, edits to 0, 6 and 8) and cut the training mistakes from 5 to 3 to 2; cycle 3's own drafts failed the screen, so as the last cycle it took the two waiting edits to the gate: 1 good flip and 0 bad (needs 4 and 0), macro recall 0.89 to 0.90, rejected as chance. Benchmark v0.1: Gemini 185, Luna 192, both right 179, 21 disagreements, none agreed wrong.
- Next, not run: a larger MNIST validation list (1,000 available) and a tie-break or third judge for the two-judge vote. The judges read the digits at their native 28 pixels.

**Measured, stacked GenAI graph arm (20 December 2026 evening, `exp-20261220T203715-1b5796`, run #6, `cdcbc0e`, gate200.val200, `--k-max 6 --stack-size 3`, $3.87 in 16 minutes):** two gate reads instead of five or six, so it cost less than the unstacked run ($5.01): baseline $0.32, training reads $0.19, 10 drafter calls $1.68, 10 screens $0.36, 2 gate reads $0.69, re-asks $0.31, benchmark $0.32. Stack of cycles 1, 3 and 4 (4 file changes): 12 good and 17 bad flips at first reading, 4 and 7 after re-asks, recall 0.40 to 0.37, FPR 0 to 0, rejected as chance. Stack of cycles 5 and 6 (one file): 5 and 5 after re-asks, recall 0.41 to 0.41, rejected as chance. Funnel: stacked 3, failed_screen 1, chance 2. Seven of ten drafts edited `GA.negative.authentic_photo`, eight of ten were local inspection steps, none was about the image file. The same v0.1 read on these 200 validation images gave both-flag recall 0.36 in the 16:26 run and 0.41 here (Gemini identical, Luna 43 to 46 found), so a 3 to 5 point change is inside Luna's read-to-read noise. On the re-asked images Luna's three readings under one text differed on 50 of 98 image-and-text sets, Gemini's on 1. Benchmark v0.1: Gemini 173 (83 AI found, 9 real flagged, one image unanswered), Luna 137 (40, 3), both-flag 40 found, 1 flagged.

**Do the gate's re-asks lean one way? (free recount on the RUSH machine, 20 December 2026 evening, runs `exp-20261220T162612-9bb68d`, #6, #12 and #13).** No. In GenAI a Luna re-ask call holds up to 10 flipped images (only the MNIST gates re-asked 1 to 3); what differs from a first reading is the mix, since nearly all flipped images are truly AI. Current and candidate first readings use identical calls, and so do the re-asks of a gate. The raw before-and-after counts look one-sided on the candidate side (106 right to wrong, 48 wrong to right of 328), but that is selection: 145 of 164 re-asked entries were picked by Luna's label alone, so one first reading is the odd one out by construction and a fresh answer falls back toward the middle (Luna says AI 41 to 47% on re-ask whichever way the entry was picked). The comparison the picking cannot bend, the other run's baseline (mixed call of 10, v0.1) against this run's current-side re-asks (v0.1): 105 of 328 differ, 53 one way and 52 the other, 158 right before and 153 after. Noise floor: two v0.1 reads of the same 200 GenAI images in identical calls differ on 23 Luna labels and 0 Gemini labels (MNIST: 2 of 100 for Luna), and a candidate's first reading differs from its baseline on 21 to 32 Luna labels. So a first-reading flip count near 23 of 200 is what no change at all looks like, and first-reading good/bad of 16/8, 18/7, 13/6, 14/10 and 17/6 fell to 6/4, 6/2, 5/5, 8/3 and 5/2 after re-asks. Keep the re-asks as they are; more Luna readings of the flipped images are the cheap lever, not a rebuilt batch. Not answerable from these runs: effects of very short calls, and whether a candidate has a real effect that the fall-back hides.


**Measured, five-tree MNIST forest rerun (`fexp-mnist5-20261220T234013`, PR 10 `a1d2f33`, 20 to 21 December 2026, shared calls everywhere, `--k-max 8 --per-tree-max-cost-usd 1.9 --max-cost-usd 13`, `--readout-seed none`; re-analysed free at `eba68e1`):** ended normally, 0 API errors. $9.85 on RUSH's books (trees $8.87, readout $0.88, language-model merge $0.09), 11,688 calls, 3 h 32 min (trees 32 to 42 min each at 4 calls in flight; readout 29 min). Gemini 5,825 calls $5.41 (1.7 s median), Luna low 5,828 calls $2.39 (5.4 s median, 72% of output reasoning), Astra 35 calls $2.06. Trees got 1 to 4 accepted splits in 8 cycles (tree 4 stopped at its $1.90 cap), so each names only 2 to 5 of the ten digits. Accuracy over image-and-judge rows, training / validation / benchmark: single trees 0.165 to 0.43 (best, tree 4: 0.43 / 0.415 / 0.4325); fitted merge (6 leaves) 0.56 / 0.52 / 0.555; language-model merge (Astra high, 11 leaves, 10 questions, all ten digits) 0.695 / 0.635 / 0.7175 (Gemini 0.765, Luna 0.67), benchmark macro recall 0.56 and FPR 0.008. Both merges passed the validation gate against tree 4 (fitted 11 better / 2 worse, p 0.011; language-model 24 / 14, p 0.072). Convergence is low because the trees are unfinished: 12 questions form 9 rules (0.9 answer agreement), one rule in three trees, one in two, none in all; mean rule Jaccard 0.095, decision agreement 0.16, same root in one pair of ten. Two more ideas recur in other wording below the 0.9 line. The language-model merge tells 5 from 3 with two wordings of one question that agree on only 82% of answers; check that branch before building on it. The graph arm's hand-written v0.1 policy reads the same 200 benchmark digits at 0.925 (Gemini) to 0.97 (Luna). Next for trees on MNIST: more cycles or several splits per cycle, now affordable at 16 calls in flight per judge.

## MNIST, second

A tree needs nine accepted splits to give each digit a leaf, and five cycles of one split give at most six leaves. Run the MNIST tree with `--splits-per-cycle 3` or from a seed tree. The graph arm already scores 0.96 to 1.00 on MNIST at the start, so there is little room to show learning there. ai_gen_image is the informative set.

## Open choices

1. Tree start: one leaf and labels alone, or a seed tree compiled from v0.1 (one Astra text call). The second is the like for like start.
2. Third vote while no local model is reachable: Haiku 5.5 at low, or wait for LM Studio.
3. Gemini judge for the reported runs: 3.5 Flash-Lite is proposed.
4. Whether to add a graph run with the Astra gate agent as an extra arm.

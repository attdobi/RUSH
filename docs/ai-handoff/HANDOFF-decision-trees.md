# Handoff: decision-tree policies (the tree arm)

Written 2026-12-19 by a Claude cloud thread ("Add decision tree growth") for the next agent or reviewer. Read the [README](../../README.md), [AGENTS.md](../../AGENTS.md) and [HANDOFF.md](HANDOFF.md) first. This note covers only the tree work.

- Branch: `claude/project-thread-3uzc1s`, created from `main` at `760841f`.
- Request (Attila, 2026-12-18): grow decision trees instead of a knowledge graph so decisions stay deterministic, on the two golden sets (ai_gen_image and MNIST), and compare a tree system with the knowledge-graph system on validation quality, cost and time (iterations). Validation must stay separate. No paid runs yet.
- **No live model call was made by this work.** Everything below was checked with offline fakes only. The first paid call is Attila's decision.
- The research plan for the comparison is a separate Google Doc ("RUSH trees versus knowledge graphs from binary labels | KDD 2027 research plan"); its session note is `docs/ai-handoff/SESSION-2026-12-18-trees-vs-graphs-plan.md` on branch `claude/project-thread-sm1qim`.

## Update, 19 December 2026 (thread "Set up tree versus graph experiment")

- Branch: `claude/project-thread-8i5h30`. It is `main` at `695b00b` (site redesign, Prompt lab, December model catalog) merged with `claude/project-thread-3uzc1s`, the branch of this note. The merge had no conflict. `python -m pytest -q tests` gives 898 passed, 3 skipped.
- Request (Attila, 19 December): test with real data, cheaply. A lite Gemini and Luna as judges at low reasoning, GPT 6.3 Astra at medium as drafter and gate agent, local judges on two RTX 3090 cards in LM Studio, and a walk through the setup. Anthropic is paused. He named Gemini 3.1 Flash-Lite as the bare minimum for test runs.
- **First live calls, 19 December:** the smoke test in the runbook (two images each for Luna low and Gemini 3.1 Flash-Lite, one seed tree compile with Astra medium) passed with no request error, $0.10 at list rates. Attila approved that and a small test run of both arms (40 fit, 40 gate, 80 validation, at most $6 in all). Nothing larger is approved.
- New: [the runbook](../runbook-tree-vs-graph.md) with the order of steps, commands, the model table and the cost estimate. Start there for a run.
- New: the two frozen split plans are committed in `data/split-plans/` (seed 42, 100 fit, 100 gate, 200 validation; fingerprints `b57732cd59de` for Generative_AI and `73bca514285b` for MNIST_Digits). The GenAI plan was drawn from the portable manifest, so set `RUSH_PORTABLE=1` on a machine that also holds the full source images.
- Changed: `ask_many` in `pipeline/tree/answers.py` now gives every local model its own single worker and lets hosted routers share the `--concurrency` workers, the same rule as the labeling runner. Before, one pool served all routers, so a local model could hold every worker. Test: `test_ask_many_gives_each_local_model_its_own_single_worker`.
- Fixed: the local (LM Studio) client used the OpenAI key as its bearer token whenever that key was set, so the key would have travelled to the address in `RUSH_LOCAL_BASE_URL` over plain http. `pipeline/providers/registry.py` and `openai_client.py` now send a placeholder, or `RUSH_LOCAL_API_KEY` if set. Test: `test_local_endpoint_never_receives_the_hosted_openai_key`. Pull this commit before a local model joins any run.
- Checked offline with the chosen ids (`openai/gpt-6-luna-low`, `google/gemini-3.1-flash-lite` or `3.5`, `local/qwen3.8-27b`, drafter `openai/gpt-6.3-astra-medium`): `--estimate`, a simulated tree run, a graph dry run on the same plan and the comparison report. The rehearsal output was deleted.

- Added later on 19 December: `local/inkling-2-mini` as a selectable local judge (Attila: "add these as additional options for the user to select"). The local speed test is in [the runbook](../runbook-tree-vs-graph.md), section 1. Fixes from it: local calls get a 600 second limit and no retry after a timeout (`pipeline/providers/registry.py`, `openai_client.py`), and two local models run side by side at `--concurrency 1` (`pipeline/runner.py`). `python -m pytest -q tests` gives 902 passed, 3 skipped.
- Not fixed, found in that test: run folders do not store reasoning tokens or the server's error text; no temperature is sent to local models although the manifest records 0.1, and Qwen3.8 labeled one image both ways in two runs; Inkling's reasoning cannot be switched off.

## Update, 20 December 2026 (same thread and branch)

Names: Attila asked (06:07 UTC) for standard terminology everywhere, and (06:12 UTC) "For the held out test don't use the word validation, call it benchmark. I think benchmark and development is a good high level split". Development = training (fit) + validation (the gate set, part of development); benchmark (test) = the plan's locked images, never seen until the end of the job, all iterations (Attila 06:16 UTC: "Add (test) to benchmark for clarity"; README "Names for the image sets"). Entries below written before that use "validation" or "held-out test" for the benchmark; flags and data keys (`--validation-final`, `validation_ids`) keep the old names.

- The small test run (40 fit, 40 gate, 80 validation, Luna low and Gemini 3.1 Flash-Lite, Astra medium drafter, at most $6) started on 20 December. Results go into the runbook when it returns.
- Request (Attila, 20 December): once the tree is grown, test the decision quality of the OpenAI Decisions API on it, and compare cost and quality with the knowledge graph and with feeding the full policy into the prompt. Record each branch's result and confidence per image and in aggregate, so every item's decision path can be traced in every run. The idea: once the tree has converged, a cheap model answers the yes/no questions and only inconclusive items escalate to a more expensive model with the full policy prompt.
- New: `pipeline/tree/trace.py` and `traces/<role>-<version>.jsonl` in every tree run (see section 7 of [the runbook](../runbook-tree-vs-graph.md)); `experiment.json` gains `traces` and a `confidence` digest in each validation block.
- New: `--k-max 0` scores a finished tree with another router and no growth (`--init-tree <run>/tree.final.json`).
- New: `scripts/tree_cascade_report.py`, the cost and quality curve of tree first, full prompt when unsure, from answers already paid for. Threshold picked on gate, read on validation.
- Changed: the Decisions router records `cache_write_tokens` (reported since general availability) and prices them at 1.25 times input (assumed). The simulated dry run routers now also report a synthetic P(yes), so a dry run exercises the traces and the cascade.
- `python -m pytest -q tests` gives 914 passed, 3 skipped. New tests: `tests/test_tree_trace.py`, plus trace and `--k-max 0` cases in `tests/test_tree_crank.py` and cache write pricing in `tests/test_tree_answers.py`.
- Graph arm of the small run finished: $0.74, no request error, policy stayed at v0.1; numbers in the runbook, section 5. Fixed from it: batched OpenAI calls scale the output cap with the batch (`pipeline/providers/openai_client.py`), and a billed call whose reply cannot be parsed keeps its usage (`abstain_response(usage=...)` in all three clients) and is booked in the cost ledger by `pipeline/runner.py`, including the batch reply that a single re-ask replaced. Tests in `tests/test_partial_error_status.py` and `tests/test_providers_smoke.py`. 917 passed, 3 skipped.
- Fixed before any Decisions spend: with openai 1.x (no typed `decisions` resource) the router's generic POST cast the reply to a bare `dict`, which raised inside the SDK after the billed request returned, so every live call would have been logged as unknown at $0 and the cap would never trip. Now `cast_to=object`, with a loopback test through the real SDK, and the crank stops (`stopped_router_errors`) after 8 live calls from one router that all failed with no usage. 919 passed, 3 skipped.
- Open from the same run: Astra medium reported 0 reasoning tokens on both drafter calls although the request carried `reasoning_effort` medium; GPT-6 Chat Completions calls write the whole prompt to the cache (1.25 times input) and read nothing back across batches.
- Local reasoning (Attila, 20 December, after loading one model per card): thinking off by default with a toggle. The Run page toggle already defaulted to off. New: `--local-reasoning` in `scripts/run_bulk_labeling.py` also takes an explicit effort per model (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`), mapped in one place, `registry.local_reasoning_params`, so the speed test can try Inkling 2 Mini at none, minimal and low. Then (Attila, 04:10 UTC) a level picker replaced the Run page's on/off switch: Qwen and other local models offer Off (default), Low, Medium, High; Inkling offers None, Minimal, Low (default), Medium, High. Registry `local_reasoning_choices` / `local_reasoning_default`, mirrored in `web/run-trigger.js`, checked by `tests/test_local_reasoning_levels.py`; `_safety.py` accepts a level or the old boolean. Smoke test passes at 390 and 1440 px. RUSH speed test (one model per card, runbook section 1): Inkling's `none` reasons about twice as much as minimal or low and is slowest, minimal and low are equal within noise, so the default stays low and the picker labels None "reasons more"; Qwen off reasons 0 tokens, 14 s per image against 25 s on low. Neither local model separates Generative_AI yet (nearly all called real); both 10 of 10 on MNIST.
- Fixed in `scripts/tree_cascade_report.py`: the "second source alone" row skipped the cost of items the panel tied on, so it looked cheaper than the panel is; it now counts every item's cost and also reports `accuracy_all_items`. 931 passed, 3 skipped.
- Decisions readout on the 4-question seed tree (`texp-20261220T040957-619515`): $0.034 for 280 calls, 0 errors, no answer changed on two repeats, $0.17 per 1,000 decisions, but 0.51 accuracy (Luna on Decisions answered yes 5 times in 1,120). Cascade with Gemini reading the full policy as the second source, threshold picked on gate: 64% escalated, 0.850 accuracy at $1.00 per 1,000, against Gemini alone 0.863 at $1.30 (via chat routers, the same tree scored Gemini 0.76 and Luna 0.53).
- Tree arm rerun from the v0.1 seed tree could not grow: the seed tree is a chain of four questions, its one impure leaf sits at depth 4, and the default `--max-depth 4` skips leaves at that depth (`pipeline/tree/growth.py`), so the drafter was never called. A regrow from that seed needs `--max-depth 6` or so.
- Regrow from the seed tree with `--max-depth 6` and the drafter seeing images (`texp-20261220T041240-865e4a`, $0.60): still no split. Best candidate, "bright white reflections with clearly defined edges in both eyes", gain 0.124 on 34 readings, failed the chance test (p 0.030 against 0.017 with three candidates). In cycle 2, with twice the data, the drafter wrote three new questions and that near miss was gone.
- New: `--carry-over N` (default 1, `TreeConfig.carry_over`): the best rejected questions at a leaf (positive gain, both branches used) are asked again, on the fit items seen by then, the next time that leaf is tried. They join that attempt's chance-test family, so the Bonferroni divisor grows by N, and the gate on gate items still decides. Each split record gains `carried_questions`, `carry_next` and `carried` per candidate. `--estimate` counts the extra questions from cycle 2 on. Tests in `tests/test_tree_crank.py`. 934 passed, 3 skipped.
- Validation hygiene (Attila, 04:32 UTC: keep validation separate from development, no leakage across iterations): the small plan's 80 validation images all sit inside `val200` and were read several times on 20 December. New frozen final test set `data/split-plans/Generative_AI.seed42.fit100.gate100.test200.json` (fingerprint `2aafa0b62101`): same fit and gate, 200 other holdout images, built with the new `--exclude-validation-of` option of `scripts/build_split_plan.py`. Score it once at the end; pick everything on gate. 936 passed, 3 skipped.
- New: `trace.probability_cut_curve`, `pick_cut`, `probability_auc` and a `probability_cut` block in `scripts/tree_cascade_report.py`: the tree alone read through soft P(positive) with a cut picked on gate. Found by an independent check of the Decisions readout (gate-picked cut 0.03: 65 of 80 on validation, against 41 at 0.5). 938 passed, 3 skipped.
- Step 4 (Attila, 04:30 UTC: route the KG to a sub-graph to save input tokens): `pipeline/policy_graph/subgraph.py`, routing file `data/policy-routing/Generative_AI.v0.1.json` (written by hand from the node texts), driver `scripts/run_kg_subgraph.py` (arms full, subgraph, compressed, subgraph_compressed; one image per call; dry run by default). Always-on core is 40% of the v0.1 policy's characters; a typical image keeps 60 to 70%. Tests in `tests/test_kg_subgraph.py`. Not run live yet. A drafter-written node has no routing question and is always kept until one is written.
- The gate is now two-dimensional (Attila, 04:40 UTC: "From now on we are doing 2D gradient descent optimizing for recall and FPR which act as the gates with some small tolerance for iterations", about 5% relative as a start, "We'll have to test it"; maximize recall, minimize FPR, while keeping time and cost down; F1 can hide FPR slipping, which is catastrophic in trust and safety). Both loops, `scripts/run_experiment.py` and `scripts/run_tree_experiment.py`, take `--gate-objective recall_fpr|macro_f1` (default `recall_fpr`), `--gate-rel-tol` (0.05) and `--gate-abs-tol` (0). Rule in `exp.recall_fpr_rule`: on the common gate items recall may fall and FPR may rise by at most `max(rel_tol x before, abs_tol)`, one of them must strictly improve, and the same holds against the run's starting policy (anchor), so allowed regressions cannot add up. Rates: the positive class's for a binary task (gen_ai), macro averages for MNIST (`exp.gate_rates`). Records: `gate.objective`, `gate.metric` (`test_system_recall_fpr` in the graph loop, `gate_system_recall_fpr` in the tree loop, the old F1 names under `macro_f1`), `gate.scorer` (`system`), `gate.rel_tol`, `gate.abs_tol`, `gate.recall_before/after`, `gate.fpr_before/after`, `gate.comparison.n_common` and `rates_basis`, `gate.rule` (`pass`, `reason`, `recall_slack`, `fpr_slack`, `recall_ok`, `fpr_ok`, `improved`, `anchor`), and per cycle or split `learned` (tree: `kind` question with the question, leaf and branch labels; graph: `kind` node with change, node id and title; both with `accepted`). The gate agent's prompt gets the rule in words (`exp.gate_rule_text`), and its rationale names the rule's reason instead of F1. F1 values are still recorded, so the existing 1D plots keep working. The 2D recall against FPR plot with the learned rules, and the About text, belong to the UI thread (PR 9). Caveat: with about 30 to 50 negatives on the compared gate items one false positive is 0.02 to 0.03 of FPR, so 5% relative allows none, and a start at FPR 0 has no relative slack at all. Hence `--gate-min-items` (default 1, `exp.rate_units`): the slack is at least one image's worth of each rate on the compared items, on each step and against the start (Attila chose one image of slack on a card, 05:54 UTC; 0 goes back to 5% only). `gate.rule` also records `min_items`, `recall_unit` and `fpr_unit`, and its `reason` lists every failed check. Runs started before this change used the F1 rule. Tests in `tests/test_experiment.py` and `tests/test_tree_crank.py`; checked with a dry run of the graph loop on the 100/100/200 plan. 954 passed, 3 skipped.
- Steps 1 and 2 on the 100/100/200 plan (20 December, 04:31 to 05:12 UTC, $2.12 together): the tree grew two questions under the old F1 gate and got worse where it matters (Gemini's false alarms 3% to 36% on validation); a free replay from the cached answers shows the new gate rejects both splits. Decisions on the seed tree with a gate-picked probability cut matches Gemini's accuracy at a tenth of the cost, but only by accepting 29% false alarms. Numbers in runbook section 5. Next: the KG sub-graph run (step 4) and the graph arm under the new gate (step 3).
- Step 4 live (`kgs-20261220T051836`, $0.98): routing kept 13 of 17 nodes and cut judge input 17%, accuracy unchanged within noise, but the router costs more than the judge saves on a graph this small (runbook section 8). The v0.1 graph in one Gemini call, 173 of 200 at 83% found / 9% flagged, beats every tree arm so far. Day total $5.11 at 05:25 UTC.
- Fixed after an independent check of the 100-image run (20 December, ~05:25 UTC): (1) the chance test shuffled labels across all images at a leaf, but the two routers send different mixes of images to a leaf (cycle 4: Luna 78 samples at 46% AI, Gemini 57 at 28%), so a question whose yes rate differs by router looked better than chance (3.2% false passes at 0.05/3 against about 1%). `growth.permutation_p_value` now shuffles within images seen by the same set of routers. (2) A carried question was retested on old plus new samples after being picked as the best near miss on the old ones (2 to 4 times the false pass rate); its chance test now runs only on samples added since it was carried (`evaluate_split(test_members=...)`, `extra.n_test`, `extra.test_gain`). (3) The drafter's first round now gets `questions_already_tried_at_this_leaf`, so it stops paying for paraphrases. (4) `chosen.carried` is recorded; the run notes hold repository- or `~`-relative paths (`_public_path`); the CLI docstring says the cap is checked per chunk of router calls. Not changed: a question the gate refused is never carried; `carry_next` is written even if the leaf is never tried again; `pipeline/web/handlers_tree.py` `_CONFIG_FIELDS` lacks `carry_over`, `refine_rounds` and the gate fields (UI thread). Both accepted splits of the 100-image run were sensitive to (1): the outline question's gain was 0.082 within Luna, 0.048 within Gemini, 0.059 pooled.
- Step 3 live (`exp-20261220T053027-ae3254`, $2.53, day total $7.64 at 05:43 UTC): the graph loop under the recall/FPR gate kept 1 of 5 edits, no change on validation beyond noise; v0.1 remains the best arm. Fixed from it: `exp.gate_comparison(basis=...)` with `--gate-basis all` (default for recall_fpr; undecided items count as not flagged, `exp.UNDECIDED`) in both loops, and the graph loop's gate keeps the judges of the baseline (`gate.system_exclude`) instead of the sticky per-batch compliance flag (`JUDGE_DEGENERATE_SHARE` 0.9 with 10 votes tripped on Luna in a 20-image batch). The optimization signal still uses the sticky flag. Gate records gain `basis`. Not yet: a coverage check, and single-judge false alarms are not counted by a majority vote. Free replay of that run's five edits under the new basis is the next check.
- Gate tolerance changed again (Attila, 05:56 UTC, after the one-image card: "a fixed FPR and recall amount is ideal. Like 0.03 regression in FPR is ok as long as a gain in recall is observed"; he also wanted more than one image of room, and said the tolerance should be measured against the validation set, which we read as the gate set: gating on the locked 200 would leak them, against his 04:32 rule). New `--gate-fpr-tol` and `--gate-recall-tol`, default 0.03 each (`exp.DEFAULT_GATE_FPR_TOL`, `DEFAULT_GATE_RECALL_TOL`); `--gate-rel-tol` now defaults to 0; `--gate-min-items 1` stays as a floor. The anchor uses the same amounts. Records gain `recall_tol` and `fpr_tol`. A free replay on the mini of both runs under fixed 0.03 gave the same decisions as the one-image rule (rates move in steps of 0.02 on 50/50 gate sets). Under the fixed gate with every gate item and both judges, the graph run's edits 1, 2, 4 and 5 pass and edit 3 (the one the run accepted) fails; both tree splits fail. Open: a separate, larger cap against the start (five accepted steps of 0.03 can otherwise drift 0.15 only if the anchor is dropped; today the anchor holds the whole run to 0.03), and a 200-image gate set so 0.03 is finer than one image.
- From the check of the replays: the rule compared rates rounded to 6 decimals against an unrounded one-image unit, so one image could be refused when a class size does not divide evenly (0 to 1/36); now compared with a 2e-6 margin. Known, not changed: `exp.system_decisions` is a majority over the judges that voted, so with a missing vote (an errored call) one judge decides that item; under `--gate-basis all` such a run is scored partly on one judge. No vote was missing in the six gate runs so far.
- Terminology (Attila, 06:04 UTC: "The gate should be the testing set aka benchmarking aka globally held out from training/validations"): answered that in standard terms the gate is the validation set (selection), the locked 200 are the test/benchmark set, and gating on the held-out set would leak it; the setup stays, the names are fixed in the runbook ("Names") and the UI thread was asked to label the site the same way.
- Images per call (Attila, 06:02 UTC: make it a tunable hyperparameter, "maybe 50 at a time"): `--batch-size` already existed but only the OpenAI judges used it; `GeminiClient.batch_label` now sends one request per batch (shared prompt first for the prefix cache, one item per image, usage split evenly; tests in `tests/test_providers_smoke.py`). Local models stay at one. In the graph loop the gate's panel metrics (`metrics.test`, `test_candidate`) now also use the baseline's judges. Measured comparison of 1, 10, 25 and 50 per call on development images is next (under $1).
- Images per call, measured (RUSH machine, 06:00 to 06:33 UTC, $1.40 for both passes; 200 development images, 100 AI and 100 real, v0.1; right of 200 with AI found and real flagged). Sorted batches (id order, mostly one class per call) flattered almost every batched cell; mixed batches are the real numbers. Gemini 3.1 Flash-Lite: 1 per call 168 (78, 10); mixed 10 per call 154 (72, 18), 25 140 (53, 13), 50 125 (29, 4); paired against 1 per call at 10: 12 images right only batched, 26 only single (two-sided p 0.034). Luna low: 1 per call 118 (20, 2); mixed 10 153 (53, 0), 25 155 (57, 2), 50 144 (44, 0). Cost per 1,000 (mixed): Gemini $1.31 / 0.55 / 0.46 / 0.57, Luna $1.14 / 0.29 / 0.22 / 0.19. So Gemini reads one image per call and Luna ten: new `--batch-size-for model=N[,model=N]` in `scripts/run_bulk_labeling.py` and `scripts/run_experiment.py` (runner `batch_size_overrides`, recorded in the run manifest and the graph config `batch_size_for`). Use `--batch-size 10 --batch-size-for google/gemini-3.1-flash-lite=1`. Noise floor: Gemini at 1 per call read the 100 gate images twice with identical labels; Luna at 10 per call with different batch-mates kept 90 of 100.
- Paired flip check at the gate (Attila, 06:06 UTC: "Seems like the gate will be highly unstable per batch"; 06:11 UTC: "Do one and three"). The gate images are the same every cycle, but on 100 of them recall and FPR move in steps of 2 to 3 points, so a gain can be two or three images flipping by chance. `exp.gate_comparison` now records `flips` (good = wrong to right, bad = right to wrong, ids each way, counts by true class, one-sided sign test `sign_p`; binary: right means flagged exactly when positive, undecided counts as not flagged; multiclass: exact match). `exp.recall_fpr_rule(flip_alpha=0.10)` also requires `sign_p <= flip_alpha`: 4 good / 0 bad passes (p 0.0625), 3 / 0 fails (0.125), 5 / 1 fails (0.109); 1.0 turns it off; a comparison without `flips` (older record) is not checked (`flip_checked` false). Flag `--gate-flip-alpha` in both loops, recorded in config (`gate_flip_alpha`), in `gate.flip_alpha`, `gate.flips` and `gate.rule` (`flips_good`, `flips_bad`, `flip_p`, `flip_ok`, `flip_checked`); the gate agent's rule text names it. The gate agent's system prompts said the edit "was evaluated on the held-out test partition"; they now say the validation (gate) partition. Done next: (3) re-ask the flipped gate images, `--gate-reask 2` (default) in both loops: `exp.majority_over_readings` (each judge's majority over the first reading and the repeats on the named images, the first reading breaks a tie; `n_readings` on each vote) and `exp.flipped_ids`. Graph loop: `reask_flipped_gate()` in `scripts/run_experiment.py` runs child runs on the flipped ids under the current and candidate versions per extra reading, recomputes the comparison, and records `cycle.gate_reask` (repeats, ids, first_reading and after_reask flips, runs, cost_usd; cycle cost includes it; the anchor check uses the smoothed candidate votes; re-ask runs are not ingested into the cross-run store). Tree arm: fresh `answers.gate-reask.k{k}.s{j}.r{n}.jsonl` stores, both trees decided from the same store, `split.gate_reask`. The tree `--estimate` does not count re-asks yet. Then (2): a 200-image validation (gate) set from the development pool, keeping the benchmark untouched.
- Batch order confound (found on the RUSH machine during the images-per-call grid, 06:15 UTC): `select_samples` sorts ids, and manifest ids run by source and class, so multi-image calls were cut from sorted ids and were mostly one class from one source (on the graph run's benchmark reading under v0.1, 15 of Luna's 20 batches of ten were all AI or all real; Luna flagged 42 of 80 in all-AI batches and 0 of 70 in all-real ones). So "Luna ten per call 150 against one per call 131" was measured on class-sorted batches. Fix: `pipeline/runner.py` `_build_work_batches(batch_order="mixed")` (default) orders images by a fixed sha256 of the id before cutting batches; `--batch-order id` in `scripts/run_bulk_labeling.py` keeps the old order; one image per call is unchanged; the run manifest records `batch_order`. The first grid pass ran in id order; a second pass of the batched cells in mixed order is planned (about $0.5).
- Bigger validation (gate) set (Attila, 06:11 UTC: "Let's increase the gate set (call this validation ... Apart of the development set)"): `split_plan.extend_gate` and `scripts/build_split_plan.py --extend-gate-of PLAN --gate-n 200` keep a frozen plan's training, gate and benchmark ids and add stratified gate items from unused development images (tag `{seed}:gate-extend`, recorded as `extends_gate_of`). Committed: `Generative_AI.seed42.fit100.gate200.val200.json` (f7eebc34890a) and `...gate200.test200.json` (34fc2b813b86); same 200 gate in both; `tests/test_split_plan.py` checks them. Attila approved the graph arm on it (card, 06:28 UTC) and raised 2026-12-20's budget to $25 ("Let's get some benchmarks"). Queued on the RUSH machine, in order: graph arm on `gate200.val200` with `--batch-size 10 --batch-size-for google/gemini-3.1-flash-lite=1` (about $3.3), tree arm on the same plan (`--max-cost-usd 6`, `--drafter-context text_and_images`, `--init-tree` the seed tree, `--max-depth 6`, `--carry-over 1`), GPT-6.2 Sol reading v0.1 on val200 after a 2-image cost check, Gemini 3.8 Flash low if 200 images cost $2 or less (Gemini 4 Neon skipped: over $5 for input alone), then the MNIST graph arm. The RUSH machine's session stopped on its plan usage limit at 06:34 UTC (resets 2026-12-23 04:00 UTC) before any of these ran, as far as this thread knows; check `data/experiments/` and `data/tree-experiments/` there for a tree run started just before. Day total then: $9.04. Summary of learnings and next steps: the Claude Doc "RUSH tree versus graph: learnings and next steps".
- Left for this request: the paid Decisions readout on the grown tree (needs Attila's go-ahead, estimate under $0.10), then the cascade report against the graph arm. Ideas not built yet: a middle tier that re-asks only the unsure question with a stronger router, per-question thresholds, escalation counts per leaf as the growth and convergence signal, and 512 versus 1024 px images for Decisions.

Left, in order:

1. Attila's go-ahead, then the smoke test in the runbook (two images per judge and one Astra text call).
2. LM Studio on the workstation: load Qwen3.8 27B and Gemma 4 26B A4B QAT, one per card, and confirm the RUSH machine reaches it through `RUSH_LOCAL_BASE_URL`.
3. Local judges run with reasoning off in both experiment drivers (registry default, no switch there yet). The labeling runner and the Run page have the per-model switch; see runbook section 1.
4. The small test run, then the ai_gen_image pilot, then MNIST with `--splits-per-cycle 3` or a seed tree.
5. `scripts/run_experiment.py` has no `--estimate` and no spend cap. Its cost in the runbook is call count times the per-label estimate.
6. The tree drafter passes `reasoning_effort="high"`, and the OpenAI chat path replaces it with the effort in the registry id, so Astra runs at medium. Confirm in the first live `calls.jsonl`.

## What a tree policy is here

The policy is a binary decision tree. Every internal node asks one yes/no question about what is visible in the image. Every leaf carries a label (ten leaves or more for MNIST, two or more for ai_gen_image). A router model answers the questions; **code** turns the answers into the label (`DecisionTree.decide`). Given the same answers the decision is always the same, and the path that produced it is recorded. What can still vary between two runs is a router's answer to one question, which the flip-rate readout measures.

Node ids are path-shaped (`r`, `r.y`, `r.n.y`). Splitting a leaf keeps its id and adds two children, so a split can only change decisions that stopped at that leaf, and every accepted version is a prefix of the next. One consequence: once validation has been answered for the final tree, every earlier version is scored from the same answers at no extra cost (`benchmark.trajectory`).

Growth is CART with language questions, close to ACT (Agentic Classification Tree, arXiv 2509.26433), run under the knowledge-graph loop's rules:

1. `k = 0`: score the starting tree on the gate items.
2. Each cycle: add a seeded batch of fit items and route them. Pick the leaf with the most fit errors. One drafter call proposes up to three candidate questions for that leaf. The routers answer each candidate on the fit items at the leaf. The candidate with the largest impurity decrease (Gini by default) wins if it clears the guards: minimum images per child, minimum gain, children must get different labels, and a seeded permutation test with a Bonferroni correction over the candidates.
3. The winning split becomes a candidate tree and faces the same gate as a graph edit: system (majority vote) macro F1 on the gate items must improve by more than epsilon. The code is the graph loop's own (`exp.gate_comparison`, `exp.metric_passes`). At most one split is accepted per cycle by default.
4. After the last cycle the tree is frozen. Only then are validation items asked about.

Two execution modes for the finished tree:

- **Router mode** (default): one question per call along the item's path (`--ask-scope path`), or every question in one call (`--ask-scope tree`). Routers are the same registry models the graph arm uses as judges, with the same request builder, token caps and image prep; only the prompt differs. `decisions/gpt-6-luna` routes through the OpenAI Decisions API instead.
- **Document mode** (`--document-final`): the tree is rendered to Markdown (`<run>/policy/<area>.tree.md`) and handed to the ordinary judge panel through `scripts/run_bulk_labeling.py --policy-dir`, exactly as the graph driver hands over a candidate bundle. The judges walk the tree themselves, one call per item and model.

## Files

| Path | What it holds |
| --- | --- |
| `pipeline/tree/model.py` | The tree: deciding, splitting, fingerprint, JSON, Markdown render. No model calls. |
| `pipeline/tree/answers.py` | Routers (`RegistryRouter`, `DecisionsRouter`, `FakeRouter`), the router prompt, and `AnswerStore`, the append-only answer log that is also the cache. Cache key: image sha256, question hash, model id. |
| `pipeline/tree/trace.py` | Per-item decision traces (path, answers, P(yes), branch confidence, soft label, cost), their aggregate, and the escalation cascade curve. Reads logged answers only. |
| `scripts/tree_cascade_report.py` | Tree first, full prompt when unsure: cost and quality per threshold against a graph run, a document readout or any run folder with `label_votes.jsonl`. |
| `pipeline/tree/growth.py` | Impurity, split scoring, the guards, leaf selection. Pure functions. |
| `pipeline/tree/drafter.py` | The question drafter's prompt and parser. Rejects questions that ask for the label itself or name a training item. |
| `pipeline/tree/compiler.py` | Rewrite an existing policy bundle (for example v0.1) as a seed tree. |
| `pipeline/tree/crank.py` | The growth loop (`TreeCrank`), the validation lock, the budget cap, the ledger. |
| `pipeline/tree/simulate.py` | Offline routers with a planted synthetic signal, for dry runs and tests. Not a measurement. |
| `pipeline/tree/compare.py` | Tree run vs graph run: summaries, fairness checks, Markdown report. |
| `pipeline/experiment/split_plan.py` | Frozen fit / gate / validation id lists shared by both arms. |
| `pipeline/experiment/near_duplicates.py` | Difference-hash check between the locked items and the learning pool. |
| `scripts/build_split_plan.py` | Write a split plan. |
| `scripts/run_tree_experiment.py` | Run the tree arm (dry by default), or print an estimate. |
| `scripts/compile_policy_tree.py` | Build a seed tree from a bundle (one text call) or from hand-written JSON (no call). |
| `scripts/compare_policy_arms.py` | Print the comparison report. |
| `scripts/run_experiment.py` | **Changed**: new `--split-plan` option only. Without it the driver behaves as before. |
| `tests/test_tree_*.py`, `tests/test_split_plan.py` | 142 offline tests. |

Tree runs are written to `data/tree-experiments/<id>/`, apart from `data/experiments/`, so the web views that list graph experiments are untouched. Nothing in `web/`, `pipeline/providers/` or the pricing files was edited (two other branches are changing those).

## How to run it

All of this is offline unless `--live --allow-spend` is passed.

```sh
M=openai/gpt-6-luna-low,anthropic/claude-haiku-5-5-low,google/gemini-3.5-flash-lite

# 1. Freeze the items once per area and seed (100 fit, 100 gate, 200 validation by default).
python scripts/build_split_plan.py --area Generative_AI --seed 42
python scripts/build_split_plan.py --area MNIST_Digits  --seed 42
PLAN=data/split-plans/Generative_AI.seed42.fit100.gate100.val200.json

# 2. What would a run cost at most? (no call)
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --validation-final --flip-repeats 3 --flip-n 100 --document-final --estimate

# 3. Dry run: proves the plumbing. Routers answer by a label-blind hash, so no split passes.
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN --validation-final

# 4. Dry run with a planted synthetic signal: watch the loop accept splits. Numbers describe the simulator only.
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --validation-final --simulate-accuracy 0.9
```

The live pair, **not run yet**:

```sh
# Tree arm
python scripts/run_tree_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --k-max 5 --batch-n 20 --validation-final --flip-repeats 3 --flip-n 100 --document-final \
    --live --allow-spend --max-cost-usd 20

# Graph arm on the same items (metric gate only, so both arms use the same accept rule)
python scripts/run_experiment.py --area Generative_AI --models $M --split-plan $PLAN \
    --k-max 5 --batch-n 20 --gate-mode metric_only --validation-final --live --allow-spend

# Report
python scripts/compare_policy_arms.py --tree <texp-id> --graph <exp-id> --out report.md
```

With the same plan and seed both arms get the same gate items and the same fit batches in the same order (checked in a dry run of both drivers on 2026-12-19).

To start the tree from the v0.1 text instead of a single leaf:

```sh
python scripts/compile_policy_tree.py --area Generative_AI --policy-version v0.1 --live --allow-spend   # one text call, no images, no labels
python scripts/run_tree_experiment.py ... --init-tree data/seed-trees/Generative_AI.v0.1.tree.json
```

A seed tree can also be written by hand as nested `{question, yes, no}` / `{label}` JSON and loaded with `--from-json`, which calls nothing.

## Safety rails

- No spend without both `--live` and `--allow-spend`. A live tree run also requires `--max-cost-usd`; the cap is checked before every chunk of router calls (8 x concurrency) and before every drafter call, and the run stops with status `stopped_budget` and keeps its artifacts.
- A live run checks that every planned image is on disk before the first call.
- Validation: growth reads and writes `answers.jsonl` only. Validation answers go to `answers.validation.jsonl`, and `TreeCrank` raises `ValidationLocked` if any step before the end tries to route a validation item. The drafter is shown fit items only. Tests assert both.
- A split plan is validated on load: roles are disjoint by id and by sha256, fit and gate sit in `dev_golden`, validation sits in a locked split, and the fingerprint matches. Both drivers record the fingerprint, and the comparison report says whether the two runs share it.
- `scripts/build_split_plan.py` refuses to overwrite a plan whose fingerprint would change unless `--force` is passed.
- Dry runs and simulated runs are stamped in the state, and the comparison report opens with "NOT A MEASUREMENT" when either arm is one.

## What was checked

- `python -m pytest -q tests`: 817 passed, 3 skipped (675 passed, 3 skipped before this work). Environment: a fresh `.venv` with `requirements.txt`.
- Dry runs of `run_tree_experiment.py` on both golden sets with the real manifests, plain and simulated, including `--validation-final`, `--flip-repeats` and `--document-final`.
- A dry run of `run_experiment.py --split-plan` (graph arm) on ai_gen_image, then `compare_policy_arms.py` over the two dry runs. The dry-run output was deleted afterwards.
- Router request shapes for OpenAI, Anthropic and Gemini were exercised against fake SDK clients.

Not checked, because it needs a paid call:

- Any live router, drafter or compiler call.
- **The Decisions adapter.** `DecisionsRouter` follows the public guide as read on 2026-12-17 (`POST /v1/decisions`, model `gpt-6-luna`, `predicate` questions, `answers[].probability`, input-only billing at $0.10 per million tokens). Smoke test before trusting it: run the tree runner live on a two-image split plan with `--models decisions/gpt-6-luna --init-tree <a hand-written two-question tree> --k-max 1 --max-cost-usd 0.05`, then read `calls.jsonl` for `error` fields and token counts.
- Real token counts. `--estimate` prices a router call from assumptions (about 1,900 input tokens for ai_gen_image, 700 for MNIST) and gives an upper bound that prices every router call as a full graph judge call.

## Estimates for the proposed pilot (assumptions, not measurements)

Per golden set, tree arm only, stump start, 100 fit / 100 gate / 200 validation, five cycles, the three cheap models, `gpt-5.5` drafter. Call counts are worst cases (every item walks the deepest path and every split is attempted).

| Run | Worst-case router calls | Assumed cost | Upper bound |
| --- | --- | --- | --- |
| Growth plus validation | 7,200 | about $7 (ai_gen_image), $5 (MNIST) | $13 |
| Plus three flip repeats on 100 items | 10,800 | about $9, $7 | $19 |
| Plus the document readout (600 judge calls) | 10,800 | about $10, $8 | $20 |

The graph arm is not estimated here; the Run page of the web UI and `pipeline/providers/pricing.py` already do that.

## Things the experiment owner should know before spending

1. **MNIST needs at least nine accepted splits** to give each digit its own leaf. Five cycles with one split each can produce at most six leaves, so a tree grown from a single leaf cannot score well on MNIST in the proposed pilot no matter how good the questions are. Options already supported: start from a compiled or hand-written seed tree (`--init-tree`), allow more splits per cycle (`--splits-per-cycle 2` or `3`, one drafter call per attempt), or run more cycles. The graph driver allows up to three node changes per cycle (`--max-changes 3`), so `--splits-per-cycle 3` is the closer match.
2. **The graph arm starts near the ceiling on MNIST.** The six live July runs stored in `data/experiments/` scored 0.96 to 1.00 system macro F1 on their gate items at `k = 0` under v0.1 (older models, 25 to 100 items). There is little room for either arm to show learning there, and a tree that may not ask "which digit is this" has to rebuild digit reading from stroke questions. ai_gen_image is the more informative set for this comparison.
3. **Label questions are rejected by default.** A question such as "Is this image AI-generated?" or "Is this a 7?" would turn the tree into a zero-shot classifier with no policy content. `--allow-label-questions` lifts that for an ablation.
4. **The metric counts a one-leaf tree generously.** The repo's macro F1 skips a class with no predictions, so a tree that always answers `gen_ai` scores 0.667 on a balanced binary gate. Both arms use the same code, so the comparison is unaffected, but read accuracy next to macro F1.
5. **Near duplicates.** `build_split_plan.py` compares every locked item with the whole `dev_golden` pool by difference hash. On the current data: ai_gen_image has none even at 4 differing bits; MNIST has 7 validation digits with an identical hash and 48 within 2 bits. Small digits of one class collide without being the same sample, so the default is to report, not drop (`--near-duplicates drop` removes them).

## What is left

- Attila's go-ahead, then the Decisions smoke test and one small live run per golden set.
- Jev is not wired: it is text-only and cannot answer questions about an image.
- The graph arm has no built-in flip-rate readout. Recipe: label the plan's validation ids two or more times under the final version with `scripts/run_bulk_labeling.py --policy-version <final> --sample-ids ... --allow-holdout` (no `--label-cache`), then pass the run ids to `compare_policy_arms.py --graph-repeat-runs`.
- The direct two-line prompt arm from the research plan is not implemented.
- The crank only adds splits. `DecisionTree.collapse` exists, but no pruning or rewording of an accepted question is done (rewording would break the prefix property and the answer cache).
- A crashed live run is not resumed in place. Its answers are cached in `answers.jsonl`, and `TreeCrank` reuses them if constructed on the same folder, but the command-line runner refuses an existing run folder.
- Tree runs are not shown in the web UI and are not synced to the experiment store.
- Multi-seed aggregation (means and intervals over seeds) is not written; `compare_policy_arms.py --json` gives one pair per call.
- The earlier tree study specification mentioned in the December handoff notes lives in a Mac-mini-only worktree and could not be read from here, so this design was not reconciled with it.

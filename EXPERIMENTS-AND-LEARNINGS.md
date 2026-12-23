# Experiments and learnings (round one, 18 to 21 December 2026)

**22 December update.** The [ten-way MNIST tree](docs/standard-growth.md#mnist-tree-growth) is available for development studies. Its preview and offline checks add no model scores. [Current experiments](EXPERIMENTS.md) and the [standard protocol](docs/standard-growth.md) supersede the launch instructions below. Every live study starts from its own simple question. The project owner identifies the first graph, `v0.1`, as a round-one AI draft. Earlier descriptions of it as handwritten were mistaken. All historical values below keep their original controls. The development validation results from GenAI 21 and MNIST 15 are separate from the earlier benchmark table.


What we ran, what it cost, what we learned, and whether the site shows it. The detailed numbers are in [docs/FINDINGS-round-one.md](docs/FINDINGS-round-one.md), the tests as one argument with figures in [the tree versus graph story](docs/tree-vs-graph-story.md), and status and next steps in [HANDOFF.md](HANDOFF.md).

Scores are images right out of the same 200 benchmark images per area (for GenAI, 100 AI images and 100 real photos) unless marked. Reading noise is about ±10 at 170 of 200, so smaller gaps need a paired test. The project's rule since 21 December: a result counts once the site shows its run with the audit trail. The last column of the table says which runs it shows.

## GenAI judge prompt audit · 21 December 2026

[Findings and protocol](docs/genai-judge-prompts.md) · **Prompt Lab → Judge** · [Aggregate audit](web/luna-audit.json)

With the same 200 development validation images and starting KG, majority recall / FPR moved from 70% / 1% with detailed instructions to 94% / 1% with the short prompt. The integrated worker repeat gave 91% / 3%. A question without a KG gave 95% / 4%. No new graph edits were scored. Only the prompt and response contract changed in the main comparison. The benchmark stayed closed. All 720 requests returned usable decisions, at an estimated $1.1870. Run IDs use UTC. The audit key selects the exact instructions in the [prompt source](scripts/luna_prompts.py).

| Run ID | Key | Recall | FPR | Correct / 200 | USD |
|---|---|---:|---:|---:|---:|
| `20261222T005422-9c20cd06` | `direct` | 72% | 0% | 172 | 0.021968 |
| `20261222T005422-85c32b55` | `plain` | 77% | 4% | 173 | 0.022060 |
| `20261222T005422-06324ea1` | `compact_kg` | 78% | 3% | 175 | 0.024029 |
| `20261222T005422-b8350d2c` | `standard` | 39% | 1% | 138 | 0.037777 |
| `20261222T005422-957d5848` | `priors` | 47% | 3% | 144 | 0.039197 |
| `20261222T005422-588b5f99` | `balanced` | 56% | 0% | 156 | 0.038769 |
| `20261222T005741-f3bf617d` | `warm` | 39% | 1% | 138 | 0.038316 |
| `20261222T005741-79b6fa30` | `cold` | 42% | 1% | 141 | 0.050610 |
| `20261222T005741-ad3979ef` | `short_again` | 75% | 2% | 173 | 0.022006 |
| `20261222T005741-1fb39035` | `kg_again` | 75% | 3% | 172 | 0.024362 |
| `20261222T005741-9b9bd0bc` | `evidence` | 72% | 0% | 172 | 0.034145 |
| `20261222T005741-e69a1188` | `reminder` | 54% | 1% | 153 | 0.039122 |
| `20261222T005741-571bd441` | `last` | 78% | 3% | 175 | 0.024140 |
| `20261222T005928-f43d27b5` | `gemini_plain` | 89% | 20% | 169 | 0.064733 |
| `20261222T005928-a640744f` | `gemini_compact_kg` | 77% | 18% | 159 | 0.072000 |
| `20261222T005928-83543789` | `gemini_standard` | 75% | 16% | 159 | 0.119394 |
| `20261222T005928-56531f33` | `gemini_evidence` | 76% | 18% | 158 | 0.113881 |
| `20261222T005928-cca8bf38` | `haiku_plain` | 99% | 3% | 196 | 0.023541 |
| `20261222T005928-4b948db8` | `haiku_compact_kg` | 96% | 3% | 193 | 0.026190 |
| `20261222T005928-676495c0` | `haiku_standard` | 80% | 3% | 177 | 0.059054 |
| `20261222T005928-29488ed0` | `haiku_evidence` | 97% | 5% | 192 | 0.043039 |
| `20261222T010047-47efdd52` | `apply` | 78% | 4% | 174 | 0.024440 |
| `20261222T010047-9520cfd1` | `gemini_apply` | 84% | 21% | 163 | 0.071979 |
| `20261222T010047-7b514eb1` | `haiku_apply` | 95% | 2% | 193 | 0.026933 |
| `20261222T010746-9707e2b6` | Worker repeat · three judges, panel score | 91% | 3% | 188 | 0.125318 |

## GenAI mixed and focused training on 21 December 2026

**[Mixed and focused GenAI training](docs/focused-batches.md)** · [Plot](docs/focused-batches.svg) · [Audit](web/focused-batches.json). Three of five focused batches produced a draft that passed training, compared with one of five mixed batches. All four drafts lost recall after rechecks and none reduced false alarms. Both runs kept v0.1. These are development results. The benchmark stayed closed.

Both runs used the same 80 training images, the same 200 development validation images, and the same starting policy. They differed in how they grouped training mistakes and prioritized examples. Run IDs use UTC, which puts both runs on 22 December. The estimated **$5.5422** includes all drafts, training passes and grouped validation rechecks. See Results → GenAI → Findings → Compare training batches.

| Run | Training batches | Writer USD | Judges USD | Total USD |
|---|---|---:|---:|---:|
| `exp-20261222T000613-8d0f53` | Mixed | 1.13662 | 0.96368 | 2.10029 |
| `exp-20261222T000716-a6f543` | Focused | 1.37312 | 2.06881 | 3.44193 |

| Pass ID | Run | Step | Purpose | Images | Estimated USD |
|---|---:|---:|---|---:|---:|
| `20261222T000613-009314b0` | 15 | 0 | Starting policy | 200 | 0.221570 |
| `20261222T000731-2d168abe` | 15 | 1 | Training | 16 | 0.017870 |
| `20261222T000801-0cc2cb2a` | 15 | 1 | Training with draft 1 | 16 | 0.022539 |
| `20261222T000827-7c4da45a` | 15 | 1 | Training with draft 2 | 16 | 0.022076 |
| `20261222T000843-3ba717e4` | 15 | 2 | Training | 16 | 0.017645 |
| `20261222T000915-af41b84d` | 15 | 2 | Training with draft 2 | 16 | 0.020556 |
| `20261222T000933-97fef0f9` | 15 | 3 | Training | 16 | 0.017246 |
| `20261222T001000-47a9d0dd` | 15 | 3 | Training with draft 1 | 16 | 0.022832 |
| `20261222T001025-0e971927` | 15 | 3 | Training with draft 2 | 16 | 0.020406 |
| `20261222T001043-5a52d8ea` | 15 | 4 | Training | 16 | 0.018568 |
| `20261222T001112-2ff0c8f9` | 15 | 4 | Training with draft 2 | 16 | 0.019528 |
| `20261222T001128-e27b4207` | 15 | 5 | Training | 16 | 0.017382 |
| `20261222T001153-691117a2` | 15 | 5 | Training with draft 1 | 16 | 0.021454 |
| `20261222T001209-169597d3` | 15 | 5 | Validation with candidate | 200 | 0.212419 |
| `20261222T001332-6623b9c1` | 15 | 5 | Recheck current · reading 2 | 80 | 0.070424 |
| `20261222T001444-27300484` | 15 | 5 | Recheck current · reading 3 | 80 | 0.073851 |
| `20261222T001408-be862ccb` | 15 | 5 | Recheck candidate · reading 2 | 80 | 0.077745 |
| `20261222T001523-4871474e` | 15 | 5 | Recheck candidate · reading 3 | 80 | 0.069566 |
| `20261222T000716-139b46d9` | 16 | 0 | Starting policy | 200 | 0.179571 |
| `20261222T000836-74046c13` | 16 | 1 | Training | 16 | 0.017778 |
| `20261222T000902-8ecd6f2b` | 16 | 1 | Training with draft 1 | 16 | 0.020272 |
| `20261222T000918-ec16f7b7` | 16 | 1 | Validation with candidate | 200 | 0.211337 |
| `20261222T001039-367e2ea3` | 16 | 1 | Recheck current · reading 2 | 90 | 0.078935 |
| `20261222T001208-11005b48` | 16 | 1 | Recheck current · reading 3 | 90 | 0.079032 |
| `20261222T001125-f31ce62d` | 16 | 1 | Recheck candidate · reading 2 | 90 | 0.078543 |
| `20261222T001256-15023f9a` | 16 | 1 | Recheck candidate · reading 3 | 90 | 0.083046 |
| `20261222T001346-4a00c241` | 16 | 2 | Training | 16 | 0.017350 |
| `20261222T001421-670f93ac` | 16 | 2 | Training with draft 2 | 16 | 0.021325 |
| `20261222T001442-a020b7dc` | 16 | 2 | Validation with candidate | 200 | 0.212135 |
| `20261222T001606-1c7fead2` | 16 | 2 | Recheck current · reading 2 | 80 | 0.076648 |
| `20261222T001719-1bc5a9a9` | 16 | 2 | Recheck current · reading 3 | 80 | 0.071067 |
| `20261222T001643-69791ea6` | 16 | 2 | Recheck candidate · reading 2 | 80 | 0.075875 |
| `20261222T001755-6616bddb` | 16 | 2 | Recheck candidate · reading 3 | 80 | 0.072484 |
| `20261222T001832-09a7daed` | 16 | 3 | Training | 16 | 0.017292 |
| `20261222T001857-5baefc59` | 16 | 3 | Training with draft 1 | 16 | 0.020294 |
| `20261222T001924-c3e9bb5d` | 16 | 3 | Training with draft 2 | 16 | 0.022065 |
| `20261222T001947-350134bd` | 16 | 4 | Training | 16 | 0.017587 |
| `20261222T002010-230bb14a` | 16 | 4 | Training with draft 1 | 16 | 0.020907 |
| `20261222T002037-14fd24e7` | 16 | 4 | Training with draft 2 | 16 | 0.025836 |
| `20261222T002058-24d9fea0` | 16 | 4 | Validation with candidate | 200 | 0.214751 |
| `20261222T002217-0a33c906` | 16 | 4 | Recheck current · reading 2 | 110 | 0.107044 |
| `20261222T002356-6431b3f3` | 16 | 4 | Recheck current · reading 3 | 110 | 0.096052 |
| `20261222T002305-fec40048` | 16 | 4 | Recheck candidate · reading 2 | 110 | 0.097147 |
| `20261222T002444-6171b64a` | 16 | 4 | Recheck candidate · reading 3 | 110 | 0.096289 |
| `20261222T002533-9a0dc815` | 16 | 5 | Training | 16 | 0.017674 |
| `20261222T002607-dc875517` | 16 | 5 | Training with draft 2 | 16 | 0.020474 |

## GenAI graph growth on 21 December 2026

**[Five steps of GenAI prompt optimization](docs/kg-growth.md)** · [Plot](docs/kg-growth.svg) · [Audit](web/kg-growth.json). Only one of nine scored drafts improved training decisions. After rechecks, it caught 73 of 100 AI images, down from 75, with one false alarm in both cases. No edit passed. Combining five proposals grew the graph from 17 to 20 nodes. Across three paired readings, mean recall rose from 69.7% to 70.3%, but the false positive rate rose from 1% to 3%. False alarms increased every time. The benchmark remained closed.

Run 14 `exp-20261221T220340-71cdfd` used 80 training images in five batches of 16. All scores below use development data. The estimated total of **$4.3352** includes $1.3709 for writing, $0.9367 for judging in the original run and $2.0275 for the separate replay. The first replay comparison reused the original starting score without another charge. See Results → GenAI → Findings → Follow five graph steps.

| Run ID | Study | Step | Purpose | Images | Estimated USD |
|---|---|---:|---|---:|---:|
| `20261221T220340-320c898d` | Run 14 | 0 | Starting policy | 200 | 0.220431 |
| `20261221T220459-b9e86d64` | Run 14 | 1 | Training | 16 | 0.017989 |
| `20261221T220533-6a8e4110` | Run 14 | 1 | Training with draft 2 | 16 | 0.021678 |
| `20261221T220549-53774450` | Run 14 | 2 | Training | 16 | 0.017545 |
| `20261221T220613-d83eecfa` | Run 14 | 2 | Training with draft 1 | 16 | 0.021872 |
| `20261221T220639-b5032f5f` | Run 14 | 2 | Training with draft 2 | 16 | 0.021055 |
| `20261221T220657-8632860b` | Run 14 | 2 | Validation with candidate | 200 | 0.215565 |
| `20261221T220820-9bed51e9` | Run 14 | 2 | Recheck current · reading 2 | 60 | 0.057397 |
| `20261221T220931-fdad4a54` | Run 14 | 2 | Recheck current · reading 3 | 60 | 0.053920 |
| `20261221T220856-b28f3d60` | Run 14 | 2 | Recheck candidate · reading 2 | 60 | 0.057259 |
| `20261221T221003-6c96a38c` | Run 14 | 2 | Recheck candidate · reading 3 | 60 | 0.051362 |
| `20261221T221037-8a4776b6` | Run 14 | 3 | Training | 16 | 0.017268 |
| `20261221T221103-8ad0185b` | Run 14 | 3 | Training with draft 1 | 16 | 0.021565 |
| `20261221T221132-4cec0eaa` | Run 14 | 3 | Training with draft 2 | 16 | 0.023079 |
| `20261221T221152-819ccb98` | Run 14 | 4 | Training | 16 | 0.016340 |
| `20261221T221215-456d9e28` | Run 14 | 4 | Training with draft 1 | 16 | 0.022122 |
| `20261221T221244-d4deae0a` | Run 14 | 4 | Training with draft 2 | 16 | 0.020976 |
| `20261221T221302-d57463ed` | Run 14 | 5 | Training | 16 | 0.017523 |
| `20261221T221328-4829b342` | Run 14 | 5 | Training with draft 1 | 16 | 0.021400 |
| `20261221T221352-337f1c2d` | Run 14 | 5 | Training with draft 2 | 16 | 0.020403 |
| `20261221T221435-171f7c78` | Replay | 1 | Cumulative replay | 200 | 0.215024 |
| `20261221T221437-53a5e7f0` | Replay | 2 | Cumulative replay | 200 | 0.215125 |
| `20261221T221439-455aa5e1` | Replay | 3 | Cumulative replay | 200 | 0.217037 |
| `20261221T221441-b4361602` | Replay | 4 | Cumulative replay · excluded, 8 unmatched image IDs | 200 | 0.215019 |
| `20261221T221659-51756fa7` | Replay | 4 | Cumulative replay · full retry | 200 | 0.177558 |
| `20261221T221623-4c506e53` | Replay | 5 | Cumulative replay | 200 | 0.216803 |
| `20261221T221625-35e1b8ce` | Replay | 0 | Starting policy · reading 2 | 200 | 0.210474 |
| `20261221T221628-a014138a` | Replay | 5 | Final replay · reading 2 | 200 | 0.186449 |
| `20261221T221856-bab4ae66` | Replay | 0 | Starting policy · reading 3 | 200 | 0.192601 |
| `20261221T221853-d7bc263f` | Replay | 5 | Final replay · reading 3 | 200 | 0.181383 |

## GenAI one-rule drafting on 21 December 2026

[Study and plot](docs/rule-study.md) · [Aggregate results and costs](web/rule-study.json) · Results → GenAI → Findings → Explore six rule proposals.

All 18 drafts passed structural checks after three repairs. On the same 200 **development validation** images, the panel averaged 73% recall and 1.5% false positives with all selected images, 71.7% and 2.0% with four, and 72.5% and 2.2% for text alone. The unchanged policy averaged 74% and 1.33%. No reliable improvement from editing emerged. Eight images looked promising on one of two larger batches. That separate follow-up is excluded from the three-way averages. We promoted no rule and kept the benchmark closed.

The estimated **$10.2457** covers $3.7936 in writing costs and $6.4521 in judging. The first study cost $8.9934. The two additional drafts and their four readings cost $1.2523. All 31 passes had 600 votes each. The earlier training runs are listed separately.

| Run ID | Development validation pass | Estimated USD |
|---|---|---:|
| `20261221T213001-8536c4f3` | Unchanged policy · reading 1 | 0.21896 |
| `20261221T213122-d39e0e67` | Unchanged policy · reading 2 | 0.20930 |
| `20261221T213305-fe744645` | Unchanged policy · reading 3 | 0.18989 |
| `20261221T213112-28563c0e` | Run 12 step 1 · Text only | 0.21717 |
| `20261221T213117-4153fd6e` | Run 12 step 1 · Focused images | 0.21640 |
| `20261221T213806-a0926495` | Run 12 step 1 · Focused images · repeat | 0.21406 |
| `20261221T213124-199249c3` | Run 12 step 1 · All selected images | 0.21598 |
| `20261221T213131-a9136cab` | Run 12 step 2 · Text only | 0.21608 |
| `20261221T213303-493261f0` | Run 12 step 2 · Focused images | 0.21476 |
| `20261221T213810-d3afb568` | Run 12 step 2 · Focused images · repeat | 0.21197 |
| `20261221T213258-4600d74d` | Run 12 step 2 · All selected images | 0.21682 |
| `20261221T213320-37180253` | Run 12 step 3 · Text only | 0.21507 |
| `20261221T213307-4c1d85cd` | Run 12 step 3 · Focused images | 0.21937 |
| `20261221T213934-fa95d326` | Run 12 step 3 · Focused images · repeat | 0.18630 |
| `20261221T213444-853a99fa` | Run 12 step 3 · All selected images | 0.22081 |
| `20261221T213509-bb671bb5` | Run 12 step 4 · Text only | 0.21533 |
| `20261221T213458-33f718d1` | Run 12 step 4 · Focused images | 0.21380 |
| `20261221T213937-9a44d9ca` | Run 12 step 4 · Focused images · repeat | 0.18062 |
| `20261221T213501-b615410f` | Run 12 step 4 · All selected images | 0.21365 |
| `20261221T213628-cb321dcf` | Run 13 step 1 · Text only | 0.21672 |
| `20261221T213634-6e6b7373` | Run 13 step 1 · Focused images | 0.21495 |
| `20261221T213940-b3903506` | Run 13 step 1 · Focused images · repeat | 0.18437 |
| `20261221T213620-a7f80f54` | Run 13 step 1 · All selected images | 0.21843 |
| `20261221T213803-50a6774f` | Run 13 step 2 · Text only | 0.21721 |
| `20261221T213800-e1570d1e` | Run 13 step 2 · Focused images | 0.21638 |
| `20261221T213947-b23e9c72` | Run 13 step 2 · Focused images · repeat | 0.17702 |
| `20261221T213642-bba97fc9` | Run 13 step 2 · All selected images | 0.21392 |
| `20261221T214141-e8a647df` | Run 13 step 1 · Eight images | 0.21365 |
| `20261221T214145-a7461af9` | Run 13 step 1 · Eight images · repeat | 0.17453 |
| `20261221T214143-77fe4709` | Run 13 step 2 · Eight images | 0.21581 |
| `20261221T214147-8a9466bf` | Run 13 step 2 · Eight images · repeat | 0.18275 |

## GenAI focused training images and automatic validation on 21 December 2026

[Study and plot](docs/anchor-study.md) · [Audited results](web/anchor-study.json) · Results → GenAI → Findings. Eighteen fresh drafts used six training packets. Seven changed coverage fields and stopped before scoring. Three complete sets of three drafts remained. Focused images averaged 74.7% recall and 1.0% false positives. All selected images averaged 73.3% and 1.3%. Text alone averaged 73.0% and 2.3%. The lead over the larger sample came from one step. No promotions or benchmark use.

Estimated spend **$7.4455** includes $3.5304 for 18 drafts, $2.8166 for 11 validation passes and two unchanged controls, and $1.0985 for six separate writer format checks. All six passed structural checks. They received no quality scores.

| Run ID | Development validation pass | Estimated USD |
|---|---|---:|
| `20261221T210832-0719366a` | Starting policy · reading 1 | 0.21640 |
| `20261221T211641-e7585a67` | Starting policy · reading 2 | 0.21538 |
| `20261221T210941-5ca85d71` | Run 12 step 1 · Text only | 0.21533 |
| `20261221T210943-dfb15e12` | Run 12 step 1 · All selected images | 0.21710 |
| `20261221T210945-82fc3e26` | Run 12 step 2 · Text only | 0.21806 |
| `20261221T211113-3a2f5540` | Run 12 step 2 · Focused images | 0.21425 |
| `20261221T211111-f78088eb` | Run 12 step 2 · All selected images | 0.21426 |
| `20261221T211242-0a2a34c3` | Run 12 step 3 · Text only | 0.22018 |
| `20261221T211115-bddb57f4` | Run 12 step 3 · Focused images | 0.21793 |
| `20261221T211244-4bc9fd1b` | Run 12 step 3 · All selected images | 0.22023 |
| `20261221T211417-4a640f68` | Run 12 step 4 · Text only | 0.21515 |
| `20261221T211246-9ed86483` | Run 12 step 4 · Focused images | 0.21659 |
| `20261221T211415-aa692330` | Run 12 step 4 · All selected images | 0.21578 |

## GenAI drafter images and validation rechecks on 21 December 2026

[Findings and plots](docs/repeatability.md) · [Download aggregate records](web/repeatability.json) · Results → GenAI → Findings. Development validation only. The unchanged panel decision varied on 12 to 16 of 200 cases. Neither proposed change passed. Images added about $0.11 per new draft with a shared prefix. Average recall rose 2.3 points, but only 0.6 without a pair containing a model-specific comment in the policy. No policy was promoted.

These follow-ups cost an estimated **$5.1250** including $1.0813 for 12 new drafts and $4.0437 for judging including the excluded pass. Original runs 12 and 13 are billed below. The six draft pairs use the same training examples and historical feedback. Each completed pass covers 200 development images with three judges. The first six passes include two more readings of each original policy.

| Validation run | Purpose | Estimated USD |
| --- | --- | ---: |
| `20261221T202524-cd998b59` | Starting KG · reading 2 | 0.21523 |
| `20261221T202706-a9d9871a` | Starting KG · reading 3 | 0.18725 |
| `20261221T202526-68288db7` | Run 12 step 2 · reading 2 | 0.22119 |
| `20261221T202704-df35e89b` | Run 12 step 2 · reading 3 | 0.18859 |
| `20261221T202528-8c21ba85` | Run 12 step 3 · reading 2 | 0.21460 |
| `20261221T202702-1fc1e57a` | Run 12 step 3 · reading 3 | 0.17631 |
| `20261221T202842-7b0c5a0b` | Run 12 step 1 · text only | 0.21792 |
| `20261221T203306-d37d4d14` | Run 12 step 1 · text + images | 0.21051 |
| `20261221T203009-27523bba` | Run 12 step 2 · text only | 0.22403 |
| `20261221T202848-71aef255` | Run 12 step 2 · text + images | 0.21790 |
| `20261221T203242-1a8c76aa` | Run 12 step 3 · text only | 0.21650 |
| `20261221T203245-488949c1` | Run 12 step 3 · text + images | 0.21920 |
| `20261221T203415-32b0af1d` | Run 12 step 4 · text only | 0.21810 |
| `20261221T203248-24a602de` | Run 12 step 4 · text + images | 0.21673 |
| `20261221T203419-87597d26` | Run 13 step 1 · text only | 0.21569 |
| `20261221T203422-db919815` | Run 13 step 1 · text + images | 0.21785 |
| `20261221T203549-acd0f0e1` | Run 13 step 2 · text only | 0.22029 |
| `20261221T203543-7ac435cc` | Run 13 step 2 · text + images | 0.21755 |
| `20261221T202845-c920e00b` | Run 12 step 1 · text + images · Excluded, 590 of 600 votes. Repeated in full. | 0.22827 |

## GenAI knowledge graph training on 21 December 2026

The [schedule comparison and recheck plot](docs/kg-schedules.md) use development data only. Four groups of 20 and two of 40 used the same 80 training images in the same order, the same 200 validation images and up to ten images per API call. [Aggregate records](web/kg-schedules.json) include each child pass, request sizes, cost, writer inputs by count and validation decisions. See GenAI → Results → Findings.

| Run | What happened | Estimated USD |
| --- | --- | ---: |
| `20261221T195818-9825bd13` | Haiku structured reply check. The same 20 groups yielded 200 usable votes and no parse failures. | 0.06344 |
| `exp-20261221T195943-21fe75` | Run 12 · 4 × 20. Two of four edits reached validation. Neither passed. KG v0.1 stayed at 70 catches and three false alarms. | 1.91348 |
| `exp-20261221T200010-ee6164` | Run 13 · 2 × 40. Both edits stopped during training. KG v0.1 stayed at 73 catches and one false alarm. | 0.99765 |

The unchanged starting passes differed on 13 images. In run 12 step 2, the first reading gave 11 fixes and four new errors. Rechecking the 15 changed cases under both policies left zero fixes and one new error. Rechecks changed the groups seen together. Check this effect before attributing a gain to the prompt. All 1,440 scheduled Haiku votes were usable across the check and both runs.

## Images per API request on 21 December 2026

**GenAI development validation only.** The [paired study](docs/image-batching.md) held KG v0.1 fixed. Each round reused the same 100 AI images and 100 real photos. A majority requires two matching votes. Results → GenAI findings shows the [aggregate records](web/image-batching.json), including costs, cache usage and unanswered cases by judge. The last row checked caching separately on 30 of the same images.

| Run | Round | Images per call | Calls | AI caught | False alarms | No majority | Seconds | Est. USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261221T182202-0dfb2b95` | 1 | 10 | 60 | 77 | 2 | 0 | 86.1 | 0.24331 |
| `20261221T182328-d354d68c` | 1 | 20 | 30 | 65 | 2 | 0 | 98.3 | 0.19543 |
| `20261221T182507-1109ac54` | 2 | 20 | 30 | 68 | 3 | 0 | 92.3 | 0.14348 |
| `20261221T182639-9e1312a6` | 2 | 10 | 60 | 71 | 2 | 12 | 96.3 | 0.19104 |
| `20261221T182817-82cd6e89` | Luna cache | 10 | 3 | — | — | — | — | 0.00744 |

**Keep 10.** Groups of 20 cost about 22% less across the two rounds. They missed the recall target. Three unreadable Haiku replies in round 2 at 10 removed 30 votes. Among the 188 images with a majority at both sizes, 10 caught 71 of 91 AI images and 20 caught 64. The separate cache check confirmed that Luna reused 6,838 policy and instruction tokens on each of two subsequent requests with different images. The five runs cost an estimated $0.78069.

## Learning follow-up on 21 December 2026

The [experiment plan](docs/experiment-plan.md) defines the primary comparison. The [gate review](docs/drafter-and-gate.md) separates training failures from validation failures. These were development experiments. No score from the fresh protected set is reported.

| GenAI run | Question | Result | Estimated cost |
| --- | --- | --- | ---: |
| `texp-20261221T150502-954cfa` | Can the two Decisions readers grow the seed tree? | 34 candidate evaluations, including repeats. 13 had too little branch support. Zero splits reached validation. | $0.8401 |
| `texp-20261221T152028-e25a84` | What if the writer knows the branch limits? | 31 candidate evaluations, eight with too little support. Zero reached validation. | $0.7984 |
| `exp-20261221T151534-722bba` | Do visual, single-edit KG proposals survive rechecks? | 62 images across five drafts. Four passed training, zero passed validation. Stopped before the benchmark. | $2.8028 |
| `exp-20261221T173128-8a8406` | GenAI KG 11 · Can three judges evaluate the starting policy? | Stopped during development validation to align images per request. Luna used 10, Gemini and Haiku used 1. Recorded 583 judgments and two invalid Haiku replies. No training, inferred gain or benchmark evaluation. | $0.4458 recorded including invalid replies |

**Why score each reader?** The last KG edit left the panel at 22/50 catches and 0/50 false alarms. Luna caught two more at the same false-alarm count. Gemini caught two fewer and raised two more false alarms. [Reader-level audit](docs/drafter-and-gate.md#why-the-panel-can-hide-a-change).

The two tree runs each scored 105/200 for Luna and 114/200 for Gemini Decision 2 on the reused pilot set. The number of candidate evaluations satisfying both the separation and agreement targets fell from 3/34 to 1/31. Fewer undersized branches alone did not produce a better tree.

The 23-run role audit found 12 of run 8’s 100 validation examples and 29 of the old expanded set’s 200 had previously been training examples. Two training examples had previously been used for validation. A replacement development plan removes the crossovers and locks out benchmark scoring in the KG and tree drivers. No earlier pilot is reclassified as a clean test.

## Follow-up on 21 December 2026

The [eight-run audit](docs/decisions-audit.md) adds 3,466 calls and an estimated $1.31, separate from the round-one figures below. Results → Findings gives each dataset its own run ledger. The same benchmark images were read again. The reserved final set stayed closed.

- **GenAI images.** One direct question beat the fixed tree for both Decisions readers. Gemini Decision 2 also selected a subset of the knowledge graph for two chat judges. Sharing the router cut the pair’s cost by 3.43%. Gemini alone cost more with routing. Haiku resolved 64 of 66 disagreements for about five cents. With unresolved votes left unflagged, recall rose from 28% to 57% and false positives rose from 0% to 1%.
- **MNIST digits.** Gemini answered 185 of 200 correctly when asked directly and 120 through the merged tree. Luna scored 169 directly and 33 through the tree. Four root refusals now score as unanswered. The older 34 below credited one fallback leaf.

## What we learned

1. **A plain question is the bar to beat.** Asked once per image with no policy, through a Decisions API, the model got 172 to 174 on GenAI and 169 to 185 on MNIST, for $0.02 to $0.13 per 1,000 images. That beats every tree and ties the graph in paired tests.
2. **A written policy helps one reader and hurts another.** With the same chat judge, the v0.1 graph lifts Gemini 3.1 Flash-Lite on GenAI from 162 to 173 to 174, and its false positives fall from 25% to 9% (likely, p 0.036 to 0.061). It drops Luna from 167 to 131 to 150 (settled, p 0.008 or less). On MNIST it changes nothing. So every policy has to be compared with the same reader given no policy.
3. **Trees lost on quality and were not cheaper to use.** The best tree got 156 to 157 on GenAI and 153 on MNIST, against 173 to 174 and 194 for the graph. On GenAI, with Gemini reading both, the graph beats the tree at p 0.005 to 0.007. A Decisions API walks a tree for $0.07 to $0.16 per 1,000 images, about the same as Luna reading the whole MNIST graph ten images a call ($0.14, 194 right). Chat judges walking a GenAI tree cost more than the same judge reading the graph (Gemini $1.66 to $2.11 against $1.31 per 1,000, Luna $0.73 to $1.01 against $0.29) and are the slowest.
4. **Pick a tree's reader by its answers to that tree's questions.** On the merged MNIST tree, Gemini Decision 2 got 120 and OpenAI's Decisions API 34. OpenAI's API names the digit from one direct question (80 of 100), but it answers the tree's compound shape questions worse than always saying "no" (326 against 340 right of 500).
5. **The loops learned little, and their edits are no bigger than the noise.** Six graph runs kept 1 edit in 26 cycles, and it did not help on the benchmark (Gemini 173 to 170, Luna 150 to 146, both right on 138 before and after). Growing the GenAI tree did not change its score (p 0.52). A 15-iteration MNIST tree that started from the plain question accepted no split: the best candidate fixed 5 images and broke 1 (p 0.109 against the 0.10 bar). Two identical readings of 200 GenAI images by Luna differ on 23 labels (Gemini on 0), which is as many as an edit moves. More validation images, or a steadier reader, have to come before more iterations.
6. **Merging small trees works, but convergence is not shown.** Five MNIST trees grown from nothing took 12 splits in 39 cycles. The best single tree scored 0.43 on the benchmark, the fitted merge 0.555 and the model merge 0.72, and both merges passed the gate. The trees share few rules (Jaccard 0.095) because they stopped early.
7. **The new gate works.** F1 accepted a tree that raised false alarms on real photos from 3% to 36%. The recall and FPR gates refuse it: 0.03 tolerance each, only one may slip, flipped images are re-read, and a sign test runs on the flips.
8. **How the question is asked changes the answer.** With two judges every disagreement is a tie, so the panel flags only what both flag (46 of 100 AI images; a third judge gives 60 to 63). Gemini reads best at one image per call, Luna at ten. Luna says yes to 19% of tree questions when they share a call and to 46% when each is asked alone. Class-sorted batches flattered results until batches were mixed. 249 of 250 AI images are square, against 171 of 250 real photos. A tree found that shortcut and only the gate refused it; images are never cropped.
9. **Speed.** Tree runs were slow because both judges shared 4 calls in flight and Luna low takes 5.3 s a call. A lane per judge is 4.8 times faster (dry run, PR 10). With a Decisions API as the reader, 15 iterations on 1,000 validation images took under 10 minutes. With reasoning off, Luna answers no to nearly everything on half the tree questions, so trees keep Luna at low.
10. **MNIST is near the ceiling for these judges.** Luna gets 194 with or without the graph. MNIST suits convergence tests, not gains.

## Experiments

Times are UTC. GenAI: AI-generated images against real photos. MNIST: handwritten digits, ten classes. "Read-out" means the run read a fixed tree with no growth iteration.

| When | Run | What | Cost | Result | On the site |
| --- | --- | --- | --- | --- | --- |
| 19 Dec 23:11 | smoke test | Two images per judge, one seed tree compile | $0.10 | Passed, no errors | No |
| 20 Dec 03:44 | `…-bb5c9b` (GenAI graph run #1) | Graph arm, small plan (40 training, 40 validation, 80 benchmark) | $0.74 | Stayed at v0.1; Gemini 0.86, Luna 0.68 | Yes |
| 20 Dec 03:53 | `texp-20261220T035330-3801b1`, `texp-20261220T040007-19172d`, `texp-20261220T041240-865e4a` | Tree arm, small plan: from one leaf, from the seed tree, regrown at depth 6 | $1.13 | No split in any; seed tree 0.76 (Gemini) | Yes for the first two; the third not checked |
| 20 Dec 04:09 | `texp-20261220T040957-619515` | Decisions API reads the seed tree, small plan | $0.03 | 0.51 at the 0.5 cut | No (read-out) |
| 20 Dec 04:31 | `texp-20261220T043111-6391ea` | GenAI tree arm under the old F1 gate | $2.04 | Seed tree 158, grown tree 152 (real photos flagged 3% to 36%) | Yes |
| 20 Dec 05:10 | `texp-20261220T051030-63c5f0`, `texp-20261220T051113-6eec67` | OpenAI Decisions API walks the seed and grown trees | $0.09 | Seed tree 105 at cut 0.5, 152 at a tuned cut; grown tree 119 | No (read-outs) |
| 20 Dec 05:18 | `kgs-20261220T051836` | Routed sub-graph, Gemini | $0.98 | 177 against 173 for the whole graph; not cheaper with the router | No |
| 20 Dec 05:30 | `exp-20261220T053027-ae3254` (GenAI graph run #2) | Graph arm, first run under the recall and FPR gate | $2.53 | 1 of 5 edits kept; benchmark unchanged within noise | Yes |
| 20 Dec 06:00 | none | Images per call: 1, 10, 25 or 50 | $1.40 | Gemini best at 1 (168), Luna at 10 (153) | No |
| 20 Dec 06:34 | `texp-20261220T063458-d47958` | GenAI tree arm, 200-image gate | $2.80 | 0 of 5 splits kept; the square-image shortcut refused at the gate | Yes |
| 20 Dec 16:26 | `exp-20261220T162612-9bb68d` | GenAI graph arm with the drafter fixes | $5.01 | 0 of 5 edits kept | Yes |
| 20 Dec, afternoon | none | Third judge: Haiku 5.5 low or Terra low | $0.70 | AI images found rise from 46 to 62 or 63 (Haiku), 60 (Terra); no real photo flagged | No |
| 20 Dec 18:20 | `exp-20261220T182042-03c0a1` | MNIST graph arm | $0.79 | No edit drafted | Yes |
| 20 Dec 18:48 | `exp-20261220T184803-5751ee` | MNIST graph arm | $1.55 | 2 edits drafted, none kept | Yes |
| 20 Dec 20:37 | `exp-20261220T203715-1b5796` | GenAI graph, drafts gated together in stacks | $3.87 | Nothing kept | Yes |
| 20 Dec 21:01 | `exp-20261220T210144-9cc0f1` | MNIST graph, drafts gated together in stacks | $2.22 | Nothing kept | Yes |
| 20 Dec 21:23 | `fexp-mnist5-20261220T212354` | Five MNIST trees, first attempt | $2.87 | Stopped by a flaw, since fixed | No (stopped) |
| 20 Dec 23:05 | none | Call shape: the same questions alone and shared | $0.41 | Luna says yes 19% shared, 46% alone; Gemini 19% and 20% | No |
| 20 Dec 23:40 | `fexp-mnist5-20261220T234013` | Five MNIST trees and their merges | $9.85 | Best tree 0.43, model merge 0.72 | Yes, since 21 Dec 03:25 |
| 20 Dec | none | Other checks: gate replay and cascade (from stored answers), Luna with reasoning off | small | Points 7 and 9 above; the cascade kept quality at $1.00 instead of $1.30 per 1,000 (80 images) | No |
| 21 Dec 03:44 | 8 read-outs (ids below) | Gemini Decision 2 against OpenAI Decisions, walking GenAI and MNIST trees | $0.31 | GenAI seed tree 152 for both; grown tree 139 against 119; MNIST merged tree 120 against 34 | No (read-outs) |
| 21 Dec 04:06 | 4 runs (ids below) | One plain question, no policy, both Decisions APIs | $0.11 | GenAI 172 (Google), 174 (OpenAI); MNIST 185, 169 | No |
| 21 Dec 04:26 | `20261221T042653-41a64db9`, `20261221T042849-2a14a703` | Chat judges with the plain question in place of the policy | $0.40 | GenAI: Gemini 162, Luna 167. MNIST: 187, 194 | No |
| 21 Dec 04:31 | `texp-20261221T043133-5fd584` | Deeper MNIST tree, false start (wrong drafter) | $0.47 | Stopped after 3 minutes | No |
| 21 Dec 04:35 | `texp-20261221T043529-a24860` | MNIST tree started from the plain question as nine yes/no steps, Gemini Decision 2 reader, 500 training and 1,000 validation images, 15 iterations | $3.07 | No split accepted; 177 against 185 for the plain question | Not checked |

Run ids for the grouped rows:

- Decisions read-outs, Gemini Decision 2: `texp-20261221T034921-18ecd8` (GenAI seed), `texp-20261221T034942-4aba0c` (GenAI grown), `texp-20261221T035010-a52a2b` (MNIST model merge), `texp-20261221T035026-a80a38` (fitted merge), `texp-20261221T035036-acd8d8` (best single tree). OpenAI Decisions on the same MNIST trees: `texp-20261221T034445-2b8461`, `texp-20261221T034503-451951`, `texp-20261221T034524-ccf339`.
- Plain question: `zs-20261221T040654-7acf94` (GenAI, Google), `zs-20261221T040705-f5a1b6` (GenAI, OpenAI), `zs-20261221T040719-308bcf` (MNIST, Google), `zs-20261221T040725-519bbf` (MNIST, OpenAI).

**On the site.** "Yes" means the run opens on the live site with its audit trail, and the live Findings page links the 20 December runs. "Not checked" means a finished run the site's copier should carry, not yet confirmed there. Read-outs, one-off checks and the plain-question and chat-judge records are not carried to the site yet; that is not built. PR 15 (merged into `main`, not live until the next release) shows 21 December's numbers on the Findings page as a figure.

**Spend for the round: about $43.50** in paid calls: $39.10 through 20 December (the $18.80 of the three evening runs approved together is part of it) and $4.40 on 21 December.

## Still open

- **Run page.** Knowledge graph experiments now use recall and FPR by default with legacy F1 available. A higher F1 can hide rising false alarms, a critical risk for trust and safety. Development excludes benchmark scoring. Tree, boosted tree and forest launches and automatically saved one-off checks remain open work.
- **Historical evidence.** [December coverage](web/audit-coverage.json) lists 391 distinct IDs from the study log: 68 runs or checks and 323 scoring passes inside them. Fourteen runs have full site records, eight are log entries only and three were stopped. The rest have aggregate summaries. Some other checks lack IDs. (The first inventory, on 21 December, counted 45 without scoring passes.) See each dataset in Results → Findings. The inventory is dated and excludes dry rehearsals.
- **Built, not merged:** PR 10 (purity growth, forests, the Gemini Decision 2 reader). The code is on `main` through later pull requests; the PR stays open for the rest, such as its handoff note.
- **Next tests:** compare every policy with the plain question asked of the same reader, and try an area where the label is a local rule (adult or racy content), where a written policy should matter. Then the priors 2x2 in PR 12, more validation images (needs the owner's OK to use about 19,000 unused source images), and a third judge or a tie-break.


## Learning a GenAI graph from zero · 21 December 2026

[Study, plots and limits](docs/cold-start.md) · [GenAI development record](web/cold-start.json) · [Matched Gemini checks](web/cold-gemini.json) · [Drafter–gate feedback loop](web/drafter-memory.json) · [Archived KG checks](web/brief-study.json).

The simple base prompt asks one question and returns a label, confidence and a short visible reason. On 100 AI images and 100 real photos it gave 94% recall and 1% FPR by majority vote. In two separate matched readings, Gemini 3.1 Flash-Lite averaged 84.5% recall and 19.5% FPR at $0.0566 per 200. Gemini 3.5 averaged 82% and 9.5% at $0.0582. Keep 3.5 on the panel. Cache reuse varied by pass.

Run 19 started at zero rules. Two of nine drafts passed training and neither passed development validation. Three of five batches started with no panel mistakes to fix. Using both training winners together in a separate replay cut average FPR from 2% to 0.5% and also cut recall from 95% to 89%. No rule was promoted. The feedback pilot scored 63/64 training decisions with either prompt. The protected benchmark stayed closed.

The three legacy comparisons are archived. Runs 17 and 18 stopped early when the study switched to a cold start. Charges for interrupted work are included. All identifiers below are covered in Results → Findings.

| Check | Experiment and worker IDs |
| --- | --- |
| Run 19 · Simple base prompt and five rounds of learning | `exp-20261222T025216-d458d7` · `20261222T025216-75b2e24e` · `20261222T025255-f2648e19` · `20261222T025309-d38f0b11` · `20261222T025324-7cc195d7` · `20261222T025334-76cf4b5e` · `20261222T025417-6d8776e6` · `20261222T025453-ca90a1da` · `20261222T025435-665e6e2b` · `20261222T025513-0fd3aa68` · `20261222T025533-b26b8abb` · `20261222T025549-9e56a804` · `20261222T025606-d150752c` · `20261222T025616-c418d6b9` · `20261222T025632-50df36dd` · `20261222T025642-981de5b3` · `20261222T025732-b3105aa2` · `20261222T025757-a7ee1e68` · `20261222T025745-c55c67f5` · `20261222T025811-be93d86c` · `20261222T025823-d96ee3a6` · `20261222T025837-2bd7e7e7` · `20261222T025852-23a97561` · `20261222T025901-7655fb1d` · `20261222T025916-4718405e` · `20261222T025932-b5141d28` |
| No rules vs two unapproved rules · Two fresh readings | `20261222T030039-70cafe63` · `20261222T030117-f063bb91` · `20261222T030159-42892aa5` · `20261222T030238-15e0fe88` |
| Simple base prompt · Gemini 3.1 and 3.5 Flash-Lite | `20261222T025632-e450c589` · `20261222T025705-546a1c26` |
| Drafter–gate feedback loop · Training replay | `20261222T030254-fedb62fe` · `20261222T030311-6dc281c5` · `20261222T030341-22e3c143` · `20261222T030325-b8ec9959` · `20261222T030355-0d12ab94` · `20261222T030409-efda71c3` · `20261222T030439-41943184` · `20261222T030422-58b510a5` |
| Legacy KG · Prompt and Gemini comparisons | `20261222T023949-2a13c2f4` · `20261222T024023-5db26d19` · `20261222T024042-5a92dc1c` · `20261222T024113-3197075d` · `20261222T024150-701d0914` · `20261222T024228-9b557e96` · `20261222T024311-09ad04bc` · `20261222T024337-b67fdd9d` · `20261222T024258-22803faa` · `20261222T024339-8e141a89` · `20261222T024807-f4d260dc` · `20261222T024839-c4152e7b` |
| Run 17 · Legacy KG · Stopped early | `exp-20261222T024222-342ad7` · `20261222T024222-eb53dd4e` · `20261222T024310-9427b1f7` · `20261222T024331-64f6e45f` · `20261222T024341-fdf6d8b2` · `20261222T024441-dd7b5e05` · `20261222T024513-01efc099` · `20261222T024457-49cae3d9` · `20261222T024529-2ba52c91` · `20261222T024550-4cc6d14c` · `20261222T024610-a4f83064` · `20261222T024620-d837dcc8` · `20261222T024702-e5b2f2f4` · `20261222T024736-7084a75a` · `20261222T024720-cf80946f` · `20261222T024753-3a4b958b` · `20261222T024811-0ab441d4` · `20261222T024832-6607bc4d` · `20261222T024851-63ccae39` |
| Run 18 · Legacy KG · Stopped early | `exp-20261222T024546-0cfe3f` · `20261222T024546-607bab5f` · `20261222T024620-4eda4f12` · `20261222T024639-b3799470` · `20261222T024656-38eafcbd` · `20261222T024704-a8fb7fa2` · `20261222T024718-02327f78` · `20261222T024735-7d443f34` · `20261222T024741-c6d117ab` · `20261222T024804-7be35f73` · `20261222T024812-ce909c3b` · `20261222T024839-2360878d` · `20261222T024849-687ab87b` |

## Wider training batches and the first MNIST cold start

GenAI run 20 used the same 80 training images and the same 200 development images as run 19. Training now had two steps of 40. One of three proposals passed training, then lost five decisions on validation. Nothing was added to the graph. Luna caught 76% of AI images with 4% FPR, compared with 98% and 4% for Haiku.

MNIST run 14 used its own 80 training images and 200 validation images. Luna ranked first at 193/200. Both digit rules improved training by one decision. After rechecks the 8 vs 9 rule gained two answers with weak evidence and the 6 vs 8 rule lost two. Both were rejected. The protected benchmark stayed closed in both datasets. See [the full results](docs/cold-start.md).

| Experiment | Experiment and worker IDs |
| --- | --- |
| GenAI run 20 · 40 images per training step | `exp-20261222T031108-90a9ed` · `20261222T031109-259877f8` · `20261222T031151-67e7f0f0` · `20261222T031210-62edc92f` · `20261222T031224-6fb978fe` · `20261222T031304-65551b7f` · `20261222T031351-7421298f` · `20261222T031324-eb423615` · `20261222T031411-7a1d7885` · `20261222T031437-fba234be` · `20261222T031455-469eb887` · `20261222T031513-65ea2310` |
| MNIST run 14 · Start from the digit question | `exp-20261222T031536-3899d2` · `20261222T031536-a9249f1f` · `20261222T031609-53e8fa53` · `20261222T031622-8e6ad5a1` · `20261222T031630-a6f22899` · `20261222T031707-596e4f42` · `20261222T031733-29232d3a` · `20261222T031719-2fc09179` · `20261222T031745-a9f6cd48` · `20261222T031759-efc9142e` · `20261222T031814-a342c8b5` · `20261222T031822-64c0a7aa` · `20261222T031854-0189095e` · `20261222T031922-693c1b25` · `20261222T031908-7c25aef5` · `20261222T031936-16cc13a7` |

## 21 December 2026 · Tree growth and larger training batches

[Read the methods and paired results](docs/tree-growth.md). All results below are exploratory development checks on revised splits. The 200-image validation sets were reused for decisions within the study. The protected benchmarks stayed closed.

| Study | What changed | Estimated total |
| --- | --- | ---: |
| GenAI Decisions | Luna fell from 164 to 127 correct after tree growth. Gemini started at 177 direct and retained only the constant leaf. Luna's low-confidence examples produced 34 more catches and 40 more false alarms than random examples. | $1.6030 |
| GenAI graph 21 | 193/200 correct before drafting on training. One of nine drafts reached validation, 195 → 193 after rechecks. Zero kept. | $1.8892 |
| MNIST graph 15 | 195/200 correct before drafting on training. Two of eight drafts reached validation. Both lost correct responses. Zero kept. | $1.1070 |

### Trace inventory

The first identifier in each graph group identifies the experiment. Subsequent identifiers cover the score passes, including any rechecks. The tree study includes the cost of the training scans.

| Study | Identifiers |
| --- | --- |
| Luna Decisions · Direct question, tree growth and final tree | `texp-20261222T040215-21aa16` · `texp-20261222T040239-109fee` · `texp-20261222T040451-0c8ad9` |
| Luna Decisions · Random and low-confidence examples | `texp-20261222T040542-a38309` · `texp-20261222T040742-fc73e0` · `texp-20261222T040635-b00666` · `texp-20261222T040757-f57396` |
| Gemini Decisions · Direct question, tree growth and final tree | `texp-20261222T040215-e07720` · `texp-20261222T040239-eeddc3` · `texp-20261222T040451-d6692a` |
| Gemini Decisions · Random and low-confidence examples | `texp-20261222T040542-be52b6` · `texp-20261222T040635-ee70c7` |
| GenAI run 21 · Five batches of 40 training images | `exp-20261222T040719-935895` · `20261222T040719-9816eb28` · `20261222T040804-d248845f` · `20261222T040824-f0156a7d` · `20261222T040844-f767a253` · `20261222T040858-d69dc3cb` · `20261222T040919-76d802cd` · `20261222T040933-7a6477c8` · `20261222T041011-e682afbe` · `20261222T041057-8dcc6c7c` · `20261222T041033-5e9ce30d` · `20261222T041122-b87b30e0` · `20261222T041146-da35350d` · `20261222T041204-fff7e35d` · `20261222T041223-c21b97e1` · `20261222T041237-f0e0c171` · `20261222T041259-b44fdb79` · `20261222T041319-dfbf5c13` · `20261222T041331-faf5c1c8` · `20261222T041351-0dfaf18d` · `20261222T041410-54d19e97` |
| MNIST run 15 · Five batches of 40 training images | `exp-20261222T041315-4cb6a0` · `20261222T041315-0ad8ad78` · `20261222T041347-588b638c` · `20261222T041403-98f27945` · `20261222T041415-ff378bc5` · `20261222T041449-98441ebf` · `20261222T041521-49cff192` · `20261222T041503-3749d030` · `20261222T041533-7e9a48ed` · `20261222T041550-b3a2f36e` · `20261222T041604-731fecf7` · `20261222T041612-7ffdddda` · `20261222T041645-7479e3ad` · `20261222T041703-322317c6` · `20261222T041655-79e2afe9` · `20261222T041711-ef2995f5` · `20261222T041719-a081d99c` · `20261222T041732-e235fed6` · `20261222T041747-07423bc5` · `20261222T041755-feaf1999` · `20261222T041811-edc6f301` · `20261222T041826-7f3d4fa9` · `20261222T041837-96eb49de` · `20261222T041851-bea3f175` · `20261222T041910-30560943` |

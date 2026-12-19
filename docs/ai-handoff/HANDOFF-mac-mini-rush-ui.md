# RUSH on the Mac mini

> Public copy of the handoff in the Mac mini's local RUSH-ui repository as of its local commit `729cfd5` (18 December 2026, 16:50 Pacific). Two passages were shortened before publishing because this repository is public: the name of a private planning folder, and the steps for restoring the original launcher, which say where protected files are kept on the mini. Each is marked "shortened for the public copy". Everything else is unchanged, and the full text is on the mini. Statements such as "No GitHub push was requested" and "No code was pushed" describe the earlier releases. Later that day Attila asked for the live build to be put on GitHub, and it went up as the branch that holds this file. The RUSH-ui repository itself was not pushed. On 19 December 2026, at Attila's request, the host's folder layout, the service label, the loopback addresses and the commands for checking, switching, rolling back and restoring the service were taken out of this copy as well. They are kept in the machine notes on the mini (`local-notes/`, which git ignores). Where this copy says "the original RUSH checkout" or "RUSH-ui", the full text gives the folder.

Finish every change with a current HANDOFF.md and a local commit on main. Record the actual deployed revision and build separately from subsequent documentation commits. Preserve the original RUSH checkout and its local HTTP queue change. Keep releases and data on the Mac. No GitHub push was requested.

## December 18, 2026 · Loop hero and demo showcase

[Overview](https://rush.attiladobi.com/) · [Review loop](https://rush.attiladobi.com/?demo=genai#about-example)

### Verified deployment

At 16:48 Pacific, December 18, 2026, the service moved to release `a612eb148709588e2ec6097e4958a3c3b9fb55fb` from local `main`, build `20261219-0048-97cc`. Attila asked for the update in the project thread after noticing the new UI was missing from the public site. The next commit records this verification only. The launch agent still points to `current/serve.py` in RUSH-ui. Rollback target is `releases/1dfe69d9dd79ef6fdc6a6b9400a9bdf4fb2343c8`, the hosted model release, which served as build `20261218-2315-4b36`. Its record is kept as `state/release-20261218-2315-4b36.json`. The first dark release is still in `releases/43cfff78cdc01e0f05d791496f2de6a4d94a1bd4`.

### What changed

Web files only. `runtime/` and `serve.py` in the new release are byte-identical to the previous one, so models, rates, presets and the backend are unchanged.

- `web/loop-hero.js`, `web/loop-hero.css` and `web/demo-showcase.css` are new and unchanged from attdobi/RUSH branch `claude/project-thread-q6v8xe`, commit `93c9d3b7`. A cloud thread wrote them against the light page on `main` without access to this Mac. Its note is `docs/ai-handoff/HANDOFF-ui-loop-hero.md` on that branch.
- `web/index.html` loads the two stylesheets after `interface.css`, and `loop-hero.js` where `loop-art.js` was.
- `web/about.js` puts `<figure data-loop-hero>` where the `.loop-field` ribbon canvas was. A "See the loop in motion" section with two demo cards sits between the hero and the jump links. Pressing a stage in the hero selects the same step in the review loop through a bubbling `loopstation` event. The intro copy and the Watch a Judge Learn action are untouched.
- `web/review.css` gains two sizing rules for the hero.
- `web/loop-art.js` and the `.loop-field` rules are still in the tree but unused. Reverting `a612eb1` brings the ribbon back.

Open points. The second card links Attila's public Claude artifact `https://claude.ai/artifact/7rfguC8PfLhy8AcYRgSSrZ`. The cloud thread took that to be the intended demo and Attila has not confirmed it. The hero names its stages Review the label, Draft a rule and Check the gate, while the walkthrough tabs say Verify the label, Refine the rule and Check the impact. The files were kept as delivered.

### Verification

- Before the switch there were no active jobs and `current` pointed at `1dfe69d`.
- The local suite passed 47 tests. `sync_prices.py --check` and JavaScript syntax checks passed.
- A preview of the exact release directory on port 8876, with the original checkout as backend, passed `tests/smoke.cjs` for both datasets at 390 and 1440 pixels and `tests/layout.cjs` from 320 to 1366 pixels. Screenshots at 1440, 900 and 390 pixels in both themes showed no page errors and no horizontal overflow, and a pressed stage selected the matching walkthrough step.
- The same web directory in single-tree form passed the RUSH suite with 700 passed, 3 skipped and 3 failed. Two failures guard against an interpreter path under this Mac's home directory and always fail here. The third, `tests/test_panel_defaults.py`, still expects the default judges from before the 15:15 release.
- After the switch the loopback and public build IDs matched, the public and loopback homepage bytes matched, and the three new files plus five existing ones fetched through the public address equalled the release files. `tests/smoke.cjs` passed against the public origin. No jobs were active afterwards.
- One optional historical file, `data/runs/20260710T051654-340c4027/cascade.json`, returns 404. It did the same on the previous build.
- The original checkout's Git status is unchanged. No model calls were made and no policy, label or run data was changed.
- Not checked: Safari, Firefox and a physical phone.

### Switching and rolling back

The switch renamed a new symlink over `current` and restarted the launch agent. Going back to the hosted model release is the same in reverse: check that no job is running, point `current` at release `1dfe69d9dd79ef6fdc6a6b9400a9bdf4fb2343c8`, restart the agent and compare the loopback and public build IDs. The commands for this are in the machine notes on the mini (`local-notes/`, which git ignores), not in this public repository.

Continue only if the job list is empty. A restart always produces a new build ID.

## December 18, 2026 · Hosted model update

[Run configuration](https://rush.attiladobi.com/?demo=genai#loop) · [Calculator](https://rush.attiladobi.com/?demo=genai#about-prices)

The working repository is RUSH-ui, local branch `main`, created from branch `ui` at `7a49831`. The earlier live release was `43cfff7` with build `20261218-2246-0c50`. The original RUSH backend is at `760841f2` with the existing queue change. `051603b` captured upstream files before local changes. Compare the active release to that baseline for provider changes and to `7a49831` for UI changes.

### Verified deployment

At 15:16 Pacific, December 18, 2026, the service was running release `1dfe69d9dd79ef6fdc6a6b9400a9bdf4fb2343c8` from local `main`, build `20261218-2315-4b36`. The next commit records this verification only. The launch agent still points to `current/serve.py` in RUSH-ui. Rollback target is `releases/43cfff78cdc01e0f05d791496f2de6a4d94a1bd4`. The previous release and its metadata were retained. GitHub main and the protected source download still reference the original backend checkout.

The public and loopback build IDs, HTML and four versioned assets matched. The public browser walkthrough passed both datasets at both sizes. Each session encountered one missing optional historical result file. Eight screenshots of Default, Extended, Frontier and Current picks matched the preview byte for byte. The original checkout's Git status and inventories of scripts served from web, server, experiments, proposals, runs, policies, seed and image data were unchanged. No active jobs were present before or after the release. No external Git remote is configured here.

### Recommended starting configurations

| Preset | Judges | Estimated USD per 1,000 items |
| --- | --- | ---: |
| Default | GPT-6 Luna, Claude Haiku 5.5 and Gemini Helium, each at low effort | 16.575 |
| Extended | Default plus GPT-6.1 Terra low and Claude Sonnet 5.5 medium | 50.825 |
| Frontier | GPT-6.3 Astra, Claude Opus 5.5 and Gemini 4 Carbon, each at medium effort | 196.00 |

Run assumes 7,500 input tokens per call and 450 or 950 output tokens for low or medium effort. The calculator holds the output budget constant across judges. Use 950 to reproduce the Frontier estimate. Estimates cover a single uncached judge pass. Repeated passes, drafting, retries, caching, reviewer effort and infrastructure change the total. No live quality comparison, entitlement check or invoice verification was performed. Failed and retried responses may be incompletely represented by the original worker ledger. Check invoices before relying on cost differences.

The default drafter is GPT-6.2 Sol medium with text-only feedback. The metric-only gate remains selected. Each change to the judge preset, selected judges, drafter or critic clears permission for paid calls. Earlier judges and local models remain opt-in. Gemini drafting remains text-only. Fable 5.2 is optional and has a retention notice. Check [Anthropic's retention terms](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention) before enabling it.

Use the default for routine comparisons. For hard cases, compare the same examples and prompts across panels. Keep challenge discovery separate from representative performance, preserve independent audits and check both recall and false positives. These presets are recommendations, with no change to historical results.

### Sources and rates

Checked the [OpenAI catalog](https://developers.openai.com/api/docs/models) and [rates](https://developers.openai.com/api/docs/pricing), [Claude catalog](https://platform.claude.com/docs/en/models/overview) and [rates](https://platform.claude.com/docs/en/about-claude/pricing), and [Google's December 18 release](https://aistudio.google.com/docs/changelog#12-18-2026), [model comparison](https://aistudio.google.com/docs/choosing-a-model#reasoning-models) and [rates](https://aistudio.google.com/docs/pricing). RUSH IDs append the reasoning level. API requests use the provider's bare model ID. Terra, Sol, Astra, Fable, Gemini 3.8 Flash, Helium, Neon and Carbon are new in this release. Luna and Claude Haiku, Sonnet and Opus 5.5 were already integrated.

Refresh the worker and browser on January 1, 2027 UTC for the scheduled Gemini 3.6 and 3.8 Flash change. The release opts out of new Gemini 4 cache writes through the REST field in the Google SDK's HTTP options ahead of [January 12](https://aistudio.google.com/docs/caching?generate-content=true#opt-out-cache-writes). Recheck support when upgrading the SDK.

### Files and verification

- `serve.py` pins the release's `runtime` and the original backend on the Python path for the server, experiment driver and bulk workers. `runtime/pipeline/__init__.py` and `runtime/pipeline/providers/__init__.py` resolve unchanged modules from the backend. `pipeline.io_paths` still reads the original data roots. Direct use of the original checkout alone continues to use its original registry.
- The release changes `runtime/pipeline/policy_diff.py` and `runtime/pipeline/providers/{registry,pricing,_config,gemini_chat}.py`. `sync_prices.py` invokes the unchanged price generator on this repository's picker only. Never run the upstream generator against the original checkout for an overlay change.
- Web edits cover `web/{index.html,interface.css,about.js,reference.js,experiment.js,run-trigger.js}`. Tests cover `tests/{layout.cjs,smoke.cjs,test_catalog.py,test_pricing.py}`. The release-specific pricing test updates the original default-panel expectation. The local ignore list excludes test caches.
- The isolated backend copy passed 431 tests covering web, provider, pricing, cost, runner, caching, experiment and chat paths with the portable manifest. The local suite separately passed 47 tests including overlapping pricing checks. SDK calls used mock transports and synthetic inputs. The installed Google SDK emitted a Python 3.17 deprecation warning. The foundation validator, web sampler, price regeneration check and JavaScript syntax checks passed.
- The browser walkthrough checks both datasets, theme persistence, direct links, calculator, all three presets and all five views at 390 × 844 and 1440 × 950. The local layout test spans 320 to 1366 pixels. Chromium simulates the phone layout. Physical iPhone Safari was not tested.

To check a revision, run the price check and the local suite from RUSH-ui with the original checkout's interpreter, then start `serve.py` as a preview on port 8876 with the original checkout as `--repo-root`. The commands for this are in the machine notes on the mini (`local-notes/`, which git ignores), not in this public repository.

Use `node tests/smoke.cjs http://127.0.0.1:8876 <screenshot-folder>` and `node tests/layout.cjs` while the preview runs. Stop the preview when done. Before an authorized deployment confirm an empty active job list and matching build IDs. Export `web`, `runtime` and `serve.py` together with `git archive` into a fresh release directory named by commit. Switch `current` atomically and restart the launch agent. Verify the build, versioned assets, health and browser flows before recording the result. To revert, restore the prior symlink target and restart after confirming no jobs are active. The first dark release has its own launcher and needs no runtime directory.

## Earlier dark-mode release · historical record


### December 18, 2026 · 14:47 Pacific

[Site](https://rush.attiladobi.com/) · [Run configuration](https://rush.attiladobi.com/?demo=genai#loop) · [Cost comparison](https://rush.attiladobi.com/?demo=genai#about-prices)

| Component | Source |
| --- | --- |
| Backend, secrets, data and jobs | The original RUSH checkout on `main` at [760841f2](https://github.com/attdobi/RUSH/commit/760841f23a8f83c39b147d69b0bed0a1f7643f38) plus the local HTTP queue fix. The verified server file SHA-256 is `f534453487b7b77871cd239b4e67cb9122ecd5361c7416607898e403f0a5e412`. Preserve the existing untracked experiment and policy directories. |
| UI source | RUSH-ui, a local repository, branch `ui` with no remote. The first commit `e906622` is a snapshot of the upstream web directory. Use `git diff e906622 HEAD -- web` for the UI delta. |
| UI in production | The LaunchAgent points at `current/serve.py` in RUSH-ui. Check `readlink current` for the deployed commit and `state/release.json` for the launch record. The source tree is separate from the deployed snapshot. |
| Earlier release | Original web directory of the original RUSH checkout, build `20261218-2205-7e79`. A restart generates a fresh build ID even after rollback. |
| Planning notes | A private folder outside this repository (path shortened for the public copy). Keep private planning and the RUSH code separate. |

The launcher changes the static web root only. It imports the original server and keeps the existing loopback binding, request queue, API, allowlisted data paths and job registry. The original GitHub and source download links still reference the backend checkout. No code was pushed. Reconcile the web diff before replacing this release with another branch. Inspect the backend diff and worktrees before any update.

### UI changes

- Overview now defaults to dark mode with a persistent theme switch. The example explains how a label dispute leads to a proposed instruction and an independent check. Votes in this example are illustrative. The separate ChatGPT demo still opens in a new tab.
- Run shows readable model names, the number of selected judges outside a filter and the single-pass estimate. Loading timing history preserves selections. **Use 5 hosted judges** selects GPT-5.4 mini low, Gemini 3.1 Flash-Lite, GPT-6 Luna low, Claude Haiku 5.5 low and Gemini 3.5 Flash-Lite. Both presets clear permission to spend. Restore defaults returns the prior four judges, including two local ones. Recheck any saved compression settings before a paired comparison.
- Summary, Review, Benchmarks, the policy graph and the history chart share the palette. Expand run counts, benchmark setup, cycle files and gate reasoning for detail. Missing final benchmark scores display as unavailable.
- The model integrations came from the December upstream commit. There are no fresh model results or verified account entitlements from this UI release. No model calls, policy edits, label changes, paper work or live experiments were requested for this release.

### Verification and operations

Use the Mac mini's existing RUSH interpreter. Files in the UI release include the web assets, launcher and read-only browser tests. The local Chromium tests use Playwright from the existing Mac npm cache. Only run the extra layout check against the loopback preview.

Before and after a change, check the RUSH-ui status and log, where `current` points, the launch agent's state, the loopback and public build IDs and the running job list. The commands for this are in the machine notes on the mini (`local-notes/`, which git ignores), not in this public repository.

While a preview runs, run `node tests/smoke.cjs http://127.0.0.1:8876 <screenshot-folder>` and `node tests/layout.cjs`. Stop only the preview after testing. The smoke script accepts the public origin for a read-only post-release check. It excludes third-party requests and tolerates missing optional cascade and error logs in historical runs.

The isolated test copy contained the backend with the local queue fix and the new UI. The foundation check, sampler, JavaScript syntax checks and regenerated price comparison passed. The web, review catalog, pricing, cost and cache tests passed 188 checks with the portable manifest. Desktop and phone checks covered both datasets, four review stages, browser Back, theme persistence, direct links, selection and reset, provider filters, Gemini text-only drafting, and the $80 calculator case. Additional local layout checks spanned 320 to 1366 CSS pixels. These checks use existing records without launching work.

### Deploying a later revision or rolling back

After deployment authorization, verify that no jobs are running. Commit the reviewed web changes on the local UI branch, export `web/` and `serve.py` from the intended commit into a new directory under `releases/`, and atomically switch `current` to that directory before restarting the service. Leave old releases intact. To revert to an earlier UI snapshot, switch the symlink back and restart. Confirm both build IDs, the homepage and a versioned browser asset. Record the results here.

To restore the original launcher, confirm there are no active jobs, point the LaunchAgent's entry script back at `scripts/rush_web_server.py` in the original checkout, validate the file and reload the agent in the logged-in user's GUI domain. (Shortened for the public copy. The exact steps, a caution about the tool used for the edit, and the location of the backup are in the full handoff on the mini.) The original checkout, server queue fix and data remain in place.

### Release record

Verified 2026-12-18T14:46:52.184662-08:00. UI commit `43cfff78cdc01e0f05d791496f2de6a4d94a1bd4` was served as build `20261218-2246-0c50`. The public and loopback HTML, versioned stylesheet and build ID matched. The preflight found no active jobs. The original checkout and its HTTP queue adjustment remain in use.

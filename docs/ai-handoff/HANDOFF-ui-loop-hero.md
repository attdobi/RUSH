# Handoff: loop hero and demo showcase (UI "WOW" layer)

Written 2026-12-18 by Claude (cloud thread "Revamp RUSH website UI") for Attila and for any other agent working on the site.

**Update 2026-12-19.** The mini's dark build is on GitHub as `claude/mini-live-build`, and it merged this layer by hand (see [HANDOFF-mini-live-build.md](HANDOFF-mini-live-build.md)). This branch, `claude/project-thread-q6v8xe`, is now based on that build and carries a site-wide redesign on one design system. Read [HANDOFF-ui-design-system.md](HANDOFF-ui-design-system.md) for the current state. Two details below are out of date: the hero stages are now named Compare votes, Verify the label, Refine the rule and Check the impact, the same as the walkthrough, and `web/loop-art.js` has been deleted. The rest of this note is kept as the record of the first step.

## Read this first: the live site is ahead of GitHub

At 2026-12-18T23:15:35Z rush.attiladobi.com restarted as build `20261218-2315-4b36`. That build is a dark UI (theme color `#090e14`, title "RUSH · AI judge optimization", nav "Overview / Run / Summary / Review / Benchmarks", hero classes `intro-copy` and `loop-field`) with newer models in the menus, for example `anthropic/claude-fable-5-2-high`. None of it is on GitHub: `main` is still `760841f` (the light UI) and no remote branch contains those strings. It was made by another agent in the Mac mini checkout.

Attila chose to keep that dark build as the base and have this work layered on top of it. So:

- If you are the agent on the mini: please commit your work to a branch, push it, and add a handoff note. Nothing here should be merged into `main` before that.
- This branch is based on `main` at `760841f` only because that was the newest code visible from the cloud. Treat the three new files as the deliverable and the edits to existing files as an integration example.

## Branch

`claude/project-thread-q6v8xe`, based on `main` at `760841f`. No pull request yet, on purpose: it should target the mini's branch once that exists.

The branch has been on GitHub since 2026-12-19 00:19 UTC. The first push, on 2026-12-18, was refused because the Claude GitHub App had no write access to the repository, so the same commit was also shared as `loop-hero-and-demo-showcase.patch` (apply with `git am` on `760841f`) and `loop-hero-dropin.zip` (the three new files plus this note) in the project's shared files under `rush-ui-preview/`.

## What was added

| File | What it is |
| --- | --- |
| `web/loop-hero.js` | Self-contained animated diagram of the RUSH loop for the About hero. No dependencies and no data. A comet travels a ring through four stages (Compare votes, Review the label, Draft a rule, Check the gate) while a small policy graph in the centre gains a node and a version when an edit passes the gate. The six scripted laps include a skipped edit and a lap where the label is corrected instead of the rule. Mounts into any element with `data-loop-hero`, or call `window.rushLoopHero.mount(element)`. |
| `web/loop-hero.css` | Styles for the stage. It keeps its own night palette through `--lh-*` custom properties on `.loop-hero`, so it looks the same on a dark or light page. Uses `--mono` and `--muted` from the page when they exist. |
| `web/demo-showcase.css` | Two cards linking the hosted demos. Uses the page tokens `--text`, `--muted`, `--line`, `--panel`, `--nav-ink` with fallbacks. |

Integration on this branch (small, redo it on the mini's build rather than merging these hunks):

- `web/index.html`: two stylesheet links and one script tag, `loop-hero.js` before `about.js`.
- `web/about.js`: the hero image `review.svg` is replaced by `<figure data-loop-hero></figure>`; a "See the loop in motion" section with the two demo cards sits after the hero; pressing a stage button in the hero selects the same step in the "Inside the review loop" walkthrough through a bubbling `loopstation` event (`event.detail.index`, 0 to 3).
- `web/review.css`: two sizing rules for `.intro-spread .loop-hero`.

On the mini's build the mount point is probably the element that now carries `loop-field`. That class sets `pointer-events: none`, which would disable the stage buttons, so either keep the figure outside it or drop that rule.

## Demo links

- Watch a Judge Learn: `https://judge-learning-loop.adobi.chatgpt.site/` (hosted on ChatGPT, has a music track). `tests/test_review_catalog.py` requires this exact `href` and `target="_blank" rel="noopener noreferrer"` in `about.js`.
- Active learning loops for linked Red-Teaming and Judge agents: `https://claude.ai/artifact/7rfguC8PfLhy8AcYRgSSrZ` (Attila's public Claude artifact). I took this to be the demo "hosted on Anthropic's server". Attila has not confirmed that reading.

## Behaviour worth knowing

- Honesty rule from `AGENTS.md` ("bake no experimental result into the explainer"): the animation shows no measured numbers. Versions and readouts are scripted, and the caption says it is an illustration.
- Motion: the loop pauses when the stage is off screen or the tab is hidden. With `prefers-reduced-motion: reduce` it renders one still frame with every readout visible.
- Narrow hosts (under 470px wide) get a square stage and a single readout line under the ring.
- Accessibility: the SVG is hidden from assistive tech; the four stage buttons have fixed names ("Step 1: Compare votes" and so on). The changing readouts are not announced.

## Checks run on this branch

- `python -m pytest -q tests`: 675 passed, 3 skipped.
- `python scripts/validate_foundation.py` and `node scripts/validate_web_sampler.js`: both pass.
- Browser (Chromium via Playwright) at 1440, 900 and 390 wide, GenAI and MNIST demos: no console errors, stage buttons select the walkthrough step, the six-lap script runs v0.1 to v0.5 and resets, reduced motion shows the still frame.
- Not checked: Safari and Firefox, and the mini's dark build, which could not be loaded from the cloud sandbox.

## What is left

1. Get the mini's dark build onto a GitHub branch.
2. Rebase or re-apply this layer onto that branch, match its tokens and spacing, and bump the `?v=` cache-buster on every asset in `web/index.html` as that build does.
3. Open the pull request against that branch with desktop and phone screenshots, then test on the mini before anything goes to `main`.
4. Optional follow-ups once the base is settled: carry the same motion language into the walkthrough (vote chips, a typed diff line) and the Run view.

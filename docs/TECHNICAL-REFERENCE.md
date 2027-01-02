# RUSH technical reference

How the current system works, checked against the code on 22 December 2026. Read it before changing the loop, the judges or the site's launcher. For what the experiments found, read the [results report for 20 to 22 December](RESULTS-2026-12-22.md). For the short version of the protocol, read [standard growth](standard-growth.md).

**In one paragraph.** RUSH improves the written instructions that AI judges follow. Model weights never change. Every run starts from one plain question and measures it. The run then labels a batch of training images and shows the mistakes to a stronger model, the drafter, which proposes one short rule. The rule has to help on the training batch, then pass a fixed check on separate validation images. Code makes that decision from two numbers, recall and false positive rate (FPR). A rule that passes becomes a new version of the policy. A rule that fails is recorded and dropped.

**Contents.** [Map](#1-map) · [Image sets](#2-image-sets) · [Policy versions](#3-policy-versions) · [Judges](#4-judges) · [One step](#5-one-step) · [The gate](#6-the-gate) · [Trees](#7-trees) · [Records](#8-records) · [Website](#9-website) · [Costs](#10-costs-and-spending) · [Run and verify](#11-run-and-verify) · [Known limits](#12-known-limits) · [Settings](#13-settings-checked-by-a-test) · [Which document to trust](#14-which-document-to-trust)

## 1. Map

```mermaid
flowchart LR
    UI["Website<br/>web/"] --> API["Web server<br/>pipeline/web/"]
    API -->|"starts a job"| KG["Graph worker<br/>scripts/run_experiment.py"]
    CLI["Command line"] --> KG
    CLI --> TREE["Tree worker<br/>scripts/run_tree_experiment.py"]
    KG --> RUN["Labeling runner<br/>pipeline/runner.py"]
    RUN --> J["Judges<br/>pipeline/providers/"]
    KG --> S["Drafter and gate<br/>pipeline/experiment/"]
    TREE --> S
    TREE --> R["Decisions routers<br/>pipeline/tree/answers.py"]
    S --> REC["Run records<br/>data/ and policy-graph/"]
```

The web server reads the run records back for the site's history, audit and graph views.

| Role | Who does it now | What it decides |
| --- | --- | --- |
| Judges | GPT-6 Luna (low), Gemini 3.5 Flash-Lite, Claude Haiku 5.5 (low) | A label for each image, with a confidence and a short visible cue |
| Panel | Code, by majority | One label per image. Without a majority there is no decision. |
| Drafter | GPT-6.3 Astra (medium, high in the [growth studies](#studies)) | The wording of one proposed rule. It never scores anything. |
| Gate | Code (`recall_fpr_rule`) | Whether the rule is kept |
| Router (trees only) | GPT-6 Luna or Gemini Decision 2, through a Decisions API | Answers to the tree's questions. Code turns the answers into a label. |
| People | Reviewers and the policy owner | Reference labels, and whether anything is released |

Both workers share the gate and the split plans, so a graph and a tree can be compared on the same images under the same rule. A graph can also grow with [a Decisions model as its judge](#decision-judges).

## 2. Image sets

| Set | Field in the plan | Used for | Who sees it |
| --- | --- | --- | --- |
| Training | `fit_ids` | Finding mistakes and screening drafts | Judges and drafter |
| Validation (the gate) | `gate_ids` | Keeping or rejecting each rule. The same images every step. | Judges only |
| Benchmark | `validation_ids` | One final reading of a frozen policy | Nobody during development |

The benchmark's field name is historical. In conversation, "validation" always means the gate set.

A **split plan** is a JSON file that fixes the three lists for one dataset and seed. Its fingerprint is a SHA-256 over the dataset, the seed and the three sorted lists (`plan_fingerprint` in [`split_plan.py`](../pipeline/experiment/split_plan.py)). Live growth needs a plan marked `development_only`, and loading one with benchmark scoring turned on is an error.

The two hosted studies use private plans built by [`strict_role_plan.py`](../scripts/strict_role_plan.py). That script also excludes any image that had a conflicting role in an earlier run.

| | GenAI images | MNIST digits |
| --- | ---: | ---: |
| Training images | 80 | 200 |
| Validation images | 200 (100 AI, 100 real) | 200 (20 per digit) |
| Seed | 42 | 42 |
| Steps × images per step | **5 × 16**, 4 × 20 or 2 × 40 | **5 × 40** or 10 × 20 |

The plans for the [agreed studies](#studies) come from [`build_large_validation.py`](../scripts/build_large_validation.py), for GenAI and MNIST alike:

| Set | Images | Drawn from |
| --- | ---: | --- |
| Training | 1,920 for the growth studies, 400 in the baseline's plans | Earlier development images, then images no run has used |
| Validation | 1,000 | Images no run has used. The growth studies keep the baseline's, so its scores still compare |
| Final | 1,000 | Images no run has used, read once after growth |

Validation images choose the rules, so a score on them flatters the result. The final images take the validation role in a second plan, which lets the usual scripts read them. The new GenAI images exclude every image in a known manifest and any near-duplicate, and are balanced over source and class. The sealed benchmark is unchanged. `--second-final N` draws one more final set for the same training images, for a policy that grows after the first one was read. With `--final-name third` it makes another after that. No two final sets share an image.

Photos of newer generators come in pairs, an AI picture made after a real one. [`build_photo_pairs.py`](../scripts/build_photo_pairs.py) draws training, validation and final sets from such pairs. Both pictures of a pair have the same shape, get the same size, and go to the same set. A generator named with `--unseen` stays out of the training and validation photos and forms a final set of its own. The manifest names the pair of every photo (`pair`). `--second-final 2500` draws one more final set later, from pairs that are in no set yet, for the same training photos.

<a id="plan-part"></a>A model on a card of your own can be too slow for all these images. [`build_plan_part.py`](../scripts/build_plan_part.py) takes a part of a study's private plan for it. Every image keeps its role, each class gives the same share, and the name of the part fixes the draw. Images can be left out of it (`--leave-out`), for example those that a graph shows as examples. Final images can be drawn first and frozen that way. Later they go with the training images on which the policy grew (`--grown-on`). Nothing replaces a plan that exists.

<a id="practice-plan"></a>A way of asking can be tried out on training images alone, so that no validation image is used up. [`build_practice_plan.py`](../scripts/build_practice_plan.py) draws a set for that, with every label equally often, in two halves that learn from each other. `--leave-out` names images that it must not take, for example those that a model has read before. The plan says that all of them are training images, so nothing found on it counts as a check.

<a id="more-digits"></a>A growth run that needs more digits than MNIST has left can take some of the 50,000 that MNIST left out. [`build_more_digits.py`](../scripts/build_more_digits.py) draws them from the test files of [QMNIST](https://github.com/facebookresearch/qmnist) and adds them to a plan as training and validation digits. It never draws MNIST's own test digits, which come first in these files, or a digit that `--leave-out` names. All new digits of one writer get the same role. The final plan keeps its final digits and learns which digits train now. The labeled digits among which a [second look](#look-again) finds similar ones come from a plan of their own (`memory`), so they stay as they are.

A third dataset, `Flagged_Digits`, belongs to the [hidden-rule test](graph-vs-tree-rule.md#the-hidden-rule-test), which the owner dropped on 22 December. No study in the list uses it. Its records stay readable, and [`build_hidden_rule.py`](../scripts/build_hidden_rule.py) made its image sets.

Bold marks the default. `development_batches` shuffles the training list once and cuts it into steps, so no training image repeats and two steps of 20 cover the same images as one step of 40.

## 3. Policy versions

A graph policy is a folder, `policy-graph/<dataset>/<version>/`. It holds one Markdown file per node plus `edges.json`.

**Step 0 is `v0.0`: one node, no edges and no rules.**

| Dataset | Question sent to the judges |
| --- | --- |
| GenAI | Is this image AI-generated (made by a generative image model) rather than a real photograph? |
| MNIST | Review the image and return the digit in the image (0–9). |

Both come from one place in the code (`GENAI_QUESTION` and `MNIST_QUESTION` in [`kg_label.py`](../pipeline/providers/kg_label.py)). The judges, the first question of a tree and the Decisions models get the same words. A Decisions model also gets the same request around them, whether the question stands alone or opens a tree (`_direct_question` in [`answers.py`](../pipeline/tree/answers.py)). For photos that holds since 23 December 2026. Before, a tree sent another opening sentence, and [that alone moved the score](../EXPERIMENTS.md#the-new-photo-tree--23-december-2026).

A kept rule adds one node under the root: `GA.learned.rule_001` for GenAI, `MD.learned.rule_001` for MNIST. Digit runs before 23:00 UTC on 22 December could only learn a boundary between two digits, named like `MD.boundary.4_vs_9`. With [`--clusters`](#clusters) several rules can join in one step, below nodes like `GA.learned.cluster_001`. With [`--themes`](#themes) a rule stands below a theme like `GA.learned.theme_001`, and links join it to other nodes. The new version is named `v<run>.<step>`, so `v23.2` would be the rule kept in step 2 of run 23. Old versions are never edited.

**A live graph run can only start from the unmodified `v0.0`.** The worker compares the seed files with the template in code and refuses anything else, including an earlier kept version. Runs are therefore not chained. An older version can be named only in an offline rehearsal. `v0.1` is an AI draft from round one, kept for its records.

## 4. Judges

**The prompt.** With `kg-brief-v1` ([`kg_label.py`](../pipeline/providers/kg_label.py)) the user message is the question alone. Once rules are kept, a "Rules" list with one line per rule follows it. With [`--themes`](#themes) this list is sorted by theme. Node names, headers, votes and draft notes are never sent. The answer format is fixed in the system message and response schema: a label, a confidence in that label and one short visible reason, stored up to 25 tokens. `GET /api/policy/render` with `render=judge` returns exactly this text for any version grown from the question alone, and the Prompt lab shows it. `kg-brief-label-v1` is the same prompt with the label alone in the answer. With `--short-trials` it ranks drafts, where thousands of answers are compared and none decides.

**The request.** Each judge gets up to ten images per request, in an order that mixes the classes. A 200-image reading is 20 requests per judge, or 60 for the panel. With one image per request (`--batch-size 1`) the image comes first and the question with its rules after it (`picture_first` in [`runner.py`](../pipeline/runner.py)). Every provider then gets the same request, word for word: the fixed instruction as the system text, the image, the question. Until 31 December 2026 Google's models got the instruction after the image, in one text with the question. With several images they still get it in front of the question. Haiku reads photos [much better one at a time](graph-vs-tree-rule.md#photos-one-per-request). That the image comes first was set from Haiku's answers alone, and it [can hold back the models of other companies](../EXPERIMENTS.md#no-ranking-of-companies). Images are never cropped. GenAI images are reduced to at most 1,024 pixels on the longest side. A digit has 28 x 28 pixels, which is one single token for some models. Every model gets it at 280 x 280, enlarged right before it is sent (`DIGIT_SENT_PX` in [`image_prep.py`](../pipeline/labeling/image_prep.py)). That is one fixed rule for all MNIST work, not a setting. [Why, and what it does to each model](image-size.md). Digit scores from before 23 December 2026, 05:00 UTC, are for smaller pictures, so do not pool them with later ones. Each provider has its own set of parallel workers, so a slow provider does not hold up the others.

**The answer.** Replies are matched to images by temporary ID. A live run stops the reading if any vote is duplicated, outside the label list or without a confidence and reason (`_check_live_votes`). An unreadable reply is asked for once more. If a provider refuses a group because of one photo, the group is split until that photo is alone, so the others keep their answers. One judge may leave out up to 2% of the images, or three in a small set (`exp.allowed_unanswered`). Those images stay in the set without that judge's vote. More than that fails the reading, and it never scores a rule. A digit is not counted here if the answer of a model on a card of your own [was cut off](#cut-off). A paid reading that failed starts again after a pause, [twice at most](#studies). Batched judges never reuse saved answers. Providers may still reuse the shared start of the prompt at a lower price, which changes the cost and not the vote.

**The vote.** The panel's label is the most common one. A tie is no decision: it counts as a miss for the true class and as a false alarm for no class. The site shows the panel's score that way for every run that stored it on all validation images. Older runs show it on the images the panel decided, and say so. A judge that gives nearly the same label to a whole batch (at least 90% of ten or more votes) is flagged. The gate keeps the same judges for the whole run, fixed at the starting reading, so a flag on a later training batch cannot change who is counted.

**Why Gemini 3.5 Flash-Lite.** It became the standard Gemini judge on 22 December. On the same 200 GenAI validation images, read twice each, it flagged 9.5% of real photos against 19.5% for 3.1 Flash-Lite, and caught 82% of AI images against 84.5% ([data](cold-start.md#gemini-flash-lite-on-the-simple-base-prompt)). Earlier runs used 3.1 and keep that label in their records. Do not pool scores from the two.

<a id="decision-judges"></a>**A Decisions model as the judge.** A graph or a tree can also grow from the mistakes of a model that decides and does not write: OpenAI's `decisions/gpt-6-luna`, Google's `decisions/gemini-decision-2`, or an open model on a server of your own, `decisions/local/<name>` ([`decisions_labeler.py`](../pipeline/providers/decisions_labeler.py)). **No real model has been asked this way yet.** The code is tested, and a whole study ran against a stand-in server.

- **What it answers.** A probability for every label, and no reason. The label is its own choice, and the confidence is the probability of that label. The vote keeps all of them as `probabilities`. The site shows them where other judges have their reason, and the drafter gets them in place of a reason.
- **One image per request** (`--batch-size 1`). Google's service and open models need this. First come the labeled pictures of the graph, each under its right answer, then the image, then the question with the rules. Without labeled pictures that is the request of `run_zero_shot_baseline.py --policy-dir`.
- **Several images per request,** at OpenAI only. The rules and the labeled pictures stand once in front, and each image has a question of its own. OpenAI keeps the part in front from one request to the next, at a tenth of the price. [Its guide](https://developers.openai.com/api/docs/guides/decisions) says that independent questions go into one request, but it does not say that the images there leave each other's answers alone. So chance is counted by the request, as with the other judges.
- **A run keeps to one form.** The form can change the answers: on 999 newer photos Luna Decisions got 78.7% right with 25 per request and [72.4% with one](../HANDOFF.md#haiku-pairings-on-ai-photos).
- **An open model** is asked in OpenAI's format. `RUSH_LOCAL_DECISIONS_URL` holds one address for all of them, or one for each graphics card: `name=http://<address>:8001/v1,other=http://<address>:8002/v1`. Without it the program asks [LM Studio](https://lmstudio.ai/docs/developer/openai-compat/decisions) on the same machine. LM Studio runs on llama.cpp, which takes eight pictures in such a request, the image itself included. So there a graph may show seven (`--max-pictures 7`). Two of these models work side by side. Their answers cost nothing on record, and they never get the key of a paid service. How many requests each gets at once, and what happens when its server is away, is the same as [for a chat model there](#own-card).
- <a id="decision-tree"></a>**A tree's questions** go to an open model too, with `--question-shape alone`: one image and one question in each request, the image first. That is the request it gets for a graph, with the question in the place of the rules. A probability of one half or more means yes. The model walks down the tree like any other judge, and the end of its path is the label. The writer of the next question sees its probabilities, because there is no reason to see (`judge_output_note` in [`drafter.py`](../pipeline/tree/drafter.py)). For digits the tree starts from the model's own reading of the starting question (`--root-answers`), which a study makes in its first step. Where a tree [grows for all pairs of labels at once](#pair-growth), the labeled pictures stand in front of the image. The two hosted services need no particular shape.
- **What is not there.** In any other question shape an open model cannot read a tree, and the program says so before it starts. `--short-trials` is refused, because there is no reason to leave out. On photos `--clusters` finds two clusters at most, because it divides them further by the judges' words.

A study in which an open model grows a graph from labeled pictures alone. No model writes rules, so nothing is paid. It needs the owner's word like any other, because only one model labels. The plans and the names in `<>` are to be filled in:

```json
{"id": "mnist-own-graph", "title": "Digits: an open model grows its own graph",
 "asks": "Does its graph beat as many labeled digits that were chosen more simply?",
 "fewer_labelers": "<the owner's words>", "estimate_usd": 0, "per_request": 1,
 "steps": [
  {"kind": "judges", "id": "start", "area": "MNIST_Digits", "plan": "<digits>.validation.json",
   "title": "It answers the simple question three times", "models": ["decisions/local/<name>"], "readings": 3},
  {"kind": "graph", "id": "graph", "area": "MNIST_Digits", "plan": "<digits>.validation.json",
   "title": "It grows a graph of labeled digits", "models": ["decisions/local/<name>"], "start": "start",
   "options": ["--writers", "0", "--example-pictures", "2", "--rules-by-example", "12",
               "--surest-mistakes", "--max-pictures", "12"]},
  {"kind": "final", "area": "MNIST_Digits", "plan": "<digits>.final.json",
   "title": "It reads fresh digits, with the graph and with as many other pictures",
   "policies": {"graph": "graph"}, "tune": "start",
   "options": ["--primary", "decisions/local/<name>", "--judges", "decisions/local/<name>", "--apis", "",
               "--picture-controls", "8"]}]}
```

<a id="own-card"></a>**A chat model on a card of your own as the judge.** A chat model that runs in LM Studio can be the one that learns as well: one of the registry, such as `local/qwen4-35b-a3b-low`, or [one from a private file](#own-models). `RUSH_LOCAL_BASE_URL` holds the address of the server. The model gets the brief questions of the hosted judges and answers them with a confidence and a short reason, so all else on this page holds for it too. **No real model has grown a graph or a tree this way yet.** Whole studies ran against a stand-in server. The first of them is the study above with this name in place of `decisions/local/<name>`, and with `"at_once": 4`.

- **One image per request** (`--batch-size 1`), as every model on a card of your own.
- <a id="own-models"></a>**A model that this repository does not name.** `local-notes/models.json` can hold more chat models. Git ignores that folder. `RUSH_OWN_MODELS` names another file, and an empty value none. Every program then knows them, and no file of the repository lists them (`own_models` in [`registry.py`](../pipeline/providers/registry.py)). An entry looks like this:

  ```json
  {"local/photos-a": {"model": "<its name on the server>", "max_completion_tokens": 2048,
                      "system_line": "<a line in front of every system prompt>"}}
  ```

  - The id is free, starts with `local/` and is what the site shows. So choose one that may be seen.
  - `max_completion_tokens` is 4,000 if the entry does not say. `reasoning_effort` goes along as for the other models, and nothing is sent if it is left out.
  - `system_line` is for models that turn their thinking down only when they read it there. It stands in front of the prompt that every other judge gets, for the simple question, a graph and a tree alike.
  - The record of a run keeps these settings under `own_models`, with a fingerprint in place of the server's name for the model. Answers given with other settings, or by another model under the same id, are not taken over.
  - A file with a mistake adds no model and says what is wrong. The site keeps running, and a run that asks for the model does not start.
- **Requests at once.** One, unless the study says `at_once`, or the machine `RUSH_LOCAL_AT_ONCE`. LM Studio reads [as many side by side as the model was loaded for](https://lmstudio.ai/docs/app/advanced/parallel-requests), four by default. Readings that run side by side share this number, but each has at least one, so a few requests can wait in line there.
- **Thinking.** The end of the name says how much. `local/qwen4-35b-a3b-low` thinks a little, and `local/qwen4-35b-a3b` does not. From 1 January 2027 a baseline is read [without thinking](COORDINATION.md#baseline-request), so it takes the second one. Until then a little thinking was the owner's choice for labels.
- **Temperature.** It gets the 0.1 that the run's record names, for the questions of a tree too. Until 26 December none was sent, and a setting on the server decided. With thinking, Qwen 4's own setting is [1.0](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B). That is too much here, because growth compares two readings of the same image.
- **The longest answer.** `local/qwen4-35b-a3b-low` may use 2,048 tokens for one answer, the thinking included. A digit takes it [about 200](../HANDOFF.md#qwen-4-on-two-3090s). A study sets another limit with `max_tokens`, and a machine with `RUSH_LOCAL_MAX_TOKENS`. The records then name it. A lower limit saves time on the images that the model thinks about longest, and costs some of their answers. So a comparison needs one limit throughout: answers given under another one are not taken over, and a stopped study does not go on with another one. The request to the server says `max_tokens` too. [LM Studio's list](https://lmstudio.ai/docs/developer/openai-compat/chat-completions) has that name and not the newer one of OpenAI, `max_completion_tokens`.
- <a id="cut-off"></a>**An answer that was cut off** at this limit counts as wrong. It is not asked for again. Otherwise the pictures that make the model think longest would get the most tries. A paid model is asked once more, so a comparison of both [takes the first reply of each](COORDINATION.md#baseline-request).
  - *Digits.* Any number of answers may be cut off. So a rule whose pictures make the model think too long does not stop the run. It loses its trial, its check or the gate.
  - *Photos and other yes/no questions.* Here they fall under the 2% for missing answers, except in the final reading. The gate takes a missing answer for a no, so it could not see what they cost. With `--gate-basis common` that is so for digits too, and they get the same limit.
  - *Trees.* A digit that was cut off in the starting reading is wrong here too, and any number of them may be. It reaches no leaf, so no question is asked about it. A yes/no question that was cut off goes the way that most images went at its branch, like every question without an answer.
  - *Too many.* If more than half of the starting reading, or of a reading in a judges' step or a final reading, is cut off or stays unreadable, the run ends and says so.
- <a id="sure-by"></a>**How sure it was.** `--surest-mistakes` goes by the confidence that the model states. With `--sure-by thinking` it goes by the length of the thought instead: the mistake with the shortest one counts as the surest (`sureness` in [`rule_pool.py`](../pipeline/experiment/rule_pool.py)). Every vote holds that length as `reasoning_tokens`, as the server reports it. If it reports none, the run ends and says so. The final reading finds its simplest set the same way. This is for one judge that thinks on a card of your own. No growth run has compared the two measures.
- <a id="own-card-tree"></a>**A tree.** Grow it with `--question-shape alone`, as in the last digit round. The model then gets each question in the same request as a hosted judge: the image, then the question. With `--short-answers` it says yes or no alone. In the other shapes a hosted judge gets ten images at once, and a model on a card of your own is asked in the older way, with one image and the bare question. Luna read worse that way.
- <a id="own-card-form"></a>**Its replies.** Anthropic and Google hold a model to the form of the answer. LM Studio does not take OpenAI's setting for bare JSON, so there the form is up to the model. Qwen 4 without thinking missed it in one of five replies about a digit.
  - Thoughts, a code block or a sentence around the answer are left out (`only_json` in [`openai_client.py`](../pipeline/providers/openai_client.py)).
  - With one image per request an answer also counts without the frame around it, with another name for the image or none, and with its confidence in quotes. A part may also come under a name like `predicted_label` or `confidence_score`, if only one field can be meant. If a brace or a comma is missing or too many, each field is looked up by its name. Where only the label is asked for, the bare word is enough (`only_item`). The run keeps the whole reply in `llm_outputs.jsonl`, under `reply`, whenever it is anything but the JSON that was asked for. Thoughts and a code block do not count as more (`as_asked`).
  - This holds for every chat model on a card of your own, for digits and photos, for the simple question, a graph and a tree. A decision model such as Jev answers in fields and not in text, so there is nothing to put in order.
  - An answer that lacks a part counts as none, and so does a reply that only mentions a label or that gives two answers: two items, "5 or 6" in one field, or one label beside the list of items and another one in it. The whole reply is kept then too, so that one can see why: in the run's `errors.jsonl` under `reply`, and for a question of a tree in its `answers.jsonl` as the reason.
- <a id="own-card-tries"></a>**One retry, then the answer counts as wrong.** A reply is first put in order, see above. If no answer can be read in it even then, the same request goes out once more, in the same run (`ask_again`). That is all, for the simple question, a graph, a question of a tree and every reading of a study: two requests at most. Nobody asks again because an answer is wrong. An answer that stays unreadable is treated like [one that was cut off](#cut-off), which gets no second try at all (`given_up` in [`stored_answers.py`](../pipeline/stored_answers.py)). It is counted by its reason and kept with the model's words in `errors.jsonl`. A run that takes over earlier answers takes these over too and asks nothing. A request that never reached the server, as when it is away, is no try: the image is missing and is asked for again. `costs.jsonl` has a line for every reply, with the words of those that gave no answer, so the number of tries can be checked for each image.
- <a id="scan-answers"></a>**Look for trouble.** `python -m scripts.scan_answers <study>` counts for every reading of a study how many replies it took, how many answers had to be put in order and in what way, and how many images have no answer and why: cut off, unreadable, empty or never arrived. It shows the words. It reads every reply that was put in order once more with today's reader and names those that it would refuse. It never says how many answers were right, so it can look at a study whose scores nobody may see yet. For any model, also a hosted one.
- <a id="count-answers"></a>**Count.** `python -m scripts.count_answers <study> --plans <folder with its plans>` says how often a model was right in the judges' steps of a study: each reading with its 95% range, the kinds of mistakes, how many of them last if the question was read three times, and what every other way to ask repaired and spoiled on the same images. It also shows what the model's own confidence would find. `--beside <study>` adds an earlier study that asked the same question about the same images. It counts a study only when it has completed, asks no model and writes nothing.
- **A server that is away.** One that is just starting gets half a minute. After that no image waits for it again: each gets one try, and for 30 seconds none at all if no machine took the request (`OwnServer` in [`retries.py`](../pipeline/providers/retries.py)). The reading then fails and [starts again after a pause](#studies), twice at most.
- **Time.** On two RTX 3090s Qwen 4 reads a digit in [2 seconds, and with twelve examples in 3](../HANDOFF.md#qwen-4-on-two-3090s). The study that ran against the stand-in server had 300 training, 200 validation and 400 fresh digits and asked for 7,966 answers: 1,500 at the start, 1,666 in two rounds of growth and 4,800 in the final reading. Qwen 4 would need about six hours for them. Each set drawn by chance reads the fresh digits once more, so `--picture-controls` is the first number to lower.
- **What is not there.** The form on the site offers neither these models nor any Decisions model for growth. A study does.

## 5. One step

```mermaid
flowchart TD
    A["Label the training batch<br/>with the current policy"] --> B["Choose up to 10 mistakes<br/>and 5 correct images"]
    B --> C["Drafter writes one rule"]
    C --> D{"Valid format?"}
    D -->|"yes"| E{"Better on the<br/>training batch?"}
    D -->|"no"| X{"Second attempt<br/>left?"}
    E -->|"no"| X
    X -->|"yes, with feedback"| C
    X -->|"no"| Z["Keep the current policy"]
    E -->|"yes"| F["Read all 200 validation images<br/>with the new rule"]
    F --> H["Read changed images twice more<br/>under both policies"]
    H --> I{"Gate passes?"}
    I -->|"no"| Z
    I -->|"yes"| K["Save the new version"]
```

1. **Label.** The panel reads the training batch with the current policy.
2. **Choose examples.** `majority_first` puts images where most judges agreed on the same wrong label first, then other disagreements. Up to ten of these go to the drafter with up to five images the panel got right. The growth studies have [many writers](#many-writers) instead.
3. **Draft.** The drafter sees those images with their reference labels, votes, confidences and reasons, the current validation rates, and the outcome of earlier steps in this run. It never sees a validation image. It returns four short fields: a title, a summary, a rule of at most 60 words, and the label the rule speaks for, or `several`. Its instructions are the same text in every area, with the area's question filled in, and name no cue to look for ([`rule_writer.py`](../pipeline/experiment/rule_writer.py)).
4. **Check the format.** Code rejects rules that mention file details, image size or shape, watermarks, dataset or image IDs, or scores, because those describe the files and not the picture. The drafter is told which word was the problem and answers again. Three refused replies use up one draft. Code also writes the node's header and link, so the drafter cannot change the graph's structure.
5. **Screen on training.** The panel relabels the same batch with the rule added. It must fix more images than it breaks, improve recall or FPR, and keep both within tolerance. A failed draft goes back once, with the reason. With `--redraft-images N` the drafter also sees up to N training images that its draft broke.
6. **Validate.** The panel reads the validation images with the rule added, and the gate decides.
7. **Record.** Kept or not, the step stores the rule, the votes, the changed images, the reason and the cost.

<a id="many-writers"></a>**Many writers at once.** `--writers 12` replaces steps 2 to 5, in both arms. It is on in the growth studies ([why, and what each arm does](graph-vs-tree-rule.md#how-both-arms-grow)).

- **Two halves.** Every other request of training images is there to look at (`half_to_look_at`). With one image per request it is every other ten. Writers see only these. The other half checks what they wrote. All training images are read in the first step. A graph reads them all again after a kept rule ([why](#first-reading)).
- **Sheets.** A kind of mistake is a pair of labels, the reader's and the true one, and in a tree also a branch. Each writer gets one kind with up to 8 of its mistakes, 8 right answers with the reader's label and 8 with the true label. `share_out` gives a kind sheets in proportion to its mistakes and to how few it had so far ([`question_pool.py`](../pipeline/tree/question_pool.py), used by both arms). Every other sheet of a kind builds on an earlier find, the one that fixes most for what it breaks. The graph's writer gets a rule with mistakes it set right and right answers it turned wrong (`to_improve`). The tree's writer gets the images on one side of a stored question and writes the one that comes below it (`to_build_on`).
- **Trying out.** For the graph, the judges read each rule on the requests that hold a mistake it should fix, and on others up to a third of the half ([`rule_pool.py`](../pipeline/experiment/rule_pool.py)). `--trial-part 5` makes that a fifth. For the tree, the reader answers each question on its branch and on the branches with the true label. With `--short-trials` the judges name the label alone here. For the graph they then also do so once per policy without a new rule, so a rule is not blamed for what the form changes. The digits use it, the photos do not ([the test](../EXPERIMENTS.md#ranking-drafts-by-the-label-alone--23-december-2026)). `--pool-min-net 3` is the score a draft needs for a full check.
- **The check.** Up to three drafts per step (`--draft-attempts 3`, `--refine-rounds 2`) are checked on the other half, the best first. The graph's check counts the answers that change to or from the label the rule speaks for (`about` in the record), and all changes together must gain as well. A rule that names several labels answers for the true label of the mistakes it was written for. In the tree, two questions that only help together are checked as one change (`from_pool.after` names the first). What yes and no predict comes from the first half (`gives` in `question_pool.Place`), so the other half only tests it. After a refusal at a branch its next question must be twice as good as one elsewhere, after two refusals three times. A refused question comes back there or further down only if another question makes it set three more images right than it did (`refused` in `question_pool.ranked`), and a refused pair does not come back in reverse order. At most two questions may wait on the way to one branch (`MAX_WAITING`).
- **Example pictures.** With `--example-pictures 2` the judges see a graph's rule together with four labeled training images from its writer's sheet: two mistakes with their true label and two right answers. The node lists them under `canonical_examples`, each as a label and a file, and every judge gets them in front of the images to label. `--rules-by-example 12` adds twelve drafts a round that need no writer: six pairs, which show both labels of one kind of mistake, and six sets of twelve mistakes, two each of six kinds, or six each where there are only two kinds (`by_example` and `a_set` in `rule_pool.py`). They only show. Their text is the fixed line `kg_label.BY_EXAMPLE`, which never reaches a judge, so a policy of such rules sends the starting question alone. For a set every changed answer counts, and its `label` in the record is `several`. After a kept rule new ones are drawn from what is still wrong, and only written rules are tried out again. A trial leaves out the rule's own pictures. `mnist-round-4` uses this. On photos such pictures only made Haiku say "AI" more often, so the photo studies in which Haiku learns have none. They do help Claude Sonnet 5.6. A Decisions model sees them [as a judge](#decision-judges), not as one of the `--apis` of a final reading.
- **The simplest set, and a fixed number of pictures.** With `--surest-mistakes` one of the sets shows the mistakes that the judge was surest of, one for each label in turn (`the_surest` in `rule_pool.py`). This is the simplest way to choose pictures, and on 26 December [a graph did no better](../HANDOFF.md#example-pictures-against-a-simpler-choice). It takes the place of the last set, so a round costs the same. How sure the judge was is what it says itself, or with `--sure-by thinking` [how short it thought](#sure-by). `--max-pictures 12` keeps the whole graph at twelve pictures, however many rules it has. New rules get the room that is left. Then the graph can be compared with as many pictures that were chosen more simply, and a small model gets no more than it takes. No run has used either option.
- **Growing without a writer.** With `--writers 0` and `--rules-by-example` every draft comes from the program: labeled images, and with `--rules-by-count` lines about how sure the judge must be. No drafter is asked. `genai-pairs-2` grows like this.
- **Images in pairs.** If the manifest names pairs and each image has a request of its own, both images of a pair are in the same half. A mistake is then shown together with the other image of its pair, if the judges got that one right (`_partners` in `run_experiment.py`, `beside` in `rule_pool.py`).
- **How sure the judge must be.** Some drafts need no writer, because the training answers already show what they would do. With `--rules-by-count` the graph's pool also gets rules like "Choose gen_ai unless you are at least 80% sure that the image is not_gen_ai.", for 60, 70, 80 and 90% and for both labels, wherever such a line would set more training answers right than wrong (`by_count` in `rule_pool.py`). The judge reads the rule and answers itself, and the draft passes the same trial, check and gate as a written one. The tree gets the same line as a question of its pool with `--split-on-confidence`: "Was the judge at least 80% sure of its first answer?" The first answer settles it, so it needs no call ([`first_answer.py`](../pipeline/tree/first_answer.py)), and chance is counted by the request of that first answer (`--per-request`). `genai-pairs` uses both, for one judge and a yes/no question.
- **A second reader in the tree.** With `--second-reader-votes` the pool also gets questions about another model that has answered the simple question on the same images: "Is Claude Opus 5.6 at least 50% sure that the image is gen_ai?", for 50 to 90% of one label and 60 to 90% of the other. They join in the first step in which no question about the judge itself is worth a check, because those are free, and before any writer is asked. They pass the same check and gate. Growth itself asks nobody, and in use the second model is only needed for the images that reach such a question. The answers carry the source `second reader`, and the run's `notes` name the model. With `--idle-rounds 0` no writer is asked at all. For one judge and a yes/no question.
- **The end.** After five rounds of new drafts in a row without a kept one (`--idle-rounds`, three in `genai-pairs`, two in `genai-pairs-2`), or when no kind of mistake has two mistakes left, growth ends. `growth_stopped` in the record says which.
- **On record.** `pool` in the run lists every draft with its score and what became of it. `cycles[k].pool.sheets` has what each writer saw. A step without a new round of writers has no sheets.

<a id="themes"></a>**A graph with themes and links.** With `--themes` a step still makes one change, and the writer says which of three kinds it is ([`graph_themes.py`](../pipeline/experiment/graph_themes.py)). Without it every rule hangs on the question, and the judges read all of them as one list. The setting is off by default. It has gone through whole runs with made-up answers, and **no real run has used it yet**.

| Change | What joins the graph | Its link |
| --- | --- | --- |
| `finding` | A new rule under a theme | On digits `confused_with`, to the digit that this one gets mixed up with |
| `exception` | A case in which one rule misleads, under the same theme | `exception_to`, to that rule |
| `split` | One rule gets a narrower text, and a new rule beside it takes the other part | `boundary_with`, to the narrower rule |

- **Themes.** A theme is a heading for the rules below it, in a small file of its own. Digits have ten from the start, one for each label, and the writer picks one of them. For a yes/no question the writer names the theme, in one to four plain words. The instructions name none and say nothing about what to look for. A theme gets its file together with its first rule, so `v0.0` stays as it is, and a graph without rules is exactly the simple question.
- **What the judges read.** The question, and then the whole graph, theme by theme, with each exception right below the rule that it limits. No sentence tells them how to use it. With made-up rules:

  ```text
  Review the image and return the digit in the image (0–9).

  Rules
  Digit 9:
  - 9 or 4: A closed loop at the top means 9.
    - Exception: A pen that slips can close the top of a 4.
  ```

- **Checks.** The same as without the setting. A change has at most three files: a rule with its theme and, on digits, the theme that it is linked to. A reply that does not fit the graph, such as an exception to a rule that does not exist, is refused with the reason and asked for again. An exception cannot have exceptions of its own.
- **Goes only with** the start from `v0.0` and one writer per step, so not with `--writers` or `--rules-by-example`.
- **On record.** The run has `themes`. `cycles[k].rule_focus` has the `kind` of change, its `theme` and, with `of`, the rule that it limits or narrows. `learned` has the rules alone, each with its theme, because a heading is nothing that was learned. The Prompt lab draws the themes and sorts its list like the text of the judges.

<a id="clusters"></a>**A graph that grows in several places at once.** With `--clusters 8` a graph with many writers can keep up to eight rules in one step, sorted into groups for different kinds of mistakes ([`rule_clusters.py`](../pipeline/experiment/rule_clusters.py)). Without it a step keeps one rule at most, and every rule stands right below the root. The setting is off by default, and **no run has used it yet** ([why it was built](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026)). To switch it on, add `"--clusters", "8"` to the `options` of a graph step in a new study.

- **Clusters.** The lasting mistakes of a step are sorted into up to eight clusters. A cluster is one kind of mistake: images with one true label that the judges give another. If there are more kinds, those with the most mistakes for each draft they had come first, so the smaller ones take turns. If there are fewer, as with photos, the largest cluster is divided by a word of the judges' own short reasons, again and again. Decisions models give no reasons, so there it stays whole. The program takes the word that divides it most evenly, with at least eight mistakes on each side, so nobody names a cue. Every cluster gets a draft before one gets a second, so `--writers` or `--rules-by-example` must be at least as many as the clusters. The pictures of one draft show mistakes of one cluster, and sets of several kinds are not drawn.
- **Nodes.** A cluster gets a node with its first kept rule, such as "9 read as 4", and a divided one a node below that, such as "gen_ai read as not_gen_ai (lighting)". Its rules stand below it. These nodes sort the graph for people. The judges read the rules alone, in the order in which they were kept.
- **Trying out.** The first trial counts both ways: the answers that a rule turns to its own label and those that it turns away from it. Without the setting it counts only the first.
- **The check.** Up to eight drafts are checked at the same time, each by itself, whatever `--draft-attempts` says. They have to set different mistakes right: a mistake counts for the best draft that repairs it, and every other one must still come to `--pool-min-net`. They share one limit for chance (`shared_level`, after Benjamini and Hochberg). Those that pass are read together once more. If they gain more together than the best one alone, they go to validation as one change. Otherwise the best one goes.
- **Validation** is the same gate. If it refuses a group, the best rule goes there by itself in the next step, with the check that it has already passed. The others stay in the pool.
- **What it trades away.**
  - *Certainty about each rule.* Validation says whether a group helps, not which of its rules does. A rule that does nothing can come along with good ones, and only its own check on training images stands against that. Of the rules that pass this check, up to one in twenty is there by chance, on average (`--screen-alpha 0.05`). One rule at a time also has to show its gain on validation.
  - *Cheap labels.* Every kept rule, with its pictures, goes along with every image from then on, in growth and in use.
  - *Cheap steps.* A step reads the checking half once for every draft and once for the group, in place of stopping at the first draft that passes. In return, several rules share one validation and one new reading of the training images. On the digits of `mnist-round-4` a step with eight drafts in the check would take about 1.8 times as many answers.
  - *Small clusters.* With a high `--pool-min-net` a small cluster can never earn a check. `mnist-round-4` asked for 10, the other studies for 3.
- **On record.** The run has `clusters`, and `cycles[k].pool.clusters` names the clusters of a step with their number of mistakes. A draft in `pool` has its `cluster`. `cycles[k].rule_ids` lists the rules that went to validation. In `draft_screen.screens` each draft has a `rule_id` and the group has `rule_ids`. A rule that validation refused in a group stays `ranked`, and its `tried` says with how many `rules` it was refused.

Another worker grows a graph or a tree for [all pairs of labels at once](#pair-growth), on top of a second look at the images in doubt.

`python -m scripts.growth_funnel --study <id>` prints for a finished graph or tree at which check every draft fell. It only reads the records.

<a id="no-usable-answer"></a>**When a judge gives no usable answer.** The group is asked once more, with the same images in the same order. Answers already given stand. A model on a card of your own [gets no more than that](#own-card-tries), with any method. A tree asks a hosted judge up to three more times for images that are still open (`UNREAD_RETRIES`), and its question always names all images of the request (`kg_label.question_for_each`): Haiku used to answer "In a person's smile, ..." for the one photo it fits and left out the other nine. Gemini refuses a whole request when its filters object to one image, on every try, and those filters cannot be turned off. Such a group is split in halves until the refused image is alone, so its neighbors still get answers. A judge may leave 2% of a pass unanswered, or three images if that is more. Those images are outside its own recall and FPR. More than that ends the reading as failed. `errors.jsonl` keeps the provider's own code for a refusal.

**When something breaks.** If the starting reading, a training batch or a training screen cannot be completed, the run ends as failed. If the drafter's call fails, the step is skipped. If validation of a draft fails, that step is marked failed and the run continues with the current policy. If a provider refuses for billing or access, the run stops and says so.

## 6. The gate

Recall is the share of the positive class that is caught. FPR is the share of other images wrongly flagged. For GenAI the positive class is "AI-generated". For MNIST both rates are averaged over the ten digits, each against the other nine.

A rule is kept only if **all four** checks pass:

| Check | Rule |
| --- | --- |
| Something improves | Recall rises or FPR falls |
| Nothing slips too far | Recall falls by at most 0.03, and FPR rises by at most 0.03 |
| No drift from step 0 | The same limits hold against the starting question, and recall and FPR are not both worse than at the start |
| Not chance | Fixes outnumber losses with a one-sided sign test at p ≤ 0.10. The two growth studies [add up answers](#6-the-gate) and ask for p ≤ 0.05 |

```text
slack      = max(0.03, one image's effect on that rate)
within     = recall_after >= recall_before - recall_slack
             and fpr_after <= fpr_before + fpr_slack
improved   = recall_after > recall_before or fpr_after < fpr_before
anchor_ok  = `within` also holds against step 0,
             and recall and FPR are not both worse than at step 0
flip_ok    = P(at least `fixed` heads in `fixed + broken` fair coin flips) <= 0.10
keep       = improved and within and anchor_ok and flip_ok
```

**Second look at changed images.** Before the rule is applied, every image whose panel result changed between right and wrong is read twice more under both policies, in its original group of ten. Each judge's answer for that image becomes its majority over the three readings. Unchanged images keep their first reading.

**Adding up the readings.** Two readings of the same policy already differ on about 7% of Luna's photo answers, so a majority still lets chance through. `--sum-readings`, on for the MNIST and GenAI growth studies, counts answers instead of images, in both arms:

- **A changed image scores** its right answers with the edit minus those without it. With `--gate-reask 2` that is three readings of each side, so between -3 and 3. The screen on training images needs a total above 0. With `--screen-alpha 0.05` that total must also be more than chance explains, on the images the drafter was not shown. The limit is 0.05 divided by the number of drafts the step has tried. Recall and FPR are then limited at the gate only.
- **The chance check** at the gate replaces the sign test. The scores of images that shared a request are added up first, because judges lean the same way on all ten. If the edit did nothing, each request's total would be as likely up as down. The p value is the share of all ways to set those signs that gain at least as much (one-sided, exact), and the growth studies ask for `--gate-flip-alpha 0.05`.
- **The gate's rates** start from the first reading of step 0 and move by the average change over the readings. So the drift check sees what the kept rules did, and little reading noise.
- <a id="first-reading"></a>**The first reading has to keep to the limits too,** against the policy before and against step 0. It is the only one that covers every image. The average asks again only about images whose answer changed, so harm that falls on other images each time counts for as little as a third in it. In the record it is `first_reading` of the gate's `rule`. This point and the next two are new since 25 December 2026, and no run on record had them ([what was wrong](graph-vs-tree-rule.md#changes-to-this-page)).
- <a id="read-again"></a>**A kept rule is read again, on training and on validation images.** Both checks have a reading under the new policy already, but the rule passed partly because these readings came out high. Next to their luck, later rules would look worse than they are. So the graph uses neither again. The next step reads all training images (`--screen-scope seen`, on in the growth studies). The next rule that gets to the gate first has all validation images read. That costs $0.57 per 1,000 digits or $0.67 per 1,000 photos with all three labelers, and the record has it as `test_run_id` of that step. `tests/test_nothing_rule.py` holds the loop to it: after a kept rule, one that does nothing has to score zero in both checks. A tree needs no such reading, because both sides of its checks share every answer except those to the new question.
- **The rates lose that luck too.** They go on from one kept rule to the next, so a third of the lucky reading would stay in them. When the validation images are read again, the rates move by a third of the difference (`exp.read_again`).
- **The drafter** gets only mistakes that a judge made in every reading of the training batch. The batch is read twice more for this (`repeated_mistakes`). A tree leaf without such a mistake is left alone, and no draft is paid for. `--min-mistakes 9` asks for such mistakes in at least nine requests of ten images, because the chance check counts a request once. The two studies of 22 December asked for eight. With many writers, two such mistakes of one kind are enough for a sheet.

[Why, with a simulation](graph-vs-tree-rule.md#how-both-arms-grow).

**What the chance check asks for:**

| Images broken | Fixes needed to pass | p |
| ---: | ---: | ---: |
| 0 | 4 | 0.063 |
| 1 | 6 | 0.063 |
| 2 | 7 | 0.090 |
| 3 | 9 | 0.073 |
| 4 | 10 | 0.090 |

This is why a strong starting question is hard to improve with 200 images. In GenAI run 21 the question got 195 of 200 right. On that reading, five images were left to fix, so a rule could pass only by fixing at least four of them and breaking none.

**Worked example.** The one rule from run 21 that reached validation fixed four images and broke six. FPR fell by 3 points, which counts as an improvement. Recall fell by 5 points, which is past the limit of 3, and four fixes against six losses is no better than chance (p 0.83). It was dropped.

**Why not F1.** A single F1 score can rise while more real photos are flagged. In trust and safety work that is the costly error, so the two rates are judged separately. F1 is still stored for older plots.

**Starting versus kept.** Run history compares the *first* reading of each policy (`validation_panel`) on the same 200 images. The second looks explain the gate's decision and are not mixed into that comparison. If nothing was kept, the change is zero by construction and nothing is measured again.

## 7. Trees

A tree asks questions one at a time and code follows the answers to a leaf, so the same answers always give the same label ([`model.py`](../pipeline/tree/model.py)). A tree grows as a step of an [agreed study](#studies) or from the command line.

| | GenAI tree | MNIST tree |
| --- | --- | --- |
| First question | The judges' question, word for word | The same. Trees before 23:00 UTC on 22 December asked "Which handwritten digit, 0 to 9, does the image show?" |
| Starting shape | Two leaves | Ten leaves, one per digit |
| Who answers | A Decisions router or an ordinary judge | The same |
| Result so far | Worse than the direct question ([results](RESULTS-2026-12-22.md#5-growing-a-tree-lost-to-asking-the-question-directly)) | Not measured from this start. Only offline rehearsals exist. |

A Decisions API returns a probability for each allowed answer and no written text. A yes/no answer of 0.5 or more takes the "yes" branch.

**Growing a tree.** Each step routes a training batch, picks the leaf with the most mistakes and asks the drafter for up to three yes/no questions. The routers answer them on the training images at that leaf. The question that separates the classes best wins (largest drop in Gini impurity), if each side keeps at least three images and the gain beats shuffled labels at 5%, corrected for the number of questions tried. The split then faces the same gate as a graph rule. By default a tree has at most four levels and 16 leaves, which leaves an MNIST tree six learned splits. The growth studies allow six levels and do not limit the leaves. They have [many writers](#many-writers) and choose the question that sets the most images right.

**A tree that is compared with a graph.** `--training-screen on` gives the tree the graph's rules of growth. It is off by default, and the agreed studies turn it on.

- A question must also pass the graph's check on the training images: over all of them seen so far it fixes more than it breaks, and recall and FPR stay within tolerance.
- The step ends with the first question that passes. The next draft after a failure sees why it failed, and with `--redraft-images N` also pictures of images it broke.
- With a development-only plan, each step reads the same training images as the graph's.
- Questions obey the graph's wording rules. A refused one is asked again in the same way.
- No drafter gets a list of example cues, in any area.
- `--contrast-pairs 8` shows eight pairs, whatever the number of classes: a mistake and a right answer from the same leaf.
- `--sum-readings` counts changes as in [section 6](#6-the-gate). A tree read by a chat judge needs that judge's further answers to the simple question for this (`--root-answers-again`, once per further reading). A Decisions model answers it again in the run.

**A deeper tree.** The growth studies use the first two of these. The other two belong to the loop of 22 December, with one writer at a time:

- `--waiting-questions`: a question whose two branches predict the same label changes no answer yet. It stays in the tree until a question below it changes one, and the gate then decides on both. In the record such a step has the status `stacked`. If both branches agree on a label other than the branch's own, the question is refused, because it only renames the branch.
- `--question-shape judge`: a chat judge reads ten images per request with the judges' instructions, one question at a time, and gives an answer, a confidence and a short reason. With one image and a bare question, Luna said yes to 8 of 100 digits where the answer was no. With ten it said yes to none. The ten are the ones that share a request when the judge reads the whole set, and only the answers for the branch are kept.
- `--question-shape branch`: the same, but all ten images are at the branch that asks. On 1,096 training digits that Haiku had called a 9, one question set 67 more of 198 right this way, and about 22 more with `judge`. Asked twice, under 2% of the answers change in place of 15%. A changed image is read again with the same nine others. The chance test counts these requests, so it has fewer draws at a small branch. [More](graph-vs-tree-rule.md#the-tree-that-asks-branch-by-branch).
- `--question-shape alone`: the judges' request again, with one image and the question after it. Every image is then a draw of its own in the chance test. For digits, Haiku's gain from a question nearly doubles against ten of the same branch. For photos it does not help.
- `--short-answers`: with any of these three, a chat judge answers every question below the first with yes or no alone, in the checks and in the final reading too. The starting question keeps its confidence and its reason. On digits Haiku says yes too often once it has to give a reason ([the test](../EXPERIMENTS.md#yes-or-no-alone)).
- `--start-policy exp-...`: the tree grows below a finished graph. Its first answers (`--root-answers`) are then the judges' answers with that graph's rules, and any others are refused. The writers see the rules. In a study, the judges' step names the graph as its `policy`. The final reading starts the tree from the answers of the same graph, which must be the `graph` of that reading. The Decisions models do not read such a tree.
- `--every-branch`: a question that changes answers in its own branch is also asked in every other branch that holds at least `--min-leaf` images with the label it gives. It stays where it corrects more answers than it breaks, and the training check and the gate count all its changes together. In the record, `also_at` lists those branches, and such a node says which branch the question was `written_for`.
- `--first-batch-n 1730`: the first step reads 1,730 training images, later ones 10 more each. The graph worker has the same option.
- `grown_tree` in the record is the largest tree the run had, `growth_stopped` says why it stopped.

**MNIST details.** The first question is always sent alone. An unusable digit is asked once more and never guessed. After that the image counts as wrong and reaches no leaf. The run stops if a router leaves out more than 2% of the images, or more than three in a small set. Answers that were [cut off](#cut-off) on a card of our own don't count here. When two routers disagree, the panel has a tie.

**Other modes.** [`run_tree_forest.py`](../scripts/run_tree_forest.py) grows several trees from different seeds, measures how far they agree and merges them. `--mode boost` grows trees that each correct the last one, for two-class tasks only. The optional merge written by a model is also two-class only.

Compare a tree with **its own router asked the direct question**. A graph score comes from different readers and a different kind of request, so the gap between the two is not evidence about trees versus graphs.

## 8. Records

| Folder | What it holds |
| --- | --- |
| `data/experiments/exp-…/` | One graph run. `experiment.json` has every setting, step and decision. `costs.jsonl` has the drafter's spend. `candidates/` has the proposed files. |
| `data/runs/<run id>/` | One reading. `label_votes.jsonl` has every vote, `costs.jsonl` the cost, `errors.jsonl` the failures and `run_manifest.json` the settings. `parts.jsonl` is there if each image had [pictures or lines of its own](#look-again). |
| `data/tree-experiments/texp-…/` | One tree run: each tree version, the answers, and a trace of every image's path. |
| `data/tree-forests/fexp-…/` | A set of trees with their merges and shared readings. |
| `data/studies/study-…/` | One agreed study. `study.json` lists its runs, the code version, its spend and one results table over all readers. |
| `data/final-readings/final-…/` | One final reading. `final.json` has the scores and verdicts. A completed one adds `answers.json`, every reader's answer to every image. |
| `data/zero-shot/zs-…/` | One direct reading by a Decisions model. `run.json` holds the question, settings and scores, `calls.jsonl` one line per image. |
| `policy-graph/<dataset>/<version>/` | The policy versions. |

To audit a decision, open `experiment.json` and read one entry of `cycles`. In the code a step is a "cycle", numbered `k`, and `k = 0` is the starting reading.

| Field | Answers |
| --- | --- |
| `validation_panel` | What did the first reading of this policy score? |
| `train_ids`, `anchor_ids`, `aligned_anchor_ids` | Which images were labeled, and which did the drafter see? |
| `drafter`, `edit_summary`, `draft_screen` | What was proposed, and how did it do on training? |
| `gate`, `gate_reask` | Both rates before and after, the fixed and broken images, p, and the reason. `counts` says whether the majority or the sum of the readings decided. With a sum, `flips` has the `gain` in right answers and the number of `requests` that moved, and `rule.first_reading` both rates in the first reading of all images |
| `repeated_mistakes` | With `--sum-readings`: how many training mistakes the first reading had, and how many came back every time |
| `learned`, `status`, `new_version` | Was it kept, and as which version? |
| `cost_usd` | What did the step cost? |
| `spend` (on the run, not the step) | What did each step, agent and model cost? |
| `start_readings` | How many answers changed when the starting question was asked again? |

A run also mirrors its results to Postgres when `RUSH_DB_URL` points at a reachable database. The files are the source of truth, and a missing database never stops a run.

Published studies are summarized as `web/*.json`. These hold totals and rule texts, never images or individual answers. Split plans, image-level traces and raw votes of the strict studies stay on the machine that ran them.

## 9. Website

The server ([`pipeline/web/`](../pipeline/web/server.py)) is plain Python with no web framework. It listens on the local machine only and serves the pages in `web/` plus a JSON API. File paths outside an allow list are refused, job folders that start with `_` are never served, and local paths are removed from every JSON reply. In the folders that hold study images, the list has the training and validation images, and a final image joins it once a completed reading has used it ([`study_images.py`](../pipeline/web/study_images.py)). No other spelling of a name opens one.

**Launch password.** Every `POST` needs the password held in the server's `RUSH_LAUNCH_CODE` setting (`require_launch_code` in [`_safety.py`](../pipeline/web/_safety.py)), checked once before any route runs. With none set, or one shorter than 12 characters, every `POST` is refused. Reading needs no password. One read still writes: opening the insights of a run that was never scored scores it from the saved votes, which costs nothing.

**Many visitors at once.** One page asks for some 200 files and lists within a second, and the server works on one thing at a time. macOS drops the connections beyond 128 that wait. So 512 threads wait for a connection themselves, and the system hands them out however busy the server is (`RushHTTPServer` in [`server.py`](../pipeline/web/server.py)). A visitor who connects and says nothing is let go after 30 seconds, because each one holds a thread. The answer to a `GET /api/...` is worked out once for everyone who asks the same within a second (`SharedAnswers`, same file). Every `POST` makes the server forget these answers, so a change shows at once. An answer that needed a password is never shared, and files are read fresh each time. The edge of the network may keep the page's own files for a day, because their address names the build, and the picture of a digit too. Nobody keeps a photo, because one that gets covered has to be blurred at once. When a request or a picture still gets lost on its way to the server, the page asks again, up to three times ([`requests.js`](../web/requests.js)). When it was one of the page's own scripts or styles, the page loads again, also up to three times (a few lines at the top of [`index.html`](../web/index.html)).

**Starting a run.** The Run page sends a request to `POST /api/experiments/start`. The server checks it, then starts the graph worker as a separate process, whose progress the page polls. For a hosted study the browser chooses only the dataset and the step size. [`study.py`](../pipeline/web/study.py) supplies everything else: judges, drafter, prompt, images per request, tolerances and plan. Custom settings can change the panel (two to five hosted judges) and the tolerances. They cannot change the start, the image roles or the benchmark lock.

The study appears only when the plan's fingerprint, the image list's hash and the `v0.0` files all match the values in code. They are checked again when the job starts. If one is missing or changed, the study is hidden and nothing is substituted.

<a id="studies"></a>**Agreed studies.** A study is a fixed list of steps, written in [`studies.json`](../scripts/studies.json) and run by [`run_study.py`](../scripts/run_study.py). A step is a judges' reading of the training images, a graph run, a tree run, a direct reading by the Decisions models, or a final reading. A final reading names its policies by the steps that grew them, or by the run of an earlier study. `GET /api/studies` lists the studies and their results. Studies of different datasets can run at the same time. A study is `blocked` while another run on its own dataset is not finished. `POST /api/studies/start` takes only the study's name, a yes to the spend and, to go on with a stopped run, the name of its newest record. `GET /api/studies/readings/<id>` lists the answers of one reading in a listed study.

The pages read the study records and hold no result of their own. `web/studies.js` draws the Run page, `study-verdicts.js` the verdicts and tables, `study-readings.js` the answers image by image, and `standing.js` the line on the Overview and the top of Findings. Four files under `web/` hold what was measured outside the studies: `baseline-runs.json` ([every model out of the box](../EXPERIMENTS.md#out-of-the-box): the exact request, and the counts, tokens, speed and cost of each run, drawn by `baseline-runs.js` in the Run history and by `baseline-summary.js` on the Overview), `side-tests.json` (what the small paid tests cost, on the Run page), `other-ways.json` (other ways to read the same images, drawn below the studies on Findings by `other-ways.js`) and `escalation.json` (a stronger judge only where a cheap one is unsure, drawn by `escalation.js` as the last part of Findings). One page holds its rows in its own script: `zero-shot.js`, with all models out of the box side by side. `tests/baseline-summary.test.cjs` compares each row with `baseline-runs.json`.

- **Every labeler labels every image.** A step without `models` asks the whole standard panel (`PANEL` in [`study.py`](../pipeline/web/study.py)). A paid study does not start if one of its steps leaves a labeler of the panel out (`left_out` in `run_study.py`). Only the owner can decide otherwise: the study then says so in `fewer_labelers`, and its record repeats it. In twelve studies of 23 December one labeler worked alone while the policy grew. They stay on the list for their results, and none can start again without the owner's word (`waits_for`). The baseline has all three labelers.
- **One set of growth options.** `growth_options` in the list holds the settings of every graph and tree step, the same in every area. [How both arms grow](graph-vs-tree-rule.md#how-both-arms-grow) says what they do. A study that is agreed to grow in another way has `growth_options` of its own, and then none of the common ones hold.
- **Spending.** All paid runs on the machine share one limit a day, $60 ([`daily_limit.py`](../pipeline/experiment/daily_limit.py)). `run_study.py --set-daily-limit 130 --only-today` changes it on the machine, never from the site. Each step may spend what is left of the day when it starts. A study can also have a limit of its own (`max_usd`), and so can a step, so that a graph and a tree may cost the same. The runner adds up the day again every minute and stops its step when the limit is reached, so two studies cannot pass it together. A step that asks only models on our own cards costs nothing and goes on. A call counts for the day it was made on, also in a run that goes on over midnight. `GET /api/studies` carries today's total, split by agent and model. `GET /api/spending` adds up every run on record for all datasets, with the published totals of runs made in other checkouts and the bill of the baseline runs.
- **Speed.** A judge that reads alone gets 24 requests at a time, a Decisions model 16, and each of three judges that read together 8 (`judge_pass.AT_ONCE`). A model on a card of your own gets [one, or `at_once`](#own-card), and the study's `max_tokens` as the limit of an answer. A study can ask for more with `at_once`: the photos have 96 and the digits 128, for each of the two arms. Round four of the digits has 64. It sends one digit per request, and 128 of those from each arm were more than the study machine's internet line could take. Connections to a provider stay open between requests (`pipeline/providers/connections.py`). Checks that belong to one change run side by side and share these. The provider's limit on output tokens sets the pace of a growth run, which is why the digits' drafts are ranked by short answers. A request to Haiku that hangs is given up after 45 seconds and sent again.
- **Side by side.** A step marked `side_by_side` runs at the same time as the step before it. The graph and the tree of an area do. If one of them fails, the other goes on to its end, and the study stops after that.
- **Uploaded photos.** Ten photos are 1.5 MB, and a growth run sends the same ten hundreds of times. With `uploads`, a study sends each photo to Anthropic once ([`upload_photos.py`](../scripts/upload_photos.py)) and names it by its file id after that. Claude also keeps the ten photos of a request in its cache for an hour, at a tenth of the price. That works only if everything before them stays the same, so the question comes first, then the photos, and the graph's rules or the tree's question last. The order changes some of Haiku's answers, so the whole study uses it, the final reading included. The index `data/uploads/anthropic.json` stays on the machine, uploads last two days, and a photo without a valid one is sent in full. Final photos are uploaded right before their reading. With `example_uploads` only a graph's example pictures go up, to an index of their own (`data/uploads/anthropic-examples.json`), and the images to label are still sent in full. That keeps requests small when a graph shows many pictures.
- **Lost connections.** The providers' clients try a request again for about half a minute. After that a paid reading waits 30 seconds, and then two minutes, before it goes on (`judge_pass.PAUSES_S`). A direct reading by a Decisions model asks up to 20 lost images again at its end. If one is lost twice, or more than 20 are lost, that model's reading starts again after the pause. The other model's answers stand. The drafter's requests are repeated for a minute.
- **An empty account.** Prepaid accounts top themselves up in small steps, and many requests at once can use up a step before the next one lands. A request that is refused for missing credit is asked again every 20 seconds for up to 30 minutes (`wait_for_credit` in [`retries.py`](../pipeline/providers/retries.py)). After that the run stops and can be continued. A bad key or a spending limit set in the account stops the run at once.
- **Images per request.** Ten, unless the study says otherwise in `per_request`. That holds for the simple question and for a graph, also in the final reading. A single image comes first, then the question, then a graph's rules. A study can choose another `order`, `rules, image, question` or `question, rules, image`, and the records name it as `one_image_order`. A tree's questions follow `--question-shape`.
- **Stopping and going on.** The first step that fails ends the study. `--resume` continues a stopped one: finished steps stand and the stopped step starts again. Its first try stays on the record with its cost. Only a final reading keeps what it had: it takes over every finished part of the stopped one at no cost (`--go-on-from`). These parts carry `taken_from` in the new record. The same holds when the runner was killed, by a restart of the machine for example. Its record still says `running` then, and the cost of the open step is read from the logs of its runs.
- **Ending growth early.** Stop the study while its graph grows, then run `run_study.py --end-growth STUDY_ID` and continue it with `--resume`. The graph's step counts as done with the rules it had kept, and the final reading starts. The records of the study and of the run say in which step growth was ended. A tree writes its last tree only when it ends by itself, so a study whose tree still grows is not to be stopped for this.
- **First answers.** A judges' step reads the training and the validation images as often as `readings` says, in runs of their own. A tree step names it in `start` and takes all its answers from there. `study/step` names a step of an earlier study, whose newest completed run counts. It must have read the same images, and `answers_of` in the record says which study it was. The same form works for `second_reader`, `tune` and `answers_from`. A graph step may name `start` as well. It then takes over the answers to the starting question, one stored reading for each of its own (`--start-answers`), and asks only for images they leave out. That needs one image per request and the same prompt, picture form and area ([`stored_answers.py`](../pipeline/stored_answers.py) compares the manifests). Such a run lists its sources under `stored_answers`, each vote has `taken_from`, and nothing is booked as spent.
- <a id="look-again"></a>**Looking again.** A judges' step with `look_again` asks a second time, but only about images in doubt, and the new answer is what the step records. For each image it takes the first answer, from the step named in `after`, or from several steps that have them together, and looks up the labeled image that looks most like it: the smallest squared distance between the pixels of the original files, among the training images of the plan named in `memory`. If both have the same label, the answer stands. If not, the image is in doubt between these two labels. A second request asks about it again, and it may still get any label. `way` says what goes along: labeled images of both labels, in an order drawn for each image, or a line. `nearest`: the three of each label that look most like it. `named`: no pictures, only the line "The label is most likely 2 or 7." under the rules, with the two labels in an order drawn for each image. `told`: the same as `nearest`, and under the rules a line for each of the two labels that says what it looks like. The step lists these lines under `words`. `hard`: the same as `nearest`, and three more of each label that were in doubt between the same two labels in training, the most similar ones first, filled up with further similar ones where there are too few. A training image gets them from the other half of the training images only, a validation image from all of them. In a [practice plan](#practice-plan) both sets are training images, and each gets them from the other. `more`: the six most similar ones of each label. `random`: three of each label drawn by chance, anew for each image. All ways ask about the same images. An image never sees itself or a copy of its file. The study's folder keeps what each image looks like (`look-alikes.jsonl`) and what goes along with it in each way. A run gets that file with `--parts`, for each image the pictures and the lines of its own, and keeps a copy (`parts.jsonl`). It refuses a picture that is no training image or has another label ([`look_again.py`](../pipeline/experiment/look_again.py)). After each second look the study's record gets a row of results, so the site shows how many of all images are right that way. The counts behind it are in the record under `looks` ([`look_results.py`](../pipeline/experiment/look_results.py)), and `python -m scripts.compare_looks <study> --plans <folder>` prints them: how many images are in doubt, how many mistakes they hold, and what each way repaired and spoiled there, by pair of labels and against the other ways. It also says how many of the mistakes left are in reach of words about the two labels, because the right label [is one of them](COORDINATION.md#in-reach). Two of these need no second request. `lookup` takes the label of the most similar image, without a model. `vote` takes the label of the seven most similar ones where they all agree, and else the first answer. The distance between pixels works for digits, which are centered and of one size. [Photos need another measure](COORDINATION.md#look-again-on-photos).
- <a id="pair-growth"></a>**Growing for all pairs of labels at once.** A `graph` or `tree` step with `grows_on` grows on top of a [second look](#look-again), the judges' step that it names, here or in an earlier study (`study/step`). [The algorithm step by step](GROWTH-ALGORITHM.md) has a page of its own, for the graph and the tree together and with the weak points. [The plan](COORDINATION.md#branch-growth) says why it was built this way. [`run_pair_growth.py`](../scripts/run_pair_growth.py) takes over the first answers and the second look from the study. So step 0, the simple question, and step 1, the second look, cost no request. If the second look does not pass the validation images, nothing grows on it. Any way of looking again can be the one, but not `told`: nothing written by hand gets into a graph or a tree. [The frozen method](COORDINATION.md#frozen-method), the same for every model, takes `nearest`, the six most similar images. Then come up to three rounds ([`pair_growth.py`](../pipeline/experiment/pair_growth.py)), each a step of the record. It works for digits only, like the lookup, and with one judge.
  - *Writing.* A graph learns lines and a tree yes/no questions, each for one place. In a graph a place is a pair of labels. In a tree it is a branch: the pair, what the second look said, and the answers so far. A place gets texts if one half of the training images holds three mistakes there and the other half at least one. Only mistakes whose right label is one of the two count and are shown, since no text about the two can repair another. The writer sees up to eight of these mistakes and four right answers for each of the two labels, as pictures with the right label and the judge's answer. That is the same for every judge: a reason, which only a chat model gives, and a probability stay out. The writer also gets what the judge is told there already, and what was tried before without success. It returns three texts and the cause of each ([`pair_writer.py`](../pipeline/experiment/pair_writer.py)). A text is refused if it names a single image or a file, is too long, or repeats what was told or tried there, and a question also if it asks for a label. If none of the three can be used, the writer hears why and tries again.
  - *Checking.* The judge reads the other half with each text. The one that repairs most, less what it spoils, is chosen, or none. For a question this also settles which label yes and no stand for: the way around that gets more of these images right.
  - *Deciding.* The judge reads the validation images in doubt once, with all chosen texts together. They stay if they repair more than they spoil by more than chance (one-sided, 0.05). Recall and false alarms of all validation images may get worse by at most 0.03, against the step before and against step 0. If they stay, the half that they were written from is read with them too, since the other half has these answers already. If not, all of them are dropped.
  - *Going on.* The two halves change their parts. Growth ends after three rounds, or earlier if no place has enough mistakes left.
  - *The limit.* What the writer costs never passes `--max-cost-usd`. Every request, a repeated one too, first sets aside what it could cost at most: the longest reply it may get, 25,000 tokens with the thinking, and a generous count of its text and pictures, all written to the cache. It waits while others are open, since they give back what they did not need. A place whose request does not fit gets no text, the round goes on with the others, and no further round begins. The run counts as completed, and `growth_stopped` says why it ended.
  - *A request* is that of the second look, with the lines of the pair or with one question as its text ([`pair_judge.py`](../pipeline/experiment/pair_judge.py)). An image that is not in doubt keeps its first answer and is never sent again.
  - *Records* ([`pair_records.py`](../pipeline/experiment/pair_records.py)). `experiment.json` says `"grows": "pairs"`. Each kept step of a graph is a policy version with a node for every digit, for every pair with its labeled images, and for every line. No judge can read it as a whole, since the program that writes the judges' prompt refuses it. In a tree a node with `settled_by` in its `provenance` asks whether an image is in doubt between two labels. The lookup settles that, so no model gets this question. `cycles[k].in_doubt` counts the validation images in doubt after the step, those still wrong and those of them that words can repair. `parts-<n>.jsonl` holds what went along with each image.
  - *The final images.* A `final` step with the same `grows_on` runs [`run_pair_final.py`](../scripts/run_pair_final.py). The judge answers the simple question once. The other policies start from these answers: the lookup and the vote without a model, the second look that the graph and the tree grew on, the same look turned around where it was wrong more often than right in training, the graph and the tree. `--ways` names other second looks to read as well, and without it all five are read that show pictures or name the labels. `final.json` has the usual fields, `in_doubt`, the number of images in doubt, and `out_of_reach`, how many of these have a right label that is neither of the two. It compares the graph and the tree with the second look that they grew on (`against_second_look`), with that look turned around (`against_overruled`) and, like the hard cases, with the vote that needs no request (`against_vote`) and with the six most similar images alone (`against_level_0`). `level_0_against` compares these six with what needs less than them. A graph or a tree that kept no words is not read: it answers like the look that it grew on. Its comparisons with that look and with the six most similar images still count, with p = 1, when the two forms are corrected for being tested together. The site does the same for readings from before 28 December 2026, which had left it out (`_count_both_forms` in `pipeline/web/studies.py`).
  - *Rehearse it* without `--live`: a random reader answers, and the scores mean nothing.
- **The studies.** `baseline` reads the simple question twice with the three judges and once with the two Decisions models, on 1,000 validation images per dataset. `genai-growth-3` and `mnist-growth-3` each read the simple question three times, grow a graph and a tree side by side, and end with a final reading. The digits have 20,000 training, 10,000 validation and 5,000 final images, the photos 5,760, 5,000 and 1,000. `genai-round-4` grows both again with one photo per request, on 2,500 validation and 3,500 final photos ([why](graph-vs-tree-rule.md#photos-one-per-request)). `mnist-round-4` does the same with one digit per request, and its graph may also show example pictures ([why](graph-vs-tree-rule.md#digits-one-per-request)). Haiku alone labels while these grow. `genai-pairs`, `genai-second-reader`, `genai-readers` and `genai-pairs-2` used Claude Sonnet 5.6 and Opus 5.6 as labelers, on photos of newer generators. They stand [beside the two studies](../EXPERIMENTS.md#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026) ([how they differ](graph-vs-tree-rule.md#photos-of-newer-generators)). `learner` in the record names the model. It is the primary reader of the final reading. A study without one names it in the list. They are separate work streams with [results of their own](graph-vs-tree-rule.md#two-areas-two-work-streams). The records `genai-growth` and `mnist-growth` are the first round and `genai-growth-2` and `mnist-growth-2` the second. All four were stopped before their final reading and cannot go on. `mnist-qwen4-first` is the first part of [Qwen 4 on December's path](COORDINATION.md#qwen-4-on-decembers-path): [parts](#plan-part) of the digits of `mnist-round-4`, read by Qwen 4 with the simple question and with the graph of that study. `mnist-qwen4-look-again` compares the six ways of [looking again](#look-again) on training digits. It ran on 28 December 2026 ([result](COORDINATION.md#small-test-result)). `mnist-qwen4-looks` and `mnist-qwen4-growth` are the two parts of [the bigger run](COORDINATION.md#two-parts). The first reads December's other digits once and looks again at those in doubt, on our own cards alone. It takes the first answers of the small test over for 4,600 of them. The second [grows a graph and a tree](#pair-growth) on that. It has a `waits_for`, because [the Codex session starts it](COORDINATION.md#frozen-method), one time, from the commit named there. Another model gets a study with the same steps, and a test compares them. All four carry `"experiment": "one method"`, which gives them [a place of their own](web-app-guide.md#findings) on the site. A record gets it from its study, or from having grown on a second look.

**Final reading.** [`run_final_reading.py`](../scripts/run_final_reading.py) takes finished growth runs and has all five models answer the final images under the simple question, the graph's rules and the tree. The simple question is read twice by the judges. The second reading gives the tree its first answers and shows how much answers move by chance. With `--readings 5` the primary reader (`--primary`, Haiku in both areas) does all of this five times. Its verdict uses how often each image was right, and counts chance by request of ten images. For a tree that asked branch by branch it also counts by the requests of the branches, and the larger p value stands. If the primary reader does not read, as with `--judges ""`, there is no verdict, and each model stands only against its own simple question. A study's record then has the result under `readers_final` in place of `final`, and no page leads with it. With `--side-by-side` each judge and each Decisions model reads on its own, all at the same time. So a slow model does not hold up the verdict, and one that breaks off does not end the others. On photos it reads two [controls](graph-vs-tree-rule.md#the-controls) as well (`--controls`): the simple question with a neutral rule, and asked once more on each branch the tree split. With `--picture-controls 8` it also reads as many labeled training pictures as the graph shows, without any rule: once its own surest mistakes in `--tune-votes`, and eight sets drawn by chance with the graph's labels. The graph has to beat [both](graph-vs-tree-rule.md#the-controls). One lucky set proves little, so take several. `--best-start` names the judge that did best on the simple question alone. If a tree asks about a second reader, that model answers the simple question once, before everyone else, and may be the `--best-start`. `--answers-from` names a completed reading of the same images. What it read of the simple question, and of every policy that is in both, is taken over and not paid for again. Missing answers are asked once more, then count as wrong. If a model leaves out more than 2% of the images, the reading ends without a verdict. An image that a provider's safety filter refuses is one of these. The Decisions API answers it with an HTTP error without usage, which is not billed, and [the direct reading](../scripts/run_zero_shot_baseline.py) goes on. It refuses a run that chose its rules on the final images, and a second reading of the same policies. The record, `data/final-readings/<id>/final.json`, holds every score, the [verdicts](graph-vs-tree-rule.md), the simple question against itself (`same_question_twice`), both policies against the area's best model with the simple question alone (`against_best_start`), the simple question with a cutoff tuned on training images (`against_tuned_cutoff`), the question asked twice (`against_asked_twice`), the other controls (`against_control`), what each control reaches alone (`controls_against_simple`), the graph against as many other pictures (`against_surest_pictures`, `against_random_pictures`) and which ones those were (`picture_sets`), and the words of every rule written by hand (`written`). Every comparison has the change in right answers with its 95% range (`accuracy`). Once the reading is complete, `answers.json` beside it holds every answer. [`ask_where_unsure.py`](../scripts/ask_where_unsure.py) works out from such a reading what it brings to ask the second model only where the first one is unsure. It learns the two limits on training answers and calls no model. `--first` with the name of a step takes every reading of that step, and more readings give steadier limits.

**Two separate releases.** Merging to `main` does not update the site. The site runs from its own checkout. `GET /api/build-id` says which build is live.

**Publishing runs.** [`publish_runs.py`](../scripts/publish_runs.py) copies finished runs from a working checkout to the site's checkout. It only reports unless given `--apply`, never overwrites, checks text for private paths and writes a manifest that `--rollback` can undo.

**Not on the site yet.** A tree starts from the site only as a step of an agreed study. Forests can be viewed after publishing but not started there.

## 10. Costs and spending

List prices in USD per million tokens, from [`pricing.py`](../pipeline/providers/pricing.py), checked against the providers' pages on 18 December 2026:

| Model | Role | Input | Output |
| --- | --- | ---: | ---: |
| GPT-6 Luna | Judge | 0.10 | 0.50 |
| Claude Haiku 5.5 | Judge | 0.10 | 0.50 |
| Gemini 3.5 Flash-Lite | Judge | 0.30 | 2.50 |
| GPT-6.3 Astra | Drafter | 8.00 | 40.00 |
| Decisions APIs, both | Tree router, or the judge of a graph | 0.10 | none |

The drafter may use up to 25,000 tokens for one reply, reasoning included, so a long think does not cut the answer off. Costs in the records are computed from the token counts each provider reports, including cached tokens and failed replies that were billed. Cached input costs a tenth. Writing to Claude's cache costs 1.25 times the input price for five minutes, and twice for the hour that uploaded photos get. Every judge request to Claude marks the part that is the same for all images: the system text, Haiku's output format and all that stands before the first picture, or the labeled pictures of a graph. Claude keeps such a start from 512 tokens on. For Haiku's simple question it has about 610, for Sonnet and Opus about 240, so there it is billed as usual. They are estimates and the provider's invoice is final. A five-step study on 200 training images cost $1.89 for GenAI and $1.11 for MNIST. In the GenAI run, about half went to the drafter.

**Nothing is spent by default.** Both workers rehearse with offline stand-ins unless given `--live --allow-spend`. Trees and forests also require `--max-cost-usd`, which is checked before each call, and `--estimate` prints the worst case without calling anything. The graph worker takes the same option and checks it before each reading and each draft, so the last one can pass the cap. Without it, only the number of steps and images bounds the spend.

<a id="half-price"></a>**Half price for Claude's readings that can wait.** Anthropic answers requests in a [batch](https://platform.claude.com/docs/en/build-with-claude/batch-processing) at half price, most batches within an hour. What is not answered after a day costs nothing.

- **How to use it.** `run_bulk_labeling.py --half-price` does one judge pass that way. `run_final_reading.py --half-price` does Claude's readings of the simple question and of every graph without labeled pictures, and sends all of them at the start. Beside other judges it needs `--side-by-side`. A judges' step of a study does it with `half_price`. No study uses it yet.
- **What happens.** The pass goes through its images twice ([`anthropic_batches.py`](../pipeline/providers/anthropic_batches.py)). First it writes down every request and sends them in parts of up to 30 MB. When all parts have ended, it labels as usual with the answers from there. So requests, votes, checks and records are the same. Each cost row has the halved price, and the run's manifest lists the batches under `half_price`.
- **Nothing is paid twice.** A part that was sent is noted in `data/half-price/` until its answers are used. If a run dies, the next one with the same requests takes the part over and sends only what has no answer there. A run that is stopped cancels its open batches first. If the account runs out of credit, the run ends before it labels anything, nothing is asked again by itself, and the next run goes on in the same way. If the sending itself breaks off, a part may be sent again, which costs cents.
- **What still goes out at the usual price.** A second try after an unreadable answer was in no batch. A run sends at most 20 such requests, or 5% of all. More would mean that its requests are not the ones it had sent, and it would pay for them twice.
- **Uploaded photos.** A batch may be answered a day after it was sent. A photo goes by its file id only if the upload lasts 25 hours more, and otherwise in full.
- **Costs come late.** They are on record once the answers are in, so the day's limit does not see an open batch. All readings of a final reading or a judges' step therefore have to fit under the limit together, by a careful guess (`judge_pass.half_price_usd`), before the first one is sent.
- **What it is not for.** Growth, which needs an answer before the next question. A few missing answers, which are asked for at the usual price. Graphs with labeled pictures, because those are cheap through the cache, and in a batch a request finds it only in 30 to 98% of cases, says Anthropic. For the same reason such a run keeps no photo in the cache, and what all its requests share only for five minutes at a time.

<a id="half-price-google"></a>**Half price for Google's readings that can wait.** Google answers at half price on its [flex tier](https://aistudio.google.com/docs/flex-inference), mostly within 15 minutes. `run_bulk_labeling.py --half-price` uses it when all models of the run are Google's.

- **What happens.** The run goes through its images once, as usual. Every request holds the same words as always and asks for the tier in one more field. A request may take 15 minutes. If the tier has no room, the run asks again for about six minutes, and never at the usual price.
- **What it costs.** Google names the tier with every answer, in the header `x-gemini-service-tier` or as `serviceTier` beside the token counts. RUSH reads both. Only an answer from the flex tier is booked at half price. The run's manifest counts them under `half_price`, in Google's words.
- **When it stops.** A model that is not on the tier can answer at the usual price without an error. Once more than 20 answers, and more than 5% of all, came that way, the run sends nothing more.
- **What it is not for.** Measuring speed. The time in the cost rows holds the waiting.

**Who spent what.** Every graph, tree and forest record has a `spend` block with one row per step, stage, agent and model ([`spend.py`](../pipeline/experiment/spend.py)). The drafter is listed with the reasoning effort that was sent, such as `openai/gpt-6.3-astra-high`, because the effort of a study overrides the one in the model's name. `rebuild_spend` works it out for older runs.

**What a study could have cost.** [`cost_review.py`](../scripts/cost_review.py) `--since TIME` reads the finished records and calls no model. It says what each study paid for first answers, writers, trying drafts out, checks and final readings, what was written and kept, after how many images each comparison was clear, how early a hopeless check could have stopped, and whether a cheap reader could go first. [What it said about the push of 22 and 23 December](../EXPERIMENTS.md#what-the-push-could-have-cost--23-december-2026).

Keys are read from the environment or an untracked `.env` file. They are never written to a run record.

## 11. Run and verify

Set up with the [README quickstart](../README.md#quickstart), then:

```sh
# Rehearse a graph run. No model is called and the scores mean nothing.
# The first use downloads a small tokenizer file (tiktoken, o200k_base).
python scripts/run_experiment.py --area Generative_AI \
  --models openai/gpt-6-luna-low,google/gemini-3.5-flash-lite,anthropic/claude-haiku-5-5-low

# Estimate a tree run without calling a model.
python scripts/run_tree_experiment.py --area MNIST_Digits --models decisions/gpt-6-luna \
  --split-plan "<development-plan.json>" --batch-n 40 --k-max 5 --estimate

# Check a change.
python -m pytest -q tests
node --test tests/*.test.cjs
python scripts/validate_foundation.py
node scripts/validate_web_sampler.js
python scripts/summarize_december_results.py --check
```

Tests that need the private plans are skipped in a public clone. After editing prices, run `python -m scripts.sync_model_prices`.

**Before trusting a result, check that:**

1. The start and the final policy were read by the same judges, with the same prompt, groups and plan fingerprint.
2. The comparison uses first readings, with ties counted as misses.
3. Each judge is reported next to the panel. A steady panel can hide one judge improving while another gets worse.
4. The score is called development evidence. The validation images have been read many times.

## 12. Known limits

- **Too few validation images.** At about 97% correct, 200 images leave almost nothing to fix. The [results report](RESULTS-2026-12-22.md) recommends a task where a written policy matters, or about 1,000 validation images. The [baseline](../EXPERIMENTS.md#baseline-on-1000-images--22-december-2026) has read 1,000. No growth run has used them yet.
- **Repeated validation.** Every run reads the same 200 images. A fresh start stops rules carrying over, but the people and models designing the next study have still seen the earlier results. Final claims need untouched images.
- **Noise.** Rereading an unchanged policy moves some answers. In the baseline, Luna changed 73 of 1,000 on the same photos and question. The checks on training images and at the gate can therefore pass a rule that does nothing. The gate's second look covers only the images that changed, so noise on the others stays unmeasured. With `--sum-readings` the first reading of all images has to keep to the limits as well. With the majority, the default, it does not, and harm that falls on other images each time is counted too low.
- **One reading is the "before" of every check until the next rule is kept.** If it came out high by chance, useful rules are refused more often, so a high one stays longer than a low one. With made-up answers that comes to less than one right answer in 1,000. Only new readings before every step would remove it.
- **Self-reported confidence.** Judges state their own confidence. It is used only to rank examples and is not a calibrated probability.
- **Shared sources.** Training and validation images come from the same three GenAI collections. The results say nothing yet about a new image generator.
- **The MNIST ten-way tree** has no paid measurement yet.
- **No Decisions model has grown a graph yet, and no model on a card of your own.** The code for both is new since 26 December 2026 and has met only a stand-in server. The same holds for [growth for all pairs of labels](#pair-growth). The first real run should start with a small reading.
- **Older docs disagree with each other.** See [section 14](#14-which-document-to-trust).

## 13. Settings checked by a test

[`tests/test_technical_reference.py`](../tests/test_technical_reference.py) compares this table with the code. If you change a value, update it here too.

<!-- settings -->
| Setting | Value | Where it is set |
| --- | --- | --- |
| Judge 1 | `openai/gpt-6-luna-low` | `pipeline/web/study.py` |
| Judge 2 | `google/gemini-3.5-flash-lite` | `pipeline/web/study.py` |
| Judge 3 | `anthropic/claude-haiku-5-5-low` | `pipeline/web/study.py` |
| Drafter | `openai/gpt-6.3-astra-medium` | `scripts/run_experiment.py` |
| Judge prompt | `kg-brief-v1` | `pipeline/providers/kg_label.py` |
| Starting policy | `v0.0` | `scripts/run_experiment.py` |
| GenAI images per step | `16, 20, 40` | `pipeline/web/study.py` |
| MNIST images per step | `40, 20` | `pipeline/web/study.py` |
| Images per request | `10` | `pipeline/web/study.py` |
| Mistakes shown to the drafter | `10` | `pipeline/experiment/__init__.py` |
| Correct images shown to the drafter | `5` | `pipeline/experiment/__init__.py` |
| Drafts per step | `2` | `pipeline/experiment/__init__.py` |
| Recall tolerance | `0.03` | `pipeline/experiment/__init__.py` |
| FPR tolerance | `0.03` | `pipeline/experiment/__init__.py` |
| Sign test level | `0.1` | `pipeline/experiment/__init__.py` |
| Extra readings of changed images | `2` | `pipeline/experiment/__init__.py` |
| Reason length, tokens | `25` | `pipeline/providers/kg_label.py` |
| Tree depth | `4` | `pipeline/tree/crank.py` |
| Tree leaves | `16` | `pipeline/tree/crank.py` |
| Smallest tree branch, images | `3` | `pipeline/tree/crank.py` |
| Tree chance level | `0.05` | `pipeline/tree/crank.py` |
| Pairs: rounds | `3` | `pipeline/experiment/pair_growth.py` |
| Pairs: texts for a place | `3` | `pipeline/experiment/pair_growth.py` |
| Pairs: mistakes in reach that a place needs | `3` | `pipeline/experiment/pair_growth.py` |
| Pairs: mistakes, right answers of each label shown | `8, 4` | `pipeline/experiment/pair_growth.py` |
| Pairs: writer | `openai/gpt-6.3-astra-medium` | `pipeline/experiment/pair_writer.py` |
| Pairs: words in a text | `60` | `pipeline/experiment/pair_writer.py` |
| Pairs: chance level | `0.05` | `pipeline/experiment/pair_records.py` |
<!-- /settings -->

## 14. Which document to trust

| Question | Current | Historical |
| --- | --- | --- |
| What is the core idea, and which hypotheses are open? | [Priors and fundamental rules](DESIGN-priors-and-fundamental-rules.md) | [Research questions, Q1](RESEARCH.md) |
| How does it work? | This page, [how a graph and a tree grow since 28 December](GROWTH-ALGORITHM.md), [standard growth](standard-growth.md), [drafter and gate](drafter-and-gate.md) | [Architecture, round one](ARCHITECTURE-apo.md), [technical report, July](TECHNICAL-REPORT.md) |
| What did we learn? | [Results, 20 to 22 December](RESULTS-2026-12-22.md), [current experiments](../EXPERIMENTS.md) | [Round-one findings](FINDINGS-round-one.md), [full run log](../EXPERIMENTS-AND-LEARNINGS.md) |
| What is in flight? | [HANDOFF.md](../HANDOFF.md) | Dated entries further down the same file |
| How do I use the site? | [Web app guide](web-app-guide.md) | [Demo flow](DEMO-FLOW.md) |
| Which models and prices? | [`registry.py`](../pipeline/providers/registry.py), [`pricing.py`](../pipeline/providers/pricing.py) | [Model check, 18 December](model-check.md) |

Words that changed meaning:

| Older text says | It means |
| --- | --- |
| "Validation", "holdout" or "locked test" in round-one notes | The benchmark |
| "Gate", "test" or `--test-n` | The validation set |
| "Fit" | The training set |
| "Cycle" in code | One step |
| "Seed" or "`v0.1` start" | The round-one AI draft, no longer used to start a live run |

# The second look: a cheap reader, and a stronger one where it is unsure

A cheap reader gets most images right. Its right answers have something in common: it scored them high, and a second cheap reader gave the same answer. The second look learns that from labelled training images, lets the cheap reader's answer stand where it can be trusted, and sends only the rest to a stronger reader. Code: `pipeline/tree/second_look.py`, `scripts/second_look.py`. Nothing in it calls a model: it works on readings that are already stored.

It is the cascade of `scripts/run_cascade.py` with one change. There the rule for "the cheap tier could not resolve this" is written by hand. Here it is a small tree learned from data, and the stronger reader is chosen by what it gains on training images.

## The standard procedure

The same five steps for any area. Every reader gets the simple question and nothing else.

1. **Two cheap readers read all training images.** The better one is the first reader, the other the second.
2. **Pick the doubtful images, without a true label** (`doubt`): every training image whose first reader scored its answer 0.86 or lower, or whose second reader gave another answer, and 100 controls drawn by seed from the rest. The controls show whether a stronger reader spoils answers that stood.
3. **The candidate stronger readers read the doubtful images and the controls,** once each.
4. **Learn the policy** (`learn`). A trust tree is compiled on the two labels "the first reader was right" and "it was wrong", so every training image counts, the many right ones as much as the few mistakes. Its questions are answered from the stored readings: did the first reader score its answer above a level, does the second reader agree. A leaf goes to a stronger reader only if that reader gets at least two more of the leaf's training images right than the first reader did. The reader, or majority of readers, that leaves the fewest training mistakes is taken. A cheaper one is taken in its place if it leaves at most two more (`--within 2`), so the readers are named from the cheapest to the dearest. Cross-validation by request gives the honest training figure.
5. **Test once on validation images** (`pick`, then `score`). The policy is written down first. The stronger reader reads only the images the policy sends it. Several stored readings of the validation images are summed into one test, counted by request, at 0.05. A yes or no area also gets recall and false positive rate, before and after.

```sh
python scripts/second_look.py doubt --plan <plan.json> --role fit \
    --first <run>:<cheap model> --second <run>:<other cheap model> --out <folder>
python scripts/second_look.py learn --area MNIST_Digits --manifest <manifest.jsonl> \
    --plan <plan.json> --first <run>:<model> --second <run>:<model> \
    --looker sol=<run>:<model> --looker "panel=<run_a>:<model_a>+<run_b>:<model_b>" \
    --levels 0.5:0.86:0.01 --max-depth 4 --min-gain 2 --within 2 --out <folder>
python scripts/second_look.py pick --policy <folder>/policy.json --plan <plan.json> \
    --role gate --first <run>:<model> --second <run>:<model>
python scripts/second_look.py score --area MNIST_Digits --policy <folder>/policy.json \
    --manifest <manifest.jsonl> --plan <plan.json> --role gate \
    --first <run>:<model> --second <run>:<model> --looker <run>:<model>
```

Benchmark images are refused unless `--allow-benchmark` is given.

## What was measured on digits

All figures are for MNIST digits with the simple question, ten digits a request. The picture size is named with every figure, because it moves the readers.

**Digits at their original 28 pixels (Haiku at 224), 23 December 2026.** Luna first, Haiku second. The learned policy: Luna's answer stands when it scored the answer above 0.75 and Haiku gave the same digit. The other 10% go to the majority of GPT-6.3 Astra, Gemini Helium, Gemini 3.8 Flash and Luna.

| | Luna alone | with the second look |
| --- | --- | --- |
| training digits | 1,867 of 1,920 (97.2%) | 1,898 (98.9%) |
| training digits left out while learning | | 1,892 (98.5%) |
| validation digits, two stored readings summed | 1,935 of 2,000 (96.75%) | 1,970 (98.50%), 28 better, 4 worse, p 0.0001 |

The validation test was written down before a stronger reader saw a validation digit. The stronger readers read 133 digits, $0.70.

**Which stronger reader.** On training digits every good one ends in the same place, about 1,894 of 1,920 on digits left out: a panel of four, the three Claude models, or GPT-6.2 Sol alone at a twelfth of the panel's price. What is left cannot be read: on 10 of the 395 doubtful digits all five strong readers are wrong, and on 7 of those they all give the same other digit, so those labels are wrong or undecidable. Six more mistakes sit where Luna is sure and Haiku agrees.

**The standard size, 280 pixels for every model, 23 December 2026.** The project has since fixed one size for digits. The figures above are for 28 pixels and stay labelled so. At 280 pixels the standard procedure gave this on the 1,920 training digits:

- The cheap readers read worse than Luna did at 28 pixels: Haiku 1,807 right (94.1%), Luna 1,783 (92.9%, against 1,867 at 28 pixels: 23 digits better, 107 worse). So Haiku is the first reader and Luna the second.
- 522 digits are doubtful (Haiku's score 0.86 or lower, or Luna differs). They hold 107 of Haiku's 113 mistakes. Of these 522 the stronger readers get right: Fable 506, Sol 505, Astra 504, Opus 495, Helium 492, and Haiku itself 415. All five are wrong on 8, on 7 of them with the same other digit.
- The learned policy: Haiku's answer stands when Luna gave the same digit and Haiku scored its answer above 0.83 (1,555 digits). The other 365 digits (19%) go to GPT-6.2 Sol. Sol is taken because it is the cheapest and within two digits of the best (all five readers together 1,899, Fable 1,898, Sol 1,897).

| | Haiku alone | with the second look by Sol |
| --- | --- | --- |
| training digits | 1,807 of 1,920 (94.1%) | 1,897 (98.8%) |
| training digits left out while learning | | 1,894 (98.65%), 1,892 to 1,895 by the way the folds are dealt |

That is the same place as at 28 pixels (1,892 to 1,894), reached from a weaker first reader with twice as many digits looked at again. It costs $0.46 per 1,920 digits: Haiku and Luna on every digit and Sol on 19%. The readings of this round cost $7.99.

**The validation test at 280 pixels, written down on 23 December 2026 at 05:25 UTC, before any reader saw one of its digits.**

- The policy is frozen: `policy.json` with sha256 `080d708a0f6729f9b509582be422fb1a5536d4c43586e2d70d6293db18ecc2ae`.
- The digits are the 4,000 validation digits of the larger set that are not among the 1,000 of the test above. No policy and no reader of this work has seen them.
- Haiku and Luna read all 4,000 once at 280 pixels, ten to a request. Sol reads the digits the policy sends it. A digit that Sol leaves unanswered keeps Haiku's answer.
- The score is the number right with the second look against Haiku alone, with the test by request at 0.05. No other policy is scored on these digits.

The result goes here.

## The official test digits

Written down on 23 December 2026 at 05:08 UTC, before any language model read an official test digit for this. The owner allowed one score of this line on the official 10,000 MNIST test digits (decision card, 23 December 2026, 05:06 UTC), and then made it depend on its worth (05:19 UTC): only if the score is worth its cost, and with prompt caching and batch calls. So no test digit is read until the validation score at 280 pixels and the price are known and the owner has seen both. What follows is fixed for the case that the reading happens. The project's 1,000 benchmark digits are among the 10,000 and count as used for this line from then on.

- **The policy** is the one learned at 280 pixels on the 1,920 training digits by the standard procedure above, as it stands before its validation test. Nothing in it is changed after the validation test, whatever that shows.
- **The set.** `scripts/build_official_test_set.py` writes the pictures of archive rows 60,000 to 69,999, a manifest and a plan that holds all 10,000 in its benchmark role and nothing to learn or to gate on.
- **The readings.** The two cheap readers read all 10,000 digits once at 280 pixels. The stronger reader reads only the digits the policy sends it.
- **The figure of the line** is the number right with the second look. The first reader alone is reported beside it, with the test by request.
- **One score.** No other policy is scored on these digits.
- **What stays closed.** The answers to single test digits are kept in the run records, for the audit. They stay out of everything that learns or designs rules, now and later, and every write-up says that this line has seen the benchmark once.

## What did not help

- Larger pictures for Luna as a judge: 1,867 right of 1,920 at 28 pixels, 1,852 at 56, 1,832 at 112.
- A question about which digit the first reader answered (`--answer-questions`): 1,890 in place of 1,892 on digits left out.
- One picture per request for Astra: 372 of the 395 doubtful digits, against 370 with ten.
- Cheap readers as the second look for photos: Haiku alone 1,851 of 1,920 training photos, 1,844 with Luna or a second Haiku reading looking again, on photos left out.

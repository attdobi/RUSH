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

Three more things for large sets and for a reader that was read several times:

- `&` between readings makes one reader that answers only where all of them give the same answer. As `--second` it lets the policy trust the first reader only when every other cheap reading agrees with it (`--second "<run_b>:<model>&<run_c>:<model>"`).
- `--sample N` (with `--sample-seed`) makes `doubt` and `learn` work on N of the plan's images, drawn by seed, when the stronger readers can read only a part of a large training set.
- `doubt --table 0.5:0.95:0.05 --manifest <manifest.jsonl>` prints, for training images, how many images each level of doubt takes and how many of the first reader's mistakes it holds. It writes nothing.
- `|` between runs joins several runs of one reader, for a reading that was cut off and finished in a second run: an image takes the first run that answered it (`--looker "<run_a>:<model>|<run_b>:<model>"`). The worker writes `abstain` for a request that failed. That is no answer: a later run fills it, and where the stronger reader has nothing else, the first reader's answer stands.
- `--leave-out <file>` takes the images listed in a text file out of `doubt` and `learn`, after the sample is drawn. It is for rules that show the readers labelled example images in their prompt: a reader that is shown an image with its label has not read it, so such an image teaches the policy nothing.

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

**The result, 23 December 2026, 05:31 UTC.** The policy's file had the hash above before the first call. The digits were the 4,000, none of them a training, final or benchmark digit of either set. One reading, nothing missing, every picture sent at 280 pixels.

| | right of 4,000 |
| --- | --- |
| Haiku alone | 3,730 (93.25%) |
| Luna alone | 3,768 (94.20%) |
| with the second look by Sol | 3,917 (97.92%), 203 digits better, 16 worse, p below 0.0001 by request |

The policy passes its test. 753 digits (18.8%) were looked at again: Luna gave another digit on 304, Haiku scored 0.83 or lower on 658, some are both. On these 753 Sol is right on 700 (93.0%), Haiku on 513, Luna on 551. 83 mistakes are left: 30 among the 3,247 digits where Haiku is trusted, and 53 where Sol is wrong, on 16 of which Haiku had been right. Counted a second time from the raw votes, with the policy written out by hand: the same numbers. The readings cost $0.98 (Haiku $0.16, Luna $0.19, Sol $0.63).

How to read it:

- **It is lower than on the training digits left out (98.65%),** in both parts: where Haiku is trusted it is wrong on 0.9% (training 0.45%), and Sol is wrong on 7.0% of what it reads (training 4.4%). The first reader, the stronger reader and the level of doubt were all chosen on the 1,920 training digits, and leaving digits out while the tree is compiled does not take that out. The validation figure is the one to quote.
- **The standard size did not make this line better.** The test at 28 pixels gave 98.50% on 1,000 other digits read twice. The gap of 0.6 points is within chance, so the two sizes cannot be told apart by the end result. They can by the cheap readers alone: 93 to 94% at 280 pixels, where Luna had 96.75% at 28 pixels on validation digits. The second look makes up for it with twice as many digits looked at again.
- **Luna alone is ahead of Haiku alone on these digits,** the reverse of the training digits (1,783 against 1,807 of 1,920). The order of the two was fixed on the training digits and stays.
- **A trained network reads the same digits better, also from the same labelled digits.** [The digit network](digit-network.md) trained on only the 1,920 training digits of this policy has 3,959 right (98.97%): right on 65 digits where this line is wrong, wrong on 23 where this line is right. The short run on 49,400 training digits has 3,979 (99.47%): 73 and 11. None of the 4,000 was among their training digits. This line and the short run are both wrong on 10 digits, on 9 of them with the same other digit: those labels may be wrong or unreadable, and nobody has looked at them. The lines are never mixed, and this is the comparison side by side.

## The second look on top of the grown rules

Until here every reader got the simple question. The growth experiments have since ended with rules that Haiku reads digits better with: one rule in words and 27 labelled example digits, one digit to a request, at 280 pixels. Their record gives 9,702 of 10,000 validation digits as the mean of three readings (97.0%), against 9,309 with the simple question. The standard procedure now runs with that reader in first place. This section was written on 23 December 2026 at 13:09 UTC, before any policy was learned for it. A stronger reader had read 20 training digits to find its price. The round ended unfinished: the policy was learned and frozen, and neither of its two tests was completed ([the end of this section](#the-second-look-on-top-of-the-grown-rules) says where it stopped).

**What the stored training readings show.** The growth study stored three readings of all 20,000 training digits of its larger set with these rules. Counting them costs nothing.

- The three readings have 19,439, 19,441 and 19,445 digits right (97.2%), and their majority 19,449. Haiku repeats its mistakes: of the 561 mistakes of the first reading, 478 are the same wrong digit in all three. So more readings of the same reader do not help, and a second reading gives away few mistakes: the first two differ on 109 digits.
- Its score gives them away. The first reading uses few scores, mostly 0.97, 0.95, 0.93, 0.90, 0.85, 0.80 and 0.60.

| doubtful: the score is at this level or lower, or the second reading differs | digits | of the 561 mistakes | the end if the stronger reader were always right |
| --- | --- | --- | --- |
| 0.80 | 1,883 (9.4%) | 383 | 99.11% |
| 0.85 | 3,657 (18.3%) | 454 | 99.47% |
| 0.90 | 6,578 (32.9%) | 509 | 99.74% |

**The procedure for this round,** with what differs from the standard one and why.

- The level of doubt is 0.85. At 0.80 the line could not end above 99.11%, and 0.90 sends a third of all digits to the stronger reader.
- The policy is learned on 10,000 of the 20,000 training digits, drawn by seed 0 (`--sample 10000`). The stronger reader's readings of this round have a limit of $15, validation test included.
- The 27 example digits are training digits. They are left out of learning (`--leave-out`): a reader that is shown a digit with its label has not read it.
- The first reader is the first stored reading and the second reader the second. A third reading adds one mistake to the doubtful digits, so it stays out.
- Three candidates for the second look, named from the cheapest: GPT-6.2 Sol with the simple question, Sol with the rules and their example digits, and the majority of those two and the first reader's own answer. Sol gets ten digits to a request. With the rules and one digit to a request, as Haiku gets them, Sol costs $0.0087 a digit against $0.0016 with ten, because it pays for the 27 pictures in every request: the provider client marks a prompt's shared part for the cache only for Luna. On 20 doubtful training digits Sol read 16 right with one to a request and 17 with ten.
- `learn` runs with `--levels 0.5:0.85:0.05 --max-depth 4 --min-gain 2 --within 10`, once without and once with the question about which digit the first reader answered. The policy without it is taken, unless the other has more than 10 digits more right on digits left out while learning.

**The validation test, fixed before the policy is learned.**

- The digits are the 10,000 validation digits of that larger set. No policy of this work has been learned or scored on them.
- The cheap tier is read already: the growth study stored three readings of these digits with the same rules. In the order of their run ids they are readings one, two and three, and they make three turns: one as first reader with two as second, two with three, three with one. Nothing in the readings decides the order.
- The stronger reader reads once every digit that the policy sends to it in any of the three turns, in the form the policy names. A digit it leaves unanswered keeps the first reader's answer.
- The score is the three turns summed: the number right with the second look against the first readers alone, with the test by request at 0.05. Each turn is printed beside the sum.
- This policy is scored once. If the growth experiments end with other rules in first place, a policy for those gets its own single test, and both are reported.
- How to read the figures: the rules were accepted step by step on these same validation digits, so the figure for the rules alone may flatter them. The second look is measured on the same digits against the same readings. A figure for digits that nothing was chosen on needs final digits.
- No official test digit is read for this.

**The final digits, added at 13:11 UTC, still before the policy was learned.** The growth experiments agreed at 13:10 UTC to one reading of the frozen policy on their final digits.

- After the validation test, whatever it shows, the same policy file is scored once on the 5,000 final digits of the growth's fourth round. Nothing is changed in between.
- The cheap tier is the growth study's own final reading of these digits with the same rules, five readings in all. Its readings one and two are the first and the second reader, as on the training digits. The stronger reader reads once the digits the policy sends it.
- Reported: the rules alone in reading one, the second look, the digits better and worse, and the exact two-sided p. The p is computed three ways, by digit, by the script's requests of ten and by the stronger reader's own requests, and the largest one counts.
- It is given twice: for all 5,000 digits, and without 410 of the 500 fives. MNIST has no unused fives left for one more set, so these 410 were training and validation digits of a test that was dropped ([the rule for graph against tree](graph-vs-tree-rule.md) has the details). No rule of the growth experiments was learned on them.
- The networks of [the other line](digit-network.md) are not readers here. No final digit is opened before the validation test is counted.

**The policy, learned on 23 December 2026 at 13:14 UTC and frozen.** `policy.json` with sha256 `752456c42caf11c47cf873346243533a6156b9b16ffd4154aa95509a0f55185c`. No validation or final answer had been opened. In words: Haiku's first answer stands when its second reading gives the same digit and the first scored itself above 0.85. Every other digit goes to GPT-6.2 Sol with the simple question, ten digits to a request. It was learned on 9,985 training digits, the sample of 10,000 without the 15 example digits in it.

| | right of 9,985 training digits |
| --- | --- |
| Haiku with the grown rules, alone | 9,693 (97.08%) |
| with the second look by Sol | 9,837 (98.52%), 1,888 digits looked at again (18.9%) |
| on digits left out while learning | 9,833 (98.48%), 9,829 to 9,837 by the way the folds are dealt |

- **The grown rules do nothing for Sol.** On the 1,888 doubtful digits Haiku has 1,648 right, Sol with the simple question 1,792, Sol with the rules and their example digits 1,786, and the majority of those two and Haiku 1,801. With the rules Sol reads 44 digits better and 50 worse than without them (p 0.62). The rules were grown on Haiku's mistakes.
- **Which reader.** Against Haiku alone Sol with the simple question gains 144 digits, with the rules 138, the majority of three 153. Sol with the simple question is taken as the cheapest within 10 of the best. The question about which digit the first reader answered was offered and not used.
- **Where Sol gains.** 85 digits on the 367 that Haiku scored 0.75 or lower, 43 on the 581 at 0.80 and 15 on the 931 at 0.85. On the 100 controls, where Haiku is trusted, Haiku has 99 right and Sol 98. So a higher level of doubt promises little.
- **What is left.** 148 mistakes: 52 where Haiku is trusted, and 96 where Sol is wrong. On 44 doubtful digits both forms of Sol give the same wrong digit, and on 25 of those Haiku gives it too.
- **Cost.** $0.000347 a digit, $3.47 for 10,000: Haiku twice, and Sol on 18.9% of the digits at $0.00083. The readings for learning cost $4.77 (Sol with the simple question $1.65, with the rules $3.12, on 1,993 digits each), the price test before them $0.23.
- The figure on digits left out tests only the rule for asking. The rules and their example digits grew on training digits themselves, so Haiku may read new digits worse.

**Cheaper forms, counted on the same training digits.** The owner asked on 23 December where money can be saved. These rows are counted from the readings above, on the 9,985 training digits the policy was learned on, so they flatter every row a little and none of them is a tested policy. The frozen policy is the last row and is the one that gets tested.

| per 10,000 digits | Sol reads | cost | right on the training digits |
| --- | --- | --- | --- |
| the grown rules alone, Haiku once | nothing | $0.95 | 97.08% |
| and Sol where Haiku scored 0.75 or lower | 3.7% | $1.26 | 97.93% |
| and Sol where Haiku scored 0.80 or lower | 9.5% | $1.74 | 98.36% |
| and Sol where Haiku scored 0.85 or lower | 18.8% | $2.51 | 98.51% |
| the frozen policy: a second Haiku reading as well, and Sol also where the two differ | 18.9% | $3.47 | 98.52% |

- **The second Haiku reading buys one digit.** Nearly every digit on which the two readings differ also has a low score. The second reading is 27% of the policy's price.
- **Half of Sol's reading buys little.** The digits Haiku scored 0.85 are half of what Sol reads and bring 15 of its 144 digits.
- **Sol with the simple question, ten digits to a request, costs a tenth** of Sol with the rules and one digit to a request ($0.83 against $8.65 for 1,000 digits), and reads the doubtful digits as well.

**Closed as not finished, 23 December 2026, 15:48 UTC.** The owner ended the experiments ("No more experiments"), after pausing them at 14:41 UTC. Neither test of this policy was completed:

- **The validation test was cut off and is not scored.** The three turns picked 1,872, 1,865 and 1,850 of the 10,000 validation digits, 1,998 together. Sol had read 360 of them when the provider's account ran out of credit, 41 seconds into the reading (13:21 UTC). No right or wrong answer of a validation digit was counted.
- **No final digit was opened.**

So this policy has figures on training digits only: 98.48% on digits left out while learning, against 97.08% for the grown rules alone. Whether that holds on new digits is not known. What stands above about the validation test and the final digits is a plan that was not carried out. This round cost $5.30.

## Photos: the learned rule is the fixed one

The growth experiments have the best photo result so far with a fixed rule ([EXPERIMENTS.md](../EXPERIMENTS.md#a-third-look-where-two-readings-disagree--23-december-2026)): Haiku reads each photo twice, once with the photo first and once with the question first, and Claude Opus 5.6 decides where the two answers differ. That gave 3,476 of 3,500 final photos (99.3%). To see whether a learned rule adds to it, the second look was learned on the stored readings of the 2,880 training photos of that test (23 December 2026, 13:50 UTC). No model was called and no validation or final photo was used.

- **The learned tree is that fixed rule.** It has one question, whether the second reading gives the same answer. With either order as the first reader it ends at 2,862 of 2,880 training photos (99.38%), the same on photos left out while learning. With the photo first, recall goes from 96.8% to 99.6% and the false positive rate from 0.6% to 0.8%. With the question first, recall stays at 99.6% and the false positive rate falls from 2.2% to 0.8%.
- **18 mistakes are left:** 4 of the 65 photos that Opus reads, and 14 on which both orders give the same wrong answer (8 real photos called AI, 6 AI photos called real).
- **Haiku's scores do not give those 14 away at a useful price.** They lean that way, but a stronger reader would have to read 480 more photos, 17% of all against the 2.3% it reads now, to reach 8 of the 14, and 1,720 to reach all of them.
- **What this cannot tell.** Opus has read only the 65 photos, so nobody knows whether it would get the 14 right. A test would need photos that nothing was chosen on, and the balanced final photos are used up.

So the fixed rule stands as it is for these photos, and no paid reading was made for this.

For a yes or no area the growth experiments also have a smaller tool, `scripts/ask_where_unsure.py`: two limits on one reader's score, learned on training images, and a second model that decides in between. The second look differs in three things. It compiles a tree from several stored readings (score levels, a second reader's agreement, the answer given), it picks among several stronger readers by what each gains, and it works for any number of labels.

## The official test digits

Written down on 23 December 2026 at 05:08 UTC, before any language model read an official test digit for this. The owner allowed one score of this line on the official 10,000 MNIST test digits (decision card, 23 December 2026, 05:06 UTC), and then made it depend on its worth (05:19 UTC): only if the score is worth its cost, and with prompt caching and batch calls. So no test digit is read until the validation score at 280 pixels and the price are known and the owner has seen both. What follows is fixed for the case that the reading happens. The project's 1,000 benchmark digits are among the 10,000 and count as used for this line from then on.

- **The policy** is the one learned at 280 pixels on the 1,920 training digits by the standard procedure above, as it stands before its validation test. Nothing in it is changed after the validation test, whatever that shows.
- **The set.** `scripts/build_official_test_set.py` writes the pictures of archive rows 60,000 to 69,999, a manifest and a plan that holds all 10,000 in its benchmark role and nothing to learn or to gate on.
- **The readings.** The two cheap readers read all 10,000 digits once at 280 pixels. The stronger reader reads only the digits the policy sends it.
- **The figure of the line** is the number right with the second look. The first reader alone is reported beside it, with the test by request.
- **One score.** No other policy is scored on these digits.
- **What stays closed.** The answers to single test digits are kept in the run records, for the audit. They stay out of everything that learns or designs rules, now and later, and every write-up says that this line has seen the benchmark once.

**What the reading would cost, and whether it is worth it (23 December 2026, 05:37 UTC, after the validation test).** No test digit has been read.

- At the prices of the validation run the 10,000 digits cost about $2.44: Haiku $0.40, Luna $0.47, and Sol $1.57 for the 19% it reads.
- Prompt caching is already at work where it can be. Haiku's fixed text is 626 tokens and was read from the cache in every request. The fixed text of the OpenAI readers is 160 tokens, too short for a cache.
- The asynchronous batch modes of Anthropic and OpenAI both take these requests at half price, which would make it about $1.22. Neither is built into RUSH: the judge worker sends each request and waits for it, so a batch path is new code for each provider (send, wait up to a day, collect, write the same run records). OpenAI's cheaper waiting tier is not offered for Sol. No Google reader is in this policy.
- The validation test already says what the reading would show: about 98%, give or take half a point. That is below the networks of 1998 (99.2%) and below the trained network on the same validation digits (99.47%). The reading can be done once, and the rules are still being grown. So the advice to the owner is to keep the one reading for the version of the rules that is meant to stand, and not to spend it on this one. The owner's coordinator agreed at 05:38 UTC: the language models stay off the official test digits until the grown rules are final. The owner's own condition was that the reading has to be worth its cost, and a later word of his goes here.

**Closed, 23 December 2026, 15:48 UTC.** The owner ended the experiments. No language model has read an official test digit for this work, and the reading stays undone.

Since the cost paragraph above was written, the growth experiments have built a half-price batch path for Claude (`--half-price` on the judge worker, 23 December, 15:36 UTC). It was tested against a stand-in and has not carried a paid reading yet. There is none for OpenAI.

## What the readings cost

Every paid reading of this work, 23 December 2026 (UTC), all on digits. They ran as normal runs, 68 paid ones, so the site's count of that day includes them. Eleven more were refused by a provider for missing credit in the first hours and cost nothing, and so were the requests after 13:21 UTC.

| test | from | to | cost |
| --- | --- | --- | ---: |
| Which stronger model reads the digits Luna is unsure about, on 495 training digits | 03:26 | 03:37 | $3.11 |
| Picture size, model by model, on the doubtful training digits (Luna on all 1,920 at 56 and 112 pixels) | 03:54 | 04:39 | $7.14 |
| The second look at the old picture sizes: its one test on 1,000 validation digits | 04:19 | 04:20 | $0.70 |
| Astra with one doubtful digit to a request in place of ten, 395 training digits | 04:22 | 04:42 | $1.57 |
| Sonnet, Opus and Fable as second readers, on the doubtful training digits | 04:42 | 04:46 | $3.63 |
| The second look at 280 pixels: two cheap readers on 1,920 training digits, five stronger readers on 622 | 05:04 | 05:22 | $7.99 |
| The second look at 280 pixels: its one test on 4,000 validation digits | 05:25 | 05:31 | $0.98 |
| On the grown rules: the price of Sol in three forms, 20 doubtful training digits | 12:57 | 12:59 | $0.23 |
| On the grown rules: Sol on 1,993 training digits, with the simple question and with the rules | 13:05 | 13:13 | $4.77 |
| On the grown rules: the validation test, cut off after 360 of 1,998 digits | 13:20 | 13:21 | $0.30 |
| all | | | $30.40 |

By model, in the row of the 280 pixel training round: Fable $2.60, Astra $1.66, Helium $1.54, Opus $1.47, Sol $0.53, Luna $0.09, Haiku $0.08. The validation test: Sol $0.63, Luna $0.19, Haiku $0.16. The network cost nothing: it trains on the owner's machine.

**By provider,** from the cost files of the 68 runs. The dollars are the worker's own, by its price list, not the providers' bills. Haiku's readings that the growth study paid for and this work only used are not in it.

| provider | cost | of it |
| --- | ---: | --- |
| OpenAI | $15.16 | GPT-6.2 Sol $7.37, GPT-6.3 Astra $7.22, GPT-6 Luna $0.43, GPT-6.1 Terra $0.14 |
| Anthropic | $7.94 | Fable 5.2 $4.65, Opus 5.5 $2.65, Sonnet 5.5 $0.40, Haiku 5.5 $0.24 |
| Google | $7.30 | Gemini Helium $5.58, Gemini 3.8 Flash $1.72 |

Up to 05:31 UTC that is $9.86, $7.94 and $7.30. The $5.30 after 12:57 UTC are all Sol's.

What these files say about the cache:

- **Nothing sent to an OpenAI model ever came back from its cache,** and $0.83 of the $15.16 was an extra for writing Sol's and Astra's prompts to it, at 1.25 times the input price. In the last round that was $0.59 of $5.30. The provider client these runs used set a mark for the cache only for Luna. The growth experiments' code sets it for every hosted GPT-6 judge since 23 December, 13:35 UTC, and no reading of this work ran with that.
- **Haiku is the one reader whose shared text was read from the cache** (365,584 of its 1,074,546 input tokens).


## What did not help

- Larger pictures for Luna as a judge: 1,867 right of 1,920 at 28 pixels, 1,852 at 56, 1,832 at 112.
- A question about which digit the first reader answered (`--answer-questions`): 1,890 in place of 1,892 on digits left out.
- One picture per request for Astra: 372 of the 395 doubtful digits, against 370 with ten.
- Cheap readers as the second look for photos: Haiku alone 1,851 of 1,920 training photos, 1,844 with Luna or a second Haiku reading looking again, on photos left out.

# Learn the rule, not the example: priors and fundamental rules in RUSH

**This is the core idea of the project. Read it before you change how RUSH drafts, checks or shows rules.** First written 20 December 2026, last updated on 28 December with the results so far.

A person who burns a hand on a stove does not learn "blue rings cause pain". They already know that fire causes heat and that heat damages cells, so one burn is enough. RUSH asks whether an AI labeler can learn the same way: a few examples, read through strong prior knowledge, giving a rule that holds on images it has never seen.

**What is principle and what is still a bet**

| | Status on 23 December 2026 |
| --- | --- |
| Learn the cause and the mechanism, not the surface cue | The project's guiding principle |
| Strong priors prevent overfitting, so a few examples are enough | Hypothesis. Consistent with the results, not yet tested on its own |
| A knowledge graph will beat a decision tree, because it can carry those priors | The project owner's hypothesis. **Not shown.** With rules in words the two tie on digits, twice, and on AI photos neither brings a proven gain. The graph got ahead once, 4,866 to 4,804 of 5,000 digits, in a test in which it alone could show labeled digits |
| Human labelers, policy teams and Decisions APIs will prefer to move freely through the rules | The project owner's hypothesis. Two Decisions APIs walked the fixed path of a grown digit tree and did not gain. The free form is not tested |

**Contents.** [The stove](#the-stove-example) · [Working by this idea](#working-by-this-idea) · [Three questions](#three-questions-to-answer-first) · [Hypotheses and evidence](#hypotheses-next-to-the-evidence) · [What the results suggest](#what-the-results-suggest) · [Free traversal](#free-traversal) · [Rule levels](#fundamental-rules-versus-surface-cues) · [Why priors prevent overfitting](#why-strong-priors-prevent-overfitting) · [Experiments](#experiments) · [Changes to RUSH](#what-would-change-in-rush) · [Risks](#risks-and-confounds)

A living copy with charts is kept in the project's doc space. When the two differ, update both.

## The stove example

You hold a hand over a lit stove and it hurts. The overfit rule is "blue rings cause pain". Nobody learns that rule, because everyone arrives with near-perfect priors:

> Fire causes heat, and heat causes cell damage when I hold my extremities nearby for too long.

Those priors already say what matters and what does not. So a person skips three tests that a pure pattern learner would need:

| Test a pattern learner would need | Why a person skips it | The same thing in machine learning |
| --- | --- | --- |
| Go to the neighbor's house and try their stove | The rule is about fire, not about this stove | Generalizing to a new source |
| Rotate the hand and try again | The rule does not depend on the angle of the hand. It is rotationally invariant, and a person knows that already | Invariance to a change that does not matter |
| Try a red campfire | Red is a little cooler than blue and still burns. Color comes with the heat and does not cause the burn | A shortcut: a feature that goes with the label without causing it |

The rule has a cause (fire), a mechanism (heat, then cell damage) and conditions (extremities, nearby, too long). The burn only confirmed which known mechanism applied. That is what a prior is: knowledge that narrows the possible rules before any example arrives.

The conditions matter as much as the cause. They also say when nothing happens: a quick pass of the hand, or a blue ring with the gas off. A surface rule cannot say that, because it does not know why it worked.

## Working by this idea

For anyone, person or agent, who works on RUSH:

1. **Compare with the simple question first.** The judge brings its own priors, and the question alone already uses them. A graph or a tree has to beat that, not just beat the other one.
2. **Ask for the why.** Write a rule as cause, mechanism, visible effect and exceptions. If the only support for a rule is that it separated the training images, record it as a surface cue.
3. **Ask the three stove questions of every rule.** Would it hold on images from another source? On the same image mirrored, turned or saved again? When the cue appears without the cause, or the cause without the cue?
4. **Never tell a judge to ignore what it knows**, unless that is the test. The round-one prompt did ("do not import outside priors about generative imagery"), and dropping that long prompt gave the largest gain so far.
5. **Change one or two rules per step**, so each change in recall or false positive rate (FPR) has one main cause.
6. **Keep the recall and FPR gate.** Priors can be wrong. The gate is how the data corrects them.
7. **Keep a hypothesis a hypothesis.** Put each new result next to the claim it bears on, in the [table below](#hypotheses-next-to-the-evidence), also when it goes against the claim.

### A hint written by hand teaches nothing

<a id="hand-written-hints"></a>**A mistake of 28 December 2026, kept here so that nobody repeats it.** Before anything was learned from Qwen 4's own mistakes, a Claude session wanted to know whether words help at all. It wrote a sentence or two about each digit, such as what a 2 and a 7 look like, and gave Qwen 4 the ones for the two digits in question, on top of six similar labeled digits. That left [65 mistakes in place of 54](COORDINATION.md#small-test-result). Then the session let the real growth wait for a second test of this kind.

- **The sentences told the model what it already knows.** Of the 12 answers that they spoiled, 10 went back to the model's first, wrong answer, with our sentence as the reason.
- **Nothing was learned in them.** They came from somebody's idea of a digit and not from the model's mistakes. So they could not say whether learned rules help.
- **They were a hint for one model.** What is tuned for one model cannot be compared across models.

The model comes with strong priors, its base knowledge. So every experiment starts from the simple, generic question of the use case, the same for every model, and a graph or a tree adds only what the model still gets wrong. That is where the [rules for every experiment](COORDINATION.md#experiment-rules) come from.

## Three questions to answer first

Every comparison starts from the simple question, measured in the same run, on the same images, with the same readers. Better means that recall rises or FPR falls, that neither slips by more than 0.03, and that the change passes the sign test ([the gate](TECHNICAL-REFERENCE.md#6-the-gate)).

| Question | Compare | Answer so far |
| --- | --- | --- |
| Does growing a graph help? | The graph a run keeps, against the question it started from | **Digits: yes.** Two rules in words bring Haiku from 4,695 to 4,746 right of 5,000 final digits, and from 4,705 to 4,751 on 5,000 others. [One rule and 27 labeled digits](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026) bring it from 4,673 to 4,866 on a third set (each p < 0.001). **AI photos: not proven.** 965 against 962 of 1,000 (p 0.43), and the last round kept nothing |
| Does a tree improve decisions? | A grown tree, against its own model asked the question directly | **Digits: yes,** 4,740, 4,744 and 4,804 right on the same three sets (each p < 0.001). **AI photos: not proven,** 963 against 961 of 1,000 (p 0.42). Earlier trees that grew from an empty start did worse than the question |
| Which is better, the graph or the tree? | Both on the same images with the same reader | **Digits: with rules in words a tie,** 4,746 to 4,740 (p 0.49) and 4,751 to 4,744 (p 0.47). In the third test the graph has [4,866 and the tree 4,804](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026) (p < 0.001), but only the graph could show labeled digits there, so that test does not say which form is better. **AI photos:** no difference, 963 each. In round one, with Gemini reading both, the graph got 173 and the tree 158 |
| Does it help the three judges together? | The majority of Haiku, Luna and Gemini 3.5 Flash-Lite, with the policy and with the question alone | **Not shown.** Of [seven comparisons](../EXPERIMENTS.md#what-the-labels-of-luna-and-gemini-taught-us) one is a clear gain, the tree in the first digit test (23 more right of 5,000, p < 0.001). The tree in the second did not repeat it. All of these policies grew from Haiku's mistakes alone |

Sources: [the answer of 23 December](../EXPERIMENTS.md#the-answer--22-and-23-december-2026), [results for 20 to 22 December](RESULTS-2026-12-22.md), [tree growth](tree-growth.md), [round-one findings](FINDINGS-round-one.md). The growth studies are read on final images that no growth step had seen, with Haiku as the learner. The round-one scores use an older benchmark that has been read many times.

**Not counted on this page:** runs in which Claude Sonnet 5.6 or Opus 5.6 labeled, because they used other photos and dearer labelers. What they showed stands in [a section of its own](../EXPERIMENTS.md#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026).

## Hypotheses next to the evidence

H1 to H5 date from 20 December. H6 to H8 are the project owner's, recorded on 22 December, and so is H9, recorded on 23 December.

| | Hypothesis | What the results show so far | What would prove it wrong |
| --- | --- | --- | --- |
| **H1** | Rules that name a mechanism hold up when the source, angle or encoding changes. Surface cues do not | One case. Adding "Is the image square?" to the round-one tree raised recall from 7% to 87% and false alarms from 0% to 41%. Within groups of the same shape and source, its separation fell from 0.36 to 0.11. The photo graph's kept rule names a mechanism, matching light reflections in both eyes. It helps the judge that learned it and harms four others. No rule of the agreed studies has been through a shift test | Both kinds of rule lose the same amount under the same shift |
| **H2** | Priors let a labeler learn from fewer examples | For, but without the comparison that would settle it. The question alone gets most images right, which is the judges' own prior. On top of it, 24 labeled pictures of its own mistakes take Haiku from 9,330 to 9,647 right of 10,000 digits, with [no rule in words](../EXPERIMENTS.md#example-pictures--23-december-2026). On 5,000 fresh digits [27 random labeled ones](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026) take it from 4,682 to 4,775, and 27 chosen by its mistakes, with one written rule, to 4,866. On AI photos it is mixed: eight labeled ones bring Haiku from 2,764 to 2,795 right of 2,880 training photos when ten come together, and from 2,825 down to 2,758 when each comes alone. Chosen for each digit, [six more examples](../EXPERIMENTS.md#examples-chosen-for-each-digit) take the digit graph from 9,708 to 9,822 of 10,000 training digits. A Decisions API gains as well: on [4,975 fresh digits](../HANDOFF.md#example-pictures-against-a-simpler-choice) GPT-6 Luna goes from 4,565 right to 4,677 with 12 random labeled digits, to 4,725 with ten of its own surest mistakes, and to 4,710 with 12 that a graph chose by the most frequent confusions, no clear difference from the ten. Qwen 4 on our own cards gained nothing certain from Haiku's 27 labeled digits and rule: [486 right of 500 instead of 477](../EXPERIMENTS.md#qwen-4-first-part), which can be chance (p 0.08). Six similar labeled digits on a second look help it a great deal: [25,900 right of 26,278](../EXPERIMENTS.md#qwen-4-decembers-digits) in place of 25,210. In [the small test](COORDINATION.md#small-test-result) sentences about the digits, written by hand, on top of them brought it down from 4,546 to 4,535 right of 4,600 | Learning curves with and without priors have the same shape |
| **H3** | The graph led in round one because of its priors, not its format | Mixed. A tree compiled from the same graph still lost, 158 to 173, so format explains part of the gap. In the growth studies writers with the same priors wrote for both forms. With rules in words both end level, which speaks for the priors and against the format. Once a graph's rule could also hold labeled digits, the graph got ahead. The tree could not show any, so this speaks for examples and not for either form | The graph keeps its lead whether or not either one has priors |
| **H4** | Rules learned with priors converge on the same few rules | Without priors, five MNIST trees agreed little: 42% of questions recurred, and 1 of 10 pairs of trees shared a first question. With the simple question as the start, every digit graph and tree began with the lower half of the 8, also in the fourth round, and two photo graphs found the same rule about eye reflections. | Rules recur equally often with and without priors |
| **H5** | The gate catches a wrong prior | Partly. It refused the square-image rule and all 17 drafts of 21 and 22 December. In the fourth photo round it refused all 16 rules, most of which did clear harm. No wrong prior has been planted on purpose | A planted wrong prior passes every check |
| **H6** | **A knowledge graph will beat a decision tree**, because it can carry the priors: why a cue matters, and when to ignore it | **Not shown.** With rules in words graph and tree tie on digits, twice, and on AI photos neither brings a proven gain. [In the last digit test](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026) the graph is ahead, 4,866 to 4,804 of 5,000 (p < 0.001). But it alone could show labeled digits, and half of its gain comes from any labeled digits. So that is a result about examples, not about the form and not about priors. For: the graph led in round one, 173 to 158 (p 0.013), and in words it lifts a second model, Gemini 3.5 Flash-Lite, where the tree helps only the reader it grew with. Against: both do harm to Luna, and the one clear gain of the three judges' majority is a tree's | On the same images and reader, a grown tree matches or beats the grown graph on recall and FPR |
| **H7** | **The graph is the more natural form for people and AI** when a prompt is being optimized | Not measured. No study has given a drafter or a person the same mistakes in both forms | Drafters and policy reviewers write, find and fix rules as well or better in tree form |
| **H8** | **Human labelers, policy teams and Decisions APIs (Jev, OpenAI, Gemini) will prefer free traversal** over one fixed path of questions | Not tested directly. On 23 December [a grown digit tree](../EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree) made OpenAI's Decisions API worse than the simple question, 3,916 against 4,636 of 5,000, and brought Google's no clear change, 4,742 against 4,758. Nobody has compared that with the same rules read freely. See [free traversal](#free-traversal) for the nearest evidence | With the same rules and reader, the fixed path is as accurate, as fast and as well liked |
| **H9** | **A much larger graph would have got further:** many rules in clusters, each for another kind of mistake, as the tree has its depth | Not tested. The setting for it is built ([`--clusters`](TECHNICAL-REFERENCE.md#clusters)), and no run has used it. On 23 December the graphs kept three, two, one and no changes, the largest tree twelve. For: a digit graph was stopped by hand while drafts with a good score were left unchecked, and pictures of what was still wrong helped it further. Against: those drafts repaired the same mistakes, its last three steps kept nothing, and it still beat the larger tree, 4,866 to 4,804 of 5,000. On AI photos 144 rules were written and one was kept. [What held the graphs back](../EXPERIMENTS.md#why-the-graphs-stayed-small--23-december-2026) | From the same start, images and money, a graph that may keep several rules per step ends no better than one that keeps one at a time |

## What the results suggest

**The judge already holds the fundamental rule.** This is our reading, not a result. On AI images and handwritten digits, the simple question is right 94% to 98% of the time with no rules at all. The model has seen countless hands, shadows and digits, as a person has met fire and heat. A rule learned from a few mistakes then has little to add and can get in the way, like telling someone who knows about fire to watch for blue rings.

**Where a rule did help,** on digits, it repaired one firm habit: Haiku reads a quarter of the 8s as something else, mostly as a 9. The rule says what makes an 8. Showing the judge a few of its own mistakes did more than telling it: [27 labeled digits and one rule](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026) take the 8s from 340 to 482 right of 500. On photos the largest gain came from [one photo per request](../EXPERIMENTS.md#one-image-per-request--23-december-2026), without any rule.

Four findings fit that reading:

- **Letting judges use what they know helped more than any rule.** The round-one prompt told judges to use only the supplied policy and to import no outside priors. A short prompt with the same graph took the panel from 169 to 193 of 200 right, and a repeat got 188. The short prompt changed several things at once, so this does not isolate the ban. The closest single test lifted only the ban, on Luna: 138 to 144 right, 16 fixed and 10 broken, which is within chance (p 0.16). [Prompt audit](genai-judge-prompts.md)
- **The written graph did not add to the question.** The question alone was ahead in all six paired readings, 192 to 194 right against 181 to 191.
- **Naming a mechanism was not enough.** Many December drafts already read like mechanisms. One said to "favor photographs when smoothing reduces surface texture but preserves coherent fine contours and physical overlaps". It fixed four images and broke six. A sound reason does not help if the judge already knows it, or if the rule tips the balance between recall and FPR.
- **Written lines added nothing to labeled pictures.** On 26 December GPT-6 Luna, in OpenAI's Decisions API, made 57 mistakes on 1,300 digits with twelve labeled ones in front, 58 with a written rule as well, and [92 with an exception to that rule](../HANDOFF.md#example-pictures-against-a-simpler-choice). The rule was about a 0 read as a 6, and with its exception 19 of 130 zeros were read that way in place of 7. On 28 December it was the same with Qwen 4: [sentences written by hand](#hand-written-hints) on top of six similar labeled digits repaired one answer and spoiled 12.

**Where a written policy should matter.** Priors cover facts about the world: what fire does, what a hand looks like. They cannot cover a house rule, such as one site's own definition of racy content. No one can guess that, however good their priors. A task built on such a rule is the fairest test of whether RUSH can learn, and the [hidden-rule test](#experiments) is the first small version of it.

**A rule needs a reader that sees the evidence.** On [photos of newer generators](../EXPERIMENTS.md#photos-of-newer-generators-a-trial--23-december-2026) Haiku misses every fifth AI photo. Neither 36 written rules nor labeled pictures nor 150 small questions help it, because it does not see what gives the photo away. There is a cheap test for that before any growth: does moving the cutoff on the reader's own confidence, cross-checked, gain anything? For Haiku it does not.

## Free traversal

**What it means here.** The reader can use whichever rules the item calls for, in any order, and weigh several together. A tree allows one path: each answer decides the next question, and a wrong answer near the top cannot be taken back.

| Reader | Fixed path (tree) | Free traversal (graph) |
| --- | --- | --- |
| Human labeler | Answers the questions in order, also when the deciding cue is obvious | Goes straight to the rule that fits, then checks its exceptions |
| Policy team | Has to place each new rule on a branch, and may need it on several | Adds a rule once and links it to its exceptions |
| Decisions API | A question that depends on an earlier answer needs a separate request | All rule questions go in one request about the same item |

**Why it is plausible.** The Decisions APIs are built for many independent questions about one input. OpenAI's guide puts independent questions in one request and asks for separate requests when a decision depends on an earlier answer ([guide](https://developers.openai.com/api/docs/guides/decisions)). Google describes asking hundreds of questions about one shared input ([Gemini Decision 2](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/)). That is about how they are used and priced. It says nothing yet about accuracy.

**The nearest evidence, none of it a direct test:**

- The fixed path brought two Decisions APIs nothing on digits. Down [the tree of digit test 3](../EXPERIMENTS.md#the-decisions-apis-on-the-grown-tree), which starts with the simple question, OpenAI's got 3,916 of 5,000 right and Google's 4,742, against 4,636 and 4,758 with that question alone. The tree had grown from Haiku's mistakes, and it helps Haiku. So this says more about a tree that does not carry over from one reader to another than about the fixed path. On AI photos a tree helped Google's API, 884 against 865 of 1,000 (p 0.013).
- The trees of 21 December asked only yes or no questions, without the simple question first. They did worse than one direct question on both datasets. On MNIST, Gemini Decision 2 got 185 right directly and 120 through the merged tree, and OpenAI's got 169 and 34.
- That is not all the path's fault. Scored one question at a time, OpenAI's API answered the tree's compound shape questions worse than always saying "no" (326 against 340 right of 500).
- Letting a Decisions router pick the relevant rules per image (12.9 of 17 on average) got 177 right against 173 with the whole graph. The difference is within noise, and it cost slightly more.

**The test that would settle it (E6 below).** Write one set of rules. Let the same reader use it three ways on the same images: the question alone, the question with all rules read freely, and the rules as a fixed path. Compare recall, FPR, cost and time. Then repeat with people: labelers timed on both forms, and policy reviewers asked to find and fix a wrong rule in each. Hosted Jev took text only when last checked on 22 December, so it needs a text policy task.

## Fundamental rules versus surface cues

A rule sits on one of four levels. Only the top two should survive a change in the data.

| Level | What the rule says | Stove | AI images | MNIST digits | Holds when the data changes? |
| --- | --- | --- | --- | --- | --- |
| 1. Observation | This example had this label | "This stove hurt me" | "Image 123 is AI" | "This exact picture is an 8" | No |
| 2. Surface cue | Something that came with the label in this data | "Blue rings cause pain" | "Square images are AI" (249 of 250 AI images in the round-one set are square) | "Ink at the center of the grid means 8" | Only in data collected the same way |
| 3. Mechanism | Why the label happens, and when it does not | "Fire makes heat, and heat damages cells if the hand stays close too long" | "A generator draws hands as texture with no skeleton behind them, so finger counts and joints drift; not when blur, gloves or a prosthetic explain it" | "An 8 has two closed loops; a 3 leaves both open on the left" | Yes, across sources, angles and colors |
| 4. Principle | The fundamental rule that many mechanisms follow from | "Heat damages tissue" (also true of kettles, irons and the sun) | "A photo records light from a real scene, so it obeys physics, anatomy, optics and spelling; a generator has no scene behind it, so it fails where the whole image must agree" | "A digit is defined by how its strokes connect, not by where the ink lands" | Yes, also in new areas, as long as the principle is true |

A learner that starts from labels alone climbs from the bottom and often stops at level 2, because a surface cue is the easiest thing that fits. A learner with strong priors starts at levels 3 and 4 and uses the examples to find which mechanism applies and where its edges are.

The round-one graph `v0.1` was an AI draft from a cold start, before any rule had been learned from labels. It sits mostly at level 3, and its boundary nodes say what is not evidence, such as compression, filters and game renders. Those nodes are the red campfire. It is retired, and every new run starts from the question with no rules (`v0.0`).

**What the round-one tree learned from labels alone** sits at level 2 or below:

| Question the tree arm proposed | Level | What happened |
| --- | --- | --- |
| "Are the image's width and height equal?" | Surface cue (file format) | Refused at the gate: recall rose from 0.07 to 0.87 and FPR from 0 to 0.41 |
| "A thin bright outline tracing the main subject's edge" | Surface cue | Kept under the old F1 gate. Yes on 74 of 100 AI images and 60 of 100 photos |
| "Is a person wearing eyeglasses or sunglasses?" | Subject proxy | Kept under the old F1 gate on 6 yes answers. Refused on replay under the recall and FPR gate |
| "Is a nonhuman animal the main subject?" | Subject proxy | Proposed, not chosen |

## Why strong priors prevent overfitting

With few examples, many rules fit equally well. A learner without priors picks whichever fits best, which is usually the shortcut. On 100 training images, "square", "thin bright outline" and "eyeglasses" all separated some AI images from photos. Nothing in the labels says that these are worse rules than "hands with fused fingers".

A prior ranks the candidate rules before any example arrives:

```
p(rule | data) ∝ p(data | rule) · p(rule)
```

When there is little data, the prior decides. A rule that comes with a mechanism gets a high prior. A rule whose only support is that it fit this sample gets a low one, and needs much more evidence.

- **Less variance.** A prior accepts a little bias in exchange for a large cut in variance, and variance is what overfitting is.
- **Fewer false discoveries.** Without priors, a learner tries many candidate rules, and each one is another chance to fit noise. Priors shrink the search to a few plausible rules.
- **Few examples are enough.** The judge arrives knowing hands, light, text and strokes. The policy points that knowledge at the right mechanism, and the examples confirm it and set the limits.

**A strong prior only helps when it is right.** "Smooth skin means AI" would flag every beauty-filtered photo, and a few examples would not wash it out. That is why the recall and FPR gate stays.

## Experiments

**Agreed on 22 December.** The [baseline is done](../EXPERIMENTS.md#baseline-on-1000-images--22-december-2026). The two growth studies are separate work streams. Both have ended since 23 December ([HANDOFF.md](../HANDOFF.md)).

| Run | What it does | What it says about this page |
| --- | --- | --- |
| 1. Baseline | Three judges answer the simple question twice, and two tree models once, on 1,000 GenAI and 1,000 MNIST validation images | The score every graph and tree must beat, and how much answers change between readings |
| 2. GenAI growth | One graph and one tree, 5,760 training, 5,000 validation and 1,000 final photos in the third round | H6, and the first two of the three questions, for AI images. Done, nothing proven |
| 3. MNIST growth | The same on digits, 20,000, 10,000 and 5,000 | The same for digits. Done. Graph and tree both help, with a tie between them, twice |
| 4. The fourth round | Both again with one image per request. The digit graph may also show pictures | H2. Photos: nothing kept. [Digits: both beat the question](../EXPERIMENTS.md#the-fourth-round-digits--23-december-2026), and the graph, which alone could show labeled digits, gets more right than the tree. For H6 it says nothing |
| 5. Photos of newer generators | [Haiku gets 87% right there and nothing helps it](../EXPERIMENTS.md#photos-of-newer-generators-a-trial--23-december-2026), so no policy grew for it. Claude Sonnet 5.6 and Opus 5.6 labeled there instead | Nothing for the hypotheses on this page, because the labelers and the photos were others. [An additional insight](../EXPERIMENTS.md#newer-photos-with-claude-sonnet-and-opus-as-labelers--23-december-2026) |
| Hidden-rule test | Digits with a label from a rule the judges are not told | Nothing. [Dropped](graph-vs-tree-rule.md#the-hidden-rule-test) by the owner |

The plan ends with the comparison that bears on H6: three judges and two Decisions APIs each read the simple question, the final graph and the final tree on 1,000 fresh images per dataset, used once. Compare the graph and the tree within one reader, and each with that reader's own answer to the question.

These runs can say which form wins. They cannot say that priors are the reason. That needs E1 or the shift tests in E2, for example learning on two image sources and testing on a third.

**Proposed, not agreed or built.** Cheapest first. Costs are rough estimates from round-one prices.

| Test | For | What it does | Cost |
| --- | --- | --- | --- |
| E0. Grade the rules we have | H1 | Two raters place the 17 `v0.1` nodes, the 34 December tree questions and the drafts that reached validation on the four levels, then compare how each level held up | No judge calls |
| E1. Priors by format | H3, H6 | The 2x2 below plus the question alone, with the short judge prompt | $3 to $6 |
| E5. Plant a wrong prior | H5 | Add "square images are AI" or "smooth skin means AI" and see which check stops it | About $1.50 |
| E6. Free or fixed path | H8 | The same rules read freely and as a fixed path, against the question alone, with both Decisions APIs and one judge | A few dollars |
| E7. People and drafters | H7, H8 | Labelers and policy reviewers use both forms. A drafter gets the same mistakes and writes a rule for each form | People's time, about $5 of drafting |
| E2. Shift tests | H1 | Read the E1 policies on the three shifted sets below | $8 to $15 |
| E3. Learning curves | H2 | Grow both forms with and without priors from 10, 25, 50 and 100 training images | $15 to $60 |
| E4. Convergence | H4 | Two five-tree forests, with and without priors in the drafter | About $15 each |

The 2x2 in E1 separates priors from format:

| | Tree (yes/no questions) | Graph (whole text to the judge) |
| --- | --- | --- |
| **Rich priors** (why, mechanism, exceptions) | The graph's rules as questions that keep each exception | `v0.1` as written |
| **Poor priors** (cues only) | Questions drafted from labels alone | The same cues without the why and the exceptions |

Every cell is compared with the question alone, which measures the judge's own prior. H3 predicts that moving between rows changes the score more than moving between columns. Use the short prompt in every cell. The long one bans outside priors and would decide the test in advance.

The three shifted sets in E2 are the stove's three tests:

- **The neighbor's stove.** AI images from generators, and photos from cameras, that are not in the training data.
- **The rotated hand.** The same images mirrored, turned 90 degrees and saved again as a lower-quality JPEG. Nothing is cropped.
- **The red campfire.** Pairs where cue and cause come apart: AI images that are not square beside photos that are, and photos with beauty filters beside stylized AI art.

## What would change in RUSH

Nothing in this list is built.

1. **A template for every rule:** cause, mechanism, visible effect, exceptions. A tree question carries its exceptions inside it: "Do the hands show extra or fused fingers that blur, gloves, a prosthetic or a crop cannot explain?"
2. **The drafter gives the why.** A rule supported only by the training images is recorded as a surface cue and needs a larger effect before the gate sees it.
3. **An invariance check:** score each candidate on mirrored and re-saved copies of its training images, and refuse it when its separation falls by more than half.
4. **The rule level in the audit trail,** set by the drafter, checked by a rater and shown beside each rule.

Put each one behind a switch that is off by default, so earlier runs stay comparable. A principle written at the root (level 4) is a separate test: every run starts from the bare question, so a root principle is a policy that has to beat it.

**How the policy grows.** The owner's rule is one or two rules per iteration, 10 or 20 iterations in a full cycle, and several cycles if needed. The code calls an iteration a "cycle". Today a live run drafts one rule per step for five steps, and since 22 December runs are not chained: each one starts again from the question. Small steps give each change in recall and FPR one primary driver. The site shows that key rule beside the plot, so an accepted step should record the rule, its level and mechanism, its change in both rates, and the images it fixed and broke.

## Risks and confounds

| Risk | Why it matters | How to handle it |
| --- | --- | --- |
| The judge brings its own priors | No version is free of priors. "Poor priors" only means the policy carries none | Always measure the question alone |
| Too little room to improve | At 97% right, 200 images leave about six mistakes to fix | 1,000 validation images, or a task with a house rule |
| Format, not priors | The compiled tree lost with the same source | The 2x2 measures format on its own |
| Different readers | Graph judges and tree models are different models and interfaces | Compare each with its own direct question, then use one reader for both |
| Author, not priors | `v0.1` was written by an AI model with general knowledge of the task | Rich and poor versions share the same cues and author |
| A strong wrong prior | It raises FPR, the costly error in trust and safety | The gate stays, and E5 tests it on purpose |
| Generators improve | Artifact rules weaken over time | State rules as principles, and refresh the images |
| Reused validation images | Every run reads the same set | Final claims only on the sealed benchmark, read once |

## References

- Geirhos et al., [Shortcut learning in deep neural networks](https://arxiv.org/abs/2004.07780), Nature Machine Intelligence 2, 665 to 673 (2020).
- Lapuschkin et al., [Unmasking Clever Hans predictors and assessing what machines really learn](https://pmc.ncbi.nlm.nih.gov/articles/PMC6411769), Nature Communications 10, 1096 (2019).
- Lake, Ullman, Tenenbaum and Gershman, [Building machines that learn and think like people](https://arxiv.org/abs/1604.00289), Behavioral and Brain Sciences 40, e253 (2017).
- Tenenbaum, Kemp, Griffiths and Goodman, [How to grow a mind: statistics, structure, and abstraction](https://collaborate.princeton.edu/en/publications/how-to-grow-a-mind-statistics-structure-and-abstraction/), Science 331, 1279 to 1285 (2011).
- Arjovsky, Bottou, Gulrajani and Lopez-Paz, [Invariant risk minimization](https://arxiv.org/abs/1907.02893), arXiv 1907.02893 (2019).
- Schölkopf et al., [Toward causal representation learning](https://arxiv.org/abs/2102.11107), arXiv 2102.11107 (2021), also in Proceedings of the IEEE.
- [ACT: Agentic Classification Tree](https://arxiv.org/abs/2509.26433), arXiv 2509.26433 (2025). Yes/no questions in plain language as splits, grown and refined on text. Our tree grows in this spirit.
- Mesabah, Elmansoury, Großmann, Neigel and Vollmer, [MYOPIA: Understanding the Limits of Tree-Based Reasoning in Vision-Language Models](https://arxiv.org/abs/2610.21573), arXiv 2610.21573 (2026). Trees written from the class names read images worse than the direct question in all 12 cases.

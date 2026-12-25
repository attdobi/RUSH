# A trained digit network, beside the rules

RUSH learns rules for language-model judges. A network trained on tens of thousands of labelled digits is the other way to read digits, and on MNIST it is the way that holds the records. `scripts/train_digit_network.py` trains such networks so that the two can be shown side by side.

**The two lines are never mixed.** A network's score is not a score of the rules, and a table or chart that shows both names each line.

## What is fixed before any training

- **Data.** The committed archive of all 70,000 MNIST digits (`data/images/mnist-classification/mnist_full.npz`). Rows 0 to 59,999 are the official training digits, rows 60,000 to 69,999 the official test digits.
- **What a network never sees.** No official test digit. No digit that a study uses for validation, as a final digit or in the benchmark: every row of the manifests given with `--manifest` is left out, except the training digits of the plans given with `--plan`.
- **Held-out digits.** 3,000 of the remaining training digits are set aside by the seed. They are an honest check. Nothing is chosen on them.
- **Recipe.** After [An et al. 2020](https://arxiv.org/abs/2008.10400): three plain convolutional networks with 3x3, 5x5 and 7x7 kernels, no pooling, batch normalisation after every layer. Adam at 0.001, falling to a twentieth over the run. Batches of 120. Every batch is shifted by up to 20% and turned by up to 20 degrees. The weights are averaged over the steps, and the average after the last epoch counts. No epoch is picked by looking at a score.
- **The ensemble** answers with the mean of its networks' probabilities.

## Commands

PyTorch is needed and is not a requirement of this repository. Install it apart, in an environment of its own.

```sh
python scripts/train_digit_network.py train --out <folder> \
    --manifest <manifest.jsonl> --plan <plan.json>
python scripts/train_digit_network.py score --out <folder> \
    --manifest <manifest.jsonl> --plan <plan.json> --role gate
```

`train` writes one file per network and `training.json` (the recipe, the digits counted, the held-out rows). `--epochs` shortens a run, with the same fall of the rate over the run. `--only-plan-training` trains on the plan's own training digits and nothing else: what a network learns from the very digits the rules were learned from. `--keep-out-training` leaves those digits out too, for a network that is to be checked on them. `--leave-out-rows <file>` leaves out the archive rows listed in a file as well, one row at the end of each line, whatever a plan says: for the closed digits of a study whose manifest is not at hand. The record keeps their number and a hash of the list.

`score` prints right answers on the held-out digits and on the plan's validation digits, for each network and for all together. It also writes the ensemble's answers for the plan's images as votes (`answers-<role>.jsonl`), so that `scripts/second_look.py` can read the network like any other reader.

The official test digits are scored only with `--official-test --allow-benchmark`, and then as counts alone. No answer for a single test digit is kept, so the sealed benchmark stays unread for everything that learns rules.

## The official test digits

Written down on 23 December 2026 at 05:08 UTC, before any network was scored on an official test digit. The owner allowed one score of this line there (decision card, 23 December 2026, 05:06 UTC).

- **The networks scored there are trained as the published records are,** with `--all-official-training`: all 60,000 official training digits, the same recipe, 150 epochs, the three networks, seed 0. No digit is held out and nothing is chosen on a score.
- **They have seen the studies' validation and final digits,** which are official training digits. So they are scored on the official test digits and on nothing else, and no answer of theirs is written. `score` refuses any other use of such a folder.
- **One score:** the three networks together, once. The count of each network alone is printed beside it and is not the line's figure.
- The networks trained without the studies' digits, by the protocol above, are scored on validation digits only and never on the official test digits.
- A network that has seen every official training digit is never a reader or a second look in a study, and every write-up says that this line has seen the benchmark once.

```sh
python scripts/train_digit_network.py train --out <folder> --all-official-training
python scripts/train_digit_network.py score --out <folder> --official-test --allow-benchmark
```

**The score, 23 December 2026, 12:52 UTC: 9,969 of the 10,000 official test digits (99.69%).** The three networks together, scored once. Each alone: 9,966 (3x3), 9,962 (5x5) and 9,957 (7x7). They trained for 150 epochs on all 60,000 official training digits, 86, 66 and 108 minutes on the owner's machine. Only counts were written, and no answer to a single test digit was kept or looked at. This line has now seen the benchmark once, and these networks are not scored on it again.

How it stands against published figures on the same 10,000 digits:

| | right of 10,000 |
| --- | --- |
| support-vector machine of the original 1998 paper | 9,920 (99.20%) |
| **these three networks, one run, the last epoch, nothing picked by a test score** | **9,969 (99.69%)** |
| committee of 35 networks, Cireşan et al. 2012 | 9,977 (99.77%) |
| An et al. 2020, a vote of three such networks, "up to" | 9,987 (99.87%) |
| An et al. 2020, their two-level ensemble, "up to" | 9,991 (99.91%) |

So the network line is well above the classic figures and below the record. The paper's figures are the best of many runs and are read off the test digits ("up to"). Here one run was fixed in advance: one seed for each network, the averaged weights after the last epoch, one score. More seeds would close a part of the gap. Picking the best of them on the test digits is what this protocol rules out.

## Results

Fill this in from a run's `score-<role>.json`, never from memory, and name the number of epochs and of training digits with every figure. Digits are read at their original 28 pixels. No figure in this section is on the official test digits: the one score there is in the section above.

| run | epochs | training digits | held-out digits (3,000) | validation digits of MNIST-1920 (1,000) | validation digits of MNIST-5760 (5,000) |
| --- | --- | --- | --- | --- | --- |
| first short run, 23 December 2026 | 10 | 49,400 | 2,978 (99.27%) | 992 (99.20%) | 4,971 (99.42%) |
| only the 1,920 training digits of the rules (`--only-plan-training`), 23 December 2026 | 800 | 1,920 | 2,973 (99.10%) | 991 (99.10%) | 4,950 (99.00%) |
| full run, every closed digit of the three sets left out, 23 December 2026 | 150 | 40,400 | 2,994 (99.80%), another draw of 3,000 | 994 (99.40%) | 4,973 (99.46%) |

The short run took under 15 minutes for the three networks. Each network alone: 2,981, 2,979 and 2,975 of the held-out digits, 994, 993 and 992 of the 1,000, and 4,971, 4,964 and 4,964 of the 5,000, so after 10 epochs the three together are no better than the best one alone. On the 4,000 validation digits of MNIST-5760 that are not among the 1,000 of MNIST-1920 the three together have 3,979 right (99.47%).

**The same 1,920 digits the rules were learned from.** The three networks took 44 minutes for 800 epochs. Each alone: 2,970, 2,969 and 2,975 of the held-out digits, 991, 987 and 990 of the 1,000, and 4,945, 4,942 and 4,945 of the 5,000. On the 4,000 validation digits that are not among the 1,000 the three together have 3,959 right (98.97%). None of the validation or final digits was among the 1,920.

**The full run** took 2 hours 59 minutes for the three networks, scored on 23 December 2026 at 13:58 UTC. On the 10,000 validation digits of MNIST-20000 the three together have **9,949 right (99.49%)**, each alone 9,949, 9,942 and 9,944. The 5,000 of MNIST-5760 are among these 10,000, and the 1,000 of MNIST-1920 among those. On the 4,000 that are not among the 1,000 it has 3,979 right (99.47%), as many as the short run.

- **The long training shows no gain.** On the same 5,000 validation digits the short run has 4,971 right after 10 epochs and 15 minutes, the full run 4,973: 8 digits better, 6 worse, p 0.79. Both are wrong on 21.
- **The validation figure is the one to quote.** Its held-out digits read easier: 6 mistakes in 3,000 against 51 in 10,000 (p 0.03). They are another draw than the other runs' held-out digits, and 1,086 of them belong to final sets that were made later (below). On the 1,914 that belong to no set it has 1,909 right (99.74%).
- The three networks together are no better than the best one alone, as in the short run.

**Beside the rules, on the same 4,000 validation digits (23 December 2026).** Three separate lines:

| line | labelled digits it learned from | right of 4,000 |
| --- | --- | --- |
| rules with language models: the second look at 280 pixels | 1,920 | 3,917 (97.92%) |
| network, 800 epochs | the same 1,920 | 3,959 (98.97%) |
| network, short run of 10 epochs | 49,400 | 3,979 (99.47%) |

Against the second look the network of the same 1,920 digits is right on 65 digits where the second look is wrong, and wrong on 23 where it is right (p 0.00001 by request). Both are wrong on 18, on 16 of them with the same wrong digit. The short run is right on 73 where the second look is wrong and wrong on 11 where it is right. Both are wrong on 10, on 9 of them with the same wrong digit. So more labelled digits are not the only reason the network is ahead: from the very same 1,920 it makes half as many mistakes, 41 against 83. Its training turns and shifts every batch, so it sees many variants of each digit. What the rules have instead is that they can be read, and that they come from a few looks at each digit. Details in [docs/second-look.md](second-look.md).

**The third growth round's larger sets** (MNIST-20000: 20,000 training, 10,000 validation and 5,000 final digits, all official training digits, and 1,000 sealed digits that are official test digits) were frozen on 23 December 2026 after the first two runs here.

- The short run had trained on 4,724 of the 10,000 validation digits and on 3,800 of the 5,000 final digits. It is never scored on the third round's digits and never reads them for a study. It is compared with readers only on the validation digits named above, none of which it trained on.
- The run on the rules' own 1,920 digits trained on none of them. 296 of the validation digits and 247 of the final digits were among its 3,000 held-out digits, counted once in the total above before the sets existed. Nothing was chosen on that count and no single answer was looked at.
- The full run leaves the larger sets out as well, with their manifest and plans given to `train`: 16,600 digits left out, 3,000 held out, 40,400 trained on. Checked before training with the script's own function: no validation, final or sealed digit of MNIST-1920, MNIST-5760 or MNIST-20000 is trained on or held out. It is scored on held-out digits and on validation digits only.
- **Three more final sets were made after that list was drawn,** for the later growth rounds (each 5,000 official training digits). The full run did not know them: of the second, third and fourth final set it trained on 4,637, 4,657 and 4,620 digits and held out 363, 343 and 380. So the full run is never scored on these three sets and never reads them, and its held-out count holds 1,086 of their digits, as a total only. Counted by row number on 23 December, 13:44 UTC, without opening an answer.
- The network for the official test digits is trained on all 60,000 official training digits and scored on the 10,000 official test digits alone. The third round's 1,000 sealed digits are among those 10,000, so that one count includes them. No answer to a single test digit is kept.

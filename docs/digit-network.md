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

## Results

Fill this in from a run's `score-<role>.json`, never from memory, and name the number of epochs and of training digits with every figure. Digits are read at their original 28 pixels. No figure here is on the official test digits.

| run | epochs | training digits | held-out digits (3,000) | validation digits of MNIST-1920 (1,000) | validation digits of MNIST-5760 (5,000) |
| --- | --- | --- | --- | --- | --- |
| first short run, 23 December 2026 | 10 | 49,400 | 2,978 (99.27%) | 992 (99.20%) | 4,971 (99.42%) |

The short run took under 15 minutes for the three networks. Each network alone: 2,981, 2,979 and 2,975 of the held-out digits, 994, 993 and 992 of the 1,000, and 4,971, 4,964 and 4,964 of the 5,000, so after 10 epochs the three together are no better than the best one alone. On the 4,000 validation digits of MNIST-5760 that are not among the 1,000 of MNIST-1920 the three together have 3,979 right (99.47%).

**Beside the rules, on the same 4,000 validation digits (23 December 2026).** The second look at 280 pixels has 3,917 right (97.92%), this short run 3,979 (99.47%). The network is right on 73 digits where the second look is wrong and wrong on 11 where it is right. Both are wrong on 10, on 9 of them with the same other digit. Details in [docs/second-look.md](second-look.md).

**The third growth round's larger sets** (20,000 training, 10,000 validation and 5,000 final digits, all official training digits) hold digits that the short run trained on. So the short run is compared with readers only on the validation digits named above. The full run is to leave the larger validation and final sets out, and its record will say whether it did.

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

`train` writes one file per network and `training.json` (the recipe, the digits counted, the held-out rows). `--epochs` shortens a run, with the same fall of the rate over the run. `--only-plan-training` trains on the plan's own training digits and nothing else: what a network learns from the very digits the rules were learned from. `--keep-out-training` leaves those digits out too, for a network that is to be checked on them.

`score` prints right answers on the held-out digits and on the plan's validation digits, for each network and for all together. It also writes the ensemble's answers for the plan's images as votes (`answers-<role>.jsonl`), so that `scripts/second_look.py` can read the network like any other reader.

The official test digits are scored only with `--official-test --allow-benchmark`, and then as counts alone. No answer for a single test digit is kept, so the sealed benchmark stays unread for everything that learns rules.

## Results

None yet. Fill this in from a run's `score-<role>.json`, never from memory, and name the number of epochs and of training digits with every figure.

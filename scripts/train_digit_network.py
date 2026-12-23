#!/usr/bin/env python3
"""Train digit networks as a reference line beside the rules (no model call).

RUSH learns rules for language-model judges. This script is the other way to
read digits: networks trained on tens of thousands of labelled digits. It is
here so that the two can be shown side by side and never mixed. A network's
score is not a score of the rules.

The protocol is fixed before any training:

* Data: the committed archive of all 70,000 MNIST digits. Rows 0 to 59,999 are
  the official training digits, rows 60,000 to 69,999 the official test digits.
* A network never trains on an official test digit, and never on a digit that a
  study uses for validation, as a final digit or in the benchmark: every row of
  the given manifests is left out, except the training digits of the given plans.
* ``--holdout`` of the remaining training digits are set aside by the seed. They
  are an honest check during development. Nothing is chosen on them by default.
* ``--leave-out-rows`` names a file of archive rows that are left out as well,
  one row to a line: the closed digits of a study that has no manifest here.
* ``--only-plan-training`` trains on the plans' own training digits and nothing
  else: what a network learns from the very digits the rules were learned from.
* ``--all-official-training`` is the protocol of the published records: all
  60,000 official training digits, the studies' validation and final digits
  among them. Such networks are scored on the official test digits and on
  nothing else, and no answer of theirs is ever written.
* Recipe after An et al. 2020 (arXiv 2008.10400): plain convolutional networks
  with 3x3, 5x5 and 7x7 kernels, no pooling, batch normalisation after every
  layer. Adam at 0.001, falling to a twentieth over the run. Batches of 120.
  Every batch is shifted by up to 20% and turned by up to 20 degrees. The
  weights are averaged over the steps (0.999), and the average after the last
  epoch counts. No epoch is picked by looking at a score.
* The ensemble answers with the mean of its networks' probabilities.

    python scripts/train_digit_network.py train --out <folder> \\
        --manifest <manifest.jsonl> --plan <plan.json>
    python scripts/train_digit_network.py score --out <folder> \\
        --manifest <manifest.jsonl> --plan <plan.json> --role gate

``score`` writes the ensemble's answers for the plan's images as votes, so that
``scripts/second_look.py`` can read the network like any other reader. The
official test digits are scored only with ``--official-test --allow-benchmark``,
and then as counts alone: no answer for a single test digit is kept.

PyTorch is needed and is not a requirement of this repository: install it apart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "images" / "mnist-classification" / "mnist_full.npz"
SCHEMA = "rush-digit-network/1"
MODEL_ID = "local/digit-network"
TRAINING_ROWS = 60_000
ALL_ROWS = 70_000
# name: (kernel, channels of each layer). No padding, so every layer trims the picture.
SHAPES = {
    "m3": (3, tuple(32 + 16 * k for k in range(10))),
    "m5": (5, tuple(32 + 32 * k for k in range(5))),
    "m7": (7, tuple(48 + 48 * k for k in range(4))),
}
ROLES = {"fit": "fit_ids", "gate": "gate_ids", "benchmark": "validation_ids"}
RECIPE = {"source": "An et al. 2020, arXiv 2008.10400", "batch": 120, "rate": 0.001,
          "rate_at_end": 0.98 ** 150, "shift": 0.2, "degrees": 20.0, "average": 0.999,
          "full_epochs": 150}


def side_after(name: str) -> int:
    """The width of the picture after the last layer of network ``name``."""
    kernel, widths = SHAPES[name]
    return 28 - len(widths) * (kernel - 1)


def manifest_rows(paths: Iterable[Path]) -> dict[str, int]:
    """Archive row of every image id in the manifests."""
    rows: dict[str, int] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("source_index") is not None and record.get("sample_id"):
                rows[str(record["sample_id"])] = int(record["source_index"])
    return rows


def plan_ids(paths: Iterable[Path], role: str) -> list[str]:
    ids: list[str] = []
    for path in paths:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        ids += [str(i) for i in plan.get(ROLES[role]) or []]
    return ids


def rows_in(paths: Iterable[Path]) -> set[int]:
    """The archive rows listed in text files: one to a line, the last word of the line."""
    rows: set[int] = set()
    for path in paths:
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            words = line.replace(",", " ").replace(";", " ").split()
            if not words or words[0].startswith("#"):
                continue
            if not words[-1].isdigit() or int(words[-1]) >= ALL_ROWS:
                raise SystemExit(f"{Path(path).name}, line {number}: no archive row at its end")
            rows.add(int(words[-1]))
    return rows


def training_rows(known: dict[str, int], fit_ids: Iterable[str], *, holdout: int, seed: int,
                  keep_out_training: bool = False, only_plan_training: bool = False,
                  leave_out: Iterable[int] = (),
                  ) -> tuple[list[int], list[int], dict[str, int]]:
    """The archive rows to train on, the rows held out, and what was left out.

    Every row a manifest names is left out, except the plans' training digits
    (and those too with ``keep_out_training``, for a network that is to be
    checked on them). The rows of ``leave_out`` are left out whatever a plan
    says. With ``only_plan_training`` the plans' training digits are all there
    is to train on. Official test rows are never returned.
    """
    if keep_out_training and only_plan_training:
        raise ValueError("a network cannot train on the plan's digits alone and leave them out")
    closed = {int(row) for row in leave_out}
    plan = {known[i] for i in fit_ids if i in known and known[i] < TRAINING_ROWS} - closed
    allowed = set() if keep_out_training else plan
    kept_out = {row for row in known.values() if row not in allowed} | closed
    free = [row for row in range(TRAINING_ROWS) if row not in kept_out]
    spare = [row for row in free if row not in plan] if only_plan_training else free
    if holdout < 0 or holdout >= len(spare):
        raise ValueError("the holdout must be smaller than the training digits that are left")
    held = set(random.Random(f"{seed}:holdout").sample(spare, holdout))
    rows = sorted(plan) if only_plan_training else [row for row in free if row not in held]
    counts = {"official_training": TRAINING_ROWS,
              "left_out_for_studies": sum(1 for row in kept_out if row < TRAINING_ROWS),
              "held_out": len(held), "trained_on": len(rows)}
    return rows, sorted(held), counts


def _torch():
    try:
        import numpy
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise SystemExit(f"this needs PyTorch and NumPy, installed apart ({exc})")
    return numpy, torch


def _device(torch, wanted: str):
    if wanted != "auto":
        return torch.device(wanted)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build(name: str, torch):
    """Network ``name`` of :data:`SHAPES`. It takes pixels in 0..1 and gives ten scores."""
    nn = torch.nn
    kernel, widths = SHAPES[name]

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[Any] = []
            before = 1
            for width in widths:
                layers += [nn.Conv2d(before, width, kernel, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU()]
                before = width
            self.features = nn.Sequential(*layers)
            self.head = nn.Linear(before * side_after(name) ** 2, 10, bias=False)
            self.head_norm = nn.BatchNorm1d(10)

        def forward(self, pictures):
            seen = self.features((pictures - 0.5) * 2.0)
            return self.head_norm(self.head(seen.flatten(1)))

    return Net()


def shift_and_turn(pictures, torch, dice, *, shift: float = 0.2, degrees: float = 20.0):
    """Each picture of the batch moved and turned by its own random amount."""
    n = pictures.shape[0]
    draws = torch.rand((3, n), generator=dice).to(pictures.device) * 2 - 1
    angle = draws[0] * math.radians(degrees)
    cos, sin = torch.cos(angle), torch.sin(angle)
    # The grid runs from -1 to 1, so a shift by a share of the width is twice that share.
    theta = torch.stack([torch.stack([cos, -sin, draws[1] * shift * 2], 1),
                         torch.stack([sin, cos, draws[2] * shift * 2], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, list(pictures.shape), align_corners=False)
    return torch.nn.functional.grid_sample(pictures, grid, mode="bilinear",
                                           padding_mode="zeros", align_corners=False)


class Average:
    """The running average of a network's weights over its training steps."""

    def __init__(self, model, decay: float) -> None:
        self.decay, self.steps = decay, 0
        self.weights = [p.detach().clone() for p in model.parameters()]

    def update(self, model) -> None:
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for mine, theirs in zip(self.weights, model.parameters()):
            mine.mul_(decay).add_(theirs.detach(), alpha=1 - decay)

    def copy_to(self, model) -> None:
        for mine, theirs in zip(self.weights, model.parameters()):
            theirs.data.copy_(mine)


def probabilities(model, pictures, torch, batch: int = 1000):
    """The network's ten probabilities for each picture (uint8 pictures on its device)."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, pictures.shape[0], batch):
            part = pictures[start:start + batch].float().div(255).unsqueeze(1)
            out.append(torch.softmax(model(part), dim=1))
    return torch.cat(out) if out else torch.zeros((0, 10), device=pictures.device)


def train_one(name: str, pictures, labels, *, epochs: int, seed: int, torch,
              log=print) -> tuple[Any, dict[str, Any]]:
    """Train network ``name`` on uint8 pictures and labels that lie on one device."""
    torch.manual_seed(seed)
    dice = torch.Generator().manual_seed(seed)
    model = build(name, torch).to(pictures.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=RECIPE["rate"])
    schedule = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=RECIPE["rate_at_end"] ** (1 / epochs))
    average = Average(model, RECIPE["average"])
    n, batch, started = pictures.shape[0], RECIPE["batch"], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=dice).to(pictures.device)
        lost = torch.zeros((), device=pictures.device)
        for start in range(0, n, batch):
            rows = order[start:start + batch]
            if rows.shape[0] < 2:
                continue
            shown = shift_and_turn(pictures[rows].float().div(255).unsqueeze(1), torch, dice,
                                   shift=RECIPE["shift"], degrees=RECIPE["degrees"])
            loss = torch.nn.functional.cross_entropy(model(shown), labels[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            average.update(model)
            lost += loss.detach() * rows.shape[0]
        schedule.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            log(f"  {name} seed {seed} epoch {epoch} of {epochs}: loss {float(lost) / n:.4f}, "
                f"{time.time() - started:.0f} s")
    average.copy_to(model)
    return model, {"network": name, "seed": seed, "epochs": epochs, "steps": average.steps,
                   "seconds": round(time.time() - started, 1)}


def _right(probs, labels) -> int:
    return int((probs.argmax(dim=1) == labels).sum())


def _load(args: argparse.Namespace):
    numpy, torch = _torch()
    with numpy.load(args.archive) as data:
        images, labels = data["images"], data["labels"]
    if images.shape != (ALL_ROWS, 28, 28):
        raise SystemExit(f"not the archive of 70,000 digits: {images.shape}")
    device = _device(torch, args.device)
    return (torch, device, torch.from_numpy(images).to(device),
            torch.from_numpy(labels.astype("int64")).to(device))


def _members(folder: Path) -> list[Path]:
    return sorted(folder.glob("m*-seed*.pt"))


def train(args: argparse.Namespace) -> dict[str, Any]:
    names = [name for name in args.networks.split(",") if name]
    if any(name not in SHAPES for name in names):
        raise SystemExit(f"networks are {', '.join(SHAPES)}")
    if args.all_official_training:
        if (args.manifest or args.plan or args.keep_out_training or args.only_plan_training
                or args.leave_out_rows):
            raise SystemExit("--all-official-training takes every official training digit: "
                             "give no manifest, no plan and no other choice of digits")
        rows, held = list(range(TRAINING_ROWS)), []
        counts = {"official_training": TRAINING_ROWS, "left_out_for_studies": 0,
                  "held_out": 0, "trained_on": TRAINING_ROWS}
    else:
        known = manifest_rows(args.manifest)
        closed = rows_in(args.leave_out_rows)
        rows, held, counts = training_rows(
            known, plan_ids(args.plan, "fit"), holdout=args.holdout, seed=args.split_seed,
            keep_out_training=args.keep_out_training,
            only_plan_training=args.only_plan_training, leave_out=closed)
    if args.limit:
        rows = rows[:args.limit]
        counts["trained_on"] = len(rows)
    split = {"split_seed": args.split_seed, "keep_out_training": bool(args.keep_out_training),
             "only_plan_training": bool(args.only_plan_training), "limit": args.limit or None,
             "digits": counts, "held_out_rows": held}
    # Each of the two only when it is used, so that the record of a folder trained before
    # these choices existed still fits.
    if args.all_official_training:
        split["all_official_training"] = True
    elif closed:
        listed = "\n".join(str(row) for row in sorted(closed)).encode()
        split["left_out_rows"] = {"n": len(closed), "sha256": hashlib.sha256(listed).hexdigest()}
    out = Path(args.out)
    record = out / "training.json"
    before = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    if before and before["split"] != split:
        raise SystemExit(f"{out.name} holds networks trained on other digits: use a new folder")
    torch, device, images, labels = _load(args)
    out.mkdir(parents=True, exist_ok=True)
    print(f"training on {len(rows)} digits, {len(held)} held out, "
          f"{counts['left_out_for_studies']} left out for the studies, device {device.type}")
    index = torch.tensor(rows, device=device, dtype=torch.long)
    held_index = torch.tensor(held, device=device, dtype=torch.long)
    members = dict((before or {}).get("networks") or {})
    for name in names:
        for seed in range(args.seed, args.seed + args.seeds):
            file = out / f"{name}-seed{seed}.pt"
            if file.exists() and not args.again:
                print(f"  {file.name} is there already, kept")
                continue
            model, note = train_one(name, images[index], labels[index], epochs=args.epochs,
                                    seed=seed, torch=torch)
            said = f"{name} seed {seed}: {note['seconds']:.0f} s"
            if held:
                note["held_out_right"] = _right(
                    probabilities(model, images[held_index], torch), labels[held_index])
                said += f", {note['held_out_right']} of {len(held)} held-out digits right"
            torch.save({"network": name, "state": model.state_dict(), "note": note}, file)
            members[file.name] = note
            print(f"  {said}")
            report = {"schema": SCHEMA, "recipe": RECIPE, "split": split, "device": device.type,
                      "torch": torch.__version__, "networks": members}
            record.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"split": split, "networks": members}


def score(args: argparse.Namespace) -> dict[str, Any]:
    if args.official_test and not args.allow_benchmark:
        raise SystemExit("refusing to score the official test digits without --allow-benchmark")
    if args.role == "benchmark" and not args.allow_benchmark:
        raise SystemExit("refusing to read benchmark images without --allow-benchmark")
    out = Path(args.out)
    files = _members(out)
    if not files:
        raise SystemExit(f"no trained network in {out.name}")
    training = json.loads((out / "training.json").read_text(encoding="utf-8"))
    seen_all = bool(training["split"].get("all_official_training"))
    if seen_all and not args.official_test:
        raise SystemExit(f"{out.name} was trained on all official training digits, the studies' "
                         "validation and final digits among them: it can be scored on the "
                         "official test digits alone")
    known = manifest_rows(args.manifest)
    torch, device, images, labels = _load(args)
    ids = [] if seen_all else [i for i in plan_ids(args.plan, args.role) if i in known]
    sets = {} if seen_all else {"held_out": list(training["split"]["held_out_rows"]),
                                args.role: [known[i] for i in ids]}
    if args.official_test:
        sets["official_test"] = list(range(TRAINING_ROWS, ALL_ROWS))
    index = {name: torch.tensor(rows, device=device, dtype=torch.long)
             for name, rows in sets.items()}
    total = {name: torch.zeros((len(rows), 10), device=device) for name, rows in sets.items()}
    members = []
    for file in files:
        saved = torch.load(file, map_location=device)
        model = build(saved["network"], torch).to(device)
        model.load_state_dict(saved["state"])
        row = {"file": file.name, "network": saved["network"]}
        for name in sets:
            probs = probabilities(model, images[index[name]], torch)
            total[name] += probs
            row[name] = _right(probs, labels[index[name]])
        members.append(row)
    report: dict[str, Any] = {"schema": SCHEMA, "networks": members, "sets": {}}
    for name, rows in sets.items():
        right = _right(total[name], labels[index[name]])
        report["sets"][name] = {"n": len(rows), "right": right}
        share = f" ({100 * right / len(rows):.2f}%)" if rows else ""
        print(f"{name}: the {len(files)} networks together {right} of {len(rows)}{share}; "
              f"each alone {[row[name] for row in members]}")
    if ids:
        mean = (total[args.role] / len(files)).cpu()
        votes = [{"image_id": image_id, "model_id": MODEL_ID, "label": str(int(row.argmax())),
                  "confidence": round(float(row.max()), 6)} for image_id, row in zip(ids, mean)]
        (out / f"answers-{args.role}.jsonl").write_text(
            "".join(json.dumps(vote) + "\n" for vote in votes), encoding="utf-8")
    name = "official-test" if seen_all else args.role
    (out / f"score-{name}.json").write_text(json.dumps(report, indent=2) + "\n",
                                            encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, run in (("train", train), ("score", score)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--out", required=True)
        p.add_argument("--archive", type=Path, default=ARCHIVE)
        p.add_argument("--manifest", type=Path, action="append", default=[])
        p.add_argument("--plan", type=Path, action="append", default=[])
        p.add_argument("--device", default="auto")
        if name == "train":
            p.add_argument("--networks", default="m3,m5,m7")
            p.add_argument("--epochs", type=int, default=RECIPE["full_epochs"])
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--seeds", type=int, default=1)
            p.add_argument("--split-seed", type=int, default=0)
            p.add_argument("--holdout", type=int, default=3000)
            p.add_argument("--keep-out-training", action="store_true")
            p.add_argument("--only-plan-training", action="store_true")
            p.add_argument("--all-official-training", action="store_true")
            p.add_argument("--leave-out-rows", type=Path, action="append", default=[])
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--again", action="store_true")
        else:
            p.add_argument("--role", choices=sorted(ROLES), default="gate")
            p.add_argument("--official-test", action="store_true")
            p.add_argument("--allow-benchmark", action="store_true")
    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

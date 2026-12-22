"""Run the final protocol: search, choose and score every configuration in turn.

The protocol trains each configuration at several learning rates, a few runs
each, keeps every epoch, and lets rules fixed in advance choose among them
(``selection.py``). Getting from an empty folder to a chosen, scored
configuration takes many steps, and their order depends on what the rules
decide: a choice at the edge of the grid asks for another rate or more epochs,
a choice inside it asks for two more runs, and only after those may the test be
scored. A fine-tuning cannot start before the configuration it starts from has
chosen, and no configuration but the first can start before the first has
chosen the schedule they all follow.

This module walks those steps. It keeps no state of its own: what to do next is
worked out each time from what is on disk, the configuration file, the runs'
histories, the tables and the decision, so a queue that stopped for any reason
is started again with the same command and carries on. Each run and each
scoring pass is a process of its own, as in every queue before this one, and
what it prints goes both to the screen and to a log of its own.

What it trains is fixed here and nowhere else: the configurations of the
catalog, with the options their catalog checkpoints were trained with. Only what
the protocol changes is changed: the rate and its schedule, an epoch budget with
no early stop, a checkpoint at every epoch, and where the files go.

Run from the project root::

    python src/protocol.py               # every configuration, in order
    python src/protocol.py --status      # where each one stands, touching nothing
    python src/protocol.py --dry-run     # what would run next, touching nothing
    python src/protocol.py --only resnet18-spacings
    python src/protocol.py --pilot       # the short check before the real runs
    python src/protocol.py --set-aside LABEL [--dry-run]   # after a rule changed
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import pandas as pd

import selection
from catalog import METHODS, NETWORKS
from evaluation import PROTOCOL_FOLDER
from readings import TEST_SPLIT, TRAIN_SPLIT
from selection import (
    CONFIGURATION_FILE,
    DECISION_FILE,
    GRID_FILE,
    Grid,
    checkpoint_path,
    final_path,
    rate_label,
    read_grid,
    run_name,
    table_path,
)
from train import checkpoint_name, epoch_learning_rate

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The networks in the order their configurations run: the ResNet18 first, being
# the one the thesis presents, so that its figures are complete before the
# cheaper networks are started; the MobileNet before the EfficientNet, which
# costs the most per epoch.
ORDER = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")
# The methods trained on the synthetic data. The prior correction trains nothing
# of its own: it is applied to the three-spacing network's decisions.
SEARCHED = ("frames", "difference", "spacings", "shift")
# What each network's fine-tuning starts from: the best configuration that
# needs no real video, so that the three ways of using real videos are measured
# on one and the same network.
ORIGIN_METHOD = "spacings"

# Every configuration trained on the synthetic data shares these, as the logs of
# the catalog's checkpoints record them: both augmentations, the scene replaced
# half of the time, the label smoothed by a tenth, the texture randomised over
# the whole frame, the middle of the gesture window, and the idle class.
SYNTHETIC_OPTIONS = (
    "--photometric",
    "--geometric",
    "--background",
    "0.5",
    "--label-smoothing",
    "0.1",
    "--texture",
    "everywhere",
    "--window",
    "middle",
    "--idle-manifest",
    "syn_ground_train_idle.csv",
)
# A fine-tuning trains on the real training videos with the augmentations and
# the smoothing, and without the scene, texture and window treatments, which
# answer a gap between rendered and filmed frames that real frames do not have.
REAL_OPTIONS = (
    "--manifest",
    "real_ground_train.csv",
    "--photometric",
    "--geometric",
    "--background",
    "0",
    "--label-smoothing",
    "0.1",
)

# The tables a chosen checkpoint is given, as every configuration of the catalog
# has them, so that the readings and the menu read the new ones unchanged: the
# held-out synthetic scenes, the real training videos and, last, the test.
SYNTHETIC_VALIDATION = ("syn_ground_train.csv", "--validation-split")
REAL_TRAINING = (f"{TRAIN_SPLIT}.csv",)
REAL_TEST = (f"{TEST_SPLIT}.csv",)

# A patience no epoch budget here reaches: the protocol stops no run early, and
# the training script refuses to keep a run's progress with a smaller one.
NEVER = 1000
# Every run of a search: no early stop, a checkpoint for every epoch, and the
# progress kept, so that runs asked for more epochs carry on from their last.
SEARCH_RUN = ("--patience", str(NEVER), "--keep-progress", "--save-every-epoch")

# How far the edge rule may carry one configuration before a person should look.
# Past these, the best setting keeps lying beyond whatever was added, which says
# something about the configuration that no further run is going to settle.
MAX_ADDED_RATES = 3
MAX_ADDED_EPOCHS = 3 * selection.EPOCH_EXTENSION


@dataclass(frozen=True)
class Search:
    """What a configuration starts by trying, before the edge rule adds to it.

    Attributes:
        rates: The learning rates, each trained at every seed.
        seeds: The runs per rate the choice is made from.
        epochs: How long every run goes.
        folds: For a fine-tuning, the subjects held out one at a time.
    """

    rates: tuple[float, ...]
    seeds: tuple[int, ...]
    epochs: int
    folds: tuple[str, ...] = ()


SYNTHETIC_SEARCH = Search((1e-5, 3e-5, 1e-4, 3e-4, 1e-3), (0, 1, 2), 20)
FINE_TUNING_SEARCH = Search(
    (1e-6, 3e-6, 1e-5, 3e-5, 1e-4),
    (0, 1, 2),
    100,
    ("S01", "S02", "S03", "S05", "S07", "S08", "S10"),
)
# The schedules compared once, on the first configuration, whose choice then
# holds for every other run on the synthetic data.
STAGE_A_SCHEDULES = ("constant", "cosine")


@dataclass(frozen=True)
class Entry:
    """One configuration the protocol trains, and how.

    Attributes:
        key: The catalog's name for it, and its folder under ``protocol/``.
        network: The backbone in torchvision's spelling.
        method: The catalog's method.
        spacings: Frames back of each difference the network reads.
        clip: Frames a shifted network reads together, or ``None``.
        origin: For a fine-tuning, the key of the configuration it starts from.
        schedules: The schedules searched over; ``None`` for the one the first
            configuration chooses.
        search: The grid it starts from.
        extra: Options added to every run, which only the pilot uses.
    """

    key: str
    network: str
    method: str
    spacings: tuple[int, ...] = ()
    clip: int | None = None
    origin: str | None = None
    schedules: tuple[str, ...] | None = None
    search: Search = SYNTHETIC_SEARCH
    extra: tuple[str, ...] = ()

    @property
    def folder(self) -> str:
        """Its folder under ``checkpoints/``, and under every other root."""
        return f"{PROTOCOL_FOLDER}/{self.key}"

    @property
    def fine_tuning(self) -> bool:
        """Whether it is chosen by holding subjects out rather than searched."""
        return self.origin is not None

    def training_options(self) -> list[str]:
        """What every run of it is given, before the rate, seed and budget.

        A fine-tuning names no backbone: the training script reads it from the
        weights it starts from, so the two cannot disagree.
        """
        if self.fine_tuning:
            options = list(REAL_OPTIONS)
        else:
            options = ["--backbone", self.network, *SYNTHETIC_OPTIONS]
        if self.spacings:
            options += ["--neighbour-stride", *(str(s) for s in self.spacings)]
        if self.clip is not None:
            options += ["--clips", str(self.clip), "--tsm"]
        return options + list(self.extra)

    def scoring_options(self) -> list[str]:
        """What scoring its checkpoints needs beyond the frames to score.

        The spacings of a difference leave no trace in the weights, so they are
        given; a shifted network records its clip, and needs nothing.
        """
        if not self.spacings:
            return []
        return ["--neighbour-stride", *(str(s) for s in self.spacings)]


def entry_key(network: str, method: str) -> str:
    """The catalog's key for a method on a network."""
    return f"{network}-{method}".replace("_", "-")


def searched(network: str, method: str) -> Entry:
    """A method trained on the synthetic data, as the catalog defines it."""
    spec = METHODS[method]
    return Entry(
        key=entry_key(network, method),
        network=network,
        method=method,
        spacings=spec.spacings,
        clip=spec.clip,
    )


def fine_tuning(network: str) -> Entry:
    """A network's fine-tuning, reading what its origin reads."""
    origin = searched(network, ORIGIN_METHOD)
    return Entry(
        key=entry_key(network, "fine_tuned"),
        network=network,
        method="fine_tuned",
        spacings=origin.spacings,
        clip=origin.clip,
        origin=origin.key,
        search=FINE_TUNING_SEARCH,
    )


STAGE_A = entry_key("resnet18", "frames")
ENTRIES: tuple[Entry, ...] = tuple(
    replace(entry, schedules=STAGE_A_SCHEDULES) if entry.key == STAGE_A else entry
    for network in ORDER
    for entry in (
        *(searched(network, method) for method in SEARCHED),
        fine_tuning(network),
    )
)


def find(key: str, entries: Sequence[Entry] = ENTRIES) -> Entry:
    """The entry a key names.

    Raises:
        KeyError: If none does, naming the ones that do.
    """
    for entry in entries:
        if entry.key == key:
            return entry
    known = ", ".join(entry.key for entry in entries)
    raise KeyError(f"no configuration {key!r}; the protocol has {known}")


class Blocked(RuntimeError):
    """A configuration that cannot go on until another one has chosen."""


class Stopped(RuntimeError):
    """A configuration that went somewhere a person should look at first."""


# --- The configuration file ---------------------------------------------------


def read_decision(folder: str, root: Path) -> dict | None:
    """A configuration's decision, or ``None`` before the first choice."""
    path = root / "checkpoints" / folder / DECISION_FILE
    return json.loads(path.read_text()) if path.exists() else None


def chosen_decision(key: str, root: Path, waiting: str) -> dict:
    """The decision of a configuration another one depends on, once it chose.

    Raises:
        Blocked: If it has not chosen yet, saying who is waiting and why.
    """
    decision = read_decision(f"{PROTOCOL_FOLDER}/{key}", root)
    if decision is None or decision["state"] != "chosen":
        raise Blocked(f"{waiting}, and {key} has not chosen yet")
    return decision


def schedules_for(entry: Entry, root: Path) -> tuple[str, ...]:
    """The schedules a configuration searches over."""
    if entry.schedules is not None:
        return entry.schedules
    decision = chosen_decision(
        STAGE_A, root, f"it follows the schedule {STAGE_A} chooses"
    )
    return (decision["schedule"],)


def configuration_record(entry: Entry, root: Path) -> dict:
    """What a configuration's file says when its runs begin.

    It holds what the selection reads, the grid, and beside it what the runs
    were given, so that the folder says how it was produced without the code.

    Raises:
        Blocked: If it depends on a configuration that has not chosen.
    """
    record: dict = {
        "network": entry.network,
        "method": entry.method,
        "training": entry.training_options(),
        "scoring": entry.scoring_options(),
        "rates": [rate_label(rate) for rate in entry.search.rates],
        "seeds": list(entry.search.seeds),
        "epochs": entry.search.epochs,
        "clip": entry.clip,
    }
    if entry.fine_tuning:
        chosen_decision(
            entry.origin, root, f"it starts from the runs {entry.origin} chooses"
        )
        record.update(
            kind="kfold",
            folds=list(entry.search.folds),
            origin=f"{PROTOCOL_FOLDER}/{entry.origin}",
        )
    else:
        record["schedules"] = list(schedules_for(entry, root))
    return record


# What an extension may change in a configuration's file. Everything else was
# fixed when its runs began, and a file that disagrees with the code on any of it
# describes runs this code would not have trained.
GROWS = {"rates", "longer", "written"}


def check_record(entry: Entry, record: Mapping, root: Path) -> None:
    """Stop if a configuration's file no longer matches what the code trains.

    Raises:
        RuntimeError: If any setting fixed when the runs began differs, or the
            grid has lost a rate it started with.
    """
    expected = configuration_record(entry, root)
    differing = sorted(
        key
        for key in set(expected) | set(record)
        if key not in GROWS and key != "epochs" and expected.get(key) != record.get(key)
    )
    if record.get("epochs") != expected["epochs"]:
        differing.append("epochs")
    if not set(expected["rates"]) <= set(record["rates"]):
        differing.append("rates")
    if differing:
        raise RuntimeError(
            f"{entry.folder}/{CONFIGURATION_FILE} differs from what the code trains "
            f"in {', '.join(differing)}; its runs belong to another configuration"
        )


def write_record(entry: Entry, record: Mapping, root: Path) -> None:
    """Write a configuration's file whole, beside itself and swapped in."""
    folder = root / "checkpoints" / entry.folder
    folder.mkdir(parents=True, exist_ok=True)
    stamped = {**record, "written": datetime.now().isoformat(timespec="seconds")}
    beside = folder / f"{CONFIGURATION_FILE}.partial"
    beside.write_text(json.dumps(stamped, indent=2) + "\n")
    beside.replace(folder / CONFIGURATION_FILE)


def extended(record: Mapping, extensions: Sequence[Mapping], entry: Entry) -> dict:
    """A configuration's file with what a decision asked for added to its grid.

    Raises:
        Stopped: If the grid would grow past the bounds set above.
    """
    grown = dict(record)
    rates = {float(label) for label in record["rates"]}
    longer = {float(label): count for label, count in record.get("longer", {}).items()}
    for extension in extensions:
        rates |= {float(label) for label in extension["rates"]}
        if extension["longer"] is not None:
            label, count = extension["longer"]
            longer[float(label)] = max(longer.get(float(label), 0), int(count))

    added = len(rates) - len(entry.search.rates)
    furthest = max(longer.values(), default=entry.search.epochs)
    if added > MAX_ADDED_RATES or furthest > entry.search.epochs + MAX_ADDED_EPOCHS:
        raise Stopped(
            f"{entry.key} would grow to {added} rates past its grid and "
            f"{furthest} epochs: the best setting keeps lying past every edge "
            "added, and that is for a person to look at before training on"
        )
    grown["rates"] = [rate_label(rate) for rate in sorted(rates)]
    if longer:
        grown["longer"] = {
            rate_label(rate): count for rate, count in sorted(longer.items())
        }
    return grown


# --- Runs ---------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """One training run the protocol asks for.

    Attributes:
        name: Its checkpoint name, relative to ``checkpoints/``; the training
            script adds the seed and, for every epoch's file, the epoch.
        seed: The repetition.
        schedule: How its rate moves.
        rate: The rate it starts at.
        epochs: How far it goes.
        cosine_epochs: The length its cosine is drawn over, or ``None``.
        options: Everything else on its command line.
        output: A file it writes only at its end, relative to the project, for
            a run whose history alone cannot say it finished; else ``None``.
    """

    name: str
    seed: int
    schedule: str
    rate: float
    epochs: int
    cosine_epochs: int | None
    options: tuple[str, ...]
    output: str | None = None

    @property
    def stem(self) -> str:
        """The run's name with its seed, as every file it writes begins."""
        return str(Path(checkpoint_name(self.name, self.seed)).with_suffix(""))

    @property
    def history(self) -> str:
        """Its history, relative to the project, where the training script puts it."""
        return f"data/history/{self.stem}.csv"

    @property
    def progress(self) -> str:
        """What it needs to carry on, relative to the project."""
        return f"checkpoints/{self.stem}_progress.pt"

    def arguments(self) -> list[str]:
        """The training script's command line for it."""
        arguments = [
            *self.options,
            "--seed",
            str(self.seed),
            "--lr",
            rate_label(self.rate),
            "--lr-schedule",
            self.schedule,
            "--max-epochs",
            str(self.epochs),
            "--checkpoint-name",
            self.name,
        ]
        if self.cosine_epochs is not None:
            arguments += ["--cosine-epochs", str(self.cosine_epochs)]
        return arguments

    def expected_rates(self) -> list[float]:
        """The rate the run trains at in each epoch, as its history must record."""
        return [
            epoch_learning_rate(self.rate, epoch, self.schedule, self.cosine_epochs)
            for epoch in range(1, self.epochs + 1)
        ]


DONE, RESUME, FRESH = "done", "resume", "fresh"


def run_state(run: Run, root: Path) -> str:
    """Whether a run is done, can carry on, or has to start from nothing.

    Its history says how far it went, and at what rate each epoch trained. A
    history whose rates are the start of the ones the run is now asked for is
    the same run, cut short or asked for more, and carries on if its progress
    was kept. Rates that differ mean a cosine drawn over another length, which
    no amount of carrying on turns into this one.
    """
    history = root / run.history
    rates = pd.read_csv(history)["lr"].tolist() if history.exists() else []
    expected = run.expected_rates()
    same_run = len(rates) <= len(expected) and all(
        math.isclose(had, wanted, rel_tol=1e-9)
        for had, wanted in zip(rates, expected, strict=False)
    )
    if not same_run or not rates:
        return FRESH
    finished = len(rates) == len(expected) and (
        run.output is None or (root / run.output).exists()
    )
    if finished:
        return DONE
    return RESUME if (root / run.progress).exists() else FRESH


def stale_files(run: Run, root: Path) -> list[Path]:
    """What a run starting from nothing must not find behind it.

    Its kept progress, which the training script would carry on from, and the
    tables of its checkpoints, which describe weights about to be replaced and
    which scoring would otherwise leave standing.
    """
    stem = Path(run.stem)
    tables = root / "data" / "predictions" / stem.parent
    found = [root / run.progress]
    found += tables.glob(f"{stem.name}_e*__*.csv")
    found += tables.glob(f"{stem.name}__*.csv")
    return sorted(path for path in found if path.exists())


def search_runs(entry: Entry, grid: Grid) -> list[Run]:
    """Every run of a search: each schedule, rate and seed of its grid."""
    options = (*entry.training_options(), *SEARCH_RUN)
    return [
        Run(
            name=f"{entry.folder}/{run_name(schedule, rate)}.pt",
            seed=seed,
            schedule=schedule,
            rate=rate,
            epochs=grid.epochs[rate],
            cosine_epochs=grid.epochs[rate] if schedule == "cosine" else None,
            options=options,
        )
        for schedule in grid.schedules
        for rate in grid.rates
        for seed in grid.seeds
    ]


def origin_start(origin: Mapping, seed: int) -> str:
    """The origin's checkpoint a fine-tuning run of this seed starts from.

    The one its synthetic rule chose at the same seed, so that every repetition
    of the fine-tuning starts from a repetition of its own.

    Raises:
        RuntimeError: If the decision does not name exactly one for the seed.
    """
    names = [
        name
        for name in origin["final"]["synthetic"]
        if f"_s{seed}_e" in Path(name).name
    ]
    if len(names) != 1:
        raise RuntimeError(
            f"the origin's decision names {len(names)} runs at seed {seed}"
        )
    return f"checkpoints/{names[0]}"


def fold_runs(entry: Entry, grid: Grid, origin: Mapping) -> list[Run]:
    """Every run of a fine-tuning's folds: each rate, seed and subject held out.

    No checkpoint is kept per epoch: each run measures the subject it holds out
    at every epoch, and its history keeps the figure.
    """
    return [
        Run(
            name=f"{entry.folder}/fold_{fold}_lr{rate_label(rate)}.pt",
            seed=seed,
            schedule="constant",
            rate=rate,
            epochs=grid.epochs[rate],
            cosine_epochs=None,
            options=(
                *entry.training_options(),
                "--validation-groups",
                fold,
                "--initial-weights",
                origin_start(origin, seed),
                "--patience",
                str(NEVER),
                "--keep-progress",
            ),
        )
        for rate in grid.rates
        for seed in grid.seeds
        for fold in grid.folds
    ]


def final_runs(entry: Entry, grid: Grid, decision: Mapping) -> list[Run]:
    """The runs a decision that chose still asks for.

    For a search, the two more seeds at each chosen rate, as far as the later of
    the epochs chosen there. For a fine-tuning, the five runs on every subject,
    each from the origin's run of its seed, keeping only their last epoch.
    """
    runs = []
    for item in decision["train"]:
        rate = float(item["rate"])
        if entry.fine_tuning:
            for seed, start in zip(item["seeds"], item["from"], strict=True):
                runs.append(
                    Run(
                        name=f"{entry.folder}/final_lr{item['rate']}.pt",
                        seed=seed,
                        schedule="constant",
                        rate=rate,
                        epochs=item["epochs"],
                        cosine_epochs=None,
                        options=(
                            *entry.training_options(),
                            "--no-validation",
                            "--initial-weights",
                            f"checkpoints/{start}",
                        ),
                        output=f"checkpoints/{final_path(grid, rate, seed)}",
                    )
                )
        else:
            for seed in item["seeds"]:
                runs.append(
                    Run(
                        name=f"{entry.folder}/{run_name(item['schedule'], rate)}.pt",
                        seed=seed,
                        schedule=item["schedule"],
                        rate=rate,
                        epochs=item["epochs"],
                        cosine_epochs=item["cosine_epochs"],
                        options=(*entry.training_options(), *SEARCH_RUN),
                    )
                )
    return runs


# --- Tables -------------------------------------------------------------------


def split_name(split: Sequence[str]) -> str:
    """The part of a table's name the frames it scores give it."""
    name = Path(split[0]).stem
    return f"{name}_validation" if "--validation-split" in split else name


def missing_epoch_tables(entry: Entry, grid: Grid, root: Path) -> list[str]:
    """The epoch checkpoints of a search not yet scored on the real training videos.

    Raises:
        FileNotFoundError: If a checkpoint to score is missing.
    """
    missing = []
    for run in search_runs(entry, grid):
        for epoch in range(1, run.epochs + 1):
            if table_path(grid, run.schedule, run.rate, run.seed, epoch, root).exists():
                continue
            checkpoint = (
                f"checkpoints/{entry.folder}/"
                f"{checkpoint_path(run.schedule, run.rate, run.seed, epoch)}"
            )
            if not (root / checkpoint).exists():
                raise FileNotFoundError(
                    f"{checkpoint} is missing; nothing can score it"
                )
            missing.append(checkpoint)
    return missing


def final_splits(entry: Entry) -> tuple[tuple[str, ...], ...]:
    """The frames a chosen checkpoint is scored on, the test last.

    A fine-tuning was trained on the real training videos, so a table of them
    would describe its training rather than measure it.
    """
    if entry.fine_tuning:
        return (SYNTHETIC_VALIDATION, REAL_TEST)
    return (SYNTHETIC_VALIDATION, REAL_TRAINING, REAL_TEST)


def missing_final_tables(
    entry: Entry, root: Path
) -> list[tuple[tuple[str, ...], list[str]]]:
    """For each split, the chosen checkpoints not yet scored on it."""
    chosen = selection.final_checkpoints(entry.folder, root)
    folder = root / "data" / "predictions" / entry.folder
    missing = []
    for split in final_splits(entry):
        unscored = [
            checkpoint
            for checkpoint in chosen
            if not (
                folder / f"{Path(checkpoint).stem}__{split_name(split)}.csv"
            ).exists()
        ]
        if unscored:
            missing.append((split, unscored))
    return missing


# --- What to do next ----------------------------------------------------------


@dataclass(frozen=True)
class Configure:
    """Write a configuration's file, which begins its runs."""

    record: Mapping

    def describe(self) -> str:
        """The action in a few words, for the queue's log."""
        return "begin: write the configuration file"


@dataclass(frozen=True)
class Train:
    """Train one run, carrying on from its progress or from nothing."""

    run: Run
    fresh: bool

    def describe(self) -> str:
        """The action in a few words, for the queue's log."""
        how = "from the start" if self.fresh else "carrying on"
        return f"train {self.run.stem} to epoch {self.run.epochs}, {how}"


@dataclass(frozen=True)
class Score:
    """Score checkpoints on one set of frames, each into its own table."""

    checkpoints: tuple[str, ...]
    split: tuple[str, ...]

    def describe(self) -> str:
        """The action in a few words, for the queue's log."""
        return (
            f"score {len(self.checkpoints)} checkpoint(s) on {split_name(self.split)}"
        )


@dataclass(frozen=True)
class Choose:
    """Apply the rules, and grow the grid if they ask for it."""

    def describe(self) -> str:
        """The action in a few words, for the queue's log."""
        return "choose: apply the rules to every run"


@dataclass(frozen=True)
class Done:
    """Nothing left: chosen, trained and scored."""

    def describe(self) -> str:
        """The action in a few words, for the queue's log."""
        return "done"


Action = Configure | Train | Score | Choose | Done


def next_action(entry: Entry, root: Path) -> Action:
    """The one thing a configuration needs next, read from what is on disk.

    Raises:
        Blocked: If it depends on a configuration that has not chosen.
        RuntimeError: If its file no longer matches what the code trains.
    """
    folder = root / "checkpoints" / entry.folder
    if not (folder / CONFIGURATION_FILE).exists():
        return Configure(configuration_record(entry, root))
    check_record(entry, json.loads((folder / CONFIGURATION_FILE).read_text()), root)
    grid = read_grid(entry.folder, root)

    if entry.fine_tuning:
        origin = chosen_decision(
            entry.origin, root, f"it starts from the runs {entry.origin} chooses"
        )
        runs = fold_runs(entry, grid, origin)
    else:
        runs = search_runs(entry, grid)
    for run in runs:
        if (state := run_state(run, root)) != DONE:
            return Train(run, fresh=state == FRESH)
    if not entry.fine_tuning and (missing := missing_epoch_tables(entry, grid, root)):
        return Score(tuple(missing), REAL_TRAINING)

    decision = read_decision(entry.folder, root)
    if decision is None or decision["state"] != "chosen":
        return Choose()
    for run in final_runs(entry, grid, decision):
        if (state := run_state(run, root)) != DONE:
            return Train(run, fresh=state == FRESH)
    for split, unscored in missing_final_tables(entry, root):
        return Score(tuple(unscored), split)
    return Done()


# --- Doing it -----------------------------------------------------------------

Executor = Callable[[list[str], Path], None]


def run_command(command: list[str], log: Path) -> None:
    """Run one step as a process of its own, its output to the screen and a log.

    Raises:
        RuntimeError: If it fails, so that the queue stops rather than build on
            a step that did not happen.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as out:
        out.write(f"\n### {datetime.now():%d/%m %H:%M:%S}  {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            out.write(line)
            out.flush()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"{command[2]} ended with code {code}; see {log}")


def perform(
    action: Action,
    entry: Entry,
    root: Path,
    executor: Executor = run_command,
    say: Callable[[str], None] = print,
) -> None:
    """Carry out one action.

    Raises:
        Stopped: If a decision would grow the grid past its bounds.
    """
    python = [sys.executable, "-u"]
    logs = root / "logs" / "runs" / entry.folder
    if isinstance(action, Configure):
        write_record(entry, action.record, root)
    elif isinstance(action, Train):
        if action.fresh:
            for stale in stale_files(action.run, root):
                say(f"    removing {stale.relative_to(root)}: left by an earlier run")
                stale.unlink()
        executor(
            [*python, "src/train.py", *action.run.arguments()],
            logs / f"{Path(action.run.stem).name}.log",
        )
    elif isinstance(action, Score):
        executor(
            [
                *python,
                "src/evaluation.py",
                *action.checkpoints,
                "--manifest",
                *action.split,
                *entry.scoring_options(),
                "--skip-existing",
            ],
            logs / "scoring.log",
        )
    elif isinstance(action, Choose):
        decision, table = selection.select(entry.folder, root)
        say(selection.report(read_grid(entry.folder, root), decision, table))
        if decision["state"] == "extend":
            record = json.loads(
                (root / "checkpoints" / entry.folder / CONFIGURATION_FILE).read_text()
            )
            write_record(entry, extended(record, decision["extend"], entry), root)


def drive(
    entry: Entry,
    root: Path = PROJECT_ROOT,
    executor: Executor = run_command,
    say: Callable[[str], None] = print,
    extensions: int | None = None,
) -> None:
    """Take one configuration as far as it goes: chosen, trained and scored.

    Args:
        entry: The configuration.
        root: The project it lives in.
        executor: What runs a step's command; the real one starts a process.
        say: Where progress is reported.
        extensions: How many times the grid may grow before stopping; ``None``
            for no limit but the bounds, which only the pilot sets.

    Raises:
        Blocked: If it depends on a configuration that has not chosen.
        Stopped: If it went where a person should look first.
        RuntimeError: If a step left things as they were, which would otherwise
            repeat it for ever.
    """
    grown = 0
    previous = None
    while not isinstance(action := next_action(entry, root), Done):
        if action == previous:
            raise RuntimeError(
                f"{entry.key}: '{action.describe()}' left everything as it was"
            )
        say(f"### {datetime.now():%d/%m %H:%M:%S}  {entry.key}: {action.describe()}")
        started = time.monotonic()
        perform(action, entry, root, executor, say)
        say(f"    ({(time.monotonic() - started) / 60:.1f} min)")
        if isinstance(action, Choose):
            decision = read_decision(entry.folder, root)
            if decision["state"] == "extend":
                grown += 1
                if extensions is not None and grown > extensions:
                    raise Stopped(
                        f"{entry.key}: stopped after {extensions} extension(s)"
                    )
        previous = action
    say(f"### {entry.key}: done")


# --- Setting aside a decision the rules no longer make ------------------------

# Where a decision the rules would no longer make is moved, with what was made
# because of it, so that its configuration chooses again from the same runs. A
# folder of this name sits in each place a configuration keeps files, and under
# it one folder per setting aside, under a name given when it is done.
SUPERSEDED = "_superseded"
# The places a configuration keeps files, relative to the project.
KEPT = ("checkpoints", "data/history", "data/predictions", "logs/runs")


def choosing_again(folder: str, root: Path) -> tuple[dict, dict] | None:
    """A configuration's decision, beside what the rules decide now from its runs.

    ``None`` for one that has not chosen: a decision that only asks for runs is
    replaced by the next choice in any case.
    """
    made = read_decision(folder, root)
    if made is None or made["state"] != "chosen":
        return None
    again, _ = selection.decide(read_grid(folder, root), root)
    return made, again


def start_moved(entry: Entry, root: Path) -> bool:
    """Whether a fine-tuning's origin would now choose other runs to start from."""
    pair = choosing_again(f"{PROTOCOL_FOLDER}/{entry.origin}", root)
    if pair is None:
        return False
    made, again = pair
    return (
        again["state"] != "chosen"
        or again["final"]["synthetic"] != made["final"]["synthetic"]
    )


def superseded(entries: Sequence[Entry], root: Path) -> list[Path]:
    """What has to move for every configuration to stand on today's rules.

    A configuration whose decision the rules no longer reach loses it, with the
    grid file written beside it and every test table, which were all scored
    because of it; its runs stay, and it chooses again from them. A fine-tuning
    whose origin would start it from other runs loses everything, since every
    one of its runs started from the old ones.

    Fine-tunings are looked at first, so that a setting aside cut short and run
    again still finds the origin decisions that say which ones to move.

    Returns:
        The paths to move, relative to the project.
    """
    paths: list[Path] = []
    for entry in sorted(entries, key=lambda entry: not entry.fine_tuning):
        if entry.fine_tuning and start_moved(entry, root):
            paths += [
                Path(place) / entry.folder
                for place in KEPT
                if (root / place / entry.folder).exists()
            ]
            continue
        pair = choosing_again(entry.folder, root)
        if pair is None or selection.same_choice(*pair):
            continue
        checkpoints = Path("checkpoints") / entry.folder
        tables = Path("data/predictions") / entry.folder
        paths += [
            checkpoints / name
            for name in (DECISION_FILE, GRID_FILE)
            if (root / checkpoints / name).exists()
        ]
        paths += sorted(
            table.relative_to(root)
            for table in (root / tables).glob(f"*__{TEST_SPLIT}*.csv")
        )
    return paths


def aside(paths: Sequence[Path], label: str) -> list[tuple[Path, Path]]:
    """Where each path goes: its place's superseded folder, then the same path."""
    moves = []
    for path in paths:
        place = next(Path(place) for place in KEPT if path.is_relative_to(Path(place)))
        moves.append((path, place / SUPERSEDED / label / path.relative_to(place)))
    return moves


def set_aside(moves: Sequence[tuple[Path, Path]], root: Path) -> None:
    """Make the moves, each a rename, so a folder of weights goes whole and at once.

    Raises:
        FileExistsError: If anything is already where a move would put it;
            then nothing moves.
    """
    taken = [target for _, target in moves if (root / target).exists()]
    if taken:
        raise FileExistsError(f"{taken[0]} is already there; nothing was moved")
    for path, target in moves:
        (root / target).parent.mkdir(parents=True, exist_ok=True)
        (root / path).rename(root / target)


# --- Where things stand ---------------------------------------------------------


def status(entry: Entry, root: Path = PROJECT_ROOT) -> str:
    """One line on where a configuration stands, read without writing anything."""
    try:
        action = next_action(entry, root)
    except Blocked as reason:
        return f"{entry.key}: waiting: {reason}"
    if isinstance(action, Configure):
        return f"{entry.key}: not started"
    if isinstance(action, Done):
        decision = read_decision(entry.folder, root)
        rules = ", ".join(
            f"{rule} {made['rate']} epoch {made['epoch']}"
            for rule, made in decision["rules"].items()
        )
        return f"{entry.key}: done ({decision['schedule']}; {rules})"

    grid = read_grid(entry.folder, root)
    if entry.fine_tuning:
        origin = chosen_decision(entry.origin, root, "it starts from its origin")
        runs = fold_runs(entry, grid, origin)
    else:
        runs = search_runs(entry, grid)
    trained = sum(run_state(run, root) == DONE for run in runs)
    return (
        f"{entry.key}: {trained}/{len(runs)} runs of the grid trained; "
        f"next: {action.describe()}"
    )


# --- The pilot ----------------------------------------------------------------

PILOT_SEARCH = Search((3e-5, 1e-4, 3e-4), (0,), 3)
PILOT_FOLDS = Search((3e-6, 1e-5, 3e-5), (0,), 3, ("S01", "S02"))
PILOT_FRACTION = "0.01"


def timed(action: Action, entry: Entry, root: Path, executor: Executor) -> float:
    """Carry out an action and say how many seconds it took."""
    started = time.monotonic()
    perform(action, entry, root, executor)
    return time.monotonic() - started


def pilot_timing(network: str, root: Path, executor: Executor) -> dict:
    """Time one network's heaviest configuration on the real amount of data.

    A run of one epoch, then the same run carried to three: the second pays the
    start once and two epochs, so the difference between the two is one epoch
    and what is left of the first is the start. The same is done for one fold
    of the fine-tuning, which starts from the third epoch. On the way it checks
    that a kept run carries on, that every epoch is scored into the run's
    folder, and that the selection reads it all.
    """
    base = searched(network, ORIGIN_METHOD)
    entry = replace(
        base,
        key=f"pilot-{base.key}",
        schedules=("constant",),
        search=Search((1e-4,), (0,), 1),
    )
    write_record(entry, configuration_record(entry, root), root)
    one = search_runs(entry, read_grid(entry.folder, root))[0]
    first = timed(Train(one, fresh=True), entry, root, executor)
    record = json.loads(
        (root / "checkpoints" / entry.folder / CONFIGURATION_FILE).read_text()
    )
    write_record(entry, {**record, "longer": {"1e-4": 3}}, root)
    three = search_runs(entry, read_grid(entry.folder, root))[0]
    if run_state(three, root) != RESUME:
        raise RuntimeError(f"{three.stem} did not keep what it needs to carry on")
    later = timed(Train(three, fresh=False), entry, root, executor)
    grid = read_grid(entry.folder, root)
    scoring = timed(
        Score(tuple(missing_epoch_tables(entry, grid, root)), REAL_TRAINING),
        entry,
        root,
        executor,
    )
    decision, _ = selection.select(entry.folder, root)

    fold_entry = replace(fine_tuning(network), key=f"{entry.key}-fine-tuned")
    start = f"checkpoints/{entry.folder}/{checkpoint_path('constant', 1e-4, 0, 3)}"
    fold = Run(
        name=f"{fold_entry.folder}/fold_S01_lr3e-6.pt",
        seed=0,
        schedule="constant",
        rate=3e-6,
        epochs=1,
        cosine_epochs=None,
        options=(
            *fold_entry.training_options(),
            "--validation-groups",
            "S01",
            "--initial-weights",
            start,
            "--patience",
            str(NEVER),
            "--keep-progress",
        ),
    )
    fold_first = timed(Train(fold, fresh=True), fold_entry, root, executor)
    fold_later = timed(
        Train(replace(fold, epochs=3), fresh=False), fold_entry, root, executor
    )

    epoch = later - first
    fold_epoch = fold_later - fold_first
    return {
        "network": NETWORKS[network],
        "synthetic epoch, min": epoch / 60,
        "synthetic start, min": (first - epoch) / 60,
        "scoring per checkpoint, s": scoring / 3,
        "fold epoch, s": fold_epoch,
        "fold start, s": fold_first - fold_epoch,
        "selection read": decision["state"],
    }


def pilot(
    root: Path = PROJECT_ROOT,
    executor: Executor = run_command,
    say: Callable[[str], None] = print,
) -> pd.DataFrame:
    """The short check before the real runs: real timings, and the whole loop.

    Its folders are named ``pilot-*`` under ``protocol/``, kept apart from the
    real ones, and are deleted by hand once read.

    Returns:
        The timings, one row per network.
    """
    timings = pd.DataFrame([pilot_timing(network, root, executor) for network in ORDER])
    say(timings.round(2).to_string(index=False))

    loop = replace(
        searched("resnet18", "frames"),
        key="pilot-loop",
        schedules=("constant",),
        search=PILOT_SEARCH,
        extra=("--fraction", PILOT_FRACTION),
    )
    loop_folds = replace(
        fine_tuning("resnet18"),
        key="pilot-loop-fine-tuned",
        spacings=(),
        origin=loop.key,
        search=PILOT_FOLDS,
    )
    for entry in (loop, loop_folds):
        try:
            drive(entry, root, executor, say, extensions=2)
        except Stopped as reason:
            say(f"### pilot: {reason}; the loop went as far as two extensions")
            break
    return timings


# --- The command --------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        metavar="CONFIGURATION",
        help="take this configuration alone as far as it goes; one it depends on "
        "has to have chosen already",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--status",
        action="store_true",
        help="say where every configuration stands, and change nothing",
    )
    actions.add_argument(
        "--dry-run",
        action="store_true",
        help="say what would run next, and change nothing",
    )
    actions.add_argument(
        "--pilot",
        action="store_true",
        help="the short check before the real runs, in folders of its own",
    )
    parser.add_argument(
        "--set-aside",
        metavar="LABEL",
        help="move every decision the rules would no longer make, and what was "
        "made because of it, under _superseded/LABEL; with --dry-run, only say "
        "what would move. Only while the queue is stopped",
    )
    arguments = parser.parse_args(argv)
    if arguments.set_aside is not None:
        if arguments.only or arguments.status or arguments.pilot:
            parser.error(
                "--set-aside looks at every configuration; only --dry-run goes with it"
            )
        if (
            arguments.set_aside in ("", ".", "..")
            or Path(arguments.set_aside).name != arguments.set_aside
        ):
            parser.error(f"{arguments.set_aside!r} is not a folder name")
    if arguments.only is not None:
        try:
            find(arguments.only)
        except KeyError as unknown:
            parser.error(str(unknown))
    return arguments


def main(argv: list[str] | None = None) -> int:
    """Run the command line; the exit code says whether it got where it was sent."""
    arguments = parse_args(argv)
    entries = [find(arguments.only)] if arguments.only else list(ENTRIES)
    if arguments.pilot:
        pilot()
        return 0
    if arguments.set_aside is not None:
        moves = aside(superseded(ENTRIES, PROJECT_ROOT), arguments.set_aside)
        if not moves:
            print("every decision is one the rules make today: nothing to set aside")
            return 0
        verb = "would move" if arguments.dry_run else "moving"
        for path, target in moves:
            print(f"{verb} {path} to {target}")
        if not arguments.dry_run:
            set_aside(moves, PROJECT_ROOT)
            print(f"{len(moves)} moved")
        return 0
    if arguments.status:
        for entry in entries:
            print(status(entry))
        return 0
    if arguments.dry_run:
        for entry in entries:
            try:
                action = next_action(entry, PROJECT_ROOT)
            except Blocked as reason:
                print(f"{entry.key}: waiting: {reason}")
                break
            print(f"{entry.key}: {action.describe()}")
            if not isinstance(action, Done):
                break
        return 0
    for entry in entries:
        try:
            drive(entry)
        except (Blocked, Stopped) as reason:
            print(f"### {entry.key} stopped: {reason}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Choose each configuration's rate and epoch from the data allowed to choose them.

Every configuration of the final protocol is trained at several learning rates,
a few runs each, with a checkpoint kept at every epoch. Two rules then choose a
rate and an epoch, and they read different data:

* the synthetic rule reads only the held-out synthetic scenes each run measured
  as it trained, so what it picks owes nothing to a real label and can stand
  beside results reported without any;
* the real rule reads the real training videos, scored at every epoch
  afterwards, which no run trained on.

A fine-tuning on the real training videos is chosen a third way, by holding
each subject out in turn: every video is then judged once, by runs that never
saw it, and the setting chosen is trained again on all of them.

Neither rule reads the test videos, and a folder holding a table of them that no
decision accounts for is refused. What comes out is a decision file beside the
checkpoints, which the later steps read to know what to train next and what
the test may score. A decision, once made, does not move: choosing again from
the same folder has to arrive at the same one.

The rules are pure functions over numbers, so they can be checked against
invented curves. The rest reads a configuration's folder into those numbers and
writes down what they decide.

Run from the project root::

    python src/selection.py protocol/<configuration>
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import PROTOCOL_FOLDER, write_table
from readings import (
    TEST_SPLIT,
    TRAIN_SPLIT,
    clip_decisions,
    frame_accuracy,
    gesture_cube,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# A rate's synthetic accuracy counts as saturated at the first epoch that no
# later one improves on by this many points or more.
SATURATION = 0.5
# Where the project trained everything before any search. A tie between rates
# falls towards it, so that a choice the numbers cannot make keeps to the
# setting every earlier result was obtained at.
REFERENCE_RATE = 1e-4
# Epochs added at once when the best epoch is the last one trained.
EPOCH_EXTENSION = 10
# The schedules a search can compare, in the order a tie is settled: an exact
# tie keeps the rate constant, as every run before the comparison was.
SCHEDULES = ("constant", "cosine")
# The two more repetitions a chosen setting is trained at, so that the reported
# figure rests on five runs while the three of the search did the choosing.
EXTRA_SEEDS = (3, 4)

CONFIGURATION_FILE = "configuration.json"
DECISION_FILE = "decision.json"
GRID_FILE = "selection.csv"
RULES = ("synthetic", "real")


# --- Names ------------------------------------------------------------------


def rate_label(rate: float) -> str:
    """A rate as it appears in a run's name: ``1e-4``, ``3e-5``.

    One significant digit, which every rate on the grid has. The label is read
    back and compared, so a rate it would round is refused rather than named
    after a different one.

    Raises:
        ValueError: If the rate has more than one significant digit.
    """
    mantissa, exponent = f"{rate:.0e}".split("e")
    label = f"{mantissa}e{int(exponent)}"
    if float(label) != rate:
        raise ValueError(f"{rate} has more than one significant digit")
    return label


def run_name(schedule: str, rate: float) -> str:
    """The name the runs at one schedule and rate share, before seed and epoch."""
    return f"{schedule}_lr{rate_label(rate)}"


def next_rate(rate: float, direction: int) -> float:
    """The rate one step past ``rate`` on the grid, below for -1 and above for 1.

    The grid takes two steps a decade, 1 and 3, so a rate just past either end
    of it is the one this returns.

    Raises:
        ValueError: If the rate is not a 1 or a 3 times a power of ten.
    """
    mantissa, exponent = (int(part) for part in rate_label(rate).split("e"))
    if mantissa not in (1, 3):
        raise ValueError(f"{rate} is not on a grid of 1 and 3 per decade")
    if direction < 0:
        return float(f"3e{exponent - 1}") if mantissa == 1 else float(f"1e{exponent}")
    return float(f"3e{exponent}") if mantissa == 1 else float(f"1e{exponent + 1}")


# --- The rules --------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    """A setting one rule picked, with the figure it picked it by.

    Attributes:
        schedule: How the rate moved over the runs.
        rate: The learning rate the runs started at.
        epoch: The one-based epoch whose checkpoints are kept.
        accuracy: The rule's own measure at that setting, in percent, averaged
            over the runs: synthetic accuracy for the synthetic rule, accuracy
            on the real training videos for the real one.
    """

    schedule: str
    rate: float
    epoch: int
    accuracy: float


@dataclass(frozen=True)
class Extension:
    """What has to be trained before a choice at the edge of the grid can stand.

    Attributes:
        schedule: The schedule the extra runs follow.
        rates: Rates to add to the grid, each at the full count of runs.
        longer: A rate whose runs go on to more epochs, and to how many.
    """

    schedule: str
    rates: tuple[float, ...] = ()
    longer: tuple[float, int] | None = None


def saturation_epoch(curve: Sequence[float], threshold: float = SATURATION) -> int:
    """The first epoch no later one improves on by ``threshold`` or more.

    A run keeps learning the synthetic task long after what it learns stops
    helping elsewhere, so the epoch the synthetic task stops paying is taken as
    the place to stop, without reading anything but the synthetic curve.

    Stopping paying is read against every later epoch, not the next one alone.
    A rate that decays slowly leaves the curve rising by small steps, with a
    pause or a dip along the way, and a single small step can come several
    points before the curve levels off: what is asked is whether anything still
    to come is worth the threshold.

    Args:
        curve: Accuracy per epoch, in percent, epoch 1 first.
        threshold: The smallest gain, in points, that still counts as rising.

    Returns:
        The one-based epoch, or the last one if every earlier epoch is still
        followed by a gain worth the threshold.
    """
    for epoch in range(1, len(curve)):
        if max(curve[epoch:]) - curve[epoch - 1] < threshold:
            return epoch
    return len(curve)


def closest_to_reference(rates: Sequence[float]) -> float:
    """The rate nearest the reference on a log scale, the lower one if two are."""
    return min(rates, key=lambda rate: (abs(math.log(rate / REFERENCE_RATE)), rate))


def synthetic_choice(schedule: str, curves: Mapping[float, Sequence[float]]) -> Choice:
    """The synthetic rule: an epoch per rate where it saturates, then the best rate.

    Each rate stops where its own mean curve saturates, and among them the one
    whose synthetic accuracy is highest there is kept. A tie goes to the rate
    nearest the reference.

    Args:
        schedule: The schedule the curves were trained under.
        curves: Mean synthetic accuracy per epoch, in percent, by rate.

    Returns:
        The rate, its epoch and its synthetic accuracy there.
    """
    epochs = {rate: saturation_epoch(curve) for rate, curve in curves.items()}
    reached = {rate: float(curves[rate][epoch - 1]) for rate, epoch in epochs.items()}
    best = max(reached.values())
    rate = closest_to_reference(
        [rate for rate, value in reached.items() if value == best]
    )
    return Choice(schedule, rate, epochs[rate], reached[rate])


def real_choice(schedule: str, scores: Mapping[tuple[float, int], float]) -> Choice:
    """The real rule: the rate and epoch with the best accuracy on the real videos.

    A tie goes to the earliest epoch, and a tie there to the rate nearest the
    reference.

    Args:
        schedule: The schedule the runs were trained under.
        scores: Mean accuracy on the real training videos, in percent, by rate
            and epoch.

    Returns:
        The rate, the epoch and the accuracy there.
    """
    best = max(scores.values())
    tied = [setting for setting, value in scores.items() if value == best]
    earliest = min(epoch for _, epoch in tied)
    rate = closest_to_reference([rate for rate, epoch in tied if epoch == earliest])
    return Choice(schedule, rate, earliest, float(best))


def schedule_choice(choices: Mapping[str, Choice]) -> str:
    """The schedule whose synthetic choice reaches the higher synthetic accuracy.

    Settled by the synthetic rule alone, so that every configuration trained
    under the winner inherits nothing chosen with a real label. An exact tie
    keeps the rate constant.

    Args:
        choices: The synthetic rule's choice under each schedule.
    """
    best = max(choice.accuracy for choice in choices.values())
    return next(
        schedule
        for schedule in SCHEDULES
        if schedule in choices and choices[schedule].accuracy == best
    )


def pooled_accuracy(accuracies: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Accuracy over every held-out frame, from each fold's own accuracy.

    Each subject is held out once, so the folds together judge every video
    once. Their accuracies are weighed by how many frames each judged: the
    subjects differ in size by a factor of three, and a plain mean would let
    the smallest count as much as the largest.

    Args:
        accuracies: ``(folds, epochs)`` accuracy on each held-out subject.
        frames: How many frames each fold judged.

    Returns:
        The accuracy per epoch over all of them.
    """
    return (accuracies * frames[:, None]).sum(axis=0) / frames.sum()


def kfold_choice(scores: Mapping[tuple[float, int], float]) -> Choice:
    """The fine-tuning's rate and epoch: the best accuracy over the held-out folds.

    A tie goes to the earliest epoch, and a tie there to the lowest rate, the
    one that moves the network it starts from the least.

    Args:
        scores: Accuracy over the held-out frames, in percent, by rate and
            epoch, averaged over the runs.
    """
    best = max(scores.values())
    tied = [setting for setting, value in scores.items() if value == best]
    earliest = min(epoch for _, epoch in tied)
    rate = min(rate for rate, epoch in tied if epoch == earliest)
    return Choice("constant", rate, earliest, float(best))


def border(
    choice: Choice, rates: Sequence[float], epochs: Mapping[float, int]
) -> Extension | None:
    """What has to be trained before ``choice`` can stand, if it sits on an edge.

    A best value at the edge of what was tried says only that the best may lie
    beyond it. A rate at either end of the grid asks for the next rate past
    that end; the last epoch of the chosen rate asks for its runs to go on.

    Args:
        choice: What a rule picked.
        rates: Every rate tried under the choice's schedule.
        epochs: How many epochs the runs at each rate went to.

    Returns:
        The runs to add, or ``None`` if the choice is inside the grid.
    """
    added: tuple[float, ...] = ()
    if choice.rate == min(rates):
        added = (next_rate(choice.rate, -1),)
    elif choice.rate == max(rates):
        added = (next_rate(choice.rate, 1),)
    trained = epochs[choice.rate]
    longer = (
        (choice.rate, trained + EPOCH_EXTENSION) if choice.epoch == trained else None
    )
    if not added and longer is None:
        return None
    return Extension(choice.schedule, added, longer)


# --- A configuration's folder -----------------------------------------------


@dataclass(frozen=True)
class Grid:
    """What a configuration's search was set to run, from its configuration file.

    Attributes:
        name: The folder under ``checkpoints/``, as ``protocol/<configuration>``.
        schedules: The schedules searched over.
        rates: The rates tried, the same under every schedule.
        seeds: The runs per rate the choice is made from.
        epochs: How many epochs the runs at each rate go to.
        clip: For a network that decides per clip, the clip's length; the real
            rule then reads the clips' decisions rather than single frames.
        kind: ``search`` for a configuration trained on the synthetic data,
            ``kfold`` for a fine-tuning chosen by holding subjects out.
        folds: For a fine-tuning, the subjects held out one at a time.
        origin: For a fine-tuning, the configuration whose chosen checkpoints
            it starts from.
    """

    name: str
    schedules: tuple[str, ...]
    rates: tuple[float, ...]
    seeds: tuple[int, ...]
    epochs: Mapping[float, int]
    clip: int | None
    kind: str = "search"
    folds: tuple[str, ...] = ()
    origin: str | None = None


def read_grid(name: str, root: Path = PROJECT_ROOT) -> Grid:
    """Read what a configuration's search was set to run.

    The configuration file is written when the configuration's runs begin, and
    rewritten when an extension adds rates or epochs. Its keys: ``schedules``,
    ``rates`` (labels such as ``"1e-4"``), ``seeds``, ``epochs`` (for every
    rate), ``longer`` (labels of rates trained further, and to how many epochs;
    optional) and ``clip`` (``null`` unless the network decides per clip). A
    fine-tuning's file says ``"kind": "kfold"`` and adds ``folds`` and
    ``origin``; its rate stays constant, so it names no schedules.

    Raises:
        ValueError: If the folder is not one of the protocol's.
    """
    if Path(name).parts[:1] != (PROTOCOL_FOLDER,):
        raise ValueError(f"{name} is not under {PROTOCOL_FOLDER}/")
    data = json.loads((root / "checkpoints" / name / CONFIGURATION_FILE).read_text())
    rates = tuple(sorted(float(label) for label in data["rates"]))
    longer = {
        float(label): int(count) for label, count in data.get("longer", {}).items()
    }
    kind = data.get("kind", "search")
    return Grid(
        name=name,
        schedules=tuple(
            data.get("schedules", ("constant",) if kind == "kfold" else ())
        ),
        rates=rates,
        seeds=tuple(data["seeds"]),
        epochs={rate: longer.get(rate, int(data["epochs"])) for rate in rates},
        clip=data.get("clip"),
        kind=kind,
        folds=tuple(data.get("folds", ())),
        origin=data.get("origin"),
    )


def history_path(grid: Grid, schedule: str, rate: float, seed: int, root: Path) -> Path:
    """Where one run's history is."""
    return (
        root
        / "data"
        / "history"
        / grid.name
        / f"{run_name(schedule, rate)}_s{seed}.csv"
    )


def checkpoint_path(schedule: str, rate: float, seed: int, epoch: int) -> str:
    """One epoch's checkpoint, relative to the configuration's folder."""
    return f"{run_name(schedule, rate)}_s{seed}_e{epoch:02d}.pt"


def table_path(
    grid: Grid, schedule: str, rate: float, seed: int, epoch: int, root: Path
) -> Path:
    """Where one epoch's scores on the real training videos are."""
    stem = Path(checkpoint_path(schedule, rate, seed, epoch)).stem
    return root / "data" / "predictions" / grid.name / f"{stem}__{TRAIN_SPLIT}.csv"


def synthetic_curves(
    grid: Grid, schedule: str, root: Path = PROJECT_ROOT
) -> dict[float, dict[str, np.ndarray]]:
    """Each rate's synthetic accuracy and loss per epoch, run by run.

    Read from the runs' histories, which keep every digit measured.

    Returns:
        By rate, ``accuracy`` in percent and ``loss``, each ``(seeds, epochs)``.

    Raises:
        FileNotFoundError: If a run's history is missing.
        ValueError: If a history does not hold exactly the epochs the
            configuration says its runs went to.
    """
    curves = {}
    for rate in grid.rates:
        accuracy, loss = [], []
        for seed in grid.seeds:
            path = history_path(grid, schedule, rate, seed, root)
            history = pd.read_csv(path)
            wanted = list(range(1, grid.epochs[rate] + 1))
            if history["epoch"].tolist() != wanted:
                raise ValueError(f"{path} holds epochs other than 1 to {wanted[-1]}")
            accuracy.append(100 * history["validation_accuracy"].to_numpy())
            loss.append(history["validation_loss"].to_numpy())
        curves[rate] = {"accuracy": np.array(accuracy), "loss": np.array(loss)}
    return curves


def real_accuracy(table: pd.DataFrame, clip: int | None = None) -> float:
    """Accuracy on scored videos in percent, over the seven gestures.

    Per frame for a network that decides frame by frame, and per clip for one
    that exchanges channels across a clip, whose frames are not independent and
    whose decision is the clip's.
    """
    cube, labels, _ = gesture_cube(table)
    if clip is None:
        return 100 * frame_accuracy(cube, labels)
    return 100 * float((clip_decisions(cube, clip) == labels[:, None]).mean())


def real_scores(
    grid: Grid, schedule: str, root: Path = PROJECT_ROOT
) -> dict[float, np.ndarray]:
    """Each rate's accuracy on the real training videos per epoch, run by run.

    Returns:
        By rate, ``(seeds, epochs)`` accuracies in percent.

    Raises:
        FileNotFoundError: If an epoch's table is missing.
    """
    scores = {}
    for rate in grid.rates:
        scores[rate] = np.array(
            [
                [
                    real_accuracy(
                        pd.read_csv(
                            table_path(grid, schedule, rate, seed, epoch, root)
                        ),
                        grid.clip,
                    )
                    for epoch in range(1, grid.epochs[rate] + 1)
                ]
                for seed in grid.seeds
            ]
        )
    return scores


def final_names(decision: Mapping | None) -> set[str]:
    """The checkpoints a decision chose, relative to ``checkpoints/``.

    None until the decision has chosen: one still asking for runs to be trained
    names nothing, and neither does a folder without a decision.
    """
    if decision is None or decision["state"] != "chosen":
        return set()
    return {name for names in decision["final"].values() for name in names}


def chosen_checkpoints(name: str | Path, root: Path = PROJECT_ROOT) -> set[str]:
    """The checkpoints a configuration's decision chose, read from its folder.

    This is what the lock on the test videos asks before letting a checkpoint of
    the protocol through, so the decision file is read here and nowhere else.

    Args:
        name: The configuration's folder under ``checkpoints/``.
        root: The project the folder belongs to.

    Returns:
        Their paths relative to ``checkpoints/``; empty if nothing is chosen.
    """
    path = root / "checkpoints" / name / DECISION_FILE
    return final_names(json.loads(path.read_text()) if path.exists() else None)


def final_checkpoints(name: str, root: Path = PROJECT_ROOT) -> list[str]:
    """The chosen checkpoints as paths from the project root, each once, in order.

    What the test is scored on: both rules' checkpoints, a checkpoint the two
    share listed once.

    Raises:
        RuntimeError: If the configuration's decision has not chosen.
    """
    chosen = chosen_checkpoints(name, root)
    if not chosen:
        raise RuntimeError(f"{name} has no decision that chose; nothing to score")
    return sorted(f"checkpoints/{checkpoint}" for checkpoint in chosen)


def fold_history_path(
    grid: Grid, fold: str, rate: float, seed: int, root: Path
) -> Path:
    """Where the history of one fold's run is: the subject held out names it."""
    return (
        root
        / "data"
        / "history"
        / grid.name
        / f"fold_{fold}_lr{rate_label(rate)}_s{seed}.csv"
    )


def final_path(grid: Grid, rate: float, seed: int) -> str:
    """A fine-tuning's kept run, relative to ``checkpoints/``."""
    return f"{grid.name}/final_lr{rate_label(rate)}_s{seed}.pt"


def kfold_scores(grid: Grid, root: Path = PROJECT_ROOT) -> dict[float, np.ndarray]:
    """Each rate's accuracy over the held-out frames per epoch, run by run.

    Read from the folds' histories: each run validates on the subject it holds
    out, over the seven gestures, and records how many frames that took.

    Returns:
        By rate, ``(seeds, epochs)`` accuracies in percent.

    Raises:
        FileNotFoundError: If a fold's history is missing.
        ValueError: If a history does not hold exactly the epochs the
            configuration says, or judged no frames.
    """
    scores = {}
    for rate in grid.rates:
        wanted = list(range(1, grid.epochs[rate] + 1))
        by_seed = []
        for seed in grid.seeds:
            accuracies, frames = [], []
            for fold in grid.folds:
                path = fold_history_path(grid, fold, rate, seed, root)
                history = pd.read_csv(path)
                if history["epoch"].tolist() != wanted:
                    raise ValueError(
                        f"{path} holds epochs other than 1 to {wanted[-1]}"
                    )
                counts = history["validation_frames"].unique()
                if len(counts) != 1 or counts[0] <= 0:
                    raise ValueError(f"{path} does not judge one same set of frames")
                accuracies.append(
                    100 * history["validation_gesture_accuracy"].to_numpy()
                )
                frames.append(counts[0])
            by_seed.append(pooled_accuracy(np.array(accuracies), np.array(frames)))
        scores[rate] = np.array(by_seed)
    return scores


def refuse_unaccounted_test_tables(
    grid: Grid, decision: Mapping | None, root: Path = PROJECT_ROOT
) -> None:
    """Stop if the folder holds test scores no decision asked for.

    The only test tables a configuration's folder may hold are those of the
    checkpoints its decision chose, scored after the choice. Any other one means
    something reached the test videos around the lock that should have stopped
    it, and choosing from such a folder would no longer be choosing blind.

    Raises:
        RuntimeError: If a test table belongs to no chosen checkpoint.
    """
    allowed = {Path(name).stem for name in final_names(decision)}
    folder = root / "data" / "predictions" / grid.name
    found = sorted(
        table
        for table in folder.glob(f"*__{TEST_SPLIT}*.csv")
        if table.name.split("__")[0] not in allowed
    )
    if found:
        raise RuntimeError(
            f"{folder} holds {len(found)} test table(s) no decision chose, "
            f"{found[0].name} among them; nothing is chosen from it"
        )


# --- Deciding ----------------------------------------------------------------


def _choice_record(choice: Choice) -> dict:
    """A choice as the decision file writes it, the rate by its label."""
    return {
        "schedule": choice.schedule,
        "rate": rate_label(choice.rate),
        "epoch": choice.epoch,
        "accuracy": round(choice.accuracy, 4),
    }


def _extension_record(extension: Extension, rule: str) -> dict:
    """An extension as the decision file writes it."""
    return {
        "asked_by": rule,
        "schedule": extension.schedule,
        "rates": [rate_label(rate) for rate in extension.rates],
        "longer": (
            None
            if extension.longer is None
            else [rate_label(extension.longer[0]), extension.longer[1]]
        ),
    }


def decide_kfold(grid: Grid, root: Path = PROJECT_ROOT) -> tuple[dict, pd.DataFrame]:
    """Choose a fine-tuning's rate and epoch from its folds.

    The kept runs are trained afresh on every subject, so all five repetitions
    are new, each starting from the run of the same seed that the origin's
    synthetic rule chose.

    Returns:
        The decision, and every setting's accuracy over the held-out frames.

    Raises:
        RuntimeError: If the origin has not chosen yet.
    """
    origin = chosen_checkpoints(grid.origin, root)
    if not origin:
        raise RuntimeError(f"{grid.origin}, where {grid.name} starts, has not chosen")
    made = json.loads((root / "checkpoints" / grid.origin / DECISION_FILE).read_text())
    starts = made["final"]["synthetic"]

    scores = kfold_scores(grid, root)
    table = pd.DataFrame(
        [
            {"rate": rate_label(rate), "epoch": epoch + 1, "accuracy": value}
            for rate, runs in scores.items()
            for epoch, value in enumerate(runs.mean(axis=0))
        ]
    )
    choice = kfold_choice(
        {
            (rate, epoch + 1): float(value)
            for rate, runs in scores.items()
            for epoch, value in enumerate(runs.mean(axis=0))
        }
    )
    decision: dict = {
        "configuration": grid.name,
        "kind": "kfold",
        "origin": grid.origin,
        "state": "extend",
    }
    extension = border(choice, grid.rates, grid.epochs)
    if extension is not None:
        decision["extend"] = [_extension_record(extension, "kfold")]
        return decision, table

    seeds = (*grid.seeds, *EXTRA_SEEDS)
    decision.update(
        {
            "state": "chosen",
            "schedule": "constant",
            "rules": {"kfold": _choice_record(choice)},
            "train": [
                {
                    "schedule": "constant",
                    "rate": rate_label(choice.rate),
                    "seeds": list(seeds),
                    "epochs": choice.epoch,
                    "cosine_epochs": None,
                    "from": starts[: len(seeds)],
                }
            ],
            "final": {"kfold": [final_path(grid, choice.rate, seed) for seed in seeds]},
        }
    )
    return decision, table


def decide(grid: Grid, root: Path = PROJECT_ROOT) -> tuple[dict, pd.DataFrame]:
    """Apply both rules to a configuration's folder.

    The synthetic rule chooses under every schedule; with more than one, it also
    chooses the schedule, and the real rule then chooses among the winner's runs
    only. A choice on an edge of the grid is not a choice yet: the decision then
    says what to train, and choosing again once that is trained moves on.

    Returns:
        The decision, as the decision file holds it, and every setting's mean
        figures, as the grid file holds them.
    """
    if grid.kind == "kfold":
        return decide_kfold(grid, root)
    synthetic = {
        schedule: synthetic_curves(grid, schedule, root) for schedule in grid.schedules
    }
    real = {schedule: real_scores(grid, schedule, root) for schedule in grid.schedules}

    rows = []
    for schedule in grid.schedules:
        for rate in grid.rates:
            accuracy = synthetic[schedule][rate]["accuracy"].mean(axis=0)
            loss = synthetic[schedule][rate]["loss"].mean(axis=0)
            on_real = real[schedule][rate].mean(axis=0)
            for epoch in range(1, grid.epochs[rate] + 1):
                rows.append(
                    {
                        "schedule": schedule,
                        "rate": rate_label(rate),
                        "epoch": epoch,
                        "synthetic_accuracy": accuracy[epoch - 1],
                        "synthetic_loss": loss[epoch - 1],
                        "real_accuracy": on_real[epoch - 1],
                    }
                )
    table = pd.DataFrame(rows)

    by_synthetic = {
        schedule: synthetic_choice(
            schedule,
            {
                rate: curves["accuracy"].mean(axis=0)
                for rate, curves in synthetic[schedule].items()
            },
        )
        for schedule in grid.schedules
    }
    extensions = [
        _extension_record(extension, "synthetic")
        for choice in by_synthetic.values()
        if (extension := border(choice, grid.rates, grid.epochs)) is not None
    ]

    decision: dict = {
        "configuration": grid.name,
        "state": "extend",
        "synthetic_by_schedule": {
            schedule: _choice_record(choice)
            for schedule, choice in by_synthetic.items()
        },
    }
    # The schedule cannot be chosen while one of its synthetic choices is still
    # on an edge, and the real rule waits for the schedule. With one schedule
    # there is nothing to wait for, and both rules' extensions go out together.
    if extensions and len(grid.schedules) > 1:
        decision["extend"] = extensions
        return decision, table

    schedule = schedule_choice(by_synthetic)
    chosen = {
        "synthetic": by_synthetic[schedule],
        "real": real_choice(
            schedule,
            {
                (rate, epoch + 1): float(value)
                for rate, scores in real[schedule].items()
                for epoch, value in enumerate(scores.mean(axis=0))
            },
        ),
    }
    real_extension = border(chosen["real"], grid.rates, grid.epochs)
    if real_extension is not None:
        extensions.append(_extension_record(real_extension, "real"))
    if extensions:
        decision["extend"] = extensions
        return decision, table

    # The extra runs for each chosen rate go as far as the later of the epochs
    # chosen at it, so one set of runs serves both rules when they share a rate.
    furthest: dict[float, int] = {}
    for choice in chosen.values():
        furthest[choice.rate] = max(furthest.get(choice.rate, 0), choice.epoch)
    seeds = (*grid.seeds, *EXTRA_SEEDS)
    final = {
        rule: [
            f"{grid.name}/" + checkpoint_path(schedule, choice.rate, seed, choice.epoch)
            for seed in seeds
        ]
        for rule, choice in chosen.items()
    }
    decision.update(
        {
            "state": "chosen",
            "schedule": schedule,
            "rules": {rule: _choice_record(choice) for rule, choice in chosen.items()},
            "train": [
                {
                    "schedule": schedule,
                    "rate": rate_label(rate),
                    "seeds": list(EXTRA_SEEDS),
                    "epochs": epochs,
                    "cosine_epochs": grid.epochs[rate]
                    if schedule == "cosine"
                    else None,
                }
                for rate, epochs in sorted(furthest.items())
            ],
            "final": final,
        }
    )
    return decision, table


def same_choice(made: Mapping, again: Mapping) -> bool:
    """Whether choosing again arrived where the decision already stood."""

    def settled(decision: Mapping) -> tuple:
        rules = decision.get("rules", {})
        return (
            decision["state"],
            decision.get("schedule"),
            tuple(
                (
                    rule,
                    rules[rule]["schedule"],
                    rules[rule]["rate"],
                    rules[rule]["epoch"],
                )
                for rule in sorted(rules)
            ),
        )

    return settled(made) == settled(again)


def select(
    name: str, root: Path = PROJECT_ROOT, write: bool = True
) -> tuple[dict, pd.DataFrame]:
    """Choose for one configuration and keep the decision beside its checkpoints.

    A decision that says what to train is replaced by the next one. A decision
    that chose is kept as it was written, and choosing again has to reach it:
    a different answer from the same folder means its contents changed after
    the choice, and is refused rather than written over.

    Args:
        name: The configuration's folder, ``protocol/<configuration>``.
        root: The project the folder belongs to.
        write: Write the decision and grid files; ``False`` only reports.

    Returns:
        The decision, and every setting's mean figures.

    Raises:
        RuntimeError: If the folder holds test tables no decision chose, or
            choosing again moves a decision already made.
    """
    grid = read_grid(name, root)
    folder = root / "checkpoints" / name
    decision_file = folder / DECISION_FILE
    made = json.loads(decision_file.read_text()) if decision_file.exists() else None
    refuse_unaccounted_test_tables(grid, made, root)

    decision, table = decide(grid, root)
    if made is not None and made["state"] == "chosen":
        if not same_choice(made, decision):
            raise RuntimeError(
                f"{decision_file} chose {made['rules']}, and choosing again from the "
                f"same folder gives {decision.get('rules', decision['state'])}; a "
                "decision does not move once made"
            )
        return made, table

    if write:
        decision["written"] = datetime.now().isoformat(timespec="seconds")
        folder.mkdir(parents=True, exist_ok=True)
        write_table(table, folder / GRID_FILE)
        beside = decision_file.with_suffix(".partial")
        beside.write_text(json.dumps(decision, indent=2) + "\n")
        beside.replace(decision_file)
    return decision, table


# --- The report --------------------------------------------------------------


def report(grid: Grid, decision: Mapping, table: pd.DataFrame) -> str:
    """What was chosen, and what the two readings that come free with it say.

    Under each schedule, every rate's synthetic choice, its best epoch on the
    real training videos, and the epoch the lowest synthetic loss would have
    kept, which is the rule every run before the search stopped by. Then what
    each rule chose, and whether the two picked the same rate. A fine-tuning
    shows instead each rate's best epoch over the held-out folds.
    """
    if grid.kind == "kfold":
        lines = [f"{grid.name}: {decision['state']}, from {grid.origin}"]
        for rate in grid.rates:
            at = table[table["rate"] == rate_label(rate)]
            best = at.loc[at["accuracy"].idxmax()]
            lines.append(
                f"  {rate_label(rate):>6} | best epoch {int(best['epoch']):>3}"
                f"  {best['accuracy']:6.2f}% over the held-out folds"
            )
        for record in decision.get("extend", []):
            lines.append(f"  to train first: {record}")
        if "rules" in decision:
            choice = decision["rules"]["kfold"]
            lines.append(
                f"  chosen by the k-fold: rate {choice['rate']}, epoch "
                f"{choice['epoch']} ({choice['accuracy']:.2f}%)"
            )
        return "\n".join(lines)
    lines = [f"{grid.name}: {decision['state']}"]
    for schedule in grid.schedules:
        rows = table[table["schedule"] == schedule]
        picked = decision["synthetic_by_schedule"][schedule]
        lines.append(
            f"\n  {schedule}   rate | synthetic rule: epoch  synthetic % | "
            "best real: epoch  real % | lowest loss: epoch  real %"
        )
        for rate in grid.rates:
            label = rate_label(rate)
            at = rows[rows["rate"] == label].reset_index(drop=True)
            synthetic_epoch = saturation_epoch(at["synthetic_accuracy"].tolist())
            best = at.loc[at["real_accuracy"].idxmax()]
            lowest = at.loc[at["synthetic_loss"].idxmin()]
            mark = "  <" if picked["rate"] == label else ""
            lines.append(
                f"  {label:>14} | {synthetic_epoch:>20} "
                f"{at['synthetic_accuracy'][synthetic_epoch - 1]:>12.2f} | "
                f"{int(best['epoch']):>16} {best['real_accuracy']:>7.2f} | "
                f"{int(lowest['epoch']):>18} {lowest['real_accuracy']:>7.2f}{mark}"
            )
    for record in decision.get("extend", []):
        lines.append(
            f"\n  to train first, asked by the {record['asked_by']} rule: {record}"
        )
    rules = decision.get("rules")
    if rules:
        lines.append(f"\n  schedule: {decision['schedule']}")
        for rule in RULES:
            choice = rules[rule]
            lines.append(
                f"  chosen by the {rule} rule: rate {choice['rate']}, epoch "
                f"{choice['epoch']} ({choice['accuracy']:.2f}%)"
            )
        same = rules["synthetic"]["rate"] == rules["real"]["rate"]
        lines.append(f"  the two rules chose the same rate: {'yes' if same else 'no'}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line: which configuration to choose for."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "configuration",
        help=f"its folder under checkpoints/, {PROTOCOL_FOLDER}/<configuration>",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--report",
        action="store_true",
        help="print what would be chosen and write nothing",
    )
    actions.add_argument(
        "--final",
        action="store_true",
        help="print the checkpoints the decision chose, one per line, for the "
        "test to be scored on, and choose nothing",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if args.final:
        try:
            print("\n".join(final_checkpoints(args.configuration)))
        except RuntimeError as error:
            raise SystemExit(str(error)) from None
        raise SystemExit(0)
    decision, table = select(args.configuration, write=not args.report)
    print(report(read_grid(args.configuration), decision, table))

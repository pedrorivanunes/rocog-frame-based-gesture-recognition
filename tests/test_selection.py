import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from selection import (
    Choice,
    border,
    checkpoint_path,
    chosen_checkpoints,
    final_checkpoints,
    history_path,
    kfold_choice,
    next_rate,
    pooled_accuracy,
    rate_label,
    read_grid,
    real_accuracy,
    real_choice,
    report,
    run_name,
    saturation_epoch,
    schedule_choice,
    select,
    synthetic_choice,
    table_path,
)

NAME = "protocol/check"
GESTURES = [
    "Advance",
    "Attention",
    "Rally",
    "MoveForward",
    "Halt",
    "FollowMe",
    "MoveInReverse",
]
VIDEOS = ("S05_10m_ground_label1_start0", "S06_10m_ground_label2_start0")
FRAMES = 24


def test_a_rate_is_named_by_its_one_significant_digit():
    assert [rate_label(rate) for rate in (1e-4, 3e-5, 3e-6, 1e-3)] == [
        "1e-4",
        "3e-5",
        "3e-6",
        "1e-3",
    ]
    assert run_name("cosine", 3e-5) == "cosine_lr3e-5"
    assert checkpoint_path("cosine", 3e-5, 2, 7) == "cosine_lr3e-5_s2_e07.pt"


def test_a_rate_its_name_would_round_is_refused():
    with pytest.raises(ValueError, match="significant"):
        rate_label(1.5e-4)


def test_the_grid_goes_one_step_past_either_end():
    assert next_rate(1e-5, -1) == 3e-6
    assert next_rate(1e-3, 1) == 3e-3
    assert next_rate(3e-5, -1) == 1e-5
    assert next_rate(3e-4, 1) == 1e-3


def test_saturation_is_the_first_epoch_nothing_later_adds_enough_to():
    assert saturation_epoch([60, 65, 68, 68.3, 68.2]) == 3


def test_a_small_step_the_curve_climbs_on_from_is_not_saturation():
    assert saturation_epoch([60, 65, 65.2, 68, 68.1]) == 4


def test_a_dip_the_curve_climbs_out_of_is_not_saturation():
    assert saturation_epoch([60, 70, 69, 72, 72.2]) == 4


def test_small_steps_that_add_up_to_the_threshold_still_count_as_rising():
    assert saturation_epoch([60, 70, 70.3, 70.6, 70.4]) == 3


def test_a_curve_that_keeps_rising_saturates_only_at_its_last_epoch():
    assert saturation_epoch([60, 61, 62, 63]) == 4


def test_the_synthetic_rule_compares_rates_where_each_one_saturates():
    """A rate is judged where it saturated, not at the best epoch after that."""
    curves = {1e-4: [60, 70, 80, 80.1], 3e-4: [70, 75, 80.05, 80.08]}

    choice = synthetic_choice("constant", curves)

    assert (choice.rate, choice.epoch, choice.accuracy) == (3e-4, 3, 80.05)


def test_a_synthetic_tie_goes_to_the_rate_nearest_the_reference():
    curves = {1e-5: [70, 80, 80.1], 3e-4: [70, 80, 80.1], 1e-3: [70, 80, 80.1]}

    assert synthetic_choice("constant", curves).rate == 3e-4


def test_the_real_rule_takes_the_best_setting_and_the_earliest_epoch_of_a_tie():
    scores = {(1e-4, 1): 30.0, (1e-4, 2): 35.0, (3e-5, 3): 35.0, (3e-5, 1): 20.0}

    choice = real_choice("constant", scores)

    assert (choice.rate, choice.epoch, choice.accuracy) == (1e-4, 2, 35.0)


def test_a_real_tie_at_the_same_epoch_goes_to_the_rate_nearest_the_reference():
    scores = {(1e-5, 2): 35.0, (3e-5, 2): 35.0, (1e-3, 2): 35.0}

    assert real_choice("constant", scores).rate == 3e-5


def test_the_schedule_is_the_one_whose_synthetic_choice_reaches_higher():
    lower, higher = Choice("constant", 1e-4, 4, 74.0), Choice("cosine", 1e-4, 5, 75.0)

    assert schedule_choice({"constant": lower, "cosine": higher}) == "cosine"


def test_a_tie_between_schedules_keeps_the_rate_constant():
    same = 75.0
    choices = {
        "cosine": Choice("cosine", 1e-4, 5, same),
        "constant": Choice("constant", 3e-5, 4, same),
    }

    assert schedule_choice(choices) == "constant"


RATES = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
EPOCHS = dict.fromkeys(RATES, 20)


def test_a_choice_inside_the_grid_asks_for_nothing():
    assert border(Choice("constant", 1e-4, 5, 70.0), RATES, EPOCHS) is None


def test_a_rate_on_an_edge_asks_for_the_next_rate_past_it():
    lowest = border(Choice("constant", 1e-5, 5, 70.0), RATES, EPOCHS)
    highest = border(Choice("constant", 1e-3, 5, 70.0), RATES, EPOCHS)

    assert lowest.rates == (3e-6,) and lowest.longer is None
    assert highest.rates == (3e-3,)


def test_the_last_epoch_asks_for_that_rate_to_train_further():
    extension = border(Choice("cosine", 3e-4, 20, 70.0), RATES, EPOCHS)

    assert extension.rates == ()
    assert extension.longer == (3e-4, 30)


def correct_frames(count: int, label: int, wrong: int) -> np.ndarray:
    """Probabilities over the seven gestures with the first ``count`` frames right."""
    frames = np.full((FRAMES, len(GESTURES)), 0.01)
    frames[:count, label] = 0.94
    frames[count:, wrong] = 0.94
    return frames


def probability_table(correct: int) -> pd.DataFrame:
    """Two videos' scores with ``correct`` of their 48 frames right."""
    rows = []
    for index, video in enumerate(VIDEOS):
        label = index
        right = min(max(correct - index * FRAMES, 0), FRAMES)
        for frame, scores in enumerate(correct_frames(right, label, 6)):
            rows.append(
                {
                    "video_id": video,
                    "frame_number": frame,
                    "position": frame / FRAMES,
                    "label": label,
                    **{
                        f"p_{name}": score
                        for name, score in zip(GESTURES, scores, strict=True)
                    },
                }
            )
    return pd.DataFrame(rows)


def build(
    root: Path,
    synthetic: Callable[[str, float, int], list[float]],
    real: Callable[[str, float, int, int], int],
    schedules: tuple[str, ...] = ("constant",),
    rates: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
    epochs: int = 4,
) -> None:
    """A configuration's folder as the queue and scoring would leave it.

    ``synthetic`` gives a run's synthetic accuracy per epoch, as a fraction, and
    ``real`` how many of the 48 frames an epoch's checkpoint gets right.
    """
    folder = root / "checkpoints" / NAME
    folder.mkdir(parents=True)
    (folder / "configuration.json").write_text(
        json.dumps(
            {
                "schedules": list(schedules),
                "rates": [rate_label(rate) for rate in rates],
                "seeds": [0, 1, 2],
                "epochs": epochs,
                "clip": None,
            }
        )
    )
    grid = read_grid(NAME, root)
    for schedule in schedules:
        for rate in rates:
            for seed in grid.seeds:
                path = history_path(grid, schedule, rate, seed, root)
                path.parent.mkdir(parents=True, exist_ok=True)
                accuracy = synthetic(schedule, rate, seed)
                pd.DataFrame(
                    {
                        "epoch": range(1, epochs + 1),
                        "lr": rate,
                        "train_loss": 1.0,
                        "validation_loss": [1 - value for value in accuracy],
                        "validation_accuracy": accuracy,
                    }
                ).to_csv(path, index=False)
                for epoch in range(1, epochs + 1):
                    table = table_path(grid, schedule, rate, seed, epoch, root)
                    table.parent.mkdir(parents=True, exist_ok=True)
                    probability_table(real(schedule, rate, seed, epoch)).to_csv(
                        table, index=False
                    )


def rising(schedule: str, rate: float, seed: int) -> list[float]:
    """Saturates at epoch 2 everywhere; highest at 1e-4."""
    top = 0.80 if rate == 1e-4 else 0.70
    return [top - 0.10, top, top + 0.001, top + 0.002]


def best_at_1e4_epoch_2(schedule: str, rate: float, seed: int, epoch: int) -> int:
    return 30 if (rate, epoch) == (1e-4, 2) else 20


def test_a_folder_chosen_inside_the_grid_names_what_to_train_and_keep(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)

    decision, table = select(NAME, tmp_path)

    assert decision["state"] == "chosen"
    assert decision["rules"]["synthetic"] == {
        "schedule": "constant",
        "rate": "1e-4",
        "epoch": 2,
        "accuracy": 80.0,
    }
    assert decision["rules"]["real"]["rate"] == "1e-4"
    assert decision["rules"]["real"]["epoch"] == 2
    assert decision["train"] == [
        {
            "schedule": "constant",
            "rate": "1e-4",
            "seeds": [3, 4],
            "epochs": 2,
            "cosine_epochs": None,
        }
    ]
    assert decision["final"]["real"] == [
        f"{NAME}/constant_lr1e-4_s{seed}_e02.pt" for seed in range(5)
    ]
    assert len(table) == 3 * 4
    folder = tmp_path / "checkpoints" / NAME
    assert json.loads((folder / "decision.json").read_text())["state"] == "chosen"
    assert len(pd.read_csv(folder / "selection.csv")) == 3 * 4


def test_choosing_again_keeps_the_decision_as_it_was_written(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)
    select(NAME, tmp_path)
    written = (tmp_path / "checkpoints" / NAME / "decision.json").read_text()

    again, _ = select(NAME, tmp_path)

    assert (tmp_path / "checkpoints" / NAME / "decision.json").read_text() == written
    assert again["rules"] == json.loads(written)["rules"]


def test_a_decision_that_choosing_again_would_move_is_refused(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)
    select(NAME, tmp_path)
    grid = read_grid(NAME, tmp_path)
    for seed in grid.seeds:
        table = table_path(grid, "constant", 1e-4, seed, 3, tmp_path)
        probability_table(40).to_csv(table, index=False)

    with pytest.raises(RuntimeError, match="does not move"):
        select(NAME, tmp_path)


def test_a_test_table_no_decision_chose_stops_the_choice(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)
    stray = (
        tmp_path
        / "data/predictions"
        / NAME
        / "constant_lr1e-4_s0_e02__real_ground_test.csv"
    )
    probability_table(30).to_csv(stray, index=False)

    with pytest.raises(RuntimeError, match="test table"):
        select(NAME, tmp_path)


def test_the_chosen_checkpoints_may_be_scored_on_the_test_afterwards(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)
    decision, _ = select(NAME, tmp_path)
    for name in decision["final"]["real"]:
        stem = Path(name).stem
        tested = tmp_path / "data/predictions" / NAME / f"{stem}__real_ground_test.csv"
        probability_table(30).to_csv(tested, index=False)

    again, _ = select(NAME, tmp_path)

    assert again["rules"] == decision["rules"]


def test_a_choice_on_an_edge_says_what_to_train_first(tmp_path):
    def best_at_lowest_rate(schedule, rate, seed, epoch):
        return 35 if (rate, epoch) == (1e-5, 2) else 20

    build(tmp_path, rising, best_at_lowest_rate)

    decision, _ = select(NAME, tmp_path)

    assert decision["state"] == "extend"
    assert decision["extend"] == [
        {"asked_by": "real", "schedule": "constant", "rates": ["3e-6"], "longer": None}
    ]
    assert "final" not in decision


def test_a_missing_table_stops_the_choice(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)
    grid = read_grid(NAME, tmp_path)
    table_path(grid, "constant", 1e-3, 2, 4, tmp_path).unlink()

    with pytest.raises(FileNotFoundError):
        select(NAME, tmp_path)


def test_with_two_schedules_the_synthetic_rule_picks_the_schedule_first(tmp_path):
    """The real rule then reads only the winner's runs, whatever the other's say."""

    def cosine_higher(schedule, rate, seed):
        lift = 0.05 if schedule == "cosine" else 0.0
        return [value + lift for value in rising(schedule, rate, seed)]

    def constant_better_on_real(schedule, rate, seed, epoch):
        if schedule == "constant":
            return 45
        return 30 if (rate, epoch) == (1e-4, 3) else 20

    build(
        tmp_path,
        cosine_higher,
        constant_better_on_real,
        schedules=("constant", "cosine"),
    )

    decision, _ = select(NAME, tmp_path)

    assert decision["schedule"] == "cosine"
    assert decision["rules"]["real"]["schedule"] == "cosine"
    assert decision["rules"]["real"]["epoch"] == 3
    assert decision["train"][0]["cosine_epochs"] == 4


def test_a_network_deciding_per_clip_is_read_by_its_clips():
    """Clips that average sure and unsure frames can be right where frames are not."""
    scores = np.full((FRAMES, len(GESTURES)), 0.01)
    scores[0::2, 0] = 0.9
    scores[1::2, 1] = 0.4
    scores[1::2, 0] = 0.3
    table = pd.DataFrame(
        {
            "video_id": VIDEOS[0],
            "frame_number": range(FRAMES),
            "position": np.arange(FRAMES) / FRAMES,
            "label": 0,
            **{f"p_{name}": scores[:, column] for column, name in enumerate(GESTURES)},
        }
    )

    assert real_accuracy(table) == 50.0
    assert real_accuracy(table, clip=8) == 100.0


def test_a_folder_outside_the_protocol_is_refused(tmp_path):
    with pytest.raises(ValueError, match="protocol"):
        read_grid("elsewhere/check", tmp_path)


def test_the_report_says_what_each_rule_chose_and_whether_they_agree(tmp_path):
    build(tmp_path, rising, best_at_1e4_epoch_2)
    decision, table = select(NAME, tmp_path, write=False)

    text = report(read_grid(NAME, tmp_path), decision, table)

    assert "chosen by the synthetic rule: rate 1e-4, epoch 2" in text
    assert "chosen by the real rule: rate 1e-4, epoch 2" in text
    assert "the two rules chose the same rate: yes" in text
    assert not (tmp_path / "checkpoints" / NAME / "decision.json").exists()


def test_the_test_is_scored_on_each_chosen_checkpoint_once(tmp_path):
    """Both rules chose the same setting here, so its five runs are listed once."""
    build(tmp_path, rising, best_at_1e4_epoch_2)
    select(NAME, tmp_path)

    listed = final_checkpoints(NAME, tmp_path)

    assert listed == [
        f"checkpoints/{NAME}/constant_lr1e-4_s{seed}_e02.pt" for seed in range(5)
    ]
    assert chosen_checkpoints(NAME, tmp_path) == {
        name.removeprefix("checkpoints/") for name in listed
    }


def test_a_configuration_not_chosen_yet_has_nothing_to_score(tmp_path):
    def best_at_lowest_rate(schedule, rate, seed, epoch):
        return 35 if (rate, epoch) == (1e-5, 2) else 20

    build(tmp_path, rising, best_at_lowest_rate)
    assert chosen_checkpoints(NAME, tmp_path) == set()

    select(NAME, tmp_path)

    assert chosen_checkpoints(NAME, tmp_path) == set()
    with pytest.raises(RuntimeError, match="nothing to score"):
        final_checkpoints(NAME, tmp_path)


def test_the_folds_are_weighed_by_the_frames_each_one_judged():
    accuracies = np.array([[50.0, 60.0], [100.0, 100.0]])

    pooled = pooled_accuracy(accuracies, np.array([3, 1]))

    assert pooled.tolist() == [62.5, 70.0]


def test_a_fine_tuning_tie_goes_to_the_earliest_epoch_and_then_the_lowest_rate():
    scores = {(1e-5, 3): 50.0, (1e-6, 3): 50.0, (3e-6, 4): 50.0, (3e-6, 1): 10.0}

    choice = kfold_choice(scores)

    assert (choice.rate, choice.epoch) == (1e-6, 3)


ORIGIN = "protocol/origin"
TUNED = "protocol/origin_ft"
# Two subjects of very different size, so that weighing by frames matters.
FOLDS = {"S01": 600, "S05": 1488}


def write_origin(root: Path, state: str = "chosen") -> list[str]:
    """The decision of the configuration a fine-tuning starts from."""
    final = [f"{ORIGIN}/constant_lr1e-4_s{seed}_e05.pt" for seed in range(5)]
    path = root / "checkpoints" / ORIGIN / "decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"state": state, "final": {"synthetic": final, "real": final}})
    )
    return final


def build_folds(
    root: Path,
    accuracy: Callable[[str, float, int], float],
    rates: tuple[float, ...] = (1e-6, 3e-6, 1e-5),
    epochs: int = 5,
) -> None:
    """A fine-tuning's folder as its folds leave it: histories only.

    ``accuracy`` gives the share of a held-out subject's frames a run gets right
    at an epoch, the same for every seed.
    """
    folder = root / "checkpoints" / TUNED
    folder.mkdir(parents=True)
    (folder / "configuration.json").write_text(
        json.dumps(
            {
                "kind": "kfold",
                "origin": ORIGIN,
                "folds": list(FOLDS),
                "rates": [rate_label(rate) for rate in rates],
                "seeds": [0, 1, 2],
                "epochs": epochs,
            }
        )
    )
    for fold, frames in FOLDS.items():
        for rate in rates:
            for seed in (0, 1, 2):
                path = (
                    root
                    / "data/history"
                    / TUNED
                    / f"fold_{fold}_lr{rate_label(rate)}_s{seed}.csv"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                shares = [accuracy(fold, rate, epoch) for epoch in range(1, epochs + 1)]
                pd.DataFrame(
                    {
                        "epoch": range(1, epochs + 1),
                        "lr": rate,
                        "train_loss": 1.0,
                        "validation_loss": 1.0,
                        "validation_accuracy": shares,
                        "validation_gesture_accuracy": shares,
                        "validation_frames": frames,
                    }
                ).to_csv(path, index=False)


def large_fold_decides(fold: str, rate: float, epoch: int) -> float:
    """By frames, 3e-6 at epoch 2 wins; by a plain mean of folds, 1e-5 at 3."""
    if (rate, epoch) == (3e-6, 2):
        return {"S01": 0.40, "S05": 0.60}[fold]
    if (rate, epoch) == (1e-5, 3):
        return {"S01": 0.70, "S05": 0.45}[fold]
    return 0.30


def test_a_fine_tuning_is_chosen_over_every_held_out_frame(tmp_path):
    starts = write_origin(tmp_path)
    build_folds(tmp_path, large_fold_decides)

    decision, _ = select(TUNED, tmp_path)

    assert decision["state"] == "chosen"
    assert decision["rules"]["kfold"]["rate"] == "3e-6"
    assert decision["rules"]["kfold"]["epoch"] == 2
    assert decision["train"] == [
        {
            "schedule": "constant",
            "rate": "3e-6",
            "seeds": [0, 1, 2, 3, 4],
            "epochs": 2,
            "cosine_epochs": None,
            "from": starts,
        }
    ]
    kept = [f"{TUNED}/final_lr3e-6_s{seed}.pt" for seed in range(5)]
    assert decision["final"] == {"kfold": kept}
    assert chosen_checkpoints(TUNED, tmp_path) == set(kept)


def test_a_fine_tuning_best_at_its_last_epoch_trains_further(tmp_path):
    def still_rising_at_3e6(fold, rate, epoch):
        return 0.1 * epoch if rate == 3e-6 else 0.2

    write_origin(tmp_path)
    build_folds(tmp_path, still_rising_at_3e6)

    decision, _ = select(TUNED, tmp_path)

    assert decision["state"] == "extend"
    (asked,) = decision["extend"]
    assert (asked["asked_by"], asked["rates"], asked["longer"]) == (
        "kfold",
        [],
        ["3e-6", 15],
    )


def test_a_fine_tuning_waits_for_its_origin_to_choose(tmp_path):
    write_origin(tmp_path, state="extend")
    build_folds(tmp_path, large_fold_decides)

    with pytest.raises(RuntimeError, match="has not chosen"):
        select(TUNED, tmp_path)


def test_the_fine_tuning_report_says_what_the_folds_chose(tmp_path):
    write_origin(tmp_path)
    build_folds(tmp_path, large_fold_decides)
    decision, table = select(TUNED, tmp_path, write=False)

    text = report(read_grid(TUNED, tmp_path), decision, table)

    assert "chosen by the k-fold: rate 3e-6, epoch 2" in text

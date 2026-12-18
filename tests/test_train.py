import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn
from torchvision.models import resnet18

from dataset import ClipSampler, SegmentSampler
from manifest import IDLE_LABEL
from model import freeze
from train import (
    HISTORY_COLUMNS,
    EarlyStopping,
    build_criteria,
    build_loaders,
    checkpoint_name,
    epoch_learning_rate,
    gesture_accuracy,
    load_progress,
    parse_args,
    record_epoch,
    save_atomically,
    save_progress,
    train_one_epoch,
)

# The run without photometric jitter, whose curve is not monotonic.
BASELINE_CURVE = [0.7773, 0.6929, 0.6992, 0.6294, 0.7510]


def test_parse_args_with_no_arguments_is_the_standard_run():
    args = parse_args([])

    assert args.seed == 0
    assert args.photometric is True
    assert args.geometric is True
    assert args.max_epochs == 15
    assert args.patience == 3
    assert args.checkpoint_name == "syn_ground_train.pt"
    assert args.num_workers == 12
    assert args.save_every_epoch is False
    assert args.label_smoothing == 0.0
    assert args.freeze == "none"
    assert args.initial_weights is None
    assert args.exclude_groups is None
    assert args.fraction == 1.0
    assert args.texture == "none"
    assert args.texture_fill == "both"
    assert args.window == "full"
    assert args.lr == 1e-4


def test_parse_args_keeps_every_epoch_when_asked():
    assert parse_args(["--save-every-epoch"]).save_every_epoch is True


def test_parse_args_takes_a_repetition_seed():
    assert parse_args(["--seed", "2"]).seed == 2


def test_parse_args_takes_a_gamma_range():
    args = parse_args(["--gamma-shift", "1.0", "3.0"])

    assert args.gamma_shift == [1.0, 3.0]


def test_the_standard_run_shifts_no_gamma():
    """Every run before this option left tone to the jitter; the default keeps that."""
    assert parse_args([]).gamma_shift is None


def test_parse_args_takes_a_learning_rate():
    assert parse_args(["--lr", "1e-3"]).lr == 1e-3


def test_the_standard_run_freezes_nothing():
    """Every run before this option trained the whole net; the default keeps that."""
    assert parse_args([]).freeze == "none"


def test_parse_args_takes_a_freeze_depth():
    assert parse_args(["--freeze", "backbone"]).freeze == "backbone"


def test_parse_args_rejects_a_depth_that_is_not_defined():
    """A typo has to fail loudly.

    A run that silently trained everything would land in the sweep as if it had
    been frozen.
    """
    with pytest.raises(SystemExit):
        parse_args(["--freeze", "everything"])


def test_the_standard_run_meets_the_person_as_rendered():
    """Every run before this option trained on the rendered body."""
    assert parse_args([]).texture == "none"


def test_parse_args_takes_a_texture_mode():
    assert parse_args(["--texture", "everywhere"]).texture == "everywhere"


def test_parse_args_rejects_a_texture_mode_that_is_not_defined():
    """A typo would land in the sweep as a cell that trained on plain frames."""
    with pytest.raises(SystemExit):
        parse_args(["--texture", "stylise"])


def test_parse_args_takes_a_single_fill_kind():
    """Naming one is how the sweep asks which of the two carries the result."""
    assert parse_args(["--texture-fill", "noise"]).texture_fill == "noise"


def test_parse_args_rejects_a_fill_that_is_not_defined():
    with pytest.raises(SystemExit):
        parse_args(["--texture-fill", "stripes"])


def test_the_standard_run_trains_on_the_whole_window():
    """Every run before this option saw the annotated window entire."""
    assert parse_args([]).window == "full"


def test_parse_args_takes_a_window_extent():
    assert parse_args(["--window", "middle"]).window == "middle"


def test_parse_args_rejects_an_extent_that_is_not_defined():
    """A typo would land in the sweep as a narrowed run that trained on everything."""
    with pytest.raises(SystemExit):
        parse_args(["--window", "centre"])


def test_parse_args_takes_a_smoothing_fraction():
    assert parse_args(["--label-smoothing", "0.1"]).label_smoothing == 0.1


def test_the_validation_criterion_is_never_smoothed():
    """The treatment must not reach the number that measures it."""
    training, validation = build_criteria(0.1)

    assert training.label_smoothing == 0.1
    assert validation.label_smoothing == 0.0


def test_smoothing_lifts_the_loss_that_a_perfect_answer_still_carries():
    """Why the two criteria stay separate: the floor moves with the treatment."""
    certain = torch.tensor([[20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    truth = torch.tensor([0])
    training, validation = build_criteria(0.1)

    assert validation(certain, truth).item() == pytest.approx(0.0, abs=1e-6)
    assert training(certain, truth).item() > 1.0


def test_no_smoothing_leaves_the_two_criteria_agreeing():
    """The default has to reproduce every run recorded before the option."""
    certain = torch.tensor([[20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    truth = torch.tensor([0])
    training, validation = build_criteria(0.0)

    assert training(certain, truth).item() == pytest.approx(
        validation(certain, truth).item()
    )


def test_checkpoint_name_marks_the_seed():
    """A grid runs each configuration once per seed; unmarked they overwrite."""
    assert checkpoint_name("es_none.pt", 0) == "es_none_s0.pt"
    assert checkpoint_name("es_none.pt", 2) == "es_none_s2.pt"


def test_checkpoint_name_adds_a_padded_epoch_when_given_one():
    assert checkpoint_name("es_none.pt", 2, 3) == "es_none_s2_e03.pt"
    assert checkpoint_name("es_none.pt", 2, 12) == "es_none_s2_e12.pt"


def test_checkpoint_name_keeps_the_folder_it_was_given():
    """The runs of one configuration sit together, apart from everything else."""
    base = "protocol/frames/cosine_lr1e-4.pt"

    assert checkpoint_name(base, 0) == "protocol/frames/cosine_lr1e-4_s0.pt"
    assert checkpoint_name(base, 0, 5) == "protocol/frames/cosine_lr1e-4_s0_e05.pt"


def test_a_checkpoint_name_leading_out_of_the_checkpoints_is_refused():
    for outside in ("/tmp/run.pt", "../run.pt", "protocol/../../run.pt"):
        with pytest.raises(SystemExit):
            parse_args(["--checkpoint-name", outside])


def test_checkpoint_names_of_one_grid_are_all_distinct():
    names = {
        checkpoint_name(base, seed)
        for base in ("none.pt", "photometric.pt")
        for seed in range(3)
    }

    assert len(names) == 6


def test_parse_args_turns_each_augmentation_off_on_its_own():
    assert parse_args(["--no-photometric"]).photometric is False
    assert parse_args(["--no-photometric"]).geometric is True
    assert parse_args(["--no-geometric"]).geometric is False


def test_parse_args_overrides_the_epoch_budget_and_the_checkpoint():
    args = parse_args(["--max-epochs", "5", "--checkpoint-name", "es_none.pt"])

    assert args.max_epochs == 5
    assert args.checkpoint_name == "es_none.pt"


def test_the_standard_run_holds_the_rate_constant():
    args = parse_args([])

    assert args.lr_schedule == "constant"
    assert args.cosine_epochs is None


def test_a_cosine_is_drawn_over_the_epoch_budget_unless_told_otherwise():
    cosine = ["--lr-schedule", "cosine"]

    assert parse_args(cosine + ["--max-epochs", "20"]).cosine_epochs == 20
    longer = parse_args(cosine + ["--max-epochs", "5", "--cosine-epochs", "20"])
    assert longer.cosine_epochs == 20


def test_a_cosine_length_without_the_cosine_is_refused():
    with pytest.raises(SystemExit):
        parse_args(["--cosine-epochs", "20"])


def test_a_cosine_shorter_than_the_run_is_refused():
    """Past its end the cosine climbs back up, which no schedule here intends."""
    with pytest.raises(SystemExit):
        parse_args(
            ["--lr-schedule", "cosine", "--max-epochs", "20", "--cosine-epochs", "10"]
        )


def test_a_constant_schedule_trains_every_epoch_at_the_given_rate():
    assert {epoch_learning_rate(3e-4, epoch) for epoch in range(1, 21)} == {3e-4}


def test_the_cosine_starts_at_the_given_rate_and_halves_at_the_middle():
    rates = [epoch_learning_rate(1e-4, epoch, "cosine", 20) for epoch in range(1, 21)]

    assert rates[0] == 1e-4
    assert rates[10] == pytest.approx(0.5e-4)
    steps = zip(rates, rates[1:], strict=False)
    assert all(later < earlier for earlier, later in steps)
    assert 0 < rates[-1] < 0.01 * 1e-4


def test_a_run_cut_short_steps_as_the_start_of_the_full_schedule():
    """The final seeds train only to the chosen epoch, on the searched schedule."""
    full = [epoch_learning_rate(1e-4, epoch, "cosine", 20) for epoch in range(1, 21)]

    cut = parse_args(
        ["--lr-schedule", "cosine", "--max-epochs", "6", "--cosine-epochs", "20"]
    )
    steps = [
        epoch_learning_rate(cut.lr, epoch, cut.lr_schedule, cut.cosine_epochs)
        for epoch in range(1, cut.max_epochs + 1)
    ]

    assert steps == full[:6]


def test_a_schedule_that_is_not_defined_is_refused():
    with pytest.raises(ValueError, match="no schedule"):
        epoch_learning_rate(1e-4, 1, "step")


def test_the_cosine_without_its_length_is_refused():
    with pytest.raises(ValueError, match="epoch count"):
        epoch_learning_rate(1e-4, 1, "cosine")


def history_row(epoch: int, accuracy: float = 0.5) -> dict:
    """One epoch's entry, with the accuracy the only value a test varies."""
    return {
        "epoch": epoch,
        "lr": 1e-4,
        "train_loss": 0.9,
        "validation_loss": 1.1,
        "validation_accuracy": accuracy,
        "validation_gesture_accuracy": accuracy,
        "validation_frames": 480,
    }


def test_each_epoch_adds_one_row_to_the_history(tmp_path):
    path = tmp_path / "history" / "run_s0.csv"
    for epoch in (1, 2, 3):
        record_epoch(path, history_row(epoch))

    history = pd.read_csv(path)

    assert list(history.columns) == list(HISTORY_COLUMNS)
    assert history["epoch"].tolist() == [1, 2, 3]
    assert list(path.parent.iterdir()) == [path]


def test_the_history_keeps_every_digit_the_run_measured(tmp_path):
    """The rule that picks an epoch compares steps finer than the console shows."""
    path = tmp_path / "run_s0.csv"
    accuracy = 0.7345678901234567

    record_epoch(path, history_row(1, accuracy))

    assert pd.read_csv(path)["validation_accuracy"].iloc[0] == accuracy


def test_an_epoch_repeated_after_a_crash_replaces_its_row(tmp_path):
    path = tmp_path / "run_s0.csv"
    for epoch in (1, 2, 3):
        record_epoch(path, history_row(epoch))

    record_epoch(path, history_row(3, accuracy=0.8))

    history = pd.read_csv(path)
    assert history["epoch"].tolist() == [1, 2, 3]
    assert history["validation_accuracy"].iloc[-1] == 0.8


def test_a_run_starting_over_leaves_nothing_of_the_old_history(tmp_path):
    path = tmp_path / "run_s0.csv"
    for epoch in range(1, 21):
        record_epoch(path, history_row(epoch))

    record_epoch(path, history_row(1, accuracy=0.3))

    history = pd.read_csv(path)
    assert history["epoch"].tolist() == [1]
    assert history["validation_accuracy"].iloc[0] == 0.3


def test_progress_from_a_run_on_another_schedule_is_refused(tmp_path):
    """A cosine run resumed as a constant one would train two schedules as one."""
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    cosine = parse_args(["--lr-schedule", "cosine"])
    save_progress(path, 3, model, optimizer, stopper, sampler, cosine)

    with pytest.raises(RuntimeError, match="different .*lr_schedule"):
        load_progress(path, model, optimizer, stopper, sampler, parse_args([]))


def test_the_first_epoch_is_always_the_best_so_far():
    stopper = EarlyStopping(patience=3)

    assert stopper.improved(9.0)


def test_a_worse_epoch_is_not_a_best():
    stopper = EarlyStopping(patience=3)
    stopper.improved(1.0)

    assert not stopper.improved(2.0)


def test_patience_runs_out_after_enough_epochs_without_a_best():
    stopper = EarlyStopping(patience=3)
    stopper.improved(1.0)

    for _ in range(2):
        stopper.improved(2.0)
    assert not stopper.exhausted

    stopper.improved(2.0)
    assert stopper.exhausted


def test_a_new_best_restores_the_patience():
    """The curve dips and recovers, and stopping on the first dip loses the best."""
    stopper = EarlyStopping(patience=3)
    stopper.improved(1.0)
    stopper.improved(2.0)
    stopper.improved(2.0)

    assert stopper.improved(0.5)
    assert not stopper.exhausted


def test_the_measured_baseline_curve_would_not_stop_early():
    """Its best epoch is the fourth, after a worse third — patience must survive it."""
    stopper = EarlyStopping(patience=3)

    best = [stopper.improved(loss) for loss in BASELINE_CURVE]

    assert best == [True, True, False, True, False]
    assert not stopper.exhausted
    assert stopper.best_loss == 0.6294


def test_a_run_that_peaked_early_is_not_reported_as_still_improving():
    """The epoch budget running out is not evidence of anything.

    With patience as large as the budget, patience can never run out, so the
    loop finishing says nothing about whether the run was still gaining. The
    count of epochs since the best one is what does.
    """
    stopper = EarlyStopping(patience=15)
    stopper.improved(1.0)
    for _ in range(4):
        stopper.improved(2.0)

    assert not stopper.exhausted
    assert stopper.epochs_without_improvement == 4


def test_a_run_whose_last_epoch_was_its_best_was_still_improving():
    stopper = EarlyStopping(patience=15)
    stopper.improved(1.0)
    stopper.improved(2.0)
    stopper.improved(0.5)

    assert stopper.epochs_without_improvement == 0


def test_an_epoch_leaves_a_frozen_stage_exactly_as_it_found_it():
    """The integration the sweep depends on: freeze applied, epoch run, nothing moved.

    Both halves are checked, because they fail separately. Weights move when the
    optimizer is handed a parameter it should not have; statistics move when the
    epoch's ``model.train()`` is allowed to stand.
    """
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 7)
    frozen = freeze(model, "backbone")
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
    batches = [(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]), ["v"] * 4)]
    weights = model.layer4[0].conv1.weight.clone()
    statistics = model.bn1.running_mean.clone()
    head = model.fc.weight.clone()

    train_one_epoch(
        model, batches, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), frozen
    )

    assert torch.equal(model.layer4[0].conv1.weight, weights)
    assert torch.equal(model.bn1.running_mean, statistics)
    assert not torch.equal(model.fc.weight, head), "the head should still be learning"


def test_a_run_trains_on_the_gestures_alone_by_default():
    """Every run recorded so far was seven classes, and stays comparable to itself."""
    args = parse_args([])

    assert args.idle_manifest is None


def test_a_run_can_name_the_frames_that_carry_no_gesture():
    args = parse_args(["--idle-manifest", "syn_ground_train_idle.csv"])

    assert args.idle_manifest == "syn_ground_train_idle.csv"


def rows_for(video, label, count, first=0):
    """Manifest rows for one video, carrying the columns the loaders read.

    No image has to exist: building a loader reads the table and nothing else,
    and these tests never draw a batch from it.
    """
    return pd.DataFrame(
        {
            "video_id": [video] * count,
            "label": [label] * count,
            "path": [f"frames/{video}_f{first + i}.jpg" for i in range(count)],
        }
    )


def mixed_rows(videos=3, gesture_frames=16, idle_frames=4):
    """Training rows as a run with the idle class assembles them."""
    return pd.concat(
        [rows_for(f"v{v}", 0, gesture_frames) for v in range(videos)]
        + [
            rows_for(f"v{v}", IDLE_LABEL, idle_frames, first=gesture_frames)
            for v in range(videos)
        ],
        ignore_index=True,
    )


def test_the_loaders_draw_each_kind_of_row_at_its_own_rate(tmp_path):
    """Counted as one kind, twenty rows a video refuse to split into eight blocks."""
    train_rows = mixed_rows(videos=3)

    train_loader, _ = build_loaders(
        train_rows, rows_for("v0", 0, 16), tmp_path, num_workers=0
    )

    assert len(train_loader.sampler) == 3 * (8 + 1)


def test_rows_of_one_kind_are_drawn_by_one_sampler(tmp_path):
    """A run without the idle class has to stay the run it was."""
    train_rows = pd.concat(
        [rows_for(f"v{v}", 0, 16) for v in range(3)], ignore_index=True
    )

    train_loader, _ = build_loaders(
        train_rows, rows_for("v0", 0, 16), tmp_path, num_workers=0
    )

    assert len(train_loader.sampler) == 3 * 8


def resumable():
    """A network, an optimizer, a stopper and a sampler, as a run holds them."""
    model = nn.Linear(4, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    stopper = EarlyStopping(patience=3)
    rows = pd.concat([rows_for(f"v{v}", 0, 8) for v in range(4)], ignore_index=True)

    return model, optimizer, stopper, SegmentSampler(rows, 4, seed=5)


def test_a_saved_file_is_whole_or_absent(tmp_path):
    """A checkpoint written over hours of work must never come back truncated."""
    path = tmp_path / "run.pt"
    save_atomically({"a": 1}, path)
    save_atomically({"a": 2}, path)

    assert torch.load(path, weights_only=False) == {"a": 2}
    assert list(tmp_path.iterdir()) == [path]


def test_nothing_to_resume_starts_at_the_first_epoch(tmp_path):
    """The ordinary case: no progress on disk is not an error."""
    model, optimizer, stopper, sampler = resumable()

    done = load_progress(
        tmp_path / "absent.pt", model, optimizer, stopper, sampler, parse_args([])
    )

    assert done == 0


def test_a_resumed_run_carries_on_from_where_it_stopped(tmp_path):
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    stopper.improved(0.8)
    stopper.improved(0.9)

    save_progress(path, 7, model, optimizer, stopper, sampler, parse_args([]))

    later, later_optimizer, later_stopper, later_sampler = resumable()
    done = load_progress(
        path, later, later_optimizer, later_stopper, later_sampler, parse_args([])
    )

    assert done == 7
    assert later_stopper.best_loss == 0.8
    assert later_stopper.epochs_without_improvement == 1
    assert torch.equal(later.weight, model.weight)


def test_a_resumed_draw_continues_instead_of_replaying(tmp_path):
    """Replaying would narrow the frames a run meets, which no clean run does."""
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    for _ in range(2):
        list(sampler)
    save_progress(path, 2, model, optimizer, stopper, sampler, parse_args([]))
    uninterrupted = list(sampler)

    fresh = resumable()
    load_progress(path, *fresh, parse_args([]))

    assert list(fresh[3]) == uninterrupted


def test_progress_from_a_differently_configured_run_is_refused(tmp_path):
    """Same name, other flags: carrying on would train one cell inside another."""
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    save_progress(path, 3, model, optimizer, stopper, sampler, parse_args([]))

    with pytest.raises(RuntimeError, match="different .*seed"):
        load_progress(
            path, model, optimizer, stopper, sampler, parse_args(["--seed", "2"])
        )


def test_a_different_worker_count_is_not_a_different_run(tmp_path):
    """How many loader processes a machine spares says nothing about the run."""
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    save_progress(path, 3, model, optimizer, stopper, sampler, parse_args([]))

    done = load_progress(
        path,
        model,
        optimizer,
        stopper,
        sampler,
        parse_args(["--num-workers", "0"]),
    )

    assert done == 3


SEARCH_RUN = ["--patience", "1000", "--keep-progress", "--save-every-epoch"]


def test_a_run_lets_its_progress_go_unless_asked_to_keep_it():
    assert parse_args([]).keep_progress is False
    assert parse_args([*SEARCH_RUN, "--max-epochs", "20"]).keep_progress is True


def test_keeping_progress_with_a_patience_that_can_stop_the_run_is_refused():
    """Continuing a run stopped early would train past the stop as if by budget."""
    with pytest.raises(SystemExit):
        parse_args(["--keep-progress", "--max-epochs", "20", "--patience", "3"])


def test_a_kept_run_carries_on_to_more_epochs_than_it_first_asked_for(tmp_path):
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    first = parse_args([*SEARCH_RUN, "--max-epochs", "20"])
    save_progress(path, 20, model, optimizer, stopper, sampler, first)

    longer = parse_args([*SEARCH_RUN, "--max-epochs", "30"])
    done = load_progress(path, model, optimizer, stopper, sampler, longer)

    assert done == 20


def test_progress_past_the_epochs_now_asked_for_is_refused(tmp_path):
    """A run is carried further, never back: its later checkpoints would linger."""
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    first = parse_args([*SEARCH_RUN, "--max-epochs", "20"])
    save_progress(path, 20, model, optimizer, stopper, sampler, first)

    shorter = parse_args([*SEARCH_RUN, "--max-epochs", "10"])
    with pytest.raises(RuntimeError, match="past the 10"):
        load_progress(path, model, optimizer, stopper, sampler, shorter)


def test_a_cosine_drawn_over_more_epochs_is_another_run(tmp_path):
    """Its rate at every epoch differs, so it cannot carry on from the shorter one."""
    path = tmp_path / "run_progress.pt"
    model, optimizer, stopper, sampler = resumable()
    cosine = [*SEARCH_RUN, "--lr-schedule", "cosine"]
    save_progress(
        path,
        20,
        model,
        optimizer,
        stopper,
        sampler,
        parse_args([*cosine, "--max-epochs", "20"]),
    )

    with pytest.raises(RuntimeError, match="different .*cosine_epochs"):
        load_progress(
            path,
            model,
            optimizer,
            stopper,
            sampler,
            parse_args([*cosine, "--max-epochs", "30"]),
        )


def test_parse_args_takes_a_checkpoint_to_start_from():
    """Fine-tuning is the one regime that does not begin at ImageNet."""
    args = parse_args(["--initial-weights", "checkpoints/idle_s0.pt"])

    assert args.initial_weights == "checkpoints/idle_s0.pt"


def test_parse_args_takes_a_fraction_of_the_training_videos():
    args = parse_args(["--fraction", "0.05"])

    assert args.fraction == 0.05


def test_parse_args_takes_groups_to_exclude_entirely():
    """Distinct from --validation-groups: an excluded group shapes nothing."""
    args = parse_args(["--exclude-groups", "S05", "S07"])

    assert args.exclude_groups == ["S05", "S07"]


def test_the_standard_run_serves_frames_rather_than_clips():
    """Every result on record was drawn frame-wise, so that stays the default."""
    args = parse_args([])

    assert args.clips is None
    assert args.tsm is False
    assert args.tsm_shuffle is False


def test_parse_args_takes_a_clip_length_and_a_shift():
    args = parse_args(["--clips", "8", "--tsm"])

    assert args.clips == 8
    assert args.tsm is True
    assert args.tsm_fold_divisor == 8


def test_a_shift_without_clips_is_refused():
    """The frames of a clip have to arrive together for anything to shift along."""
    with pytest.raises(SystemExit):
        parse_args(["--tsm"])


def test_the_control_without_the_treatment_is_refused():
    with pytest.raises(SystemExit):
        parse_args(["--tsm-shuffle"])


def test_a_clip_of_no_frames_is_refused():
    with pytest.raises(SystemExit):
        parse_args(["--clips", "0"])


def test_clips_put_the_draw_under_the_batch_sampler(tmp_path):
    """A loader built with one keeps a stateless sampler under the usual name."""
    train_rows = pd.concat(
        [rows_for(f"v{v}", 0, 24) for v in range(16)], ignore_index=True
    )

    train_loader, _ = build_loaders(
        train_rows, rows_for("v0", 0, 24), tmp_path, num_workers=0, clips=8
    )

    assert isinstance(train_loader.batch_sampler, ClipSampler)
    assert len(train_loader.batch_sampler) == 2


def test_clips_keep_the_eighth_class_at_the_weight_the_frames_gave_it(tmp_path):
    """One idle frame a video became a clip of four from a quarter of them."""
    train_rows = mixed_rows(videos=64, gesture_frames=24, idle_frames=4)

    train_loader, _ = build_loaders(
        train_rows, rows_for("v0", 0, 24), tmp_path, num_workers=0, clips=8
    )

    served = [position for batch in train_loader.batch_sampler for position in batch]
    idle = sum(train_rows.iloc[served]["label"] == IDLE_LABEL)

    assert idle == 64
    assert idle / len(served) == pytest.approx(1 / 9, abs=0.001)


def test_the_clipped_evaluation_loader_serves_every_row_exactly_once(tmp_path):
    """Window-spanning clips permute the rows; they must not lose any."""
    eval_rows = pd.concat(
        [rows_for(f"v{v}", 0, 24) for v in range(4)], ignore_index=True
    )
    train_rows = pd.concat(
        [rows_for(f"t{v}", 0, 24) for v in range(16)], ignore_index=True
    )

    _, eval_loader = build_loaders(
        train_rows, eval_rows, tmp_path, num_workers=0, clips=8
    )

    served = [position for batch in eval_loader.batch_sampler for position in batch]
    assert sorted(served) == list(range(len(eval_rows)))


def test_the_standard_run_validates_on_what_it_holds_out():
    assert parse_args([]).no_validation is False


def test_holding_nothing_out_and_naming_what_to_hold_out_is_refused():
    with pytest.raises(SystemExit):
        parse_args(["--no-validation", "--validation-groups", "S03"])


def test_a_frame_given_to_idle_is_read_by_its_best_gesture():
    """The eighth output is dropped, as the thesis reads every frame."""
    logits = torch.tensor(
        [
            [0.1, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 4.0],
        ]
    )
    labels = torch.tensor([1, 1, 2])

    assert gesture_accuracy(logits, labels) == pytest.approx(2 / 3)
    assert (logits.argmax(dim=1) == labels).float().mean().item() == 0.0


def test_leaving_at_once_keeps_what_was_printed_and_reports_success():
    """Leaving skips the shutdown that empties the console, so it empties it first.

    The output goes to a pipe, as it does to a queue's log, where it waits in a
    buffer instead of being written line by line.
    """
    source = Path(__file__).resolve().parents[1] / "src"
    script = (
        f"import sys; sys.path.insert(0, {str(source)!r}); import train; "
        "print('last line', end=''); train.exit_without_waiting(); "
        "print('never reached')"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0
    assert result.stdout == "last line"

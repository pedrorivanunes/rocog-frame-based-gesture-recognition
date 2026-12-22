import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import catalog
import evaluation
import protocol
import selection
import train
from protocol import (
    DONE,
    ENTRIES,
    FRESH,
    MAX_ADDED_RATES,
    ORDER,
    RESUME,
    STAGE_A,
    Blocked,
    Done,
    Run,
    Search,
    Stopped,
    Train,
    aside,
    check_record,
    configuration_record,
    drive,
    extended,
    find,
    next_action,
    parse_args,
    pilot,
    pilot_timing,
    run_state,
    set_aside,
    stale_files,
    status,
    superseded,
    write_record,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
FOLD_FRAMES = {"S01": 600, "S02": 504}

SMALL = Search((1e-5, 1e-4, 1e-3), (0, 1, 2), 4)
FOLDS = Search((1e-6, 1e-5, 1e-4), (0, 1, 2), 4, ("S01", "S02"))
STAGE = replace(find(STAGE_A), search=SMALL)
SPACINGS = replace(find("resnet18-spacings"), search=SMALL)
TUNING = replace(find("resnet18-fine-tuned"), search=FOLDS)


# --- The entries --------------------------------------------------------------


def test_every_configuration_of_the_catalog_trained_on_its_own_is_an_entry():
    """The prior correction reuses the three spacings' runs, so it trains none."""
    expected = {
        configuration.key
        for configuration in catalog.CATALOG
        if configuration.method not in ("pose", "prior")
    }

    assert {entry.key for entry in ENTRIES} == expected
    assert len(ENTRIES) == 15


def test_the_resnet18_runs_first_and_the_efficientnet_last():
    networks = [entry.network for entry in ENTRIES]

    assert networks == [network for network in ORDER for _ in range(5)]
    assert ENTRIES[0].key == STAGE_A


def test_only_the_first_configuration_compares_the_schedules():
    assert find(STAGE_A).schedules == ("constant", "cosine")
    assert all(entry.schedules is None for entry in ENTRIES[1:])


def test_each_fine_tuning_starts_from_its_own_networks_three_spacings():
    for network in ORDER:
        tuning = find(f"{network}-fine-tuned".replace("_", "-"))
        origin = find(tuning.origin)

        assert (origin.network, origin.method) == (network, "spacings")
        assert tuning.spacings == origin.spacings == (2, 5, 10)
        assert tuning.clip is None


def test_each_method_reads_what_the_catalog_says_it_reads():
    options = {
        entry.method: train.parse_args(entry.training_options())
        for entry in ENTRIES
        if entry.network == "resnet18"
    }

    assert options["frames"].neighbour_stride is None
    assert options["difference"].neighbour_stride == [5]
    assert options["spacings"].neighbour_stride == [2, 5, 10]
    assert (options["shift"].clips, options["shift"].tsm) == (8, True)
    assert options["fine_tuned"].manifest == "real_ground_train.csv"


def test_a_fine_tuning_takes_its_network_from_the_weights_it_starts_from():
    assert "--backbone" not in find("efficientnet-b0-fine-tuned").training_options()
    assert "--backbone" in find("efficientnet-b0-spacings").training_options()


SEED_LINE = re.compile(
    r"photometric (?P<photometric>\w+)\s+geometric (?P<geometric>\w+)\s+"
    r"background (?P<background>[\d.]+)\s+label smoothing (?P<smoothing>[\d.]+)"
    r".*texture (?P<texture>\w+)/(?P<fill>\w+)\s+window (?P<window>\w+)"
    r".*idle (?P<idle>\S+)"
)


def logged_options(stem: str) -> dict | None:
    """What a catalog checkpoint's log says its first seed trained with."""
    log = PROJECT_ROOT / "logs" / "runs" / f"{stem}_s0.log"
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        if line.startswith("seed 0 ") and (found := SEED_LINE.search(line)):
            return found.groupdict()
    return None


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry.key)
def test_every_entry_trains_with_what_its_catalog_checkpoints_trained_with(entry):
    """Everything but what the protocol changes stays as the catalog had it.

    The difference spacings and the clip are checked against the logs by the
    catalog's own tests; this checks the rest of the options. A fine-tuning is
    compared with the catalog's fine-tuning of the same network.
    """
    stem = catalog.STEMS[(entry.network, entry.method)]
    logged = logged_options(stem)
    if logged is None:
        pytest.skip(f"no training log for {stem} on this machine")
    arguments = train.parse_args(entry.training_options())

    assert str(arguments.photometric) == logged["photometric"]
    assert str(arguments.geometric) == logged["geometric"]
    assert arguments.background == float(logged["background"])
    assert arguments.label_smoothing == float(logged["smoothing"])
    assert (arguments.texture, arguments.texture_fill) == (
        logged["texture"],
        logged["fill"],
    )
    assert arguments.window == logged["window"]
    assert (arguments.idle_manifest or "off") == logged["idle"]


# --- The configuration file ---------------------------------------------------


def test_a_decision_on_an_edge_grows_the_grid(tmp_path):
    record = configuration_record(STAGE, tmp_path)
    extensions = [
        {"asked_by": "real", "schedule": "constant", "rates": ["3e-6"], "longer": None},
        {
            "asked_by": "synthetic",
            "schedule": "cosine",
            "rates": [],
            "longer": ["1e-4", 14],
        },
    ]

    grown = extended(record, extensions, STAGE)

    assert grown["rates"] == ["3e-6", "1e-5", "1e-4", "1e-3"]
    assert grown["longer"] == {"1e-4": 14}
    assert grown["training"] == record["training"]


def test_a_grid_that_keeps_running_off_its_edge_stops_for_a_person(tmp_path):
    record = configuration_record(STAGE, tmp_path)
    many = [f"1e-{power}" for power in range(6, 6 + MAX_ADDED_RATES + 1)]

    with pytest.raises(Stopped, match="person"):
        extended(
            record,
            [
                {
                    "asked_by": "real",
                    "schedule": "constant",
                    "rates": many,
                    "longer": None,
                }
            ],
            STAGE,
        )


def test_a_file_that_disagrees_with_the_code_is_refused(tmp_path):
    record = configuration_record(STAGE, tmp_path)
    write_record(STAGE, {**record, "training": ["--background", "0.9"]}, tmp_path)

    with pytest.raises(RuntimeError, match="training"):
        next_action(STAGE, tmp_path)


def test_a_configuration_waits_for_the_schedule_the_first_one_chooses(tmp_path):
    with pytest.raises(Blocked, match=STAGE_A):
        next_action(SPACINGS, tmp_path)
    assert "waiting" in status(SPACINGS, tmp_path)
    assert status(STAGE, tmp_path).endswith("not started")


# --- Runs ---------------------------------------------------------------------


def a_run(schedule="constant", epochs=4, cosine_epochs=None, output=None) -> Run:
    return Run(
        name="protocol/check/run.pt",
        seed=0,
        schedule=schedule,
        rate=1e-4,
        epochs=epochs,
        cosine_epochs=cosine_epochs,
        options=(),
        output=output,
    )


def write_history(root: Path, run: Run, epochs: int, cosine_epochs=None) -> None:
    rates = [
        train.epoch_learning_rate(run.rate, epoch, run.schedule, cosine_epochs)
        for epoch in range(1, epochs + 1)
    ]
    path = root / run.history
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"epoch": range(1, epochs + 1), "lr": rates}).to_csv(path, index=False)


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


def test_a_run_never_started_starts_from_nothing(tmp_path):
    assert run_state(a_run(), tmp_path) == FRESH


def test_a_run_cut_short_with_its_progress_kept_carries_on(tmp_path):
    run = a_run(epochs=14)
    write_history(tmp_path, run, 4)
    touch(tmp_path / run.progress)

    assert run_state(run, tmp_path) == RESUME


def test_a_run_cut_short_without_its_progress_starts_over(tmp_path):
    run = a_run(epochs=14)
    write_history(tmp_path, run, 4)

    assert run_state(run, tmp_path) == FRESH


def test_a_run_whose_history_reaches_its_last_epoch_is_done(tmp_path):
    run = a_run()
    write_history(tmp_path, run, 4)

    assert run_state(run, tmp_path) == DONE


def test_a_cosine_drawn_over_fewer_epochs_is_not_carried_on(tmp_path):
    """Its rates differ from the longer cosine's at every epoch after the first."""
    run = a_run(schedule="cosine", epochs=14, cosine_epochs=14)
    write_history(tmp_path, run, 4, cosine_epochs=4)
    touch(tmp_path / run.progress)

    assert run_state(run, tmp_path) == FRESH


def test_a_run_that_writes_its_weights_at_the_end_is_done_only_once_they_exist(
    tmp_path,
):
    run = a_run(output="checkpoints/protocol/check/run_s0.pt")
    write_history(tmp_path, run, 4)
    touch(tmp_path / run.progress)

    assert run_state(run, tmp_path) == RESUME
    touch(tmp_path / run.output)
    assert run_state(run, tmp_path) == DONE


def test_a_run_starting_over_clears_its_progress_and_its_own_tables_only(tmp_path):
    run = a_run()
    tables = tmp_path / "data/predictions/protocol/check"
    touch(tmp_path / run.progress)
    touch(tables / "run_s0_e01__real_ground_train.csv")
    touch(tables / "run_s1_e01__real_ground_train.csv")

    assert [path.name for path in stale_files(run, tmp_path)] == [
        "run_s0_progress.pt",
        "run_s0_e01__real_ground_train.csv",
    ]


# --- The loop, with a laboratory that answers instantly -------------------------


def probability_table(correct: int) -> pd.DataFrame:
    """Two videos' scores with ``correct`` of their 48 frames right."""
    rows = []
    for index, video in enumerate(VIDEOS):
        right = min(max(correct - index * FRAMES, 0), FRAMES)
        for frame in range(FRAMES):
            scores = np.full(len(GESTURES), 0.01)
            scores[index if frame < right else 6] = 0.94
            rows.append(
                {
                    "video_id": video,
                    "frame_number": frame,
                    "position": frame / FRAMES,
                    "label": index,
                    **{
                        f"p_{name}": s for name, s in zip(GESTURES, scores, strict=True)
                    },
                }
            )
    return pd.DataFrame(rows)


def saturating(schedule: str, rate: float, epoch: int) -> float:
    """Saturates at epoch 2 everywhere; highest at 1e-4 and at a constant rate."""
    top = (0.80 if rate == 1e-4 else 0.70) - (0.05 if schedule == "cosine" else 0)
    return top - 0.10 if epoch == 1 else top + 0.001 * (epoch - 2)


def best_at_1e4_epoch_2(schedule: str, rate: float, epoch: int) -> int:
    return 30 if (rate, epoch) == (1e-4, 2) else 20


def folds_best_at_1e5_epoch_2(fold: str, rate: float, epoch: int) -> float:
    return 0.60 if (rate, epoch) == (1e-5, 2) else 0.50


RUN = re.compile(
    r"(?P<schedule>constant|cosine)_lr(?P<rate>[\de.-]+)_s\d+_e(?P<epoch>\d+)"
)
INCIDENTAL = sorted(train.INCIDENTAL_OPTIONS)


class Laboratory:
    """Stands in for the training and scoring processes, writing what they write.

    Each command is read by the real scripts' own parsers, so every command the
    queue builds is one they accept.
    """

    def __init__(
        self,
        root: Path,
        synthetic=saturating,
        real=best_at_1e4_epoch_2,
        folds=folds_best_at_1e5_epoch_2,
    ):
        self.root, self.synthetic, self.real, self.folds = root, synthetic, real, folds
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], log: Path) -> None:
        self.commands.append(command)
        if command[2] == "src/train.py":
            self.train(train.parse_args(command[3:]))
        else:
            self.score(evaluation.parse_args(command[3:]))

    def train(self, arguments) -> None:
        best = Path(train.checkpoint_name(arguments.checkpoint_name, arguments.seed))
        history = self.root / "data/history" / best.with_suffix(".csv")
        progress = (
            self.root / "checkpoints" / best.with_name(f"{best.stem}_progress.pt")
        )
        identity = {
            key: value
            for key, value in json.loads(json.dumps(vars(arguments))).items()
            if key not in INCIDENTAL
        }
        rows = []
        if progress.exists():
            saved = json.loads(progress.read_text())
            if saved["identity"] != identity:
                raise RuntimeError("progress written by a different run")
            rows = pd.read_csv(history).to_dict("records")[: saved["epochs_done"]]
        for epoch in range(len(rows) + 1, arguments.max_epochs + 1):
            rate = train.epoch_learning_rate(
                arguments.lr, epoch, arguments.lr_schedule, arguments.cosine_epochs
            )
            if arguments.no_validation:
                accuracy, frames = float("nan"), 0
            elif arguments.validation_groups:
                fold = arguments.validation_groups[0]
                accuracy = self.folds(fold, arguments.lr, epoch)
                frames = FOLD_FRAMES[fold]
            else:
                accuracy = self.synthetic(arguments.lr_schedule, arguments.lr, epoch)
                frames = 1000
            rows.append(
                {
                    "epoch": epoch,
                    "lr": rate,
                    "train_loss": 1.0,
                    "validation_loss": 1 - accuracy,
                    "validation_accuracy": accuracy,
                    "validation_gesture_accuracy": accuracy,
                    "validation_frames": frames,
                }
            )
            if arguments.save_every_epoch:
                touch(
                    self.root
                    / "checkpoints"
                    / train.checkpoint_name(
                        arguments.checkpoint_name, arguments.seed, epoch
                    )
                )
            history.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(history, index=False)
            touch(progress)
            progress.write_text(
                json.dumps({"identity": identity, "epochs_done": epoch})
            )
        if arguments.no_validation:
            touch(self.root / "checkpoints" / best)
        if not arguments.keep_progress:
            progress.unlink(missing_ok=True)

    def score(self, arguments) -> None:
        split = Path(arguments.manifest).stem
        if arguments.validation_split:
            split += "_validation"
        for checkpoint in arguments.checkpoints:
            folder = evaluation.results_folder(self.root / checkpoint, self.root)
            table = (
                self.root
                / "data/predictions"
                / folder
                / f"{checkpoint.stem}__{split}.csv"
            )
            if arguments.skip_existing and table.exists():
                continue
            if split == selection.TEST_SPLIT:
                chosen = selection.chosen_checkpoints(folder, self.root)
                assert str(checkpoint.relative_to("checkpoints")) in chosen
            found = RUN.search(checkpoint.stem)
            correct = (
                self.real(found["schedule"], float(found["rate"]), int(found["epoch"]))
                if found
                else 30
            )
            table.parent.mkdir(parents=True, exist_ok=True)
            probability_table(correct).to_csv(table, index=False)


def decision_of(entry, root: Path) -> dict:
    return json.loads(
        (root / "checkpoints" / entry.folder / "decision.json").read_text()
    )


def test_a_search_goes_from_an_empty_folder_to_scored_choices(tmp_path):
    lab = Laboratory(tmp_path)

    drive(STAGE, tmp_path, lab, say=lambda _: None)

    decision = decision_of(STAGE, tmp_path)
    assert decision["schedule"] == "constant"
    assert decision["rules"]["synthetic"]["rate"] == "1e-4"
    assert decision["rules"]["real"]["epoch"] == 2
    folder = tmp_path / "data/predictions" / STAGE.folder
    for name in selection.final_checkpoints(STAGE.folder, tmp_path):
        stem = Path(name).stem
        for split in (
            "syn_ground_train_validation",
            "real_ground_train",
            "real_ground_test",
        ):
            assert (folder / f"{stem}__{split}.csv").exists()
    assert next_action(STAGE, tmp_path) == Done()
    assert status(STAGE, tmp_path).startswith(
        f"{STAGE_A}: done (constant; synthetic 1e-4"
    )


def test_the_two_extra_seeds_go_only_as_far_as_the_chosen_epoch(tmp_path):
    drive(STAGE, tmp_path, Laboratory(tmp_path), say=lambda _: None)

    extra = pd.read_csv(
        tmp_path / "data/history" / STAGE.folder / "constant_lr1e-4_s3.csv"
    )
    assert extra["epoch"].tolist() == [1, 2]


def test_the_test_is_scored_last_and_only_on_what_was_chosen(tmp_path):
    lab = Laboratory(tmp_path)

    drive(STAGE, tmp_path, lab, say=lambda _: None)

    scored = [command for command in lab.commands if command[2] == "src/evaluation.py"]
    manifests = [command[command.index("--manifest") + 1] for command in scored]
    assert manifests[-1] == "real_ground_test.csv"
    assert manifests.count("real_ground_test.csv") == 1


def test_a_choice_on_the_lowest_rate_adds_the_next_one_down_and_chooses_again(
    tmp_path,
):
    def best_at_1e5(schedule, rate, epoch):
        top = {1e-5: 0.80, 3e-6: 0.75}.get(rate, 0.70)
        return top - 0.10 if epoch == 1 else top + 0.001 * (epoch - 2)

    def real_best_at_1e5(schedule, rate, epoch):
        return 30 if (rate, epoch) == (1e-5, 2) else 20

    entry = replace(STAGE, schedules=("constant",))
    lines = []

    drive(
        entry,
        tmp_path,
        Laboratory(tmp_path, best_at_1e5, real_best_at_1e5),
        lines.append,
    )

    record = json.loads(
        (tmp_path / "checkpoints" / entry.folder / "configuration.json").read_text()
    )
    assert record["rates"] == ["3e-6", "1e-5", "1e-4", "1e-3"]
    assert decision_of(entry, tmp_path)["rules"]["synthetic"]["rate"] == "1e-5"
    assert sum("choose" in line for line in lines) == 2


def test_more_epochs_carry_a_constant_run_on_and_draw_a_cosine_again(tmp_path):
    """The constant runs keep their epochs; the cosine ones start over, tables too."""

    def cosine_climbs_at_1e4(schedule, rate, epoch):
        if schedule == "cosine" and rate == 1e-4:
            return 0.70 + 0.01 * min(epoch, 6)
        return saturating(schedule, rate, epoch)

    lines = []

    drive(STAGE, tmp_path, Laboratory(tmp_path, cosine_climbs_at_1e4), lines.append)

    assert any("cosine_lr1e-4_s0 to epoch 14, from the start" in line for line in lines)
    assert any("constant_lr1e-4_s0 to epoch 14, carrying on" in line for line in lines)
    assert any(
        "removing" in line and "cosine_lr1e-4_s0_e01__real_ground_train" in line
        for line in lines
    )
    cosine = pd.read_csv(
        tmp_path / "data/history" / STAGE.folder / "cosine_lr1e-4_s0.csv"
    )
    assert np.isclose(
        cosine["lr"].iloc[6], train.epoch_learning_rate(1e-4, 7, "cosine", 14)
    )
    assert decision_of(STAGE, tmp_path)["state"] == "chosen"


def test_the_next_configurations_follow_the_schedule_the_first_chose(tmp_path):
    drive(STAGE, tmp_path, Laboratory(tmp_path), say=lambda _: None)

    drive(SPACINGS, tmp_path, Laboratory(tmp_path), say=lambda _: None)

    record = json.loads(
        (tmp_path / "checkpoints" / SPACINGS.folder / "configuration.json").read_text()
    )
    assert record["schedules"] == ["constant"]
    assert decision_of(SPACINGS, tmp_path)["state"] == "chosen"


def test_a_fine_tuning_waits_for_its_origin_then_chooses_by_its_folds(tmp_path):
    with pytest.raises(Blocked, match="resnet18-spacings"):
        next_action(TUNING, tmp_path)
    drive(STAGE, tmp_path, Laboratory(tmp_path), say=lambda _: None)
    drive(SPACINGS, tmp_path, Laboratory(tmp_path), say=lambda _: None)
    lab = Laboratory(tmp_path)

    drive(TUNING, tmp_path, lab, say=lambda _: None)

    decision = decision_of(TUNING, tmp_path)
    assert decision["rules"]["kfold"]["rate"] == "1e-5"
    assert decision["rules"]["kfold"]["epoch"] == 2
    origin = decision_of(SPACINGS, tmp_path)["final"]["synthetic"]
    finals = [command for command in lab.commands if "--no-validation" in command]
    assert len(finals) == 5
    for command in finals:
        seed = command[command.index("--seed") + 1]
        start = command[command.index("--initial-weights") + 1]
        assert start in {f"checkpoints/{name}" for name in origin}
        assert f"_s{seed}_e" in start
    folds = [command for command in lab.commands if "--validation-groups" in command]
    assert all("--save-every-epoch" not in command for command in folds)
    tables = tmp_path / "data/predictions" / TUNING.folder
    assert sorted(path.name for path in tables.glob("*.csv")) == sorted(
        f"final_lr1e-5_s{seed}__{split}.csv"
        for seed in range(5)
        for split in ("syn_ground_train_validation", "real_ground_test")
    )


def first_small_step(curve, threshold=selection.SATURATION):
    """Saturation read from the next step alone, as an earlier rule read it."""
    for epoch in range(1, len(curve)):
        if curve[epoch] - curve[epoch - 1] < threshold:
            return epoch
    return len(curve)


def pausing(schedule: str, rate: float, epoch: int) -> float:
    """Pauses after epoch 1 and climbs again at 3; highest at 1e-4 and constant."""
    top = (0.80 if rate == 1e-4 else 0.70) - (0.05 if schedule == "cosine" else 0)
    return top + {1: -0.100, 2: -0.098, 3: 0.0, 4: 0.001}[epoch]


def test_a_decision_the_rules_no_longer_make_is_set_aside_and_made_again(
    tmp_path, monkeypatch
):
    entries = (STAGE, SPACINGS, TUNING)
    with monkeypatch.context() as earlier:
        earlier.setattr(selection, "saturation_epoch", first_small_step)
        for entry in entries:
            drive(entry, tmp_path, Laboratory(tmp_path, pausing), say=lambda _: None)
    assert decision_of(SPACINGS, tmp_path)["rules"]["synthetic"]["epoch"] == 1

    set_aside(aside(superseded(entries, tmp_path), "earlier"), tmp_path)
    for entry in entries:
        drive(entry, tmp_path, Laboratory(tmp_path, pausing), say=lambda _: None)

    assert decision_of(SPACINGS, tmp_path)["rules"]["synthetic"]["epoch"] == 3
    kept = tmp_path / "checkpoints" / "_superseded" / "earlier"
    before = json.loads((kept / SPACINGS.folder / "decision.json").read_text())
    assert before["rules"]["synthetic"]["epoch"] == 1
    assert (kept / TUNING.folder / "decision.json").exists()
    origin = decision_of(SPACINGS, tmp_path)["final"]["synthetic"]
    assert decision_of(TUNING, tmp_path)["train"][0]["from"] == origin
    tables = tmp_path / "data/predictions" / SPACINGS.folder
    chosen = selection.final_checkpoints(SPACINGS.folder, tmp_path)
    assert sorted(
        table.name.split("__")[0] for table in tables.glob("*__real_ground_test.csv")
    ) == sorted(Path(name).stem for name in chosen)
    earlier_tables = tmp_path / "data/predictions/_superseded/earlier" / SPACINGS.folder
    assert len(list(earlier_tables.glob("*__real_ground_test.csv"))) == 10
    assert superseded(entries, tmp_path) == []


def test_a_decision_the_rules_still_make_stays_where_it_is(tmp_path):
    drive(STAGE, tmp_path, Laboratory(tmp_path), say=lambda _: None)

    assert superseded((STAGE,), tmp_path) == []


def test_setting_aside_moves_nothing_if_anything_is_in_the_way(tmp_path):
    paths = [
        Path("checkpoints/protocol/a/decision.json"),
        Path("data/predictions/protocol/a/x__real_ground_test.csv"),
    ]
    for path in paths:
        touch(tmp_path / path)
    moves = aside(paths, "earlier")
    assert moves[1][1] == Path(
        "data/predictions/_superseded/earlier/protocol/a/x__real_ground_test.csv"
    )
    touch(tmp_path / moves[1][1])

    with pytest.raises(FileExistsError, match="nothing was moved"):
        set_aside(moves, tmp_path)
    assert all((tmp_path / path).exists() for path in paths)


def test_setting_aside_looks_at_every_configuration_under_a_plain_name():
    with pytest.raises(SystemExit):
        parse_args(["--set-aside", "earlier", "--only", "resnet18-frames"])
    with pytest.raises(SystemExit):
        parse_args(["--set-aside", "../elsewhere"])
    assert parse_args(["--set-aside", "earlier", "--dry-run"]).dry_run


def test_a_step_that_changes_nothing_stops_the_queue(tmp_path):
    with pytest.raises(RuntimeError, match="left everything as it was"):
        drive(STAGE, tmp_path, lambda command, log: None, say=lambda _: None)


def test_a_queue_stopped_anywhere_carries_on_from_what_is_on_disk(tmp_path):
    """Two queues, the second started after the first broke off, end as one would."""
    lab = Laboratory(tmp_path)
    calls = []

    def breaks_off(command, log):
        calls.append(command)
        if len(calls) > 20:
            raise RuntimeError("the machine went down")
        lab(command, log)

    with pytest.raises(RuntimeError, match="went down"):
        drive(STAGE, tmp_path, breaks_off, say=lambda _: None)
    drive(STAGE, tmp_path, lab, say=lambda _: None)

    uninterrupted = tmp_path / "again"
    drive(STAGE, uninterrupted, Laboratory(uninterrupted), say=lambda _: None)
    assert (
        decision_of(STAGE, tmp_path)["rules"]
        == decision_of(STAGE, uninterrupted)["rules"]
    )


def test_the_pilot_times_each_network_and_walks_the_whole_loop(tmp_path):
    lab = Laboratory(tmp_path)
    lines = []

    timings = pilot(tmp_path, lab, lines.append)

    assert len(timings) == 3
    assert set(timings["selection read"]) == {"extend"}
    assert any("pilot-loop: done" in line for line in lines)
    assert any("pilot-loop-fine-tuned: done" in line for line in lines)
    resumed = [
        command
        for command in lab.commands
        if command[2] == "src/train.py"
        and command[command.index("--max-epochs") + 1] == "3"
        and "protocol/pilot-resnet18-spacings/constant_lr1e-4.pt" in command
    ]
    assert len(resumed) == 1


class TimedLaboratory(Laboratory):
    """A laboratory with a clock: a run costs its start and every epoch it trains."""

    START, EPOCH, FOLD_EPOCH, SCORE = 150.0, 200.0, 4.0, 10.0

    def __init__(self, root: Path):
        super().__init__(root)
        self.now = 0.0

    def __call__(self, command: list[str], log: Path) -> None:
        if command[2] == "src/train.py":
            arguments = train.parse_args(command[3:])
            best = Path(
                train.checkpoint_name(arguments.checkpoint_name, arguments.seed)
            )
            progress = (
                self.root / "checkpoints" / best.with_name(f"{best.stem}_progress.pt")
            )
            done = (
                json.loads(progress.read_text())["epochs_done"]
                if progress.exists()
                else 0
            )
            epoch = self.FOLD_EPOCH if arguments.validation_groups else self.EPOCH
            self.now += self.START + (arguments.max_epochs - done) * epoch
        else:
            checkpoints = evaluation.parse_args(command[3:]).checkpoints
            self.now += self.SCORE * len(checkpoints)
        super().__call__(command, log)

    def monotonic(self) -> float:
        return self.now


def test_the_pilot_reads_one_epoch_between_its_two_runs_and_the_rest_as_the_start(
    tmp_path, monkeypatch
):
    """The second run pays the start and two epochs, the first the start and one."""
    lab = TimedLaboratory(tmp_path)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(monotonic=lab.monotonic))

    timing = pilot_timing("resnet18", tmp_path, lab)

    assert timing["synthetic epoch, min"] == pytest.approx(lab.EPOCH / 60)
    assert timing["synthetic start, min"] == pytest.approx(lab.START / 60)
    assert timing["fold epoch, s"] == pytest.approx(lab.FOLD_EPOCH)
    assert timing["fold start, s"] == pytest.approx(lab.START)
    assert timing["scoring per checkpoint, s"] == pytest.approx(lab.SCORE)


def test_an_unknown_configuration_is_refused_on_the_command_line():
    with pytest.raises(SystemExit):
        parse_args(["--only", "resnet18-everything"])


def test_the_command_line_defaults_to_running_every_configuration():
    arguments = parse_args([])

    assert (arguments.only, arguments.status, arguments.dry_run, arguments.pilot) == (
        None,
        False,
        False,
        False,
    )


def test_a_train_action_says_whether_it_starts_over():
    run = a_run()

    assert Train(run, fresh=True).describe().endswith("from the start")
    assert Train(run, fresh=False).describe().endswith("carrying on")


def test_check_record_accepts_a_grid_grown_by_its_decisions(tmp_path):
    record = configuration_record(STAGE, tmp_path)
    grown = extended(
        record,
        [
            {
                "asked_by": "real",
                "schedule": "constant",
                "rates": ["3e-6"],
                "longer": ["1e-4", 14],
            }
        ],
        STAGE,
    )

    check_record(STAGE, {**grown, "written": "now"}, tmp_path)

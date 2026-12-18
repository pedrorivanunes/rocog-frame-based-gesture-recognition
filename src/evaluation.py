"""Run a trained model over a set of frames and report what it predicted.

Inference and analysis are deliberately kept apart. A pass over the model is the
expensive half and happens once per model and set of rows; the questions asked
of its output are many — loss, accuracy per frame, aggregation over a growing
number of frames, confusion between classes — and every one of them is
arithmetic over the same numbers. Returning the raw scores instead of a single
figure is what lets the expensive half run once and the cheap half run often.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

# The two runtime imports not left to the main block below. CROP_SIZE because
# parse_args has to name its default and parse_args is read at import time; the
# shift helpers because ``predict`` itself calls them, and training imports
# ``predict`` to score its validation split every epoch.
from dataset import CROP_SIZE
from model import reset_shuffle, set_segments

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BATCH_SIZE = 64

# The folder under checkpoints/ the final protocol's runs are written to, and the
# manifest of the subjects its results are reported on. Every check that keeps
# the one away from the other reads these two names.
PROTOCOL_FOLDER = "protocol"
REPORTED_MANIFEST = "real_ground_test.csv"

# Default for the one option parse_args gives a default to. Worker count is
# safe to vary here, unlike in training: eval_transform is deterministic, so no
# random draw depends on how the frames were split across processes.
NUM_WORKERS = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line: which checkpoints to score against which frames.

    Several checkpoints are scored one after another in one process, each into
    its own table, which is how every epoch of a run gets scored without paying
    for a fresh process and a fresh read of the manifest each time.

    The manifest is required rather than defaulted. The obvious default would be
    the training manifest, and scoring that without ``--validation-split`` would
    quietly measure the model on the frames it was fitted to — the one mistake
    this script must not make easy. Naming the rows is therefore always a
    deliberate act.

    Args:
        argv: Arguments to parse. ``None`` reads ``sys.argv``.

    Returns:
        A namespace with ``checkpoints`` (paths to the trained weights, one
        table each), ``skip_existing`` (leave a checkpoint whose table is
        already written),
        ``manifest`` (a file name under data/manifests/), ``validation_split``
        (score only the manifest's held-out scenes, not all of it), ``adapt_bn``
        (a manifest to re-estimate the normalisation statistics on first, or
        ``None`` to score the checkpoint as it was trained), ``output`` (the
        table's name under data/predictions/, or ``None`` to derive it from the
        checkpoint and manifest), ``crop_size`` (the side to crop each stored
        frame to) and ``num_workers``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "checkpoints",
        nargs="+",
        type=Path,
        metavar="checkpoint",
        help="trained weights to score, e.g. checkpoints/syn_ground_train.pt; "
        "several are scored one after another, each into its own table",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="frames to score, a file name under data/manifests/",
    )
    parser.add_argument(
        "--validation-split",
        action="store_true",
        help="score only the held-out validation scenes of the manifest",
    )
    parser.add_argument(
        "--difference-gain",
        type=float,
        default=1.0,
        metavar="FACTOR",
        help="multiply each difference channel by this, matching what the "
        "checkpoint was trained with. A plain state dict has nowhere to record "
        "it, so it is asked for — and it goes into the table's name, because a "
        "checkpoint scored at the wrong gain would otherwise write over the "
        "table scored at the right one",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        type=int,
        metavar="VIEW",
        help="keep only these synthetic camera positions before scoring, and "
        "before the validation split so the held-out scenes are the ones the "
        "matching training run held out. A checkpoint trained on a subset of "
        "the viewpoints has to be scored on the same subset, or its origin "
        "figure is read off angles it never saw",
    )
    neighbours = parser.add_mutually_exclusive_group()
    neighbours.add_argument(
        "--neighbour-stride",
        nargs="+",
        type=int,
        default=None,
        metavar="STRIDE",
        help="how many frames back the difference channels were taken from, "
        "for a checkpoint trained to read them. Asked for rather than read off "
        "the file because a plain state dict has nowhere to record it; scoring "
        "such a checkpoint without it is refused rather than guessed.",
    )
    neighbours.add_argument(
        "--neighbour-anchor",
        action="store_true",
        help="the same, for a checkpoint trained to difference each frame "
        "against the one scored before it rather than one a fixed distance "
        "back. Must match how the checkpoint was trained.",
    )
    parser.add_argument(
        "--features",
        action="store_true",
        help="write the penultimate features instead of class probabilities, "
        "for a head that reads a sequence of frames rather than one frame.",
    )
    parser.add_argument(
        "--adapt-bn",
        metavar="MANIFEST",
        help="re-estimate the batch normalisation statistics on these frames "
        "before scoring, a file name under data/manifests/. Reads no label, but "
        "reads the target domain: a result produced this way is not source-only "
        "and its baseline is the published adaptation row, not the source-only "
        "one. Naming the target's training split keeps the scored subjects "
        "unseen; naming the scored manifest itself is the transductive variant",
    )
    parser.add_argument(
        "--output",
        help="table name under data/predictions/; derived from the checkpoint "
        "and manifest when omitted",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=CROP_SIZE,
        metavar="PIXELS",
        help="side the crop takes from each stored frame. Has to be the one the "
        "checkpoint was trained with, or the model meets a field of view it "
        "never learnt on; a crop that is not a margin on these frames is "
        "refused rather than scored",
    )
    parser.add_argument(
        "--clips",
        type=int,
        metavar="FRAMES",
        help="score a model that carries a shift at this clip length instead of "
        "the one it trained at, which is what the accuracy-against-K curve "
        "needs: at K frames aggregated, a decision that read K frames is the "
        "honest comparison against an order-blind model's K. Omit to use the "
        "recorded length, which is the default and the right one for a single "
        "figure. Has no effect on a checkpoint without a shift",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help="DataLoader subprocesses",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="leave a checkpoint whose table is already written, so that a "
        "queue cut short carries on where it stopped instead of scoring again",
    )
    arguments = parser.parse_args(argv)
    if arguments.output and len(arguments.checkpoints) > 1:
        parser.error("--output names one table, and several checkpoints write several")
    return arguments


def feature_cube(
    features: torch.Tensor, manifest: pd.DataFrame, video_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stack a pass of penultimate features into one array per video.

    The stacking reuses the probability table's own grouping rather than
    repeating it, by cubing a column of row positions and then gathering. That
    keeps the checks that matter — equal frame counts, one label per video — in
    one place, and avoids building a five-hundred-column frame to throw away.

    Args:
        features: ``(frames, width)`` as returned by ``predict`` on a model
            whose head was stripped.
        manifest: The rows that were scored, in the order they were served.
        video_ids: The video each row came from, used to check the alignment.

    Returns:
        The ``(videos, frames, width)`` features, each video's label, and the
        video ids, all in the same order.

    Raises:
        RuntimeError: If the features are not in the manifest's order.
    """
    from aggregation import cube_by_video

    rows = manifest.reset_index(drop=True)
    if video_ids != rows["video_id"].tolist():
        raise RuntimeError(
            "features are out of manifest order; the cube would be wrong"
        )

    order = rows[["video_id", "label"]].copy()
    order["row"] = np.arange(len(order))
    positions, labels, ids = cube_by_video(order, ["row"])

    return features.numpy()[positions[:, :, 0]], labels, ids


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    clips: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Score every frame a loader serves, without updating the model.

    The scores are returned before the softmax, as logits, because both things
    built on top of them want that form: the loss is defined on logits, and
    class probabilities are one softmax away. Normalising here would only force
    the loss to undo it.

    They come back on the CPU. The caller keeps a whole split's worth of scores,
    and accumulating them on the GPU would compete with the memory training
    needs on the next epoch.

    Args:
        model: The network to run. Switched to evaluation mode, which fixes the
            batch normalization statistics instead of updating them from the
            batch at hand.
        loader: Serves the frames to score. Its order is preserved in the
            result, so the rows can be matched back to a manifest.
        device: Where the forward pass runs.
        clips: Frames per clip the loader serves, when it serves clips at all.
            A model carrying a shift needs it: its prediction for a frame
            depends on which frames arrived beside it, so the number is part of
            what is being measured rather than a detail of batching. A single
            value, unlike training, because an evaluation split holds one kind
            of row.

    Returns:
        The ``(frames, classes)`` logits, the matching labels, and the video
        each frame came from, all in the order the loader served them.
    """
    model.eval()
    # Before the pass, not during it, so that two passes over the same frames
    # return the same numbers. The control draws a permutation per batch, and
    # left running it would depend on how many batches training happened to
    # consume first, putting that in the epoch-to-epoch curve as noise.
    reset_shuffle(model)
    if clips:
        set_segments(model, clips)

    logits = []
    labels = []
    video_ids = []

    with torch.no_grad():
        for frames, batch_labels, batch_video_ids in loader:
            logits.append(model(frames.to(device)).cpu())
            # Copied off the shared memory the workers hand it over on. A
            # loader with workers backs every batch it serves by a file
            # descriptor, and keeping the tensor keeps the descriptor: a split
            # of a quarter of a million frames is four thousand batches, which
            # is past the usual open-file limit. The scores do not need this
            # because moving them off the device allocates afresh.
            labels.append(batch_labels.clone())
            video_ids.extend(batch_video_ids)

    return torch.cat(logits), torch.cat(labels), video_ids


def frame_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Reduce a pass over the model to a loss and a per-frame accuracy.

    Both are computed over every frame at once rather than averaged across
    batches. The evaluation loader keeps its last partial batch, so a mean of
    batch means would weight the frames in that batch more heavily than the
    rest.

    Accuracy here counts frames, not videos: it says how often a single frame is
    read correctly on its own, which is the quantity the whole project is about.
    The video-level figure comes later, from aggregating these same scores.

    Args:
        logits: Scores as returned by ``predict``.
        labels: The true class of each frame.
        criterion: Loss function, the same one training minimises, so that the
            two numbers can be read against each other.

    Returns:
        The mean loss and the fraction of frames classified correctly.
    """
    loss = criterion(logits, labels).item()
    accuracy = (logits.argmax(dim=1) == labels).float().mean().item()

    return loss, accuracy


def probability_table(
    logits: torch.Tensor,
    video_ids: list[str],
    manifest: pd.DataFrame,
    class_names: dict[int, str],
) -> pd.DataFrame:
    """Turn one pass over the model into the table every later analysis reads.

    This is the artefact that separates the expensive half of evaluation from
    the cheap one. Scoring frames needs a GPU and minutes; the questions asked
    of the scores — aggregating over a growing number of frames, comparing
    strategies, confusion between classes, where in the gesture the information
    sits — are arithmetic over these same numbers, and there are dozens of them.
    Writing the scores down once is what keeps the dozens free.

    Probabilities are stored rather than logits because every one of those
    questions is posed in probability space: averaging predictions, ranking
    frames by confidence, reading a class score. A mean of logits is not a mean
    of probabilities, and storing the form the analysis does not use would
    invite the wrong one.

    Only the columns that vary frame by frame are carried. Class, viewpoint and
    scene belong to the video, so they join back on ``video_id`` alone — which
    matters, because a frame is not uniquely identified by its video and frame
    number: short clips round two segments onto the same frame in about 1.7% of
    rows, and joining on that pair would multiply them.

    Args:
        logits: Scores as returned by ``predict``.
        video_ids: The video each score came from, also from ``predict``. Used
            to check the alignment rather than to fill a column.
        manifest: The rows that were scored, in the order they were served.
        class_names: Label to gesture name, so the columns say what they hold.

    Returns:
        One row per frame: the video it came from, where in the gesture it sits,
        its true label, and one probability column per gesture.

    Raises:
        RuntimeError: If the scores are not in the manifest's order, which would
            silently attach every probability to the wrong frame.
    """
    rows = manifest.reset_index(drop=True)
    if video_ids != rows["video_id"].tolist():
        raise RuntimeError("scores are out of manifest order; the table would be wrong")

    table = rows[["video_id", "frame_number", "position", "label"]].copy()
    probabilities = logits.softmax(dim=1).numpy()
    for label, name in sorted(class_names.items()):
        table[f"p_{name}"] = probabilities[:, label]

    return table


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Write a table so that a pass stopped partway cannot leave half of one.

    A table is only ever found by its name. ``--skip-existing`` takes one that
    exists as finished, and choosing a rate and an epoch reads every row it
    holds as all the rows there are. A pass cut while writing would leave the
    right name over part of the rows, and both would carry on from it without a
    word, the choice from a figure measured on a fraction of the videos. A queue
    that is stopped every morning makes that cut routine rather than rare.

    Writing beside the name and renaming once the file is complete makes the
    swap atomic: the name holds the whole table or nothing, and a pass that was
    cut is simply done again.

    Args:
        table: What to write, without its index.
        path: Where it belongs. Its folder is created if missing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_suffix(".partial")
    table.to_csv(beside, index=False)
    beside.replace(path)


class Scorer(NamedTuple):
    """A trained network rebuilt from its checkpoint, and what the file said of it.

    Attributes:
        model: The network, on the device it will score on, weights loaded.
        num_classes: Width of its head. A run trained with the idle class has
            one output more than the dataset has gesture names.
        backbone: Which architecture wrote the file.
        in_channels: Channels its first convolution reads. More than three is a
            run that was handed differences beside each frame.
        segments: Frames per clip it scores at, for a network carrying a
            temporal shift; ``None`` for one that reads each frame alone.
        recorded_segments: The clip length it was trained at, or ``None``.
        arm: Which shift it carries, ``"ordered"``, ``"shuffled"`` or
            ``"causal"``, or ``None`` without one.
        fold_divisor: The share of channels each shift moves, as the divisor
            the run trained with, or ``None`` without a shift.
    """

    model: nn.Module
    num_classes: int
    backbone: str
    in_channels: int
    segments: int | None
    recorded_segments: int | None
    arm: str | None
    fold_divisor: int | None


def load_scorer(
    checkpoint: Path, device: torch.device, clips: int | None = None
) -> Scorer:
    """Rebuild a trained network from its checkpoint, ready to score frames.

    Everything the file can say about the network is read off it rather than
    asked for: how wide the head is, which backbone wrote it, how many channels
    the first convolution reads, and whether a temporal shift sits inside. A
    caller asked to remember any of these would eventually pair the wrong two,
    and the failure is a shape mismatch at best. A model whose features were
    learned with neighbours visible predicts differently without them, so
    scoring one as though it had no shift would report a number for a network
    that never existed.

    The network is built without ImageNet's weights. Loading replaces every one
    of them, and fetching them first would only make scoring depend on a
    network connection.

    Args:
        checkpoint: The trained weights.
        device: Where scoring will run. The weights are loaded straight onto it.
        clips: Clip length to score a shifted network at instead of the one it
            trained at, which is what an accuracy-against-K curve needs. Ignored
            for a network without a shift: its prediction for a frame does not
            depend on what arrived beside it, and inserting a shift a run never
            trained with would score a network that never existed.

    Returns:
        The network with what the file said about it.
    """
    from model import (
        backbone_of,
        build_model,
        head_width,
        insert_temporal_shift,
        load_shifted,
        shift_causal,
        shift_fold_divisor,
        shift_segments,
        shift_shuffled,
        stem_width,
    )

    weights = torch.load(checkpoint, map_location=device)
    num_classes = head_width(weights)
    backbone = backbone_of(weights)
    in_channels = stem_width(weights)
    model = build_model(num_classes, backbone, in_channels, pretrained=False)
    model = model.to(device)

    recorded = shift_segments(weights)
    segments = None if recorded is None else (clips or recorded)
    if segments is None:
        model.load_state_dict(weights)
        return Scorer(model, num_classes, backbone, in_channels, None, None, None, None)

    fold_divisor = shift_fold_divisor(weights)
    insert_temporal_shift(
        model,
        backbone,
        segments=segments,
        fold_divisor=fold_divisor,
        shuffle=shift_shuffled(weights),
        causal=shift_causal(weights),
    )
    # Tolerant only about the markers, and only because this network was built
    # from this file: a checkpoint written before a marker existed would
    # otherwise be refused for lacking it.
    load_shifted(model, weights)
    if shift_shuffled(weights):
        arm = "shuffled"
    elif shift_causal(weights):
        arm = "causal"
    else:
        arm = "ordered"

    return Scorer(
        model, num_classes, backbone, in_channels, segments, recorded, arm, fold_divisor
    )


def with_neighbour_frames(
    manifest: pd.DataFrame,
    in_channels: int,
    strides: Sequence[int] | None = None,
    anchor: bool = False,
    dense: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Name the frames a checkpoint that reads differences takes them against.

    A plain state dict records how many channels its first convolution reads
    and nothing about where the extra ones came from, so the caller has to say.
    Saying something the file contradicts is refused here rather than left to
    the shape error, which arrives after the manifest, the dense pass and the
    model are all loaded.

    Args:
        manifest: The rows to score.
        in_channels: Channels the checkpoint's first convolution reads.
        strides: How many frames back each neighbour sits, one per spacing the
            checkpoint was trained on.
        anchor: Difference each frame against the one scored before it rather
            than against one a fixed distance back. Must match how the
            checkpoint was trained.
        dense: Every frame of each window, where the neighbours a fixed
            distance back are looked up.

    Returns:
        The manifest itself for a checkpoint reading three channels, and the
        manifest with its neighbour columns otherwise.

    Raises:
        ValueError: If a checkpoint reading differences is given no source for
            them, or a number of spacings its stem was not widened for.
    """
    from splits import with_neighbours, with_previous_anchor

    if in_channels <= 3:
        return manifest
    if anchor:
        return with_previous_anchor(manifest)
    if not strides:
        raise ValueError(
            f"it reads {in_channels} channels; say which frames the extra ones "
            "came from, as spacings or as the anchor"
        )
    # The count has to match what the stem was widened to, or the batch and the
    # network disagree on how many channels a frame has.
    if 3 * (1 + len(strides)) != in_channels:
        raise ValueError(
            f"it reads {in_channels} channels, so it was trained on "
            f"{in_channels // 3 - 1} spacing(s); {len(strides)} were given"
        )

    return with_neighbours(manifest, strides, dense)


def frame_loader(
    manifest: pd.DataFrame,
    root: Path = PROJECT_ROOT,
    crop_size: int = CROP_SIZE,
    difference_gain: float = 1.0,
    segments: int | None = None,
    num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """Serve a manifest's frames exactly as scoring will meet them.

    Used for an adaptation pass as well as for scoring, and that is the point:
    statistics estimated from augmented frames would describe images the model
    never sees at evaluation.

    Args:
        manifest: The rows to serve, with any neighbour columns already named.
        root: Directory the manifest's paths are relative to.
        crop_size: Side the central crop takes. Has to be the one the checkpoint
            was trained with.
        difference_gain: Multiplies each difference channel, matching what the
            checkpoint was trained with.
        segments: Frames per clip, for a network carrying a shift. Its batches
            are then whole clips taken in order through each window.
        num_workers: DataLoader subprocesses.

    Returns:
        A loader that serves frames, labels and video ids.
    """
    from dataset import FrameDataset, clip_batches, eval_transform

    dataset = FrameDataset(
        manifest, root, eval_transform(crop_size), difference_gain=difference_gain
    )
    if segments is not None:
        return DataLoader(
            dataset,
            batch_sampler=clip_batches(manifest, segments, BATCH_SIZE),
            num_workers=num_workers,
        )
    return DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers
    )


def manifest_places(manifest: pd.DataFrame, segments: int | None) -> list[int] | None:
    """Where each row of a window-spanning pass belongs in the manifest.

    Computed from the sampler's construction rather than read off a loader,
    because a second loader built only to read its sampler is a second thing
    that can disagree with the first.

    Args:
        manifest: The rows being served.
        segments: Frames per clip, or ``None`` for a pass served in order.

    Returns:
        The served position of each manifest row, or ``None`` when the pass
        keeps the manifest's order and there is nothing to undo.
    """
    from dataset import clip_batches, restore_order

    if segments is None:
        return None
    return restore_order(clip_batches(manifest, segments, BATCH_SIZE))


def score_frames(
    model: nn.Module,
    manifest: pd.DataFrame,
    device: torch.device,
    root: Path = PROJECT_ROOT,
    crop_size: int = CROP_SIZE,
    difference_gain: float = 1.0,
    segments: int | None = None,
    num_workers: int = NUM_WORKERS,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Score every frame a manifest lists, handing the scores back in its order.

    The one call between a rebuilt network and a probability table. Clips that
    span a window do not arrive in the manifest's order, and moving the three
    arrays back by the one permutation is what lets the table be built at all:
    it refuses scores out of that order, and that refusal is the only thing
    standing between a permuted pass and every probability attached to the
    wrong frame.

    Args:
        model: The network, as ``load_scorer`` rebuilt it.
        manifest: The rows to score, neighbours named where the network reads
            differences.
        device: Where the forward pass runs.
        root: Directory the manifest's paths are relative to.
        crop_size: Passed to ``frame_loader``.
        difference_gain: Passed to ``frame_loader``.
        segments: Frames per clip for a shifted network, ``None`` otherwise.
        num_workers: DataLoader subprocesses.

    Returns:
        The logits, labels and video ids, in the manifest's order.
    """
    loader = frame_loader(
        manifest, root, crop_size, difference_gain, segments, num_workers
    )
    logits, labels, video_ids = predict(model, loader, device, segments)

    places = manifest_places(manifest, segments)
    if places is None:
        return logits, labels, video_ids
    return logits[places], labels[places], [video_ids[place] for place in places]


def results_folder(checkpoint: Path, root: Path = PROJECT_ROOT) -> Path:
    """The folder a checkpoint sits in under ``checkpoints/``, for its results.

    A run's tables go into the same folder under ``data/predictions/``, so two
    configurations can name their runs alike without one table landing on the
    other. A checkpoint directly in ``checkpoints/``, or anywhere outside it,
    gives the empty path, and every table named before folders existed keeps
    its name.

    Args:
        checkpoint: The weights being scored.
        root: The project the ``checkpoints/`` folder belongs to.

    Returns:
        The folder, relative to ``checkpoints/``.
    """
    folder = checkpoint.resolve().parent
    checkpoints = (root / "checkpoints").resolve()
    return (
        folder.relative_to(checkpoints)
        if folder.is_relative_to(checkpoints)
        else Path()
    )


def refuse_unchosen_on_test(
    checkpoint: Path, rows: pd.DataFrame, root: Path = PROJECT_ROOT
) -> None:
    """Keep a run of the final protocol away from the subjects it is reported on.

    The protocol chooses each configuration's rate and epoch on other data and
    scores the choice on the test subjects once. That the choice never saw them
    has to hold in the code rather than in the order a queue happens to run, so
    a checkpoint under ``checkpoints/protocol/`` is refused on a row of a test
    video unless its configuration's decision has chosen it. Every path that
    scores a checkpoint calls this first.

    The rows are checked by video rather than by the name of the file they came
    from: a manifest renamed, rescaled or assembled by hand still carries the
    test videos' ids. Where the test manifest cannot be read, a protocol
    checkpoint is refused anyway, since the check cannot be made.

    Args:
        checkpoint: The weights about to be scored.
        rows: The rows they would be scored on, with a ``video_id`` column.
        root: The project the checkpoint and the manifests belong to.

    Raises:
        RuntimeError: If a protocol checkpoint no decision chose would be scored
            on a test video.
        FileNotFoundError: If it is a protocol checkpoint and the test manifest
            is missing.
    """
    # Imported here because the selection reads names from this module, and
    # only a protocol checkpoint ever needs to ask it anything.
    from selection import chosen_checkpoints

    checkpoints = (root / "checkpoints").resolve()
    resolved = checkpoint.resolve()
    if not resolved.is_relative_to(checkpoints / PROTOCOL_FOLDER):
        return
    reported = pd.read_csv(
        root / "data" / "manifests" / REPORTED_MANIFEST, usecols=["video_id"]
    )
    found = sorted(set(rows["video_id"]) & set(reported["video_id"]))
    if not found:
        return
    relative = resolved.relative_to(checkpoints)
    if relative.as_posix() in chosen_checkpoints(relative.parent, root):
        return
    raise RuntimeError(
        f"{checkpoint.name} is a run of the final protocol, and {len(found)} "
        f"of the videos to score are test videos ({found[0]} among them). "
        "The test subjects are scored only for the checkpoints a decision has "
        "chosen, and the decision in its folder does not name this one."
    )


if __name__ == "__main__":
    from device import describe, pick_device
    from manifest import dense_name_for, load_class_names, with_idle_class
    from model import DEFAULT_BACKBONE, adapt_batchnorm
    from splits import keep_views, split_by_scene

    args = parse_args()

    manifest = pd.read_csv(PROJECT_ROOT / "data/manifests" / args.manifest)
    split_name = Path(args.manifest).stem
    # Before the split, as training does it, so that the held-out scenes are the
    # ones the matching run held out. The viewpoints go into the table's name for
    # the same reason --adapt-bn does: the same checkpoint scored on the same
    # manifest with and without them is two different measurements, and a name
    # that hid the difference would let one overwrite the other in silence.
    if args.views:
        manifest = keep_views(manifest, args.views)
        split_name = f"{split_name}_views{''.join(str(v) for v in args.views)}"
    if args.validation_split:
        _, manifest = split_by_scene(manifest)
        split_name = f"{split_name}_validation"
    # The gain leaves no trace in the weights, so it leaves one here. A table
    # named without it and a table named with it are two measurements, and the
    # one that would be silently wrong is the one scored at the default.
    if args.difference_gain != 1.0:
        split_name = f"{split_name}_gain{args.difference_gain:g}"

    adaptation_rows = (
        pd.read_csv(PROJECT_ROOT / "data/manifests" / args.adapt_bn)
        if args.adapt_bn
        else None
    )
    # Every checkpoint is checked before any is scored, so that a list holding a
    # single refused one stops at once rather than after the others' tables.
    try:
        for checkpoint in args.checkpoints:
            refuse_unchosen_on_test(checkpoint, manifest)
            if adaptation_rows is not None:
                refuse_unchosen_on_test(checkpoint, adaptation_rows)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None

    class_names = load_class_names(PROJECT_ROOT / "data" / "class_dict.json")
    device = pick_device()
    print(f"device: {describe(device)}")

    predictions_dir = PROJECT_ROOT / "data" / "predictions"
    features_dir = PROJECT_ROOT / "data" / "features"
    dense = None
    count = len(args.checkpoints)

    def loader_for(rows: pd.DataFrame, segments: int | None) -> DataLoader:
        """Serve rows the way a scoring pass at this clip length meets them."""
        return frame_loader(
            rows,
            PROJECT_ROOT,
            args.crop_size,
            args.difference_gain,
            segments,
            args.num_workers,
        )

    for number, checkpoint in enumerate(args.checkpoints, start=1):
        print(
            (f"[{number}/{count}] " if count > 1 else "")
            + f"checkpoint {checkpoint}  manifest {args.manifest}"
            f"{'  (validation split)' if args.validation_split else ''}"
        )

        scorer = load_scorer(checkpoint, device, args.clips)
        model, segments = scorer.model, scorer.segments
        # One trained with the idle class carries an output the dataset's own
        # vocabulary has no name for, so the names follow the head.
        names = (
            with_idle_class(class_names)
            if scorer.num_classes > len(class_names)
            else class_names
        )

        # Read once, by the first checkpoint that needs it: the windows do not
        # depend on which checkpoint is looking them up.
        if scorer.in_channels > 3 and args.neighbour_stride and dense is None:
            dense_name = dense_name_for(args.manifest)
            dense = pd.read_csv(PROJECT_ROOT / "data/manifests" / dense_name)
        try:
            rows = with_neighbour_frames(
                manifest,
                scorer.in_channels,
                args.neighbour_stride,
                args.neighbour_anchor,
                dense if scorer.in_channels > 3 else None,
            )
        except ValueError as error:
            raise SystemExit(
                f"{checkpoint.name}: {error}; see --neighbour-stride and "
                "--neighbour-anchor"
            ) from None
        if scorer.in_channels > 3:
            if args.neighbour_anchor:
                print("differencing against the frame scored before it")
            else:
                spacings = " and ".join(str(s) for s in args.neighbour_stride)
                print(f"differencing against the frames {spacings} back")

        name = split_name
        if scorer.recorded_segments is None and args.clips:
            print(f"--clips ignored: {checkpoint.name} carries no shift")
        if scorer.backbone != DEFAULT_BACKBONE:
            print(f"backbone: {scorer.backbone}")
        if segments is not None:
            recorded = scorer.recorded_segments
            direction = "from the past" if scorer.arm == "causal" else "each way"
            print(
                f"temporal shift: {scorer.arm}, clips of {segments}, "
                f"1/{scorer.fold_divisor} of the channels {direction}"
                + (f"  (trained at {recorded})" if recorded != segments else "")
            )
            # Only an overridden length goes into the name, and the asymmetry is
            # the point. The recorded one needs no mark because the weights carry
            # it, so the default table keeps the name every other cell's does and
            # the canonical reader finds it. A length the caller chose has nothing
            # in the file to disambiguate it, and the curve scores one checkpoint
            # at several of them, so those must not write over each other.
            if segments != recorded:
                name = f"{name}_clips{segments}"

        # An adapted model is a different model, so its table must not land on
        # the name the unadapted one already wrote. Where the statistics came
        # from goes into the name too: the inductive and transductive variants
        # differ in nothing else, and a name that hid it would let one silently
        # overwrite the other.
        adapted = f"_adabn_{Path(args.adapt_bn).stem}" if args.adapt_bn else ""
        folder = results_folder(checkpoint)
        if args.features:
            output = features_dir / folder / f"{checkpoint.stem}__{name}.npz"
        elif args.output:
            output = predictions_dir / args.output
        else:
            output = (
                predictions_dir / folder / f"{checkpoint.stem}{adapted}__{name}.csv"
            )
        if args.skip_existing and output.exists():
            print(f"{output.relative_to(PROJECT_ROOT)} already written, skipped")
            continue

        if adaptation_rows is not None:
            seen = adapt_batchnorm(model, loader_for(adaptation_rows, segments), device)
            transductive = args.adapt_bn == args.manifest and not args.validation_split
            print(
                f"batch norm re-estimated on {seen} frames from {args.adapt_bn}"
                + (
                    "  (transductive: the scored rows themselves)"
                    if transductive
                    else ""
                )
            )

        output.parent.mkdir(parents=True, exist_ok=True)

        if args.features:
            from model import strip_head

            width = strip_head(model, scorer.backbone)
            features, _, video_ids = predict(
                model, loader_for(rows, segments), device, segments
            )
            places = manifest_places(rows, segments)
            if places is not None:
                features = features[places]
                video_ids = [video_ids[place] for place in places]
            cube, video_labels, ids = feature_cube(features, rows, video_ids)
            np.savez_compressed(
                output,
                features=cube.astype(np.float32),
                labels=video_labels,
                video_ids=np.array(ids),
            )
            print(f"{cube.shape[0]} videos x {cube.shape[1]} frames x {width} features")
            print(f"written to {output.relative_to(PROJECT_ROOT)}")
            continue

        logits, labels, video_ids = score_frames(
            model,
            rows,
            device,
            PROJECT_ROOT,
            args.crop_size,
            args.difference_gain,
            segments,
            args.num_workers,
        )
        loss, accuracy = frame_metrics(logits, labels, nn.CrossEntropyLoss())
        table = probability_table(logits, video_ids, rows, names)
        write_table(table, output)

        print(f"scored {len(table)} frames from {table['video_id'].nunique()} videos")
        print(f"frame loss {loss:.4f}  frame accuracy {accuracy:.1%}")
        print(f"written to {output.relative_to(PROJECT_ROOT)}")

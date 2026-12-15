import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from frame_cache import VideoSource, prepare
from joint_cache import (
    find_joints,
    joints_file,
    kept_joints,
    pose_environment,
)
from pose_train import Joints

NAMES = {0: "Advance", 1: "Attention"}

# Stands in for the detector: writes joints of the stored kind for each row
# file, prints the progress lines and some chatter, and notes every call.
FAKE_DETECTOR = """
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path)
parser.add_argument("--rows", nargs="+", type=Path)
parser.add_argument("--joints", nargs="+", type=Path)
args = parser.parse_args()
with open(args.root / "calls.txt", "a") as handle:
    handle.write(" ".join(rows.name for rows in args.rows) + "\\n")
print("a library says hello")
for done, (rows, output) in enumerate(zip(args.rows, args.joints), 1):
    paths = pd.read_csv(rows)["path"].tolist()
    image = np.full((len(paths), 33, 4), float(done), dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        image=image,
        world=image[..., :3],
        path=np.array(paths),
        names=np.array([f"N{index}" for index in range(33)]),
    )
    print(f"{done}/{len(args.rows)}", flush=True)
"""

FAILING_DETECTOR = """
import sys

print("the model file is missing")
sys.exit(3)
"""


def write_video(path: Path, frames: int = 40, size: int = 32) -> Path:
    """A short lossless video whose frames brighten one step at a time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"FFV1"), 10.0, (size, size)
    )
    for index in range(frames):
        writer.write(np.full((size, size, 3), 4 * index, dtype=np.uint8))
    writer.release()
    return path


def prepared(tmp_path: Path, names: list[str]) -> list[VideoSource]:
    """Videos from outside the dataset, their frames already in the cache."""
    sources = [
        VideoSource(write_video(tmp_path / "videos" / f"{name}.avi"), "external")
        for name in names
    ]
    for source in sources:
        prepare(source, NAMES, root=tmp_path)
    return sources


def script(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "detector.py"
    path.write_text(text)
    return path


def calls(tmp_path: Path) -> list[str]:
    return (tmp_path / "calls.txt").read_text().splitlines()


def test_the_joints_of_a_video_are_found_once(tmp_path):
    detector = script(tmp_path, FAKE_DETECTOR)
    first = prepared(tmp_path, ["one", "two"])

    find_joints(first, root=tmp_path, python=Path(sys.executable), detector=detector)
    find_joints(first, root=tmp_path, python=Path(sys.executable), detector=detector)
    third = prepared(tmp_path, ["three"])
    find_joints(
        first + third, root=tmp_path, python=Path(sys.executable), detector=detector
    )

    assert all(joints_file(source, tmp_path).is_file() for source in first + third)
    made = calls(tmp_path)
    assert len(made) == 2
    assert made[0].count(".csv") == 2
    assert made[1].startswith("three-")


def test_progress_is_told_after_each_video_and_nothing_else_is(tmp_path):
    detector = script(tmp_path, FAKE_DETECTOR)
    sources = prepared(tmp_path, ["one", "two"])
    told = []

    find_joints(
        sources,
        lambda done, total: told.append((done, total)),
        root=tmp_path,
        python=Path(sys.executable),
        detector=detector,
    )

    assert told == [(1, 2), (2, 2)]


def test_a_detector_that_stops_says_what_it_printed(tmp_path):
    detector = script(tmp_path, FAILING_DETECTOR)
    sources = prepared(tmp_path, ["one"])

    with pytest.raises(RuntimeError, match="code 3") as stopped:
        find_joints(
            sources, root=tmp_path, python=Path(sys.executable), detector=detector
        )

    assert "the model file is missing" in str(stopped.value)
    assert not joints_file(sources[0], tmp_path).exists()


def test_kept_joints_line_up_with_the_rows_of_the_same_videos(tmp_path):
    detector = script(tmp_path, FAKE_DETECTOR)
    sources = prepared(tmp_path, ["one", "two"])
    find_joints(sources, root=tmp_path, python=Path(sys.executable), detector=detector)
    rows = pd.concat(
        [prepare(source, NAMES, root=tmp_path)[0] for source in sources],
        ignore_index=True,
    )

    kept = kept_joints(sources, tmp_path)

    assert kept["path"].tolist() == rows["path"].tolist()
    assert kept["image"].shape == (len(rows), 33, 4)
    # The fake marks each video's joints with its place in the call.
    first = len(prepare(sources[0], NAMES, root=tmp_path)[0])
    assert np.all(kept["image"][:first] == 1)
    assert np.all(kept["image"][first:] == 2)


def test_an_environment_that_is_not_there_is_reported_absent(tmp_path):
    assert not pose_environment(tmp_path / "bin" / "python")


@pytest.mark.skipif(
    not pose_environment(), reason="the pose environment is not set up here"
)
def test_the_real_detector_stores_joints_the_classifier_can_read(tmp_path):
    sources = prepared(tmp_path, ["blank"])

    find_joints(sources, root=tmp_path)

    rows = prepare(sources[0], NAMES, root=tmp_path)[0]
    kept = kept_joints(sources, tmp_path)
    joints = Joints(rows, kept, "a blank video")
    # Nobody is in a plain grey frame, and the detector says so.
    assert np.isnan(kept["image"]).all()
    assert not joints.found.any()

"""Find the joints in the frames the program prepared, and keep them.

The pose configuration reads where the body's joints are rather than the
pixels, and the detector that finds them lives in an environment of its own:
MediaPipe pins versions of libraries that the environment the networks run in
also pins, differently. So the program never imports it. It names the row files
of the videos it prepared, runs the detector on them in that environment as a
separate process, and reads back what the detector stored. That is the same
arrays the extraction stored for the dataset's frames, made by the same code
with the same settings, so the classifier reads joints found the way the joints
it was trained and measured on were found.

The joints of a video are kept in the cache beside its frames, one file per
video, and are found once. The detector writes each file aside and moves it
into place, so a file that is there is whole, and a video met again is not
detected again.
"""

import re
import subprocess
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from frame_cache import CACHE_DIR, VideoSource, cache_key, rows_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The pose environment's interpreter, and the script it runs.
POSE_PYTHON = PROJECT_ROOT / ".venv-pose" / "bin" / "python"
DETECTOR = PROJECT_ROOT / "src" / "pose_keypoints.py"

# What the detector prints after each video: how many done, out of how many.
DONE = re.compile(r"^(\d+)/(\d+)$")

# Lines of the detector's other output kept to explain a failure.
KEPT_LINES = 40

# The arrays a reader of the joints needs, as the detector stores them.
ARRAYS = ("image", "path", "names")


def _quiet(done: int, total: int) -> None:
    """The progress report of a caller that wants none."""


def joints_file(source: VideoSource, root: Path = PROJECT_ROOT) -> Path:
    """Where a video's joints are kept, whether or not they are there yet.

    Args:
        source: The video.
        root: Directory the cache lives under.

    Returns:
        The path of its joints file.
    """
    return (
        root / CACHE_DIR / "joints" / source.domain / f"{cache_key(source)}_sampled.npz"
    )


def pose_environment(python: Path = POSE_PYTHON) -> bool:
    """Whether the detector's environment is set up on this computer."""
    return python.is_file()


def find_joints(
    sources: list[VideoSource],
    progress: Callable[[int, int], None] = _quiet,
    root: Path = PROJECT_ROOT,
    python: Path = POSE_PYTHON,
    detector: Path = DETECTOR,
) -> None:
    """Run the detector on every chosen video whose joints are not kept yet.

    The videos' frames must have been prepared first: the detector reads the
    frames their row files list.

    Args:
        sources: The videos.
        progress: Told after each video detected, how many and out of how many.
        root: Directory the cache lives under, and the one the rows' paths are
            relative to.
        python: The pose environment's interpreter.
        detector: The script it runs.

    Raises:
        RuntimeError: If the detector stops before every file is written, with
            the end of what it printed.
    """
    missing = [source for source in sources if not joints_file(source, root).exists()]
    if not missing:
        return

    command = [
        str(python),
        str(detector),
        "--root",
        str(root),
        "--rows",
        *(str(rows_file(source, root=root)) for source in missing),
        "--joints",
        *(str(joints_file(source, root)) for source in missing),
    ]
    other = deque(maxlen=KEPT_LINES)
    with subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout:
            done = DONE.match(line.strip())
            if done:
                progress(int(done[1]), int(done[2]))
            else:
                other.append(line.rstrip())
    if process.returncode != 0:
        printed = "\n".join(other)
        raise RuntimeError(
            f"the pose detector stopped with code {process.returncode}:\n{printed}"
        )


def kept_joints(
    sources: list[VideoSource], root: Path = PROJECT_ROOT
) -> dict[str, np.ndarray]:
    """The joints kept for the chosen videos, one after another in their order.

    That is the order their rows are scored in, so the result lines up with the
    rows the frame cache returned for the same videos.

    Args:
        sources: The videos, their joints already found.
        root: Directory the cache lives under.

    Returns:
        The stored arrays a reader of the joints needs, joined.
    """
    parts = []
    for source in sources:
        with np.load(joints_file(source, root)) as stored:
            parts.append({name: stored[name] for name in ARRAYS})
    return {
        "image": np.concatenate([part["image"] for part in parts]),
        "path": np.concatenate([part["path"] for part in parts]),
        "names": parts[0]["names"],
    }

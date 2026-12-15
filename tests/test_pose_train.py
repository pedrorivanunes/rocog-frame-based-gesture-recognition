import numpy as np
import pandas as pd
import pytest
import torch

import pose_train
from manifest import IDLE_LABEL
from pose_train import (
    JOINT_NAMES,
    JOINTS,
    JointClassifier,
    Joints,
    joint_logits,
    load_classifier,
    width,
)

LANDMARKS = 33
WRIST = 15


def landmark_names() -> np.ndarray:
    """Thirty-three names, the ones the classifier reads where it reads them."""
    names = np.array([f"OTHER_{index}" for index in range(LANDMARKS)], dtype=object)
    names[list(JOINTS)] = JOINT_NAMES
    return names.astype(str)


def body(wrist_x: float = 0.5) -> np.ndarray:
    """One frame's landmarks: shoulders at y 0.3, hips at y 0.7, a torso of 0.4."""
    image = np.zeros((LANDMARKS, 4), dtype=np.float32)
    image[:, 3] = 0.9
    image[11, :2] = 0.4, 0.3
    image[12, :2] = 0.6, 0.3
    image[23, :2] = 0.4, 0.7
    image[24, :2] = 0.6, 0.7
    image[13, :2] = 0.3, 0.5
    image[14, :2] = 0.7, 0.5
    image[WRIST, :2] = wrist_x, 0.7
    image[16, :2] = 0.8, 0.7
    return image


def frames(video_frames: list[tuple[str, int]]) -> pd.DataFrame:
    """Rows for the given (video, frame number) pairs, one path each."""
    return pd.DataFrame(
        {
            "video_id": [video for video, _ in video_frames],
            "frame_number": [number for _, number in video_frames],
            "path": [f"{video}_f{number:04d}.jpg" for video, number in video_frames],
        }
    )


def stored_for(rows: pd.DataFrame, image: np.ndarray) -> dict[str, np.ndarray]:
    """What the extraction writes for the rows, given each row's landmarks."""
    return {
        "image": image,
        "path": rows["path"].to_numpy().astype(str),
        "names": landmark_names(),
    }


def test_positions_are_measured_from_the_shoulders_in_torsos():
    rows = frames([("a", 0)])
    joints = Joints(rows, stored_for(rows, body()[None]), "test")

    wrist = JOINTS.index(WRIST)
    # The shoulders' midpoint is (0.5, 0.3) and the torso 0.4 long, so a wrist
    # at (0.5, 0.7) is one torso straight below it.
    assert joints.position[0, wrist] == pytest.approx([0.0, 1.0])
    assert joints.position[0, JOINTS.index(11)] == pytest.approx([-0.25, 0.0])


def test_motion_is_later_minus_earlier_and_a_first_frame_takes_the_next():
    # Stored out of order, as nothing promises a manifest lists frames in time.
    rows = frames([("a", 6), ("a", 0), ("a", 3)])
    image = np.stack([body(0.9), body(0.5), body(0.6)])
    joints = Joints(rows, stored_for(rows, image), "test")

    wrist = JOINTS.index(WRIST)
    step = 0.1 / 0.4  # 0.1 of the image is a quarter of the torso
    moved = joints.motion[:, wrist, 0]
    assert moved[1] == pytest.approx(step)  # frame 0 takes 0 to 3
    assert moved[2] == pytest.approx(step)  # frame 3: 3 minus 0
    assert moved[0] == pytest.approx(3 * step)  # frame 6: 6 minus 3


def test_a_video_of_one_distinct_frame_does_not_move():
    rows = frames([("a", 4), ("a", 4), ("b", 0), ("b", 2)])
    image = np.stack([body(0.5), body(0.5), body(0.5), body(0.7)])
    joints = Joints(rows, stored_for(rows, image), "test")

    assert np.all(joints.motion[:2] == 0)
    assert np.any(joints.motion[2:] != 0)


def test_frames_out_of_line_with_their_joints_are_refused():
    rows = frames([("a", 0), ("a", 1)])
    stored = stored_for(rows, np.stack([body(), body()]))
    stored["path"] = stored["path"][::-1]

    with pytest.raises(RuntimeError, match="not aligned"):
        Joints(rows, stored, "test")


def test_joints_numbered_otherwise_are_refused():
    rows = frames([("a", 0)])
    stored = stored_for(rows, body()[None])
    stored["names"] = stored["names"][::-1]

    with pytest.raises(RuntimeError, match="named"):
        Joints(rows, stored, "test")


def test_a_frame_without_a_person_scores_zero_and_the_others_the_model():
    rows = frames([("a", 0), ("a", 1), ("a", 2), ("a", 3)])
    image = np.stack([body(0.5), body(0.6), body(0.7), body(0.8)])
    image[1] = np.nan  # no person in the second frame
    joints = Joints(rows, stored_for(rows, image), "test")
    torch.manual_seed(0)
    model = JointClassifier(width("motion"), IDLE_LABEL + 1).eval()

    logits = joint_logits(model, joints, rows, "motion")

    assert logits.shape == (4, IDLE_LABEL + 1)
    # The second frame has no joints, and the first and third measure their
    # motion against it; only the last has everything its input needs.
    assert torch.all(logits[:3] == 0)
    with torch.no_grad():
        expected = model(
            torch.as_tensor(pose_train.inputs(joints, np.array([3]), "motion"))
        )
    assert torch.equal(logits[3], expected[0])


def test_a_manifest_reads_the_joints_stored_under_its_name(tmp_path, monkeypatch):
    rows = frames([("a", 0), ("a", 3)])
    image = np.stack([body(0.5), body(0.6)])
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    rows.to_csv(tmp_path / "data" / "manifests" / "split.csv", index=False)
    keypoints = tmp_path / "keypoints"
    keypoints.mkdir()
    np.savez(keypoints / "split.npz", **stored_for(rows, image))
    monkeypatch.setattr(pose_train, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pose_train, "KEYPOINTS_DIR", keypoints)

    loaded = Joints.of_manifest("split.csv")
    built = Joints(rows, stored_for(rows, image), "split.csv")

    assert np.array_equal(loaded.position, built.position)
    assert np.array_equal(loaded.motion, built.motion)
    assert loaded.row_of == built.row_of


def test_a_saved_classifier_scores_as_it_did_when_saved(tmp_path):
    torch.manual_seed(0)
    trained = JointClassifier(width("motion"), IDLE_LABEL + 1)
    trained.mean.fill_(0.3)
    trained.scale.fill_(2.0)
    torch.save(trained.state_dict(), tmp_path / "pose_motion_s0.pt")
    rows = torch.randn(5, width("motion"))

    loaded = load_classifier(tmp_path / "pose_motion_s0.pt", "motion")

    assert not loaded.training
    with torch.no_grad():
        assert torch.equal(loaded(rows), trained.eval()(rows))


def test_a_classifier_of_another_input_is_refused(tmp_path):
    saved = JointClassifier(width("position"), IDLE_LABEL + 1)
    torch.save(saved.state_dict(), tmp_path / "pose_s0.pt")

    with pytest.raises(RuntimeError, match="size mismatch"):
        load_classifier(tmp_path / "pose_s0.pt", "motion")

import numpy as np
import pytest

from gripstream import DatasetSpec, Stream, StreamKind
from gripstream.testing import make_episode


def test_synthetic_episode_shapes() -> None:
    ep = make_episode(num_frames=40, image_size=(32, 48), num_cameras=2, state_dim=6, action_dim=6)
    assert set(ep.stream_names(StreamKind.CAMERA)) == {
        "observation.images.cam0",
        "observation.images.cam1",
    }
    cam = ep.streams["observation.images.cam0"]
    assert cam.data.shape == (40, 32, 48, 3)
    assert cam.data.dtype == np.uint8
    assert ep.streams["observation.state"].data.shape == (40, 6)
    assert ep.streams["action"].data.shape == (40, 6)


def test_synthetic_is_deterministic() -> None:
    a = make_episode(3)
    b = make_episode(3)
    for name in a.streams:
        np.testing.assert_array_equal(a.streams[name].data, b.streams[name].data)


def test_rate_detection() -> None:
    ep = make_episode(num_frames=60, fps=15.0)
    assert ep.streams["action"].rate_hz == pytest.approx(15.0)
    assert ep.duration_s == pytest.approx(59 / 15.0)


def test_stream_validates_lengths() -> None:
    with pytest.raises(ValueError, match="timestamps"):
        Stream("x", StreamKind.STATE, np.zeros((5, 2)), np.arange(4, dtype=np.float64))


def test_stream_rejects_decreasing_timestamps() -> None:
    with pytest.raises(ValueError, match="non-decreasing"):
        Stream("x", StreamKind.STATE, np.zeros((3, 2)), np.array([0.0, 0.2, 0.1]))


def test_dataset_spec_from_episode() -> None:
    spec = DatasetSpec.from_episode("demo", make_episode(image_size=(16, 16)))
    cam = spec.streams["observation.images.cam0"]
    assert cam.shape == (16, 16, 3)
    assert cam.kind is StreamKind.CAMERA

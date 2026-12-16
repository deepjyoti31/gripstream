from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gripstream.ingest import detect_format, open_dataset
from gripstream.ingest.rlds import RLDSReader, parse_example
from gripstream.schema import StreamKind
from gripstream.testing import make_episode

pytest.importorskip("PIL")

from gripstream.testing.rlds_fake import encode_example, write_fake_rlds  # noqa: E402


def test_parse_example_roundtrip() -> None:
    ex = encode_example(
        {"a": np.array([1.5, -2.0], dtype=np.float32), "b": np.array([3, -4, 0]), "c": [b"x", b""]}
    )
    out = parse_example(ex)
    np.testing.assert_array_equal(out["a"], [1.5, -2.0])
    np.testing.assert_array_equal(out["b"], [3, -4, 0])
    assert out["c"] == [b"x", b""]


def test_rlds_reader(tmp_path: Path) -> None:
    write_fake_rlds(tmp_path, num_episodes=3, shards=2)
    assert detect_format(tmp_path) == "rlds"
    r = open_dataset(tmp_path, fps=5.0)
    assert isinstance(r, RLDSReader)
    assert r.name == "fake_rlds"
    assert r.num_episodes == 3
    # TFDS reads shards in order: shard 0 holds episodes 0 and 2, shard 1 holds episode 1
    order = [0, 2, 1]
    for i, ep in enumerate(r):
        src = make_episode(
            order[i], num_frames=10 + order[i], image_size=(16, 16), state_dim=7, action_dim=7
        )
        n = src.streams["action"].num_samples
        assert ep.task == "move the red blob"
        assert ep.metadata["file_path"] == f"ep_{order[i]}.npy"
        assert set(ep.streams) == {
            "observation.images.image",
            "observation.state",
            "action",
            "next.reward",
            "next.done",
        }
        assert ep.streams["action"].kind is StreamKind.ACTION
        np.testing.assert_array_equal(ep.streams["action"].data, src.streams["action"].data)
        np.testing.assert_array_equal(
            ep.streams["observation.images.image"].data, src.streams["observation.images.cam0"].data
        )
        done = ep.streams["next.done"].data
        assert done.shape == (n, 1) and done[-1, 0] == 1 and done[:-1].sum() == 0
        assert ep.streams["action"].rate_hz == pytest.approx(5.0)


def test_missing_split(tmp_path: Path) -> None:
    write_fake_rlds(tmp_path)
    with pytest.raises(FileNotFoundError, match="split"):
        RLDSReader(tmp_path, split="validation")


def test_string_tensor_instruction(tmp_path: Path) -> None:
    """RT-1 era Open X-Embodiment datasets (jaco_play, toto, viola, ...) keep the instruction
    as a string Tensor feature rather than Text."""
    import json

    root = write_fake_rlds(tmp_path, num_episodes=1, shards=1)
    feats = json.loads((root / "features.json").read_text())
    steps = feats["featuresDict"]["features"]["steps"]["sequence"]["feature"]
    steps["featuresDict"]["features"]["language_instruction"] = {
        "pythonClassName": "tensorflow_datasets.core.features.tensor_feature.Tensor",
        "tensor": {"shape": {}, "dtype": "string", "encoding": "none"},
    }
    (root / "features.json").write_text(json.dumps(feats))
    ep = open_dataset(tmp_path).read_episode(0)
    assert ep.task == "move the red blob"

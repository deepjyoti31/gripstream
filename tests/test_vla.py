"""VLA training inputs (M41): action tokenizers, token datasets, prompt formats, recipes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions, pack
from gripstream.testing import make_episode
from gripstream.vla import (
    ActionTokenDataset,
    BinTokenizer,
    Bounds,
    ByteTokenizer,
    VLAInputs,
    action_chunks,
    evaluate,
    list_tokenizers,
    load_tokenizer,
    recipe_mixture,
    recipe_weights,
    save_tokenizer,
)
from gripstream.vla.action_tokens import dct_matrix
from gripstream.vla.dataset import IGNORE

pytest.importorskip("zstandard")


def _smooth_chunks(n: int, t: int = 20, d: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, t)
    f = rng.uniform(0.2, 2.0, (n, 1, d))
    p = rng.uniform(0, 1, (n, 1, d))
    a = rng.uniform(0.2, 3.0, (n, 1, d))
    return np.asarray(a * np.sin(2 * np.pi * (f * x[None, :, None] + p)) + 5.0)


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("vla") / "ds"
    eps = []
    for i in range(4):
        ep = make_episode(i, num_frames=40, image_size=(16, 16), state_dim=3, action_dim=3)
        ep.task = ["pick up the cube", "Open_the drawer"][i % 2]
        eps.append(ep)
    pack(eps, root, PackOptions(codec="ffv1"), name="toy")
    return root


def test_dct_matrix_is_orthonormal() -> None:
    c = dct_matrix(17)
    np.testing.assert_allclose(c @ c.T, np.eye(17), atol=1e-12)
    # DC row is the scaled mean
    x = np.random.default_rng(0).normal(size=17)
    assert (c @ x)[0] == pytest.approx(x.sum() / np.sqrt(17))


def test_bounds() -> None:
    b = Bounds(np.array([0.0, 1.0]), np.array([2.0, 1.0]))  # second dimension is constant
    z = b.normalize([[0.0, 1.0], [2.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(z, [[-1, 0], [1, 0], [0, 0]])
    np.testing.assert_allclose(b.unnormalize(z), [[0, 1], [2, 1], [1, 1]])
    s = Bounds.from_stats({"min": [0, 0], "max": [9, 9], "p01": [1, 2], "p99": [3, 4]})
    np.testing.assert_allclose(s.low, [1, 2])


def test_binning_round_trips_within_half_a_bin() -> None:
    ch = _smooth_chunks(400)
    tok = BinTokenizer.fit(ch, n_bins=64, horizon=20)
    ids = tok.encode(ch[:3])
    assert len(ids) == 3 and all(len(x) == 20 * 4 for x in ids)
    assert max(max(x) for x in ids) < 64 and min(min(x) for x in ids) >= 0
    rep = evaluate(tok, ch)
    assert rep["max_error_in_bins_inside"] <= 0.5 + 1e-9
    assert 0 < rep["fraction_outside_bounds"] < 0.05  # quantile bounds clip the tails
    # malformed sequences decode to the right shape and are flagged
    back = tok.decode([ids[0][:10], ids[0] + [999]])
    assert back.shape == (2, 20, 4) and tok.last_valid == [False, False]


def test_fast_round_trip_and_compression() -> None:
    pytest.importorskip("tokenizers")
    from gripstream.vla import FastTokenizer

    ch = _smooth_chunks(1500)
    tok = FastTokenizer.fit(ch[:1200], scale=10, vocab_size=512)
    rep = evaluate(tok, ch[1200:])
    assert rep["values_per_token"] > 2.0  # smooth chunks compress
    # the error is the rounding of DCT coefficients: at most 1/(2*scale) each, so the RMS
    # error per value is about 1/(scale*sqrt(12)) in normalised units
    assert rep["rmse_normalized"] < 1.5 / (10 * np.sqrt(12))
    finer = FastTokenizer.fit(ch[:1200], scale=50, vocab_size=1024)
    rep2 = evaluate(finer, ch[1200:])
    assert rep2["rmse_normalized"] < rep["rmse_normalized"] / 3
    assert rep2["tokens_mean"] > rep["tokens_mean"]
    # decode of a cut sequence keeps the shape, flagged invalid
    ids = tok.encode(ch[:1])[0]
    out = tok.decode([ids[: len(ids) // 2]])
    assert out.shape == (1, 20, 4) and tok.last_valid == [False]
    tok.decode([ids])
    assert tok.last_valid == [True]
    with pytest.raises(ValueError, match="vocab_size"):
        FastTokenizer.fit(ch[:100], scale=1000, vocab_size=64)


def test_save_load_and_chunks(packed: Path) -> None:
    pytest.importorskip("tokenizers")
    from gripstream.vla import FastTokenizer

    ch = action_chunks(packed, horizon=8)
    assert ch.shape == (4 * 33, 8, 3)
    fast = FastTokenizer.fit(ch, vocab_size=300)
    binned = BinTokenizer.fit(ch, horizon=8)
    save_tokenizer(fast, packed, "action", {"stream": "action"})
    save_tokenizer(binned, packed, "action_bins")
    found = list_tokenizers(packed)
    assert set(found) == {"action", "action_bins"} and found["action"]["dim"] == 3
    assert found["action"]["fitted_on"]["fingerprint"]
    again = load_tokenizer(packed, "action")
    assert again.encode(ch[:5]) == fast.encode(ch[:5])
    np.testing.assert_allclose(again.decode(fast.encode(ch[:5])), fast.decode(fast.encode(ch[:5])))
    assert load_tokenizer(packed, "action_bins").encode(ch[:2]) == binned.encode(ch[:2])
    with pytest.raises(KeyError):
        load_tokenizer(packed, "nope")
    # short episodes still give a chunk (the end repeats the last step)
    long = action_chunks(packed, horizon=100, max_chunks=None)
    assert long.shape == (4, 100, 3)


def test_action_token_dataset(packed: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    src = GsxFrameDataset(packed, chunk_len=8, streams=["observation.state", "action"])
    tok = BinTokenizer.fit(action_chunks(packed, 8), n_bins=32, horizon=8)
    ds = ActionTokenDataset(src, tok)
    item = ds[5]
    assert item["action_tokens"].shape == (24,) and item["action_tokens_mask"].all()
    np.testing.assert_array_equal(item["action_tokens"], tok.encode(item["action"])[0])
    assert len(ds) == len(src) and ds.kinds == src.kinds  # passthrough


@pytest.mark.parametrize("style", ["pi0fast", "openvla"])
def test_vla_inputs(packed: Path, style: str) -> None:
    from gripstream.loader import GsxFrameDataset

    src = GsxFrameDataset(packed, chunk_len=8, streams=["observation.state", "action"])
    tok = BinTokenizer.fit(action_chunks(packed, 8), n_bins=32, horizon=8)
    text = ByteTokenizer(extra=32 + 128)
    ds = VLAInputs(src, tok, text, style=style, max_length=160)
    item = ds[3]
    ids, attn, ar, loss, labels = (
        item[k] for k in ("input_ids", "attention_mask", "ar_mask", "loss_mask", "labels")
    )
    n = int(attn.sum())
    assert not item["truncated"] and ids.shape == (160,)
    assert ids[0] == text.bos_token_id and ids[n - 1] == text.eos_token_id
    prompt = text.decode(list(ids[:n]))
    if style == "pi0fast":
        assert prompt.startswith("Task: pick up the cube, State: ")
        assert "Action: " in prompt and "|" in prompt
        assert not ar[0] and ar[n - 1]  # prefix bidirectional, suffix causal
    else:
        assert prompt.startswith("In: What action should the robot take to pick up the cube?")
        assert ar[:n].all()
    # labels hold exactly the action ids (and the end markers) where the loss is on
    acts = tok.encode(item["action"])[0]
    trained = ids[loss]
    assert list(ds.from_text_ids(list(trained))) == acts
    assert (labels[~loss] == IGNORE).all() and (labels[loss] == ids[loss]).all()
    np.testing.assert_allclose(ds.decode_actions([list(ids[:n])])[0], tok.decode([acts])[0])
    # instructions are lower-cased; pi0-FAST (openpi) also turns "_" into spaces
    other = ds[40]
    want = "open the drawer" if style == "pi0fast" else "open_the drawer"
    assert want in text.decode(list(other["input_ids"][other["attention_mask"]]))
    assert ds.length_stats(16)["max"] <= 160


def test_vla_inputs_truncates_and_checks_vocab(packed: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    src = GsxFrameDataset(packed, chunk_len=8, streams=["observation.state", "action"])
    tok = BinTokenizer.fit(action_chunks(packed, 8), n_bins=32, horizon=8)
    with pytest.raises(ValueError, match="no room"):
        VLAInputs(src, tok, ByteTokenizer(extra=0), style="pi0fast")
    short = VLAInputs(src, tok, ByteTokenizer(extra=200), style="openvla", max_length=20)
    assert short[0]["truncated"] and short[0]["attention_mask"].all()


def test_recipes(tmp_path: Path, packed: Path) -> None:
    w, missing = recipe_weights("oxe_magic_soup", {"viola": 100, "jaco_play": 300, "bridge": 1000})
    # weight x frames: viola 2 x 100, jaco 1 x 300, bridge_orig (as "bridge") 1 x 1000
    assert w == pytest.approx({"viola": 200 / 1500, "jaco_play": 300 / 1500, "bridge": 1000 / 1500})
    assert "kuka" in missing and "bridge_orig" not in missing
    w2, _ = recipe_weights([("a", 1.0), ("b", 3.0)], {"a": 10, "b": 10}, balance=False)
    assert w2 == pytest.approx({"a": 0.25, "b": 0.75})
    with pytest.raises(ValueError):
        recipe_weights([("x", 1.0)], {"a": 1})
    mix: Any = recipe_mixture(
        [("toy", 1.0), ("other", 1.0)],
        {"toy": packed},
        chunk_len=4,
        streams=["observation.state", "action"],
    )
    assert mix.recipe_missing == ["other"] and len(mix) == len(mix.sources[0])
    assert mix[0]["action"].shape == (4, 3)


def test_cli_tokenizer(tmp_path: Path, packed: Path) -> None:
    pytest.importorskip("tokenizers")
    from typer.testing import CliRunner

    from gripstream.cli import app

    r = CliRunner().invoke(
        app,
        ["tokenizer", "fit", str(packed), "--horizon", "8", "--vocab-size", "300", "--name", "cli"],
    )
    assert r.exit_code == 0, r.output
    assert "tokens per 8-step chunk" in " ".join(r.output.split())
    r = CliRunner().invoke(
        app, ["tokenizer", "fit", str(packed), "--kind", "bin", "--horizon", "8", "--name", "b"]
    )
    assert r.exit_code == 0, r.output
    r = CliRunner().invoke(app, ["tokenizer", "list", str(packed)])
    assert "cli" in r.output and "fast" in r.output
    r = CliRunner().invoke(app, ["tokenizer", "eval", str(packed), "--name", "b"])
    rep = json.loads(r.output)
    assert rep["max_error_in_bins_inside"] <= 0.5 + 1e-9

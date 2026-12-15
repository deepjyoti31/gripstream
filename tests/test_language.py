from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app as cli_app
from gripstream.labels import EpisodeLabels, Labels, Segment
from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader, collate
from gripstream.loader.language import (
    EpisodeText,
    LanguageConfig,
    LanguageTable,
    episode_texts,
    to_imperative,
)
from gripstream.testing import make_episode

pytest.importorskip("zstandard")
pytest.importorskip("av")

FPS = 10.0
STEPS = [(0.0, 1.0, "reach for the blob"), (1.0, 2.0, "grasp  the blob"), (2.0, 2.9, "lift it")]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from gripstream.format import PackOptions, pack

    eps = [make_episode(i, num_frames=30, fps=FPS, image_size=(16, 16)) for i in range(3)]
    eps[2].task = None
    out = tmp_path_factory.mktemp("lang") / "d"
    pack(eps, out, PackOptions(profile="random_access"), name="d")
    labels = Labels(out, name="d")
    labels.set(
        0,
        EpisodeLabels(
            index=0,
            caption="The robot picks up the blob.",
            segments=[Segment(a, b, s) for a, b, s in STEPS],
        ),
        save=False,
    )
    labels.set(1, EpisodeLabels(index=1, caption="The robot waves."), save=False)
    labels.save()
    return out


def test_fallback_order_and_steps(dataset: Path) -> None:
    ds = GsxFrameDataset(dataset, streams=["action"], language=["step", "caption", "task"])
    got = [ds[i] for i in range(len(ds))]
    ep0 = [g for g in got if g["episode_index"] == 0]
    assert [g["language"] for g in ep0[:10]] == ["reach for the blob"] * 10
    assert [g["language"] for g in ep0[10:20]] == ["grasp the blob"] * 10  # whitespace cleaned
    assert {g["language"] for g in ep0[20:]} == {"lift it"}  # past the last end: last step
    assert [g["subtask_index"] for g in ep0[::10]] == [0, 1, 2]
    assert ep0[15]["subtask"] == "grasp the blob"
    assert ep0[15]["subtask_progress"] == pytest.approx(0.5)
    ep1 = [g for g in got if g["episode_index"] == 1]
    assert {g["language"] for g in ep1} == {"The robot waves."}
    assert {int(g["subtask_index"]) for g in ep1} == {-1}
    ep2 = [g for g in got if g["episode_index"] == 2]
    assert {g["language"] for g in ep2} == {""}  # no task and no labels: the default
    assert {g["task"] for g in ep0} == {"move the red blob"}  # the task key is unchanged


def test_templates_and_neighbours(dataset: Path) -> None:
    cfg = LanguageConfig(
        instruction=["{task}, now {step} then {next_step}", "{task}"], default="do it"
    )
    ds = GsxFrameDataset(dataset, streams=["action"], language=cfg, episodes=[0, 2])
    assert ds[0]["language"] == "move the red blob, now reach for the blob then grasp the blob"
    assert ds[25]["language"] == "move the red blob"  # last step: no next_step
    assert ds[30]["language"] == "do it"
    table = ds.language
    assert table is not None
    assert table.all_instructions() == {
        "move the red blob, now reach for the blob then grasp the blob",
        "move the red blob, now grasp the blob then lift it",
        "move the red blob",
        "do it",
    }


def test_weights_are_deterministic_and_respected(dataset: Path) -> None:
    cfg = LanguageConfig(instruction=["task", "step"], weights=[0.25, 0.75], seed=3)
    a = GsxFrameDataset(dataset, streams=["action"], language=cfg, episodes=[0])
    b = GsxFrameDataset(dataset, streams=["action"], language=cfg, episodes=[0])
    texts = [a[i]["language"] for i in range(len(a))]
    assert texts == [b[i]["language"] for i in range(len(b))]
    table = a.language
    assert table is not None
    n = 4000
    picks = Counter(table.instruction(0, f, 0.5)[0] for f in range(n))
    assert picks["move the red blob"] / n == pytest.approx(0.25, abs=0.03)
    other = LanguageTable(table.texts, LanguageConfig(["task", "step"], [0.25, 0.75], seed=4))
    assert [other.instruction(0, f, 0.5)[0] for f in range(50)] != [
        table.instruction(0, f, 0.5)[0] for f in range(50)
    ]
    # an episode where only one template applies always gets that one
    assert {table.instruction(1, f, 0.5)[0] for f in range(100)} == {"move the red blob"}


def test_paraphrases(dataset: Path) -> None:
    cfg = LanguageConfig(
        instruction="task", paraphrases={"move the red blob": ["push the red ball", " "]}
    )
    table = LanguageTable(episode_texts(GsxFrameDataset(dataset).ds.manifest), cfg)
    seen = Counter(table.instruction(0, f, 0.0)[0] for f in range(2000))
    assert set(seen) == {"move the red blob", "push the red ball"}
    assert seen["push the red ball"] / 2000 == pytest.approx(0.5, abs=0.05)
    assert "push the red ball" in table.all_instructions()


def test_tokens_and_embeddings(dataset: Path) -> None:
    def tok(text: str) -> list[int]:
        return [ord(c) for c in text]

    cfg = LanguageConfig(
        instruction=["step", "task"],
        tokenizer=tok,
        max_length=8,
        embed=lambda texts: np.array([[len(t), t.count(" ")] for t in texts]),
    )
    ds = GsxFrameDataset(dataset, streams=["action"], language=cfg, episodes=[0, 1])
    s = ds[0]
    assert s["language_tokens"].dtype == np.int64 and s["language_tokens"].shape == (8,)
    assert s["language_tokens"].tolist() == [ord(c) for c in "reach fo"]  # cut at max_length
    assert s["language_mask"].all()
    assert s["language_embedding"].tolist() == [18.0, 3.0]
    assert s["language_embedding"].dtype == np.float32
    # the table keeps no callables, so it pickles for spawn workers
    assert ds.language is not None and ds.language.config.tokenizer is None
    pickle.loads(pickle.dumps(ds))

    class HFTok:  # the parts of a Hugging Face tokenizer the table uses
        pad_token_id = 7

        def __call__(self, texts: list[str]) -> dict[str, list[list[int]]]:
            return {"input_ids": [[1, *range(10, 10 + len(t.split()))] for t in texts]}

    left = LanguageConfig(instruction="task", tokenizer=HFTok(), padding_side="left")
    t = LanguageTable(episode_texts(ds.ds.manifest), left).sample(0, 0, 0.0)
    assert t["language_tokens"].tolist()[-5:] == [1, 10, 11, 12, 13]
    assert t["language_tokens"].tolist()[:3] == [7, 7, 7]
    assert t["language_mask"].sum() == 5 and t["language_mask"][-1]

    vecs = {"move the red blob": [1.0, 2.0, 3.0]}
    with pytest.raises(KeyError, match="no embedding"):
        LanguageTable(episode_texts(ds.ds.manifest), LanguageConfig("task", embed=vecs))
    texts = [EpisodeText(task="move the red blob")]
    table = LanguageTable(texts, LanguageConfig("task", embed=vecs))
    assert table.sample(0, 0, 0.0)["language_embedding"].tolist() == [1.0, 2.0, 3.0]


def test_bad_configs() -> None:
    texts = [EpisodeText(task="a")]
    with pytest.raises(ValueError, match="unknown field"):
        LanguageTable(texts, LanguageConfig("{goal}"))
    with pytest.raises(ValueError, match="names no field"):
        LanguageTable(texts, LanguageConfig("pick it up"))
    with pytest.raises(ValueError, match="one non-negative number per template"):
        LanguageTable(texts, LanguageConfig(["task", "step"], weights=[1.0]))
    with pytest.raises(ValueError, match="padding_side"):
        LanguageTable(texts, LanguageConfig("task", padding_side="middle"))
    with pytest.raises(TypeError):
        LanguageConfig.coerce(3)  # type: ignore[arg-type]
    assert LanguageConfig.coerce(True).instruction == ("task", "caption", "step")


def test_labels_sources(dataset: Path, tmp_path: Path) -> None:
    no_labels = LanguageConfig("step", labels=False)
    off = GsxFrameDataset(dataset, streams=["action"], language=no_labels)
    assert {off[i]["language"] for i in range(len(off))} == {""}
    other = Labels(tmp_path)
    other.set(2, EpisodeLabels(caption="Elsewhere."))
    ds = GsxFrameDataset(
        dataset, streams=["action"], language=LanguageConfig("caption", labels=tmp_path)
    )
    assert ds[60]["language"] == "Elsewhere." and ds[0]["language"] == ""
    ds = GsxFrameDataset(
        dataset, streams=["action"], language=LanguageConfig("caption", labels=other)
    )
    assert ds[60]["language"] == "Elsewhere."


def test_batches_numpy_torch_and_mixture(dataset: Path) -> None:
    lang = LanguageConfig(["step", "task"], tokenizer=lambda t: [len(t)], max_length=4)
    ds = GsxFrameDataset(dataset, streams=["action"], language=lang, chunk_len=4)
    with NumpyLoader(ds, batch_size=6, shuffle=None, num_workers=1) as loader:
        batch = next(iter(loader))
    assert batch["language"][:2] == ["reach for the blob"] * 2
    assert batch["language_tokens"].shape == (6, 4)
    assert batch["subtask_index"].tolist() == [0] * 6
    mix = MixtureDataset([ds, GsxFrameDataset(dataset, streams=["action"], chunk_len=4)])
    assert "language" in mix.text_keys and "language" not in mix.specs
    a, b = mix[0], mix[len(ds)]
    assert a["language"] == "reach for the blob" and b["language"] == ""
    assert b["language_tokens_present"] == np.False_
    out = collate([a, b])
    assert out["language"] == ["reach for the blob", ""]

    torch = pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    tds = GsxTorchDataset(dataset, streams=["action"], language=lang)
    loader = make_dataloader(tds, batch_size=4, shuffle=None, num_workers=1)
    tb = next(iter(loader))
    assert tb["language"] == ["reach for the blob"] * 4
    assert isinstance(tb["language_tokens"], torch.Tensor) and tb["language_tokens"].shape == (4, 4)


def test_lerobot_adapter_language(dataset: Path) -> None:
    pytest.importorskip("torch")
    from gripstream.integrations.lerobot import LeRobotAdapter

    cfg = SimpleNamespace(
        observation_delta_indices=None,
        action_delta_indices=[0, 1],
        reward_delta_indices=None,
        input_features={"observation.joints": None},
        output_features={"action": None},
    )
    a = LeRobotAdapter(dataset, rename_map={"observation.state": "observation.joints"})
    item = a.dataset(cfg, language=["step", "task"])[12]
    assert item["task"] == "grasp the blob" and item["dataset_task"] == "move the red blob"
    assert "observation.joints" in item
    plain = a.dataset(cfg)[12]
    assert plain["task"] == "move the red blob" and "dataset_task" not in plain


def test_remote_labels(dataset: Path) -> None:
    pytest.importorskip("fsspec")
    pytest.importorskip("aiohttp")
    from gripstream.testing.http_server import serve_directory

    with serve_directory(dataset.parent) as server:
        ds = GsxFrameDataset(
            f"{server.url}/{dataset.name}",
            streams=["action"],
            language="step",
            cache_dir=dataset.parent / "cache",
        )
        assert ds[0]["language"] == "reach for the blob"


def test_coverage_and_cli(dataset: Path) -> None:
    ds = GsxFrameDataset(dataset, streams=["action"], language=["step", "task"])
    assert ds.language is not None
    rep = ds.language.coverage(lambda p: ds.ds.timestamps(p, "action"))
    assert rep["episodes"] == 3 and rep["with_task"] == 2 and rep["with_caption"] == 2
    assert rep["with_steps"] == 1 and rep["frames"] == 90 and rep["frames_with_default"] == 30
    assert rep["instructions"]["move the red blob"] == 30
    args = ["instructions", str(dataset), "-i", "step", "-i", "task", "-e", "0"]
    r = CliRunner().invoke(cli_app, args)
    assert r.exit_code == 0, r.output
    assert "reach for the blob" in r.output and "1 of 3" in r.output
    r = CliRunner().invoke(cli_app, [*args, "--imperative", "--weights", "1,1"])
    assert r.exit_code == 0, r.output
    r = CliRunner().invoke(cli_app, ["instructions", str(dataset), "-i", "{goal}"])
    assert r.exit_code != 0


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("moves towards the pink brick", "move towards the pink brick"),
        ("grasps the pink brick", "grasp the pink brick"),
        (
            "The robot picks up the pink LEGO brick and places it in the box.",
            "pick up the pink LEGO brick and place it in the box.",
        ),
        (
            "The robot arm reaches for the cup, lifts it and then pours",
            "reach for the cup, lift it and then pour",
        ),
        ("carries the box", "carry the box"),
        ("pushes the T block", "push the T block"),
        ("goes home", "go home"),
        ("picks up cups and plates", "pick up cups and plates"),  # nouns stay plural
        ("stacks blocks and cups on the tray", "stack blocks and cups on the tray"),
        ("is idle", "is idle"),
        ("Pick up the cube", "Pick up the cube"),
    ],
)
def test_to_imperative(text: str, want: str) -> None:
    assert to_imperative(text) == want


def test_imperative_option(dataset: Path) -> None:
    cfg = LanguageConfig(["step", "caption"], imperative=True)
    ds = GsxFrameDataset(dataset, streams=["action"], language=cfg)
    assert ds[0]["language"] == "reach for the blob"
    assert ds[30]["language"] == "wave."  # "The robot waves." as a command
    assert ds[60]["language"] == ""

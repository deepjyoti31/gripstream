"""Open X-Embodiment mixture recipes as `MixtureDataset`s of packed datasets.

A recipe is a list of (dataset name, weight). As in Octo and OpenVLA, a dataset's sampling
share is its weight times its number of frames (`balance=True`), so a weight of 1.0 samples
frames uniformly across datasets and 2.0 doubles a dataset's share. Names are the RLDS names
of the Open X-Embodiment bucket, which `gripstream pack` keeps as the dataset name.

    from gripstream.vla import recipe_mixture

    roots = {"austin_buds_dataset_converted_externally_to_rlds": "data/buds", "viola": "data/viola"}
    mix = recipe_mixture("oxe_magic_soup", roots, chunk_len=10, language=True)
    # pair it with a MixtureSampler; missing recipe datasets are listed in mix.recipe_missing

The "oxe_magic_soup" and "oxe_magic_soup_plus_minus" weights are OpenVLA's
(`prismatic/vla/datasets/rlds/oxe/mixtures.py`, MIT licence). Pass your own list for any other
mix. With `mappings` (M36 `SpaceMapping`s by dataset name) every source is wrapped in a
`SharedSpaceDataset`, so actions and states of all robots come out in one layout.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RECIPES: dict[str, list[tuple[str, float]]] = {
    "oxe_magic_soup": [
        ("fractal20220817_data", 0.54087122203),
        ("kuka", 0.8341046294),
        ("bridge_orig", 1.0),
        ("taco_play", 2.0),
        ("jaco_play", 1.0),
        ("berkeley_cable_routing", 1.0),
        ("roboturk", 2.0),
        ("viola", 2.0),
        ("berkeley_autolab_ur5", 2.0),
        ("toto", 1.0),
        ("language_table", 0.1),
        ("stanford_hydra_dataset_converted_externally_to_rlds", 2.0),
        ("austin_buds_dataset_converted_externally_to_rlds", 1.0),
        ("nyu_franka_play_dataset_converted_externally_to_rlds", 3.0),
        ("furniture_bench_dataset_converted_externally_to_rlds", 0.1),
        ("ucsd_kitchen_dataset_converted_externally_to_rlds", 2.0),
        ("austin_sailor_dataset_converted_externally_to_rlds", 1.0),
        ("austin_sirius_dataset_converted_externally_to_rlds", 1.0),
        ("dlr_edan_shared_control_converted_externally_to_rlds", 1.0),
        ("iamlab_cmu_pickup_insert_converted_externally_to_rlds", 1.0),
        ("utaustin_mutex", 1.0),
        ("berkeley_fanuc_manipulation", 2.0),
        ("cmu_stretch", 1.0),
    ],
    "oxe_magic_soup_plus_minus": [
        ("fractal20220817_data", 1.0),
        ("kuka", 0.8341046294),
        ("bridge_orig", 1.0),
        ("taco_play", 2.0),
        ("jaco_play", 1.0),
        ("berkeley_cable_routing", 1.0),
        ("roboturk", 2.0),
        ("viola", 2.0),
        ("berkeley_autolab_ur5", 2.0),
        ("toto", 1.0),
        ("stanford_hydra_dataset_converted_externally_to_rlds", 2.0),
        ("austin_buds_dataset_converted_externally_to_rlds", 1.0),
        ("nyu_franka_play_dataset_converted_externally_to_rlds", 3.0),
        ("furniture_bench_dataset_converted_externally_to_rlds", 0.1),
        ("ucsd_kitchen_dataset_converted_externally_to_rlds", 2.0),
        ("austin_sailor_dataset_converted_externally_to_rlds", 1.0),
        ("austin_sirius_dataset_converted_externally_to_rlds", 1.0),
        ("dlr_edan_shared_control_converted_externally_to_rlds", 1.0),
        ("iamlab_cmu_pickup_insert_converted_externally_to_rlds", 1.0),
        ("utaustin_mutex", 1.0),
        ("berkeley_fanuc_manipulation", 2.0),
        ("cmu_stretch", 1.0),
        ("bc_z", 0.2),
        ("fmb_dataset", 1.0),
        ("dobbe", 0.2),
    ],
}

# names the bucket and OpenVLA use for the same data
ALIASES = {"bridge_orig": ("bridge", "bridge_oxe"), "fmb_dataset": ("fmb",)}


def _recipe(recipe: str | Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    if isinstance(recipe, str):
        if recipe not in RECIPES:
            raise KeyError(f"unknown recipe {recipe!r}; known: {sorted(RECIPES)}")
        return list(RECIPES[recipe])
    return [(str(n), float(w)) for n, w in recipe]


def _frames(root: str | Path) -> int:
    m = json.loads((Path(root) / "manifest.json").read_text())
    return int(m["num_frames"])


def _match(name: str, roots: Mapping[str, Any]) -> str | None:
    for cand in (name, *ALIASES.get(name, ())):
        if cand in roots:
            return cand
    return None


def recipe_weights(
    recipe: str | Sequence[tuple[str, float]],
    frames: Mapping[str, int],
    balance: bool = True,
) -> tuple[dict[str, float], list[str]]:
    """({dataset: sampling share}, recipe datasets not in `frames`). Shares sum to 1."""
    raw: dict[str, float] = {}
    missing = []
    for name, w in _recipe(recipe):
        got = _match(name, frames)
        if got is None:
            missing.append(name)
            continue
        if w > 0:
            raw[got] = w * (frames[got] if balance else 1.0)
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("none of the recipe's datasets are available")
    return {k: v / total for k, v in raw.items()}, missing


def recipe_mixture(
    recipe: str | Sequence[tuple[str, float]],
    roots: Mapping[str, str | Path],
    balance: bool = True,
    mappings: Mapping[str, Any] | None = None,
    shared_kwargs: Mapping[str, Any] | None = None,
    key_maps: Mapping[str, Mapping[str, str | None]] | None = None,
    image_size: tuple[int, int] | None = None,
    **dataset_kwargs: Any,
) -> Any:
    """A `MixtureDataset` of the recipe's datasets found in `roots` ({name: packed folder}).

    dataset_kwargs: passed to every `GsxFrameDataset` (chunk_len, language, image_size, ...).
    mappings: {name: SpaceMapping} to put every robot in one M36 layout (`shared_kwargs` go to
        `SharedSpaceDataset`, for example action_mode and normalize).
    key_maps: {name: key map} to rename cameras to common keys.
    The result has `recipe_weights` ({name: share}) and `recipe_missing` (names not found).
    """
    from gripstream.loader import GsxFrameDataset, MixtureDataset

    frames = {name: _frames(root) for name, root in roots.items()}
    weights, missing = recipe_weights(recipe, frames, balance)
    names = list(weights)
    sources = []
    for name in names:
        kw = dict(dataset_kwargs)
        ds: Any
        if mappings is not None and name in mappings:
            m = mappings[name]
            ds = GsxFrameDataset(roots[name], **kw)
            from gripstream.spaces import SharedSpaceDataset

            ds = SharedSpaceDataset(ds, m, **dict(shared_kwargs or {}))
        else:
            ds = GsxFrameDataset(roots[name], **kw)
        sources.append(ds)
    maps = [dict((key_maps or {}).get(n, {})) for n in names]
    mix = MixtureDataset(
        sources, weights=[weights[n] for n in names], key_maps=maps, image_size=image_size
    )
    mix.recipe_weights = weights
    mix.recipe_missing = missing
    mix.recipe_names = names
    return mix

"""M36 check: four robots in one shared end-effector layout.

    python benchmarks/m36_action_spaces.py --data ../data

Needs, next to gripstream: `mujoco` and `gym-aloha` (ALOHA's own MuJoCo model), and
`lerobot` with `placo` (LeRobot's SO-101 kinematics) for the reference poses. Expects these
packed datasets under `--data` (see the guide for the pack commands):

    aloha_sim_gsx  lerobot/aloha_sim_transfer_cube_human  bimanual ViperX 300, joints (rad)
    so101_gsx      lerobot/svla_so101_pickplace           SO-101, joints in degrees
    lift_gsx       robomimic lift (ph, low_dim)           Panda, recorded EE pos + quat
    buds_gsx       OXE austin_buds (RLDS, Franka)          recorded EE as a 4x4 matrix

and `urdf/so101_nomesh.urdf` (TheRobotStudio's SO-101 URDF without meshes) for LeRobot's
kinematics. For each dataset it reports:

- the largest difference between the shared layout's end-effector pose (position, and the
  rotation matrix rebuilt from rot6d) and the source's own: MuJoCo forward kinematics of the
  ALOHA scene, LeRobot's `RobotKinematics` (placo) for SO-101, the recorded pose for
  robomimic and austin_buds (M36 target: within 1e-5)
- the round trip `to_source(state_to_shared(x))` over every mapped copy and rotation
  column: how many values come back bit-exact (a quaternion counts when it comes back as
  the same rotation with the other sign, since `to_source` gives w >= 0), from the mapping's
  float64 vectors and from the float32 vectors samples hold
- then all four mix in one `MixtureDataset` (per-robot `mean_std` normalisation, relative
  actions) and a few batches are drawn: shapes, masks and per-robot mean and std.

Results go to `benchmarks/results/m36_action_spaces.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import GsxDataset
from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader
from gripstream.spaces import Layout, SharedSpaceDataset, SpaceMapping, to_matrix

HERE = Path(__file__).resolve().parent
LAYOUT = Layout.ee(arms=2, rotation="rot6d", gripper=True, joints=7)
DEG = math.pi / 180


def arm(
    prefix: str, stream: str, cols: list[int], chain: str, grip: int, scale: float = 1.0
) -> dict[str, Any]:
    fk = {"type": "fk", "stream": stream, "columns": cols, "chain": chain, "scale": scale}
    return {
        f"{prefix}.pos": {**fk, "part": "pos"},
        f"{prefix}.rot": {**fk, "part": "rot"},
        f"{prefix}.gripper": {"type": "copy", "stream": stream, "columns": [grip]},
        f"{prefix}.joints": {"type": "copy", "stream": stream, "columns": cols, "scale": scale},
    }


def mappings() -> dict[str, SpaceMapping]:
    st, ac = "observation.state", "action"
    aloha = {
        **arm("arm0", st, list(range(6)), "aloha_left", 6),
        **arm("arm1", st, list(range(7, 13)), "aloha_right", 13),
    }
    aloha_act = {
        **arm("arm0", ac, list(range(6)), "aloha_left", 6),
        **arm("arm1", ac, list(range(7, 13)), "aloha_right", 13),
    }
    so = arm("arm0", st, list(range(5)), "so101", 5, DEG)
    so_act = arm("arm0", ac, list(range(5)), "so101", 5, DEG)
    lift_state = {
        "arm0.pos": {"type": "copy", "stream": "observation.robot0_eef_pos", "columns": [0, 1, 2]},
        "arm0.rot": {
            "type": "rotation",
            "stream": "observation.robot0_eef_quat",
            "columns": [0, 1, 2, 3],
            "format": "quat_xyzw",
        },
        "arm0.gripper": {
            "type": "copy",
            "stream": "observation.robot0_gripper_qpos",
            "columns": [0],
        },
        "arm0.joints": {
            "type": "copy",
            "stream": "observation.robot0_joint_pos",
            "columns": list(range(7)),
        },
    }
    # robosuite OSC_POSE: actions in [-1, 1] scaled to 0.05 m and 0.5 rad, world-frame deltas
    lift_action = {
        "arm0.pos": {"type": "copy", "stream": ac, "columns": [0, 1, 2], "scale": 0.05},
        "arm0.rot": {
            "type": "rotation",
            "stream": ac,
            "columns": [3, 4, 5],
            "format": "axis_angle",
            "scale": 0.5,
        },
        "arm0.gripper": {"type": "copy", "stream": ac, "columns": [6]},
    }
    mat = {"type": "pose_matrix", "stream": st, "columns": list(range(8, 24)), "order": "col"}
    buds_state = {
        "arm0.pos": {**mat, "part": "pos"},
        "arm0.rot": {**mat, "part": "rot"},
        "arm0.gripper": {"type": "copy", "stream": st, "columns": [7]},
        "arm0.joints": {"type": "copy", "stream": st, "columns": list(range(7))},
    }
    # the RLDS card says "6x end effector delta pose" without units or frame: only the
    # gripper is mapped; the pose columns stay masked rather than guessed
    buds_action = {"arm0.gripper": {"type": "copy", "stream": ac, "columns": [6]}}
    return {
        "aloha": SpaceMapping(LAYOUT, aloha, aloha_act, name="aloha"),
        "so101": SpaceMapping(LAYOUT, so, so_act, name="so101"),
        "lift": SpaceMapping(
            LAYOUT,
            lift_state,
            lift_action,
            {"arm0.pos": "delta", "arm0.rot": "delta", "arm0.gripper": "absolute"},
            name="robomimic_lift",
        ),
        "buds": SpaceMapping(LAYOUT, buds_state, buds_action, name="austin_buds"),
    }


def reference_poses(
    name: str, ds: GsxDataset, ep: int, data_dir: Path
) -> list[tuple[str, Any, Any]]:
    """(component prefix, positions (N, 3), rotation matrices (N, 3, 3)) from the source."""
    if name == "aloha":
        import gym_aloha
        import mujoco

        xml = Path(gym_aloha.__file__).parent / "assets" / "bimanual_viperx_transfer_cube.xml"
        m = mujoco.MjModel.from_xml_path(str(xml))
        d = mujoco.MjData(m)
        q = ds.read(ep, "observation.state").astype(np.float64)
        out = []
        for a, side, cols in (("arm0", "left", range(6)), ("arm1", "right", range(7, 13))):
            names = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
            adr = [m.joint(f"vx300s_{side}/{n}").qposadr[0] for n in names]
            site = m.site(f"cali_{side}_site1").id
            pos, mats = [], []
            for row in q:
                d.qpos[:] = 0
                d.qpos[adr] = row[list(cols)]
                mujoco.mj_kinematics(m, d)
                pos.append(d.site_xpos[site].copy())
                mats.append(d.site_xmat[site].reshape(3, 3).copy())
            out.append((a, np.array(pos), np.array(mats)))
        return out
    if name == "so101":
        from lerobot.model.kinematics import RobotKinematics

        k = RobotKinematics(
            str(data_dir / "urdf" / "so101_nomesh.urdf"),
            "gripper_frame_link",
            ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        )
        q = ds.read(ep, "observation.state").astype(np.float64)
        t = np.array([k.forward_kinematics(row) for row in q])
        return [("arm0", t[:, :3, 3], t[:, :3, :3])]
    if name == "lift":
        p = ds.read(ep, "observation.robot0_eef_pos").astype(np.float64)
        qx = ds.read(ep, "observation.robot0_eef_quat").astype(np.float64)
        from scipy.spatial.transform import Rotation

        return [("arm0", p, Rotation.from_quat(qx).as_matrix())]
    s = ds.read(ep, "observation.state").astype(np.float64)
    t = s[:, 8:24].reshape(-1, 4, 4).transpose(0, 2, 1)
    return [("arm0", t[:, :3, 3], t[:, :3, :3])]


def check(
    name: str, root: Path, mapping: SpaceMapping, data_dir: Path, episodes: int
) -> dict[str, Any]:
    ds = GsxDataset(root)
    pos_err = rot_err = 0.0
    rt64 = {"values": 0, "exact": 0, "sign_flipped_quaternions": 0}
    rt32 = {"values": 0, "exact": 0, "sign_flipped_quaternions": 0}
    rows = 0
    for ep in range(min(episodes, len(ds.episodes))):
        data = {s: ds.read(ep, s) for s in mapping.streams if s in ds.manifest["streams"]}
        shared = mapping.state_to_shared(data).astype(np.float32)  # as samples store it
        for prefix, p_ref, r_ref in reference_poses(name, ds, ep, data_dir):
            sl_p = LAYOUT.slices[f"{prefix}.pos"]
            sl_r = LAYOUT.slices[f"{prefix}.rot"]
            pos_err = max(pos_err, float(np.abs(shared[:, sl_p] - p_ref).max()))
            r = to_matrix(shared[:, sl_r], "rot6d")
            rot_err = max(rot_err, float(np.abs(r - r_ref).max()))
        for vec, counts in ((mapping.state_to_shared(data), rt64), (shared, rt32)):
            back = mapping.to_source("state", vec)
            for stream, arr in back.items():
                known = ~np.isnan(arr)
                src = np.asarray(data[stream], dtype=np.float32).reshape(arr.shape[0], -1)
                src = src[:, : arr.shape[1]]
                got = arr.astype(np.float32)
                same = got == src
                quat = [
                    s
                    for s in mapping.state.values()
                    if s.stream == stream and s.format and s.format.startswith("quat")
                ]
                for s_ in quat:  # q and -q are the same rotation; to_source gives w >= 0
                    c = s_.columns
                    flip = (-got[:, c] == src[:, c]).all(1) & ~same[:, c].all(1)
                    same[np.ix_(flip, c)] = True
                    counts["sign_flipped_quaternions"] += int(flip.sum())
                counts["exact"] += int(same[known].sum())
                counts["values"] += int(known.sum())
        rows += shared.shape[0]
    return {
        "episodes": min(episodes, len(ds.episodes)),
        "rows": rows,
        "ee_position_max_abs_diff_m": pos_err,
        "ee_rotation_matrix_max_abs_diff": rot_err,
        "round_trip_float64": rt64,
        "round_trip_from_float32_samples": rt32,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("../data"))
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m36_action_spaces.json")
    args = ap.parse_args()
    roots = {
        k: args.data / f"{k if k != 'aloha' else 'aloha_sim'}_gsx"
        for k in ("aloha", "so101", "lift", "buds")
    }
    maps = mappings()
    results: dict[str, Any] = {"layout": LAYOUT.to_dict(), "datasets": {}}
    for name, m in maps.items():
        r = check(name, roots[name], m, args.data, args.episodes)
        results["datasets"][name] = r
        print(f"{name}: {json.dumps(r)}", flush=True)
        m.save(args.out.parent / f"m36_mapping_{name}.json")

    cams = {
        "aloha": {"observation.images.top": "observation.image"},
        "so101": {"observation.images.up": "observation.image"},
        "lift": {},
        "buds": {"observation.images.image": "observation.image"},
    }
    sources = []
    for name, m in maps.items():
        streams = m.streams + [c for c in cams[name]]
        fps = float(GsxDataset(roots[name]).manifest["streams"][m.streams[0]]["rate_hz"])
        obs = [-1 / fps, 0.0]
        state_streams = sorted({s.stream for s in m.state.values()})
        delta = {s: obs for s in state_streams}
        src = GsxFrameDataset(
            roots[name],
            streams=streams,
            delta_timestamps=delta,
            chunk_len=8 if "action" in streams else None,
            image_dtype="uint8",
        )
        sources.append(
            SharedSpaceDataset(
                src, m, action_mode="relative", normalize="mean_std", rename=cams[name]
            )
        )
    mix = MixtureDataset(sources, image_size=(96, 96))
    seen: dict[int, list[Any]] = {}
    with NumpyLoader(mix, batch_size=32, num_workers=2, shuffle="global") as loader:
        for b, batch in enumerate(loader):
            if b == 0:
                results["batch_shapes"] = {
                    k: list(np.shape(v)) for k, v in batch.items() if not isinstance(v, list)
                }
            for d in np.unique(batch["dataset_index"]):
                sel = batch["dataset_index"] == d
                seen.setdefault(int(d), []).append(batch["action"][sel])
            if b + 1 >= args.batches:
                break
    per = {}
    for d, chunks in seen.items():
        a = np.concatenate(chunks).reshape(-1, LAYOUT.size)
        mask = sources[d].mapping.action_mask
        per[sources[d].mapping.name] = {
            "samples": int(sum(len(c) for c in chunks)),
            "action_dims": int(mask.sum()),
            "masked_dims_all_zero": bool((a[:, ~mask] == 0).all()),
            "mean_abs_mean": round(float(np.abs(a[:, mask].mean(0)).mean()), 3),
            "mean_std": round(float(a[:, mask].std(0).mean()), 3),
        }
    results["mixture"] = per
    print(json.dumps(results["batch_shapes"]))
    print(json.dumps(per, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

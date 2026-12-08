import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def export_mhr_motion(human_dir, output):
    config_path = Path(__file__).resolve().parents[2] / "configs/ik/human/mhr.json"
    config = json.loads(config_path.read_text())
    if config["units"] != "m":
        raise ValueError("Convert human keypoints to metres before retargeting")
    native = np.load(human_dir / "mhr_native.npz")
    raw = np.load(human_dir / "trajectory_keypoints.npz")
    palm = np.repeat(np.eye(4)[None], len(native["frame_indices"]), axis=0)
    palm[:, :3, :3] = Rotation.from_quat(
        raw[config["palm_pose_key"]][:, [4, 5, 6, 3]]
    ).as_matrix()
    palm[:, :3, 3] = raw[config["palm_pose_key"]][:, :3]
    local = np.einsum(
        "tji,tkj->tki",
        palm[:, :3, :3],
        native[config["world_keypoints_key"]] - palm[:, None, :3, 3],
    )
    names = config["keypoint_names"]
    if len(names) != local.shape[1] or len(set(names)) != len(names):
        raise ValueError("Human config must name each source keypoint exactly once")
    recovered = np.einsum("tij,tkj->tki", palm[:, :3, :3], local)
    np.testing.assert_allclose(
        recovered + palm[:, None, :3, 3],
        native[config["world_keypoints_key"]],
        atol=1e-7,
    )
    contacts = np.load(human_dir / "ik_segment_contacts.npz")
    np.testing.assert_array_equal(contacts["frame_indices"], native["frame_indices"])
    info = json.loads((human_dir.parent / "task_info.json").read_text())
    hz = float(info.get("source_fps", 400))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "hand_motion.npz",
        version=2,
        human_config=json.dumps(config, sort_keys=True),
        frequency=hz,
        frame_indices=native["frame_indices"],
        time=(native["frame_indices"] - native["frame_indices"][0]) / hz,
        palm_pose=palm,
        keypoints_local=local,
        keypoint_names=names,
        object_pose=raw["qpos_obj_right"],
        world_from_capture=native["world_from_capture"],
        contact_names=contacts["names"],
        contact=contacts["contact"]
        & (contacts["distance"] <= 0.003)
        & np.isfinite(contacts["distance"]),
        contact_world=contacts["world"],
        contact_distance=contacts["distance"],
    )
    (output / "motion_source.json").write_text(
        json.dumps(
            dict(
                source=str(human_dir.resolve()),
                frames=len(local),
                frequency=hz,
                skeleton="wrist plus four points per named digit; metres in anatomical palm axes",
                wrist="MHR root origin; +Z towards middle MCP; +Y towards index side",
                object="World pose and physical size are not scaled with the hand",
            ),
            indent=2,
        )
        + "\n"
    )

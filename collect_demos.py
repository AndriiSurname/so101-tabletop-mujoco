import argparse
import shutil
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import env

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def solve_ik_step(world: env._World, site_id: int, target_pos: np.ndarray, gripper_val: float) -> np.ndarray:
    mujoco.mj_forward(world.model, world.data)
    cur_pos = world.data.site_xpos[site_id].copy()
    err = target_pos - cur_pos

    jacp = np.zeros((3, world.model.nv))
    mujoco.mj_jacSite(world.model, world.data, jacp, None, site_id)
    dof_ids = [world.model.joint(name).dofadr[0] for name in env.JOINTS[:5]]
    J = jacp[:, dof_ids]

    lam = 0.04
    dq_rad = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(3), err)
    dq_deg = np.clip(np.rad2deg(dq_rad), -10.0, 10.0)

    cur_deg = world.joint_state()
    cmd = cur_deg.copy()
    cmd[:5] = cur_deg[:5] + dq_deg
    cmd[3] = np.clip(cmd[3], 35.0, 95.0)
    cmd[5] = gripper_val
    return cmd


def move_to(
    sim_env: env.SO101Env,
    site_id: int,
    target_pos: np.ndarray,
    gripper_val: float,
    max_steps: int = 60,
    tol: float = 0.008,
    trajectory: list | None = None,
):
    world = sim_env._ensure_world()
    obs = sim_env._obs(world)
    for _ in range(max_steps):
        action = solve_ik_step(world, site_id, target_pos, gripper_val)
        if trajectory is not None:
            trajectory.append((obs["agent_pos"].copy(), action.copy(), obs["pixels"]["wrist"].copy()))
        obs, _, _, _, _ = sim_env.step(action)
        if np.linalg.norm(target_pos - world.data.site_xpos[site_id]) < tol:
            break
    return obs


def hold_gripper(
    sim_env: env.SO101Env,
    gripper_val: float,
    steps: int = 15,
    trajectory: list | None = None,
):
    world = sim_env._ensure_world()
    obs = sim_env._obs(world)
    base_joints = obs["agent_pos"].copy()
    for _ in range(steps):
        action = base_joints.copy()
        action[5] = gripper_val
        if trajectory is not None:
            trajectory.append((obs["agent_pos"].copy(), action.copy(), obs["pixels"]["wrist"].copy()))
        obs, _, _, _, _ = sim_env.step(action)
    return obs


def move_joints(
    sim_env: env.SO101Env,
    target_joints: np.ndarray,
    steps: int = 15,
    trajectory: list | None = None,
):
    world = sim_env._ensure_world()
    obs = sim_env._obs(world)
    start = obs["agent_pos"].copy()
    for i in range(1, steps + 1):
        alpha = i / steps
        action = (1.0 - alpha) * start + alpha * target_joints
        if trajectory is not None:
            trajectory.append((obs["agent_pos"].copy(), action.copy(), obs["pixels"]["wrist"].copy()))
        obs, _, _, _, _ = sim_env.step(action)
    return obs


def scan_from_home(sim_env: env.SO101Env, trajectory: list | None = None, sweep_deg: float = 25.0):
    home = np.array(env.HOME, dtype=np.float32)
    left = home.copy()
    left[0] = home[0] - sweep_deg
    right = home.copy()
    right[0] = home[0] + sweep_deg

    obs = move_joints(sim_env, home, steps=16, trajectory=trajectory)
    obs = move_joints(sim_env, left, steps=14, trajectory=trajectory)
    obs = move_joints(sim_env, right, steps=20, trajectory=trajectory)
    obs = move_joints(sim_env, home, steps=14, trajectory=trajectory)
    return obs


def set_body_xy(world: env._World, body_name: str, xy: np.ndarray, z: float = 0.02):
    body_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    jnt_adr = world.model.body_jntadr[body_id]
    if jnt_adr >= 0 and world.model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE:
        qpos_adr = world.model.jnt_qposadr[jnt_adr]
        world.data.qpos[qpos_adr : qpos_adr + 2] = xy
        world.data.qpos[qpos_adr + 2] = z
        dof_adr = world.model.jnt_dofadr[jnt_adr]
        world.data.qvel[dof_adr : dof_adr + 6] = 0.0


def pick_and_place(
    sim_env: env.SO101Env,
    world: env._World,
    site_id: int,
    cube_name: str,
    box_name: str,
    OPEN: float,
    CLOSED: float,
    trajectory: list,
):
    cube_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, cube_name)
    box_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, box_name)

    cube_xy = world.data.xpos[cube_id][:2].copy()
    box_xy = world.data.xpos[box_id][:2].copy()

    print(
        f"  -> Moving {cube_name} from {np.round(cube_xy, 3)} to {box_name} {np.round(box_xy, 3)}",
        flush=True,
    )

    move_to(sim_env, site_id, np.array([cube_xy[0], cube_xy[1], 0.085]), OPEN, 55, 0.01, trajectory)
    move_to(sim_env, site_id, np.array([cube_xy[0], cube_xy[1], 0.015]), OPEN, 55, 0.006, trajectory)
    hold_gripper(sim_env, CLOSED, 16, trajectory)
    move_to(sim_env, site_id, np.array([cube_xy[0], cube_xy[1], 0.095]), CLOSED, 45, 0.012, trajectory)
    move_to(sim_env, site_id, np.array([box_xy[0], box_xy[1], 0.095]), CLOSED, 65, 0.012, trajectory)
    move_to(sim_env, site_id, np.array([box_xy[0], box_xy[1], 0.025]), CLOSED, 45, 0.008, trajectory)
    hold_gripper(sim_env, OPEN, 14, trajectory)
    obs = move_to(sim_env, site_id, np.array([box_xy[0], box_xy[1], 0.095]), OPEN, 40, 0.015, trajectory)
    return obs


def record_episode(
    sim_env: env.SO101Env,
    seed: int,
    stray_prob: float = 0.3,
) -> tuple[bool, list, np.ndarray]:
    obs, _ = sim_env.reset(seed=seed)
    world = sim_env._ensure_world()
    site_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    trajectory: list = []

    order = list(sim_env.np_random.permutation(len(env.SORT_PAIRS)))
    OPEN = 60.0
    CLOSED = 5.0

    is_stray = sim_env.np_random.random() < stray_prob
    if is_stray:
        # Leave 1 cube stray on the tabletop and start the other 2 already inside their trays
        target_idx = int(order[0])
        for idx in order[1:]:
            cube_name, box_name = env.SORT_PAIRS[idx]
            box_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, box_name)
            box_xy = world.data.xpos[box_id][:2].copy()
            set_body_xy(world, cube_name, box_xy, z=0.02)
        mujoco.mj_forward(world.model, world.data)
        to_sort = [target_idx]
        print(f"  [stray-start] Only {env.SORT_PAIRS[target_idx][0]} left to sort", flush=True)
    else:
        to_sort = order

    # Initial scan so the wrist camera sees the table layout before moving
    obs = scan_from_home(sim_env, trajectory)

    for idx in to_sort:
        cube_name, box_name = env.SORT_PAIRS[idx]
        obs = pick_and_place(sim_env, world, site_id, cube_name, box_name, OPEN, CLOSED, trajectory)

    # Final scan from home after sorting
    obs = scan_from_home(sim_env, trajectory)

    sorted_count = world.sorted_cubes()
    print(f"  [seed {seed}] Sorted {sorted_count}/{len(env.SORT_PAIRS)} cubes ({len(trajectory)} frames)", flush=True)
    return sorted_count == len(env.SORT_PAIRS), trajectory, obs["pixels"]["wrist"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--stray-prob", type=float, default=0.3)
    parser.add_argument("--repo-id", type=str, default="local/so101_color_sort")
    parser.add_argument("--root", type=str, default=str(Path.home() / "so101_color_sort_v3_dataset"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root_path = Path(args.root)
    if root_path.exists() and args.overwrite:
        shutil.rmtree(root_path)

    print("Initializing environment...", flush=True)
    sim_env = env.SO101Env(**env.DEFAULTS)
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": env.JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": env.JOINT_NAMES},
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=30,
        root=root_path,
        robot_type="so101_follower",
        features=features,
        use_videos=True,
    )

    task_str = sim_env.task_description

    saved = 0
    seed = 0
    max_attempts = args.episodes * 5
    while saved < args.episodes and seed < max_attempts:
        print(f"Running attempt seed={seed}...", flush=True)
        ok, traj, last_img = record_episode(sim_env, seed=seed, stray_prob=args.stray_prob)
        seed += 1
        if not ok:
            Image.fromarray(last_img).save("debug_sort.png")
            continue

        for state, action, img in traj:
            frame = {
                "observation.state": state.astype(np.float32),
                "action": action.astype(np.float32),
                "observation.images.wrist": img,
                "task": task_str,
            }
            dataset.add_frame(frame)

        dataset.save_episode()
        saved += 1
        print(f"Saved episode {saved}/{args.episodes}", flush=True)

    if hasattr(dataset, "finalize"):
        dataset.finalize()
    sim_env.close()
    print(f"Done! Saved {saved} verified episodes to {root_path}", flush=True)


if __name__ == "__main__":
    main()

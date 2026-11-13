---
title: SO-101 table top MuJoCo
emoji: 🤖
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
license: apache-2.0
library_name: lerobot
tags: [lerobot, envhub, robotics, simulation, mujoco, so101, keyboard-control]
---

# SO-101 table top MuJoCo

A keyboard-controlled MuJoCo demo and LeRobot EnvHub environment. Each browser session gets an independent world. No policy checkpoint or GPU is required.

## Interactive demo

Click **Start simulation**, then click the main camera view to focus keyboard controls:

| Control                  | Action                                           |
| ------------------------ | ------------------------------------------------ |
| W / S                    | Move the gripper forward / back across the table |
| A / D                    | Move left / right across the table               |
| Q / E                    | Move up / down                                   |
| Up / Down arrows         | Tilt the gripper upward / downward               |
| Left / Right arrows      | Roll the wrist                                   |
| Space                    | Open / close the gripper                         |
| Hold Shift, or Slow mode | Precision movement                               |
| Joint sliders            | Set each joint target directly                   |

The demo solves XYZ position, tool tilt and tool roll together. Translation preserves the two controlled orientation components; tilt and roll compensate with the arm to keep the fingertip in place. The third orientation component is free because the arm has five joints. Joint limits, reach and contact can prevent a requested pose; the controller reports limits without accumulating unreachable targets.

The on-screen buttons also support holding with a mouse or touch. Release stops changing the target; physics continues. **Reset** replays the same seed, **New scene** randomizes it, and **Home pose** folds the arm without resetting the objects. The goal is to put all four cubes into the green box.

The demo uses the original scene and physics. Only the browser app substitutes lower-detail visual meshes and renders 320 × 240 camera images without shadows or reflections, using Mesa software rendering. Collision meshes, masses, inertias, physics and the distributed environment's default 640 × 480 observations remain unchanged. Frames stream continuously, without waiting for a browser round trip; hidden tabs pause rendering. Actual Space performance depends on load. There are at most two active sessions by default (`DEMO_MAX_SESSIONS`). End a session using the button in the controls panel or by closing its tab.

## Run the web demo locally

Using Docker (software rendering libraries included):

```bash
docker build -t so101-tabletop-demo .
docker run --rm -p 7860:7860 so101-tabletop-demo
```

Then open http://localhost:7860. No GPU flags are needed.

Or install Python 3.12+, `libosmesa6`, `libgl1` and `libglib2.0-0`, then:

```bash
uv venv
uv pip install -r requirements-demo.txt
MUJOCO_GL=osmesa .venv/bin/python app.py
```

`requirements.txt` is the simulator's dependency list; `requirements-demo.txt` adds the web app dependencies. Importing `env.py` does not import the web application or start a server.

## Demo-only visual optimization

`demo/visual_meshes.npz` contains simplified copies of visual-only robot meshes. `app.py` loads them only for the browser session, after creating its private model. Meshes used for collisions are rejected. `env.py` and the original `robotstudio_so101/` assets do not load these optimizations.

To regenerate the demo asset, install `trimesh==5.2.1` and `fast-simplification==0.2.0` in a development environment with the simulator requirements, then run `python tools/build_visual_meshes.py`. Neither tool is needed at runtime. The controller tests also check that the visual substitution produces bit-for-bit identical physics trajectories.

## Space SDK and deployment Dockerfiles

This demo uses `sdk: docker`, so Spaces builds the **root `Dockerfile`** to launch the web app on port 7860. A separate EnvHub deployment image should use a different path, for example `deploy/Dockerfile.envhub`, and be selected explicitly:

```bash
docker build -f deploy/Dockerfile.envhub -t my-env-server .
```

That second file is a future deployment recipe, not included here, and Spaces will not select it as the app's root Dockerfile. A Space using `sdk: static` or `sdk: gradio` does not select the Docker SDK just because a Dockerfile exists. The SDK is chosen by the README metadata.

The browser demo speaks its own small HTTP/WebSocket interface; it is not a public LeRobot Zenoh env-server endpoint. LeRobot still downloads and uses `env.py`, or runs its standard simulator server with this repository's requirements.

## Source environment

This Space bundles `lerobot/so101-tabletop-mujoco` at revision `e68145d8bd793c27fa2c13e31369a616895c5acb`. Spaces are preferred for new EnvHub environments; the original model repository remains fully supported and does not need to migrate. This environment is published as the Space `lerobot/so101-tabletop-mujoco`. Use a commit from this Space when pinning experiments. Loading it by Space ID requires LeRobot's Space-aware EnvHub loader; on older releases, download or clone the Space and use its local directory instead.

A LeRobot [EnvHub](https://huggingface.co/docs/lerobot/envhub) environment: an SO-101 arm in the turquoise of the LeRobot kits, four painted wooden 3 cm cubes (red, green, blue, yellow) and a green open box on a table in a simple room, simulated with MuJoCo. Each reset places the cubes, the box and the front camera with seeded offsets.

![Front and wrist cameras](media/cameras.png)

The same scene can also be implemented with another simulator while keeping the observation and action conventions.

|              |                                                                                                                                                                                                            |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Observation  | `pixels`: `front` (scene camera) and `wrist` (gripper camera), 480×640 RGB; `agent_pos`: 6 joint positions                                                                                                 |
| Action       | 6 absolute joint position targets: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` in degrees, `gripper` 0-100 (the units of LeRobot's `so101_follower` with `use_degrees=True`) |
| Control rate | 30 fps                                                                                                                                                                                                     |
| Task         | "Put all the cubes in the green box."                                                                                                                                                                      |
| Reward       | the fraction of cubes in the box at each step (0, 0.25, ... 1); `info["cubes_in_box"]` gives the count                                                                                                     |
| Episode end  | success (terminated) when all four cubes are in the box; truncated after 3600 steps (2 minutes), set with `episode_length`                                                                                 |
| Reset        | seeded cube and box poses, front camera jitter, joint noise                                                                                                                                                |

## With the LeRobot simulator server

From a LeRobot checkout, start the server. The image installs `requirements.txt`, and `env.py` declares the control rate and joint names in `LEROBOT_SIM`. Serving runs this repository's code, so the server asks for your consent with `--trust_remote_code=true`: read `env.py` and `requirements.txt` first. These commands use the Space-aware EnvHub loader. Replace `<commit>` with a revision from this Space:

```bash
lerobot-env-server --envhub=spaces/lerobot/so101-tabletop-mujoco@<commit> --trust_remote_code=true --docker=true
```

Then drive it as a robot, here with a policy:

```bash
lerobot-rollout --robot.type=sim \
  --robot.env.type=envhub --robot.env.hub_path=spaces/lerobot/so101-tabletop-mujoco@<commit> --robot.env.task=so101_tabletop \
  --robot.env.server.endpoint=tcp/127.0.0.1:7448 \
  --policy.path=<your SO-101 checkpoint> --fps=30
```

Without `--robot.env.server.endpoint`, the same command runs the environment in-process (with `--robot.env.trust_remote_code=true` and the requirements installed next to LeRobot). `lerobot-eval` takes the same options as `--env.*`, e.g. `--env.type=envhub --env.hub_path=spaces/lerobot/so101-tabletop-mujoco@<commit> --env.task=so101_tabletop`.

Observations reach policies as `observation.images.front`, `observation.images.wrist` and `observation.state`; use `--rename_map` if your checkpoint names its cameras differently.

## In-process

```python
from lerobot.envs import HubEnvConfig, make_env

envs = make_env(HubEnvConfig(hub_path="spaces/lerobot/so101-tabletop-mujoco@<commit>", trust_remote_code=True), n_envs=1)
```

`make_env_kwargs` (`--env.make_env_kwargs` on the command line) override the defaults of `SO101Env` in `env.py` (episode length, image size, cameras, initial joints, reset randomization). Headless machines need `MUJOCO_GL=egl`.

## Files

| File                 | Content                                                                                           |
| -------------------- | ------------------------------------------------------------------------------------------------- |
| `env.py`             | the EnvHub entry point (`make_env`), the Gymnasium env and `LEROBOT_SIM`                          |
| `so101_tabletop.xml` | the scene: room, table, cubes, box, lights, front camera and the arm's mount site                 |
| `robotstudio_so101/` | MuJoCo Menagerie's SO-101 model, attached at the mount site (`env.py` recolors its printed parts) |
| `textures/wood.png`  | a seamless wood grain, tinted per cube                                                            |

## Licenses

- This environment is Apache-2.0, including `textures/wood.png` (generated procedurally for it).
- `robotstudio_so101/` is MuJoCo Menagerie's SO-101 model (commit `0059d4335f8156206f63a35662313385f7ad6d74`), derived from TheRobotStudio's SO-ARM100, under the Apache-2.0 license in that folder.

## Page assets

Typography: Source Sans 3, distributed under the SIL Open Font License in the bundled `SourceSans3-OFL.txt`. LeRobot logo from the [official branding Space](https://huggingface.co/spaces/lerobot/LeRobot-branding), revision `b86bad97891f8ecd6a2bd30f6441dfea1a72ad86`.

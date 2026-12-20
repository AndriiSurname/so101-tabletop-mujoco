# SO-101 Tabletop MuJoCo (ACT Policy)

Wrist-camera-only SO-101 robotic arm simulation in MuJoCo for sorting three colored cubes (`coral_cube`, `teal_cube`, `blue_cube`) using LeRobot ACT.

## Hugging Face Resources
- **Clean Baseline Model (50k):** `utmRobotics/ROBO_ARM` (commit `9643e26e13`)
- **Dataset v1 (200 clean episodes):** `utmRobotics/so101_color_sort`
- **Dataset v3 (200 clean + stray-start + home-scan episodes):** `utmRobotics/so101_color_sort_v3`

## Usage
Collect v3 demonstrations (200 episodes, 30% stray starts):
```bash
MUJOCO_GL=egl python -u collect_demos.py --episodes 200 --stray-prob 0.3 --overwrite
```

Evaluate a policy locally:
```bash
MUJOCO_GL=egl python -u eval_sim.py --episodes 5 --max-steps 600
```

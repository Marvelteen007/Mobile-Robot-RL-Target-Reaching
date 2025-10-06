# PyBullet Differential Drive SAC: Target Reaching with Random Obstacles

This project trains a **Soft Actor-Critic (SAC)** agent to drive a **differential-drive mobile robot** in **PyBullet** to reach a target while avoiding **random obstacles**. The **state is in error space** (`target - robot state`) expressed in the robot frame.

## Features
- Diff-drive robot (cylindrical base) with continuous control `[v, ω]`.
- Random start/goal and random static obstacles each episode.
- Observations include error vector, distance/heading error, recent action, and a coarse front-arc lidar min-distance.
- Reward: progress shaping, smoothness, success bonus, and collision penalty.
- Trains with **Stable-Baselines3 SAC** using a **large MLP**.
- Deploy/evaluate and save **trajectory plots**.

## Install
```bash
# Python 3.9+ recommended
pip install -r requirements.txt
```

## Train
```bash
python train_and_deploy.py --mode train --timesteps 300000 --out runs/exp1
```

TensorBoard is available under `runs/exp1/tb`.

## Deploy (Run the trained policy)
```bash
# GUI on for visualization
python train_and_deploy.py --mode deploy --model runs/exp1/sac_diffdrive_final.zip --episodes 3 --gui
```
Trajectory plots are saved as `trajectory_ep*.png`.

## Notes
- The robot velocity is applied via `resetBaseVelocity` to approximate diff-drive kinematics; actions are `[linear_v, angular_w]` with limits.
- The observation is in **error space**: target error `(ex, ey)` in the robot frame, heading error, distance, previous action `(v, w)`, and a coarse lidar minimum range.
- Success when within `target_radius` (default `0.2 m`). Episode truncation on collision or `max_steps`.
- Tweak reward and network size in `train_and_deploy.py` for your setup.

### New: Curriculum, Domain Randomization, and Richer Lidar
- **Curriculum**: `CurriculumCallback` ramps up world size, obstacle count, target distance, lidar FOV/sectors, and noise based on training progress.
- **Domain Randomization**: mass, friction, dt jitter, action noise, observation noise, sensor dropouts – improves sim2real robustness.
- **Richer Lidar**: configurable FOV and sector count; observation appends per-sector normalized ranges.

To customize curriculum, edit `CurriculumCallback` in `train_and_deploy.py` or call `env.set_curriculum(...)`.

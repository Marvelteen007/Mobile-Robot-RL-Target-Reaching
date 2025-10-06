# train_and_deploy.py
# Train a SAC agent on the DiffDriveTargetEnv and then run a deployment demo.
# Adds:
#   - Curriculum learning (staged difficulty over timesteps)
#   - Domain randomization controls passed into env via curriculum
#   - Richer lidar config
# Author: ChatGPT

import os
import time
import argparse
import numpy as np
from mobile_robot_env import DiffDriveTargetEnv

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed

def make_env(render=False, seed=42, base_kwargs=None):
    base_kwargs = base_kwargs or {}
    def _init():
        env = DiffDriveTargetEnv(render=render, **base_kwargs)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init

class CurriculumCallback(BaseCallback):
    """
    Updates environment parameters as training progresses.
    Stages defined as fractions of total_timesteps.
    """
    def __init__(self, total_timesteps, verbose=0):
        super().__init__(verbose)
        self.total = float(total_timesteps)

    def _on_step(self) -> bool:
        frac = min(1.0, self.num_timesteps / self.total)

        # Define curriculum over time:
        # Early: small world, few obstacles, short target distance, low noise.
        # Later: larger world, more obstacles, longer target distance, more noise, larger lidar FOV/sectors.
        world = 5.0 + 3.0*frac             # 5 -> 8 m
        obstacles = int(3 + 9*frac)        # 3 -> 12
        target_min = 1.5 + 2.0*frac        # 1.5 -> 3.5 m
        lidar_fov = np.pi * (0.5 + 0.5*frac)      # 90deg -> 180deg
        lidar_sectors = int(8 + 16*frac)          # 8 -> 24
        obs_noise_std = 0.005 + 0.015*frac
        sensor_dropout = 0.0 + 0.1*frac
        action_noise = 0.0 + 0.1*frac
        dt = (1/60.0)  # keep base; env jitters internally

        # Push to all envs
        for env in self.training_env.envs:
            # set curriculum for *next* reset
            env.env.set_curriculum(world_size=world,
                                   obstacle_count=obstacles,
                                   target_min_dist=target_min,
                                   lidar_fov=lidar_fov,
                                   lidar_sectors=lidar_sectors,
                                   obs_noise_std=obs_noise_std,
                                   sensor_dropout_prob=sensor_dropout,
                                   action_noise_std=action_noise,
                                   dt=dt)
        return True

def train(output_dir="runs/exp1", total_timesteps=400000, seed=42):
    os.makedirs(output_dir, exist_ok=True)
    set_random_seed(seed)

    base_kwargs = dict(
        world_size=6.0,
        obstacle_count=5,
        lidar_fov=np.pi/2,
        lidar_sectors=12,
        lidar_max_range=6.0,
        obs_noise_std=0.005,
        sensor_dropout_prob=0.0,
        action_noise_std=0.0
    )

    env = DummyVecEnv([make_env(render=False, seed=seed, base_kwargs=base_kwargs)])
    eval_env = DummyVecEnv([make_env(render=False, seed=seed+1, base_kwargs=base_kwargs)])

    policy_kwargs = dict(
        net_arch=dict(pi=[512, 512, 256], qf=[512, 512, 256]),
    )

    n_actions = 2
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1*np.ones(n_actions))

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=400_000,
        batch_size=256,
        tau=0.02,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        action_noise=action_noise,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=seed,
        tensorboard_log=os.path.join(output_dir, "tb")
    )

    eval_callback = EvalCallback(eval_env, best_model_save_path=output_dir,
                                 log_path=output_dir, eval_freq=10_000,
                                 deterministic=True, render=False, n_eval_episodes=5)

    ckpt_callback = CheckpointCallback(save_freq=50_000, save_path=output_dir, name_prefix="sac_checkpoint")
    curriculum = CurriculumCallback(total_timesteps=total_timesteps)

    model.learn(total_timesteps=total_timesteps, callback=[eval_callback, ckpt_callback, curriculum])
    model.save(os.path.join(output_dir, "sac_diffdrive_final"))
    env.close()
    eval_env.close()

def deploy(model_path="runs/exp1/sac_diffdrive_final.zip", episodes=3, render=True, sleep=1/120.0, record_trajectory=True):
    env = DiffDriveTargetEnv(render=render,
                             world_size=8.0,
                             obstacle_count=10,
                             lidar_fov=np.pi,
                             lidar_sectors=24,
                             lidar_max_range=6.0,
                             obs_noise_std=0.0,
                             sensor_dropout_prob=0.0,
                             action_noise_std=0.0)
    obs, _ = env.reset()
    model = SAC.load(model_path)

    all_trajs = []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        traj = []
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            if render:
                time.sleep(sleep)
            (x, y), theta = env._get_robot_xytheta()
            traj.append([x, y, env.target_pos[0], env.target_pos[1]])
        all_trajs.append(np.array(traj))

    env.close()

    if record_trajectory:
        import matplotlib.pyplot as plt
        for i, tr in enumerate(all_trajs):
            plt.figure()
            plt.plot(tr[:,0], tr[:,1], label="robot path")
            plt.scatter(tr[0,0], tr[0,1], marker="o", label="start")
            plt.scatter(tr[-1,0], tr[-1,1], marker="x", label="end")
            plt.scatter(tr[:,2], tr[:,3], marker="*", label="target")
            plt.title(f"Episode {i+1} trajectory")
            plt.axis("equal")
            plt.legend()
            plt.savefig(f"trajectory_ep{i+1}.png", dpi=150)
            plt.close()
        print("Saved trajectory plots: ", [f"trajectory_ep{i+1}.png" for i in range(len(all_trajs))])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "deploy"], default="train")
    parser.add_argument("--timesteps", type=int, default=400000)
    parser.add_argument("--out", type=str, default="runs/exp1")
    parser.add_argument("--model", type=str, default="runs/exp1/sac_diffdrive_final.zip")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    if args.mode == "train":
        train(output_dir=args.out, total_timesteps=args.timesteps, seed=args.seed)
    else:
        deploy(model_path=args.model, episodes=args.episodes, render=args.gui)

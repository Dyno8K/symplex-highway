# Headless batch eval. No window, no flagging, just runs a load of episodes
# across 16 envs to fill maneuver_log.csv fast. Use run.py when I actually want
# to watch and flag stuff. (the SDL dummy bits stop pygame opening a window.)
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import csv
import numpy as np
import gymnasium as gym
import highway_env
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from semantic_logger import SemanticLogger, CSV_HEADERS

MODEL_PATH = "models/DQN004_5MIL.zip"
TOTAL_EPISODES = 1000
N_ENVS = 16

EVAL_CFG = {
    "render_agent": False,
    "real_time_rendering": False,
    "show_trajectories": False,
    "lanes_count": 3,
    "vehicles_count": 60,
    "simulation_frequency": 15,
    "policy_frequency": 2,
    "duration": 200,
    "offscreen_rendering": True,
    "high_speed_reward": 0.8,
    "right_lane_reward": 0.0,
    "collision_reward": -1,
    "reward_speed_range": [22, 32],
    "normalize_reward": True,
}


def make_env():
    def _init():
        env = gym.make("highway-v0")
        env.unwrapped.configure(EVAL_CFG)
        env.reset()
        return Monitor(env)
    return _init


def merge_outputs(n_envs, out_csv="maneuver_log.csv", out_npz="maneuver_log_snapshots.npz"):
    """Merge per-env temp CSVs and npz files into one output, re-numbering episodes."""

    tmp_csvs = [f"_eval_tmp_{i}.csv" for i in range(n_envs) if os.path.exists(f"_eval_tmp_{i}.csv")]
    if not tmp_csvs:
        print("WARNING: No _eval_tmp_*.csv files found, merge aborted to avoid overwriting existing output.")
        return

    ep_offset = 0
    merged_rows = []

    for i in range(n_envs):
        fname = f"_eval_tmp_{i}.csv"
        if not os.path.exists(fname):
            continue
        with open(fname, 'r') as f:
            rows = list(csv.reader(f))
        rows = rows[1:]  # skip header
        if rows:
            max_ep = max(int(r[0]) for r in rows)
            for row in rows:
                row[0] = str(int(row[0]) + ep_offset)
                merged_rows.append(row)
            ep_offset += max_ep + 1
        # temp CSVs kept as backup, delete manually once verified
        print(f"  merged {fname} ({len(rows)} rows) [kept as backup]")

    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADERS)
        w.writerows(merged_rows)

    # merge NPZ snapshots
    ep_offset = 0
    all_ep, all_step, all_bef, all_aft, all_acts = [], [], [], [], []
    for i in range(n_envs):
        fname = f"_eval_tmp_{i}_snapshots.npz"
        if not os.path.exists(fname):
            continue
        with np.load(fname) as d:
            ep   = d["episode"].copy()
            step = d["step"].copy()
            bef  = d["obs_before"].copy()
            aft  = d["obs_after"].copy()
            acts = d["action"].copy()
        if len(ep):
            all_ep.append(ep + ep_offset)
            all_step.append(step)
            all_bef.append(bef)
            all_aft.append(aft)
            all_acts.append(acts)
            ep_offset += ep.max() + 1
        os.remove(fname)
        print(f"  merged {fname} ({len(ep)} snapshots)")

    if all_ep:
        np.savez(out_npz,
                 episode=np.concatenate(all_ep),
                 step=np.concatenate(all_step),
                 obs_before=np.concatenate(all_bef),
                 obs_after=np.concatenate(all_aft),
                 action=np.concatenate(all_acts))

    print(f"Saved {len(merged_rows)} maneuver rows -> {out_csv}")
    print("Temp CSVs kept as backup, delete _eval_tmp_*.csv once verified.")


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Could not find model at {MODEL_PATH}")
        exit()

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device}...")
    model = DQN.load(MODEL_PATH, device=device)

    loggers = [SemanticLogger(filepath=f"_eval_tmp_{i}.csv") for i in range(N_ENVS)]
    episode_rewards = [0.0] * N_ENVS
    completed = 0

    obs = env.reset()
    print(f"Running {TOTAL_EPISODES} episodes across {N_ENVS} parallel envs...")

    while completed < TOTAL_EPISODES:
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(actions)

        for i in range(N_ENVS):
            loggers[i].log_step(obs[i], rewards[i], actions[i])
            episode_rewards[i] += float(rewards[i])

            if dones[i]:
                if infos[i].get("crashed", False):
                    loggers[i].notify_crash()

                loggers[i].reset()
                completed += 1
                episode_rewards[i] = 0.0

                if completed % 100 == 0:
                    print(f"  {completed}/{TOTAL_EPISODES} episodes done...")

                if completed >= TOTAL_EPISODES:
                    break

    env.close()

    print("Merging outputs...")
    merge_outputs(N_ENVS)
    print("Evaluation complete.")

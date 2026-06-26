# Trains the DQN on highway-env. Two extra bits on top of a normal SB3 setup.
# CurriculumCallback ramps the crash penalty up as training goes on, and
# RuleShapingWrapper bolts the norms.json penalties onto the env reward.
# Run with `python train.py`, watch it with `tensorboard --logdir ./logs/`.
import os
import json
import torch
import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-v0)
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_linear_fn
from datetime import datetime

from stats import TensorboardCallback

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

class CurriculumCallback(BaseCallback):
    """Ramps the crash penalty up over training. Start it weak so the agent isn't
    scared to change lanes, then crank it up so it learns to do that safely
    instead of just driving slow. Three phases: weak -> ramp -> full."""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.phase_a_end = 1_200_000
        self.phase_b_end = 2_800_000
        
        self.start_penalty = -0.5
        self.final_penalty = -5.0

    def _on_step(self) -> bool:
        current_step = self.num_timesteps
        
        if current_step < self.phase_a_end:
            new_penalty = self.start_penalty

        elif current_step < self.phase_b_end:
            # linear ramp from start to final penalty
            progress = (current_step - self.phase_a_end) / (self.phase_b_end - self.phase_a_end)
            new_penalty = self.start_penalty + progress * (self.final_penalty - self.start_penalty)
            
        else:
            new_penalty = self.final_penalty

        if current_step % 10_000 == 0:  # update every 10k steps
            self.training_env.env_method("configure", {"collision_reward": new_penalty})
            # ramp norm scale in lockstep: 0.1 in Phase A, linear 0.1->1.0 in Phase B, 1.0 in Phase C
            if current_step < self.phase_a_end:
                norm_scale = 0.1
            elif current_step < self.phase_b_end:
                progress = (current_step - self.phase_a_end) / (self.phase_b_end - self.phase_a_end)
                norm_scale = 0.1 + progress * 0.9
            else:
                norm_scale = 1.0
            self.training_env.env_method("set_norm_scale", norm_scale)
            if self.verbose > 0:
                print(f"[{current_step}] collision_reward={new_penalty:.2f}  norm_scale={norm_scale:.2f}")

        return True


# Penalty thresholds from rules.ipynb. Obs layout: [presence, x, y, vx, vy] relative to ego.
RULE_PENALTIES = {
    "rear_gap_threshold":    0.10,   # min rear gap during lane change
    "rear_gap_penalty":     -0.20,
    "peak_vy_threshold":     0.08,   # from zig-zag decision tree
    "peak_vy_penalty":      -0.10,
    "speed_delta_threshold": -0.05,  # decelerating during merge
    "speed_delta_penalty":  -0.15,
}

NORMS_CONFIG_PATH = "norms.json"


def load_norm_rules(path=NORMS_CONFIG_PATH):
    """Load active rules from norms.json sorted by order_index. Returns [] if missing/malformed."""
    try:
        with open(path, "r") as fh:
            data = json.load(fh)
        rules = [r for r in data.get("rules", []) if r.get("active", True)]
        rules.sort(key=lambda r: r.get("order_index", 0))
        return rules
    except FileNotFoundError:
        return []
    except Exception as exc:
        print(f"[RuleShapingWrapper] WARNING: could not load {path}: {exc}")
        return []


class RuleShapingWrapper(gym.Wrapper):
    """Applies per-step penalties from norms.json (or hardcoded fallback if absent). Wrap before Monitor."""
    def __init__(self, env, penalties=None, log_norm_fires=False,
                 norm_log_path="norm_fire_log.csv"):
        super().__init__(env)
        self._p           = penalties if penalties is not None else RULE_PENALTIES
        self._json_rules  = load_norm_rules()
        self._prev_vx     = None
        self._in_lc       = False
        self._episode     = 0
        self._step        = 0
        self._vy_history  = []  # rolling 16-step vy history for zigzag detection

        self._norm_scale = 0.1  # starts low, ramped by CurriculumCallback alongside collision penalty

        self._log_fires  = log_norm_fires
        if self._log_fires:
            import csv as _csv
            self._norm_log_path = norm_log_path
            with open(norm_log_path, "w", newline="") as f:
                _csv.writer(f).writerow(["episode", "step", "rule_name", "penalty"])
            print(f"[RuleShapingWrapper] Logging norm fires -> {norm_log_path}")

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_vx    = float(obs[0][3])
        self._in_lc      = False
        self._episode   += 1
        self._step       = 0
        self._vy_history = []
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        reward += self._shaping(obs)
        self._step += 1
        return obs, reward, done, truncated, info

    def _shaping(self, obs):
        penalty = 0.0
        ego_vy  = float(obs[0][4])
        ego_vx  = float(obs[0][3])

        self._in_lc = abs(ego_vy) > 0.02

        # Keep a rolling 16-step vy history for zigzag detection
        self._vy_history.append(ego_vy)
        if len(self._vy_history) > 16:
            self._vy_history.pop(0)

        if self._json_rules:
            for rule in self._json_rules:
                if all(self._eval_condition(c, obs, ego_vx, ego_vy)
                       for c in rule.get("conditions", [])):
                    penalty += float(rule["penalty"]) * self._norm_scale
                    if self._log_fires:
                        import csv as _csv
                        with open(self._norm_log_path, "a", newline="") as f:
                            _csv.writer(f).writerow([
                                self._episode, self._step,
                                rule.get("name", "?"), rule["penalty"],
                            ])
        else:
            # fallback hardcoded rules (norms.json absent)
            # Rule 1: rear gap during lane change
            if self._in_lc:
                rear_gaps = [
                    abs(float(v[1]))
                    for v in obs[1:]
                    if float(v[0]) > 0.5 and float(v[1]) < 0
                ]
                if rear_gaps and min(rear_gaps) < self._p["rear_gap_threshold"]:
                    penalty += self._p["rear_gap_penalty"]

            # Rule 2: lateral aggressiveness
            if abs(ego_vy) > self._p["peak_vy_threshold"]:
                penalty += self._p["peak_vy_penalty"]

            # Rule 3: decelerating merge
            if self._in_lc and self._prev_vx is not None:
                if (ego_vx - self._prev_vx) < self._p["speed_delta_threshold"]:
                    penalty += self._p["speed_delta_penalty"]

        self._prev_vx = ego_vx
        return penalty

    def set_norm_scale(self, scale):
        self._norm_scale = float(scale)

    def _eval_condition(self, cond, obs, ego_vx, ego_vy):
        """Evaluate one condition dict from norms.json against current obs."""
        ctype = cond.get("type", "")
        val   = cond.get("value")

        if ctype == "in_lane_change":
            return abs(ego_vy) > 0.02

        if ctype == "in_lc_right":
            return ego_vy > 0.02

        if ctype == "in_lc_left":
            return ego_vy < -0.02

        if ctype == "rear_gap_lt":
            rear_gaps = [
                abs(float(v[1]))
                for v in obs[1:]
                if float(v[0]) > 0.5 and float(v[1]) < 0
            ]
            return bool(rear_gaps and min(rear_gaps) < val)

        if ctype == "front_gap_lt":
            front_gaps = [
                abs(float(v[1]))
                for v in obs[1:]
                if float(v[0]) > 0.5 and float(v[1]) > 0
            ]
            return bool(front_gaps and min(front_gaps) < val)

        if ctype == "ego_vy_abs_gt":
            return abs(ego_vy) > val

        if ctype == "speed_delta_lt":
            if self._prev_vx is None:
                return False
            return (ego_vx - self._prev_vx) < val

        if ctype == "recent_zigzag":
            # true if vy history has both left and right movements in last 16 steps
            threshold = 0.022   # same as VY_TRIGGER in semantic_logger
            had_left  = any(v < -threshold for v in self._vy_history)
            had_right = any(v >  threshold for v in self._vy_history)
            return had_left and had_right

        print(f"[RuleShapingWrapper] WARNING: unknown condition type '{ctype}', skipping")
        return False


# tensorboard --logdir ./logs/
TRAIN_CFG = {
    "offscreen_rendering": True,
    "real_time_rendering": False,
    "render_agent": False,
    "show_trajectories": False,

    "lanes_count": 3,
    "vehicles_count": 30,
    "simulation_frequency": 15,
    "policy_frequency": 2,      
    "duration": 200,

    "high_speed_reward": 0.8,
    "right_lane_reward": 0.0,   
    "collision_reward": -1,
    "reward_speed_range": [22, 32],
    "normalize_reward": True,
}


def make_env():
    def _init():
        import os
        env = gym.make("highway-v0")
        env.unwrapped.configure(TRAIN_CFG)
        env.reset()
        env = RuleShapingWrapper(
            env,
            log_norm_fires=True,
            norm_log_path=f"norm_fire_log_{os.getpid()}.csv",
        )
        return Monitor(env)
    return _init

if __name__ == "__main__":
    n_envs = 16
    env = SubprocVecEnv([make_env() for _ in range(n_envs)])
    # lr decays from 1e-3 to 1e-4 over all training steps
    lr_schedule = get_linear_fn(start=1e-3, end=1e-4, end_fraction=1.0)

    checkpoint_callback = CheckpointCallback(
        save_freq=18_750, 
        save_path="models/checkpoints",
        name_prefix="highway_dqn",
    )

    stats_callback = TensorboardCallback()
    curriculum_callback = CurriculumCallback(verbose=1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DQN(
        "MlpPolicy",
        env,
        device=device,
        verbose=1,
        tensorboard_log="logs/",
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        train_freq=4,
        gradient_steps=4,
        buffer_size=1_000_000,
        learning_starts=20_000,
        batch_size=256,
        gamma=0.99,
        learning_rate=lr_schedule,
        exploration_fraction=0.85,  # decay epsilon over 85% of training
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
    )

    print("Starting training...")
    print(f"Model is currently living on: {model.policy.device}")
    model.learn(
        total_timesteps=5_000_000, 
        callback=[checkpoint_callback, stats_callback, curriculum_callback]
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    model.save(f"models/highway_dqn_{stamp}")
    print("Training finished!")
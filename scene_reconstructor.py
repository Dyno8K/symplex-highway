"""Rebuild a rough copy of a flagged scene and replay it under the model with some
actions banned, to get the "safe" counterfactuals (E-) that RIPPER trains against.

It's only approximate. Other cars get snapped to the nearest lane centre, so the
scene is recognisable but not a pixel-perfect replay. Good enough for this."""

import numpy as np
import gymnasium as gym
import highway_env  # noqa: F401

# Denormalisation constants. Turn the KinematicsObservation back into SI units.
# LANE_WIDTH=0.33 => 3 lanes x 4m = 12m road width normalised to 1.0
# VY_TRIGGER=0.022 => ~0.44 m/s lateral (typical lane-change onset)
Y_SCALE       = 12.0    # normalised y [0,1] -> actual y [0, 12m]
VX_SCALE      = 40.0    # normalised vx uses lmap([0,40],[-1,1]); invert with (obs+1)*(VX_SCALE/2)
VY_SCALE      = 10.0    # normalised vy [-1,1] -> actual vy [-10, 10 m/s]
X_REL_SCALE   = 100.0   # normalised relative x -> actual Δx [-100, 100m]
VX_REL_SCALE  = 40.0    # relative vx
LANE_WIDTH_M  = 4.0
N_LANES       = 3
EGO_X_FIXED   = 100.0   # fixed longitudinal position for reconstruction
PRESENCE_MIN  = 0.5

# highway-env DiscreteMetaAction indices
LANE_LEFT  = 0
IDLE       = 1
LANE_RIGHT = 2
FASTER     = 3
SLOWER     = 4

# Legacy fixed-script alternatives. Prefer MODEL_ALTERNATIVES in the notebook.
DEFAULT_ALTERNATIVES = [
    {"name": "Hold lane (do nothing)",  "desc": "Stay exactly where you are",
     "actions": [IDLE,   IDLE,   IDLE,   IDLE,   IDLE]},
    {"name": "Brake and hold",          "desc": "Slow down for 2 steps then hold",
     "actions": [SLOWER, SLOWER, IDLE,   IDLE,   IDLE]},
    {"name": "Brake hard",              "desc": "Brake for 5 steps",
     "actions": [SLOWER, SLOWER, SLOWER, SLOWER, SLOWER]},
    {"name": "Merge left instead",      "desc": "Lane change left over 3 steps then hold",
     "actions": [LANE_LEFT,  LANE_LEFT,  LANE_LEFT,  IDLE, IDLE]},
    {"name": "Merge right instead",     "desc": "Lane change right over 3 steps then hold",
     "actions": [LANE_RIGHT, LANE_RIGHT, LANE_RIGHT, IDLE, IDLE]},
]

# Model-guided alternatives: constraint-based, not fixed scripts.
# DQN picks the best allowed action each step, so timing and gaps stay adaptive.
MODEL_ALTERNATIVES = [
    {
        "name": "Model: avoid right merge",
        "desc": "LANE_RIGHT forbidden",
        "forbidden": [LANE_RIGHT],
        "lookback": 8,
    },
    {
        "name": "Model: avoid left merge",
        "desc": "LANE_LEFT forbidden",
        "forbidden": [LANE_LEFT],
        "lookback": 8,
    },
    {
        "name": "Model: no lane changes",
        "desc": "Both merges forbidden, model stays in lane.",
        "forbidden": [LANE_LEFT, LANE_RIGHT],
        "lookback": 16,
    },
    {
        "name": "Hold lane (brake only)",
        "desc": "Lane changes + FASTER forbidden. Forces SLOWER steps before pinpoint.",
        "forbidden": [LANE_LEFT, LANE_RIGHT, FASTER],
        "lookback": 16,
        "brake_escalate": True,
    },
]


def reconstruct_and_compare(obs_seq, pinpoint_idx, env_cfg, alternatives=None):
    """
    Reconstruct the scene at pinpoint_idx and roll forward under each alternative.
    Returns a list of result dicts (name, actions, success, obs_seq, frames, crashed, total_reward).
    """
    if alternatives is None:
        alternatives = DEFAULT_ALTERNATIVES

    pinpoint_obs = np.array(obs_seq[pinpoint_idx], dtype=np.float32)
    results = []

    for alt in alternatives:
        try:
            result = _run_alternative(pinpoint_obs, alt, env_cfg)
        except Exception as exc:
            result = {
                "name":         alt["name"],
                "actions":      alt["actions"],
                "success":      False,
                "obs_seq":      [],
                "frames":       [],
                "crashed":      None,
                "total_reward": None,
                "error":        str(exc),
            }
            print(f"[scene_reconstructor] WARNING: '{alt['name']}' failed: {exc}")
        results.append(result)

    return results


def render_comparison_figure(original_obs, results, pinpoint_idx=None):
    """Matplotlib figure: original obs alongside each alternative's final frame."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    n_alts = len(results)
    fig, axes = plt.subplots(1, n_alts + 1, figsize=(4 * (n_alts + 1), 3.5))
    if n_alts == 0:
        return fig

    _draw_obs_on_ax(axes[0], original_obs, title="Original (flagged)")

    for i, res in enumerate(results):
        ax    = axes[i + 1]
        title = res["name"]
        if not res["success"]:
            ax.text(0.5, 0.5, f"Failed\n{res.get('error','')[:60]}",
                    ha="center", va="center", transform=ax.transAxes, fontsize=7)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
            continue
        last_obs = res["obs_seq"][-1] if res["obs_seq"] else original_obs
        crashed_txt = "  CRASH" if res.get("crashed") else ""
        rw_txt      = f"  r={res['total_reward']:.2f}" if res.get("total_reward") is not None else ""
        _draw_obs_on_ax(ax, np.array(last_obs), title=f"{title}{crashed_txt}{rw_txt}")

    fig.tight_layout()
    return fig


def render_clip_animation(obs_sequence, interval_ms=200, title=""):
    """Animate obs sequence as FuncAnimation. Call display(HTML(anim.to_jshtml())) in Jupyter."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(8, 3))
    plt.close(fig)   # prevent double-display in notebooks

    def _update(i):
        ax.clear()
        _draw_obs_on_ax(ax, np.array(obs_sequence[i]),
                        title=f"{title}  frame {i + 1}/{len(obs_sequence)}")

    return FuncAnimation(fig, _update, frames=len(obs_sequence),
                         interval=interval_ms, repeat=True)


def reconstruct_with_model(obs_seq, pinpoint_idx, env_cfg, model_path,
                            alternatives=None,
                            default_lookback=8, default_future=15,
                            n_tries=5, epsilon=0.25, warmup_steps=1):
    """
    Reconstruct scene around pinpoint_idx, roll forward with DQN under each alternative's action mask.
    n_tries rollouts per alternative; returns best non-crashed result (or best crashed if all crash).
    """
    if alternatives is None:
        alternatives = MODEL_ALTERNATIVES

    from stable_baselines3 import DQN
    import torch

    model = DQN.load(model_path, device="cpu")
    model.policy.set_training_mode(False)

    results = []
    for alt in alternatives:
        base_lookback = alt.get("lookback", default_lookback)
        brake_escalate = alt.get("brake_escalate", False)

        # Try lb=1 first (one step before the pinpoint), only go further back if it crashes.
        # The dangerous car often only shows up 1-2 steps before the pinpoint, so starting
        # 6+ frames back just misses it and you end up replaying a different scene.
        if brake_escalate:
            # brake alts want some run-up, but keep lb=1 in so the car's still visible in one try
            candidates = [1, base_lookback, base_lookback * 2, pinpoint_idx]
        else:
            candidates = [1, 2, 6, base_lookback, base_lookback * 2, pinpoint_idx]

        schedule = []
        for lb in candidates:
            lb = min(lb, pinpoint_idx)   # cap at earliest possible frame
            if not schedule or lb > schedule[-1]:
                schedule.append(lb)

        print(f"  [{alt['name']}] lb schedule: {schedule}")
        first_result = None   # lb=1 result, the fallback if every lookback crashes (right scene)
        last_result  = None

        for lookback in schedule:
            start_idx = max(0, pinpoint_idx - lookback)
            n_steps   = (pinpoint_idx - start_idx) + default_future
            start_obs = np.array(obs_seq[start_idx], dtype=np.float32)

            _amap = {0: "L", 1: "_", 2: "R", 3: "+", 4: "-"}
            visible = [(float(r[1]), float(r[2])) for r in start_obs[1:] if float(r[0]) > 0.5]
            vis_str = "  ".join(f"xr={x:.2f} yr={y:.2f}" for x, y in visible) or "none"
            _ego_vx_actual = (float(start_obs[0][3]) + 1.0) * (VX_SCALE / 2.0)
            print(f"    trying lb={lookback} (start_frame={start_idx})"
                  f"  ego_y={float(start_obs[0][2]):.2f}"
                  f"  ego_vx={_ego_vx_actual:.1f}m/s"
                  f"  others=[{vis_str}]")

            try:
                result = _run_model_alternative(
                    start_obs, alt, env_cfg, model, n_steps,
                    n_tries=n_tries, epsilon=epsilon,
                    warmup_steps=warmup_steps,
                    lookback_steps=pinpoint_idx - start_idx,
                )
                result["lookback_used"] = pinpoint_idx - start_idx
            except Exception as exc:
                result = {
                    "name":         alt["name"],
                    "desc":         alt.get("desc", ""),
                    "actions":      [],
                    "success":      False,
                    "obs_seq":      [],
                    "frames":       [],
                    "crashed":      None,
                    "total_reward": None,
                    "error":        str(exc),
                    "lookback_used": pinpoint_idx - start_idx,
                }
                print(f"    lb={lookback} ERROR: {exc}")

            crashed = result.get("crashed", True)
            print(f"    lb={lookback} -> {'CRASH' if crashed else 'SAFE'} "
                  f"(reward={result.get('total_reward', 0):.2f}, "
                  f"steps={len(result.get('actions', []))})")

            if first_result is None:
                first_result = result
            last_result = result

            if not crashed:
                break   # non-crash found, stop escalating
        else:
            # all lookbacks crashed, show the lb=1 result (right scene, even if crashed)
            print(f"  [{alt['name']}] all lb crashed, showing lb={schedule[0]} result (right-scene fallback)")
            result = first_result

        results.append(result)

    return results


def _run_model_alternative(start_obs, alt, env_cfg, model, n_steps,
                            n_tries=1, epsilon=0.25, warmup_steps=1,
                            lookback_steps=None):
    """Roll forward one alternative with DQN + forbidden action mask. Returns best non-crashed result."""
    import torch

    forbidden       = set(alt.get("forbidden", []))
    brake_escalate  = alt.get("brake_escalate", False)
    n_actions       = 5

    lb = lookback_steps if lookback_steps is not None else n_steps  # pinpoint index within rollout

    best_result = None

    for attempt in range(max(1, n_tries)):
        if brake_escalate:
            # force SLOWER for whole approach; model takes over after pinpoint
            force_brake_from = 0
            use_eps          = False
        else:
            force_brake_from = lb   # no forced braking
            use_eps          = (attempt > 0 and len(forbidden) > 0)

        cfg = {**env_cfg, "offscreen_rendering": True, "real_time_rendering": False}
        env = gym.make("highway-v0", render_mode="rgb_array", config=cfg)

        actions_taken = []
        try:
            env.reset()
            _set_scene_from_obs(env, start_obs)

            # warmup skipped, model acts from step 0 (IDLE warmup worsens tight scenes)
            obs = start_obs
            effective_warmup = 0
            for _ in range(effective_warmup):
                obs, _, done, truncated, info = env.step(IDLE)
                if done or truncated:
                    break   # crashed or ended, model phase will handle it

            obs_frames   = [obs]
            rgb_frames   = []
            total_reward = 0.0
            crashed      = False

            for step_i in range(n_steps):
                if brake_escalate and force_brake_from <= step_i < lb:
                    action = SLOWER
                else:
                    obs_t, _ = model.policy.obs_to_tensor(obs)
                    with torch.no_grad():
                        q_vals = model.policy.q_net(obs_t).cpu().numpy()[0].copy()

                    for a in forbidden:
                        if 0 <= a < len(q_vals):
                            q_vals[a] = -np.inf

                    if use_eps and len(forbidden) > 0 and np.random.random() < epsilon:
                        allowed = [a for a in range(n_actions) if a not in forbidden]
                        action = int(np.random.choice(allowed)) if allowed else int(np.argmax(q_vals))
                    else:
                        action = int(np.argmax(q_vals))

                actions_taken.append(action)
                obs, reward, done, truncated, info = env.step(action)
                obs_frames.append(obs)
                total_reward += float(reward)
                if info.get("crashed", False):
                    crashed = True
                try:
                    frame = env.render()
                    if frame is not None:
                        rgb_frames.append(frame.copy())
                except Exception:
                    pass
                if done or truncated:
                    break

        finally:
            env.close()

        candidate = {
            "name":         alt["name"],
            "desc":         alt.get("desc", ""),
            "actions":      actions_taken,
            "success":      True,
            "obs_seq":      obs_frames,
            "frames":       rgb_frames,
            "crashed":      crashed,
            "total_reward": total_reward,
        }

        if best_result is None:
            best_result = candidate
        elif best_result["crashed"] and not crashed:
            best_result = candidate
        elif (not best_result["crashed"]) and (not crashed):
            if total_reward > best_result["total_reward"]:
                best_result = candidate

    if best_result is None:
        best_result = {
            "name":         alt["name"],
            "desc":         alt.get("desc", ""),
            "actions":      [],
            "success":      False,
            "obs_seq":      [],
            "frames":       [],
            "crashed":      True,
            "total_reward": 0.0,
            "error":        "No attempts completed",
        }

    return best_result


def _run_alternative(pinpoint_obs, alt, env_cfg):
    """Run a fixed action sequence from pinpoint_obs. Returns a result dict."""
    # rgb_array render so we can capture frames without a display window
    cfg = {**env_cfg, "offscreen_rendering": True, "real_time_rendering": False}
    env = gym.make("highway-v0", render_mode="rgb_array", config=cfg)

    try:
        env.reset()
        _set_scene_from_obs(env, pinpoint_obs)

        obs_frames   = [pinpoint_obs]
        rgb_frames   = []
        total_reward = 0.0
        crashed      = False

        for action in alt["actions"]:
            obs, reward, done, truncated, info = env.step(int(action))
            obs_frames.append(obs)
            total_reward += float(reward)
            if info.get("crashed", False):
                crashed = True
            try:
                frame = env.render()
                if frame is not None:
                    rgb_frames.append(frame)
            except Exception:
                pass
            if done or truncated:
                break

    finally:
        env.close()

    return {
        "name":         alt["name"],
        "actions":      alt["actions"],
        "success":      True,
        "obs_seq":      obs_frames,
        "frames":       rgb_frames,
        "crashed":      crashed,
        "total_reward": total_reward,
    }


def _set_scene_from_obs(env, obs):
    """Place ego and other vehicles from a normalised obs. Approximate: snapped to lane centres."""
    road = env.unwrapped.road
    ego  = env.unwrapped.vehicle

    ego_y_norm  = float(obs[0][2])
    ego_vx_norm = float(obs[0][3])
    ego_vy_norm = float(obs[0][4])

    ego_y  = ego_y_norm  * Y_SCALE
    ego_vx = (ego_vx_norm + 1.0) * (VX_SCALE / 2.0)   # lmap inversion: obs=0.25 -> 25 m/s
    ego_vy = ego_vy_norm * VY_SCALE

    ego.position = np.array([EGO_X_FIXED, ego_y])
    ego.speed    = float(np.linalg.norm([ego_vx, ego_vy]))
    ego.heading  = float(np.arctan2(ego_vy, max(ego_vx, 0.1)))

    ego_lane_idx = _nearest_lane_idx(road, ego_y, EGO_X_FIXED)
    if ego_lane_idx is not None:
        ego.lane_index = ego_lane_idx
        ego.lane       = road.network.get_lane(ego_lane_idx)
        # clear pending lane-change target so IDLE truly means stay here
        if hasattr(ego, "target_lane_index"):
            ego.target_lane_index = ego_lane_idx

    road.vehicles = [v for v in road.vehicles if v is ego]

    from highway_env.vehicle.behavior import IDMVehicle

    for row in obs[1:]:
        p, xr, yr, vxr, vyr = (float(v) for v in row)
        if p < PRESENCE_MIN:
            continue

        other_dx  = xr  * X_REL_SCALE
        other_dy  = yr  * Y_SCALE
        other_dvx = vxr * VX_REL_SCALE   # relative speed (negative = slower than ego)

        other_x  = EGO_X_FIXED + other_dx
        other_y  = ego_y       + other_dy
        other_vx = max(1.0, ego_vx + other_dvx)   # clamp to positive forward speed

        other_lane_idx = _nearest_lane_idx(road, other_y, other_x)
        if other_lane_idx is None:
            continue   # off-road, skip it

        try:
            lane_obj = road.network.get_lane(other_lane_idx)
            vehicle  = IDMVehicle(road, [other_x, other_y],
                                  speed=other_vx, heading=0.0)
            vehicle.lane_index = other_lane_idx
            vehicle.lane       = lane_obj
            road.vehicles.append(vehicle)
        except Exception:
            pass   # silently skip vehicles that can't be placed


def _nearest_lane_idx(road, y_actual, x_actual=EGO_X_FIXED):
    """Return (from, to, lane_id) of the lane centre closest to y_actual. None if road is empty."""
    best_idx  = None
    best_dist = float("inf")

    for from_node, to_nodes in road.network.graph.items():
        for to_node, lanes in to_nodes.items():
            for i, lane in enumerate(lanes):
                try:
                    lane_y = lane.position(x_actual, 0)[1]
                    dist   = abs(lane_y - y_actual)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx  = (from_node, to_node, i)
                except Exception:
                    continue

    return best_idx


def _draw_obs_on_ax(ax, obs, title=""):
    """Bird's-eye schematic of one normalised obs frame. Ego centred, lanes horizontal."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    LANE_WIDTH_NORM = 0.33
    N_LANES         = 3
    X_HALF          = 0.4   # ±0.4 normalised units shown

    # Road background
    ax.set_facecolor("#1e2c1e")
    for i in range(N_LANES):
        shade = 0.16 + 0.03 * (i % 2)
        ax.add_patch(patches.Rectangle(
            (-X_HALF, i * LANE_WIDTH_NORM), 2 * X_HALF, LANE_WIDTH_NORM,
            color=(shade, shade + 0.02, shade), zorder=0,
        ))

    # Lane dividers
    for i in range(N_LANES + 1):
        lw = 1.2 if (i == 0 or i == N_LANES) else 0.6
        ax.axhline(i * LANE_WIDTH_NORM, color="#808080", lw=lw, zorder=1)

    ego_y = float(obs[0][2])

    # Other vehicles
    VEH_W, VEH_H = 0.06, 0.025
    for row in obs[1:]:
        p, xr, yr, vxr, _ = (float(v) for v in row)
        if p < PRESENCE_MIN:
            continue
        cx = xr
        cy = ego_y + yr
        if vxr < -0.025:  color = "#e05050"
        elif vxr >  0.025: color = "#50c050"
        else:              color = "#909090"
        ax.add_patch(patches.FancyBboxPatch(
            (cx - VEH_W / 2, cy - VEH_H / 2), VEH_W, VEH_H,
            boxstyle="round,pad=0.003", color=color, zorder=3,
        ))

    # Ego
    ax.add_patch(patches.FancyBboxPatch(
        (-VEH_W / 2, ego_y - VEH_H / 2), VEH_W, VEH_H,
        boxstyle="round,pad=0.003", color="#5080e8", zorder=4,
    ))

    ax.set_xlim(-X_HALF, X_HALF)
    ax.set_ylim(-0.05, N_LANES * LANE_WIDTH_NORM + 0.05)
    ax.set_aspect("auto")
    ax.set_title(title, fontsize=8, pad=3)
    ax.set_xlabel("x (ego-relative)", fontsize=7)
    ax.set_ylabel("y (abs norm)",     fontsize=7)
    ax.tick_params(labelsize=6)

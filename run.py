# Watch the trained agent drive and flag the dodgy maneuvers live.
#   SPACE  : flag "that looked wrong" (grabs a few extra frames first)
#   arrows : scrub the replay, ENTER pins the exact bad frame, Q discards
#   R      : save the scene to flagged_scenes.pkl (norm_builder.ipynb reads that)
# Crashes pop a 'review' prompt so you can scrub back and pin what actually caused it.
import os
import time
import pickle
import numpy as np
import pygame
from collections import deque
import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-v0)
from stable_baselines3 import DQN
from semantic_logger import SemanticLogger, BUFFER_LEN


MODEL_PATH = r"models\DQN004_5MIL.zip"   # the baseline agent; repoint to watch a different one

INTERACTIVE = True   # False = just run it full speed, no flagging UI

EVAL_CFG = {
    "render_agent":         True,
    "real_time_rendering":  False,          # always fast; use SPACE + replay for flagging
    "show_trajectories":    False,
    "lanes_count":          3,
    "vehicles_count":       30,
    "simulation_frequency": 15,
    "policy_frequency":     2,
    "duration":             200,
    "offscreen_rendering":  False,

    "high_speed_reward":    0.8,
    "right_lane_reward":    0.0,
    "collision_reward":     -1,
    "reward_speed_range":   [22, 32],
    "normalize_reward":     True,
}

AFTERMATH_STEPS = 5     # extra steps to capture after SPACE press before showing replay
STEP_DELAY      = 0.06  # seconds per step when interactive (tune up/down for speed)

_FONT_CACHE = {}

# Constants for the little bird's-eye schematic (replay fallback when there are no real frames).
# Lanes sit at normalised y = 0, 0.33, 0.66.
_LW      = 0.33                       # lane width in normalised units
_N_LANES = 3
_Y_LO    = -_LW / 2 - 0.04           # screen bottom  (-0.205)
_Y_HI    = (_N_LANES - 0.5) * _LW + 0.04   # screen top   ( 0.865)
_Y_RNG   = _Y_HI - _Y_LO             # total y span shown
_X_SPAN  = 0.5                        # half of x range shown (±0.5 normalised)


def _get_font(size=24):
    if size not in _FONT_CACHE:
        if not pygame.font.get_init():
            pygame.font.init()
        _FONT_CACHE[size] = pygame.font.SysFont("consolas", size)
    return _FONT_CACHE[size]


def _to_screen(W, H, x_rel, y_abs):
    """Map (x_rel, y_abs) in normalised obs units to (px, py) in pixels."""
    px = int(W * 0.5 + x_rel * W / (2 * _X_SPAN))
    py = int(H * (1.0 - (y_abs - _Y_LO) / _Y_RNG))
    return px, py


def _draw_schematic(surface, obs, frame_idx, total_frames, pinpointed=None):
    """Render one normalised obs frame as a bird's-eye schematic."""
    W, H = surface.get_size()
    surface.fill((20, 30, 20))

    # Road bands, one per lane, centred on i * _LW
    lane_colors = [(45, 58, 45), (35, 46, 35)]
    for i in range(_N_LANES):
        _, py_bot = _to_screen(W, H, 0, i * _LW - _LW / 2)
        _, py_top = _to_screen(W, H, 0, i * _LW + _LW / 2)
        py_bot = min(py_bot, H)
        py_top = max(py_top, 0)
        pygame.draw.rect(surface, lane_colors[i % 2],
                         (0, py_top, W, max(1, py_bot - py_top)))

    # Lane dividers
    for i in range(_N_LANES + 1):
        _, sy = _to_screen(W, H, 0, (i - 0.5) * _LW)
        sy = max(0, min(H, sy))
        lw = 2 if (i == 0 or i == _N_LANES) else 1
        pygame.draw.line(surface, (130, 130, 130), (0, sy), (W, sy), lw)

    ego_y = float(obs[0][2])

    # Other vehicles, coloured by relative longitudinal speed
    for row in obs[1:]:
        p, xr, yr, vxr, _ = (float(v) for v in row)
        if p < 0.5:
            continue
        sx, sy = _to_screen(W, H, xr, ego_y + yr)
        if not (0 <= sx <= W and 0 <= sy <= H):
            continue
        color = (210, 70, 70) if vxr < -0.025 else (70, 200, 70) if vxr > 0.025 else (150, 150, 150)
        pygame.draw.rect(surface, color, (sx - 11, sy - 5, 22, 10))

    # Ego vehicle (always at x=0, y=ego_y)
    ex, ey = _to_screen(W, H, 0.0, ego_y)
    pygame.draw.rect(surface, (80, 130, 230), (ex - 14, ey - 6, 28, 12))

    # HUD
    font  = _get_font(20)
    pin_s = f"  ★ pinpointed" if pinpointed == frame_idx else ""
    lines = [
        f"Frame {frame_idx + 1} / {total_frames}{pin_s}",
        "\u2190 \u2192  step frame    ENTER  confirm bad frame    Q  discard",
    ]
    for i, txt in enumerate(lines):
        surf = font.render(txt, True, (230, 230, 230))
        bg   = pygame.Surface((surf.get_width() + 8, surf.get_height() + 4), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 160))
        surface.blit(bg,   (6, 6 + i * 26))
        surface.blit(surf, (10, 8 + i * 26))

    pygame.display.flip()


def _replay_and_pinpoint(buf_snapshot, surface, frame_snapshot=None,
                          start_at_end=False, banner=None):
    """
    Frame-by-frame replay. LEFT/RIGHT to step, ENTER to confirm bad frame, Q to discard.
    start_at_end=True starts at the last frame (useful for crash review).
    Returns pinpoint_idx (int) or None if discarded.
    """
    n   = len(buf_snapshot)
    idx = n - 1 if start_at_end else 0
    print(f"\n[REPLAY] {n} frames. Arrow keys to step, ENTER to confirm the bad frame.")

    W, H = surface.get_size()
    font = _get_font(12)
    ROW_H = 15   # px per text row

    def _draw_frame(i, pinpointed):
        if frame_snapshot and i < len(frame_snapshot):
            scaled = pygame.transform.scale(frame_snapshot[i], (W, H))
            surface.blit(scaled, (0, 0))
        else:
            _draw_schematic(surface, np.array(buf_snapshot[i]), i, n, pinpointed)
            return

        pin_s = " *" if pinpointed == i else ""
        lines = [f"F{i+1}/{n}{pin_s}  <- -> step   ENTER confirm   Q discard"]
        if banner:
            lines.append(banner)
        start_y = H - len(lines) * ROW_H - 4
        for row, txt in enumerate(lines):
            colour = (255, 220, 60) if (banner and row == len(lines) - 1) else (220, 220, 220)
            surf = font.render(txt, True, colour)
            bg   = pygame.Surface((surf.get_width() + 6, surf.get_height() + 2),
                                  pygame.SRCALPHA)
            bg.fill((0, 0, 0, 160))
            y = start_y + row * ROW_H
            surface.blit(bg,   (4, y))
            surface.blit(surf, (7, y + 1))
        pygame.display.flip()

    prev = {k: False for k in (pygame.K_LEFT, pygame.K_RIGHT,
                                pygame.K_RETURN, pygame.K_KP_ENTER,
                                pygame.K_q, pygame.K_ESCAPE)}

    while True:
        _draw_frame(idx, pinpointed=idx)
        pygame.event.pump()
        keys = pygame.key.get_pressed()

        right_edge = bool(keys[pygame.K_RIGHT])
        left_edge  = bool(keys[pygame.K_LEFT])
        enter_edge = bool(keys[pygame.K_RETURN]) or bool(keys[pygame.K_KP_ENTER])
        quit_edge  = bool(keys[pygame.K_q]) or bool(keys[pygame.K_ESCAPE])

        if right_edge and not prev[pygame.K_RIGHT]:
            idx = min(idx + 1, n - 1)
        if left_edge and not prev[pygame.K_LEFT]:
            idx = max(idx - 1, 0)

        if enter_edge and not prev[pygame.K_RETURN]:
            print(f"  Pinpointed at frame {idx + 1}/{n}")
            return idx

        if quit_edge and not prev[pygame.K_q]:
            print("  Flag discarded.")
            return None

        prev[pygame.K_RIGHT]     = right_edge
        prev[pygame.K_LEFT]      = left_edge
        prev[pygame.K_RETURN]    = enter_edge
        prev[pygame.K_KP_ENTER]  = enter_edge
        prev[pygame.K_q]         = quit_edge
        prev[pygame.K_ESCAPE]    = quit_edge

        time.sleep(0.03)   # ~33 fps poll rate


def _show_menu(surface):
    """Menu overlay: R=save scene, S=skip, Q=quit."""
    W = surface.get_size()[0]
    surface.fill((18, 22, 18))
    font  = _get_font(26)
    small = _get_font(22)
    lines = [
        ("FLAGGED MANEUVER", (230, 200, 80)),
        ("", None),
        ("[R]  Save scene, then open norm_builder.ipynb to reconstruct alternatives", (180, 230, 180)),
        ("[S]  Skip (flag still gets recorded in CSV), jump to next episode",          (180, 180, 230)),
        ("[Q]  Quit evaluation",                                                   (230, 130, 130)),
        ("", None),
        ("Press R / S / Q ...", (160, 160, 160)),
    ]
    for i, (txt, color) in enumerate(lines):
        if not txt:
            continue
        f    = font if i == 0 else small
        surf = f.render(txt, True, color)
        surface.blit(surf, (W // 2 - surf.get_width() // 2, 80 + i * 38))
    pygame.display.flip()

    print("  Pygame window: [R] save scene  [S] skip/continue  [Q] quit")

    # wait for ENTER release from pinpoint before reading menu input
    while pygame.key.get_pressed()[pygame.K_RETURN] or pygame.key.get_pressed()[pygame.K_KP_ENTER]:
        pygame.event.pump()
        time.sleep(0.03)

    while True:
        pygame.event.pump()
        keys = pygame.key.get_pressed()
        if keys[pygame.K_r]:
            time.sleep(0.15)
            return "R"
        if keys[pygame.K_s] or keys[pygame.K_RETURN] or keys[pygame.K_KP_ENTER]:
            time.sleep(0.15)
            return "S"
        if keys[pygame.K_q] or keys[pygame.K_ESCAPE]:
            time.sleep(0.15)
            return "Q"
        time.sleep(0.04)


def _prompt_crash_review(surface):
    """Show crash prompt on pygame window. Returns 'c' (review) or 'skip'."""
    W = surface.get_size()[0]
    font  = _get_font(26)
    small = _get_font(22)
    lines = [
        ("CRASH DETECTED", (230, 80, 80)),
        ("", None),
        ("[C]  Review, navigate back to find the causal maneuver", (180, 230, 180)),
        ("[ENTER / S]  Skip this crash",                            (180, 180, 230)),
    ]
    surface.fill((18, 18, 22))
    for i, (txt, color) in enumerate(lines):
        if not txt:
            continue
        f    = font if i == 0 else small
        surf = f.render(txt, True, color)
        surface.blit(surf, (W // 2 - surf.get_width() // 2, 100 + i * 42))
    pygame.display.flip()

    pygame.event.clear()
    while True:
        pygame.event.pump()
        keys = pygame.key.get_pressed()
        if keys[pygame.K_c]:
            time.sleep(0.15)
            return 'c'
        if keys[pygame.K_s] or keys[pygame.K_RETURN] or keys[pygame.K_KP_ENTER]:
            time.sleep(0.15)
            return 'skip'
        time.sleep(0.04)


def _save_flagged_scene(logger, ep, buf_snapshot, pinpoint_idx,
                        frame_snapshot=None, scenes_path="flagged_scenes.pkl",
                        step_override=None):
    """Save flagged obs buffer + rendered frames to flagged_scenes.pkl for notebook reconstruction."""
    _SAVE_W = 400
    frames = []
    if frame_snapshot:
        for surf in frame_snapshot:
            orig_w, orig_h = surf.get_size()
            target_h = max(1, int(orig_h * _SAVE_W / orig_w))
            small = pygame.transform.scale(surf, (_SAVE_W, target_h))
            arr   = pygame.surfarray.array3d(small)   # (W, H, 3)
            frames.append(arr.transpose(1, 0, 2))     # (H, W, 3) for imshow

    entry = {
        "episode":      ep,
        "step_at_flag": step_override if step_override is not None else logger.step,
        "pinpoint_idx": pinpoint_idx,
        "obs_seq":      [np.array(o, dtype=np.float32) for o in buf_snapshot],
        "frames":       frames,
        "seed":         logger._seed,
    }
    existing = []
    if os.path.exists(scenes_path):
        with open(scenes_path, "rb") as f:
            existing = pickle.load(f)
    existing.append(entry)
    with open(scenes_path, "wb") as f:
        pickle.dump(existing, f)
    print(f"  Saved to {scenes_path} ({len(existing)} scene(s) total)")
    print("  Open norm_builder.ipynb -> Cell 3 to reconstruct alternatives.")


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Could not find model at {MODEL_PATH}")
        exit()

    env    = gym.make("highway-v0", render_mode="human", config=EVAL_CFG)
    model  = DQN.load(MODEL_PATH)
    logger = SemanticLogger(filepath="maneuver_log.csv")

    if INTERACTIVE:
        print("Controls:  SPACE = flag bad maneuver | Q / Esc = quit")

    space_prev      = False   # debounce for SPACE
    flag_countdown  = 0       # steps remaining after a flag press
    buf_at_flag     = None    # obs buffer snapshot taken after countdown
    frame_buf       = deque(maxlen=BUFFER_LEN)  # parallel rendered-frame capture
    crash_frame_buf = deque(maxlen=60)           # longer buffer for crash retrospective
    crash_events    = []                          # crash snapshots pending review

    for ep in range(1, 2001):
        obs, info = env.reset()
        logger.reset()

        done = truncated = False
        total_reward = 0.0
        episode_quit = False

        if ep % 100 == 0:
            print(f"Episode {ep}...")

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            logger.log_step(obs, reward, action)

            if not INTERACTIVE:
                continue

            # Capture the frame highway-env just rendered to the display
            _surf = pygame.display.get_surface().copy()
            frame_buf.append(_surf)
            crash_frame_buf.append(_surf)

            # slice crash_frame_buf to match obs length so frame[i] corresponds to obs[i]
            if (done or truncated) and info.get("crashed", False):
                obs_snap   = list(logger.buf)
                frame_snap = list(crash_frame_buf)[-len(obs_snap):]
                crash_events.append({
                    "obs_snapshot":   obs_snap,
                    "frame_snapshot": frame_snap,
                    "step_at_crash":  logger.step,
                    "episode":        ep,
                })

            time.sleep(STEP_DELAY)

            keys      = pygame.key.get_pressed()
            space_now = bool(keys[pygame.K_SPACE])

            if keys[pygame.K_q] or keys[pygame.K_ESCAPE]:
                episode_quit = True
                break

            # rising-edge SPACE, flag and start the aftermath countdown
            if space_now and not space_prev and flag_countdown == 0:
                logger.flag_current_maneuver()
                flag_countdown = AFTERMATH_STEPS
                print(f"  [FLAGGED] ep={ep} step={logger.step}, capturing {AFTERMATH_STEPS} more steps...")

            space_prev = space_now

            # countdown done, pause for replay + menu
            if flag_countdown > 0:
                flag_countdown -= 1
                if flag_countdown == 0:
                    buf_snapshot   = list(logger.buf)
                    frame_snapshot = list(frame_buf)

                    surface      = pygame.display.get_surface()
                    pinpoint_idx = _replay_and_pinpoint(buf_snapshot, surface,
                                                        frame_snapshot)

                    if pinpoint_idx is None:
                        print("  Flag discarded, resuming episode.")
                    else:
                        choice = _show_menu(surface)
                        if choice == "R":
                            _save_flagged_scene(logger, ep, buf_snapshot, pinpoint_idx,
                                                frame_snapshot)
                            print("  Saved, resuming episode.")
                        elif choice == "S":
                            print("  Flag recorded, resuming episode.")
                        elif choice == "Q":
                            episode_quit = True
                            done         = True
                    env.render()

        if info.get("crashed", False):
            logger.notify_crash()
            print(f"\n[CRASH] Episode {ep} ended in crash.")

        print(f"Episode {ep} finished. Total Reward: {total_reward:.2f}")

        if INTERACTIVE and crash_events:
            for ev in crash_events:
                print(f"\n[CRASH] Episode {ev['episode']}: C to review, ENTER/S to skip (pygame window)")
                surface = pygame.display.get_surface()
                raw     = _prompt_crash_review(surface)
                if raw == "c":
                    pinpoint_idx = _replay_and_pinpoint(
                        ev["obs_snapshot"], surface,
                        frame_snapshot=ev["frame_snapshot"],
                        start_at_end=True,
                        banner="CRASH REVIEW: navigate BACK to the causal maneuver, then ENTER",
                    )
                    if pinpoint_idx is not None:
                        _save_flagged_scene(
                            logger, ev["episode"],
                            ev["obs_snapshot"], pinpoint_idx,
                            frame_snapshot=ev["frame_snapshot"],
                            step_override=ev["step_at_crash"],
                        )
                        logger.flag_current_maneuver()
                        print("  Crash scene saved.")
                    env.render()
            crash_events.clear()

        if episode_quit:
            print("Quitting evaluation.")
            break

    print("Evaluation complete.")
    env.close()

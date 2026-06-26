# Turns the raw obs stream into one row per lane-change.
# Little state machine: IDLE -> ACTIVE (car starts drifting sideways) -> IDLE (settled).
# Along the way it measures the stuff RIPPER cares about: rear/front gaps, speed delta,
# did the car behind brake, was it a zig-zag, did it crash. Rows go to maneuver_log.csv;
# the rolling obs buffer gets dumped to <name>_snapshots.npz for the reconstructor.
import csv
import os
import numpy as np
from collections import deque


LANE_WIDTH    = 0.33
VY_TRIGGER    = 0.022
SETTLE_Y      = 0.07
SETTLE_STEPS  = 3
BUFFER_LEN    = 30   # rolling obs buffer length
BRAKE_THRESH  = 0.006   # ego-adjusted vx drop threshold for brake detection
EVADE_INIT_MAX = 0.60   # initial rear gap must be within this to watch for evasion
EVADE_GAP_JUMP = 0.04   # gap growth needed to flag evasion
ZIGZAG_WIN    = 15      # steps window for cross-event zig-zag
MIN_DRIFT     = 0.09
LANE_TOL      = 0.18    # y-tolerance for lane membership

# Heads up on the obs layout (highway-v0, normalized): obs[0] is the ego in absolute
# terms, obs[1:] are the other cars *relative* to ego. So _closest() shifts a lane's
# y into ego-relative space before comparing, and a negative relative vx = that car
# is slower than us (which is how the overtake/brake checks below work).

CSV_HEADERS = [
    "episode", "step",
    "maneuver", "direction",
    "start_lane", "end_lane",
    "duration",
    "pre_speed", "post_speed", "speed_delta",
    "was_overtake",
    # mins observed during the entire event
    "min_gap_front", "min_gap_rear",
    # snapshot at event open, useful ILP antecedent features
    "init_gap_front",
    "init_gap_rear_c",   # rear gap in current lane at open
    "init_gap_rear_t",   # rear gap in target lane at open
    "n_vehicles",        # visible vehicles in obs at open
    "peak_vy",
    "caused_brake", "brake_magnitude",
    "follower_evaded",
    "zig_zag",
    "reversals",         # direction changes within this event
    "min_reward",
    "user_flagged",      # set via flag_current_maneuver(); patched via index -2
    "caused_crash",      # always last; notify_crash() patches via index -1
]


class SemanticLogger:
    def __init__(self, filepath="maneuver_log.csv"):
        self.filepath = filepath
        self.episode  = 0
        self._seed    = None
        with open(filepath, 'w', newline='') as f:
            csv.writer(f).writerow(CSV_HEADERS)
        self._reset_state()

    def reset(self):
        if self.ev is not None:
            end = self.ev["lane_track"]  # use crossing-based lane, not rounding
            self._close(0.0, end, 0.0)
        self._flush_pending()
        self._save_obs_snapshots()
        self.episode += 1
        self._reset_state()

    def log_seed(self, seed):
        """Store the episode seed for scene reconstruction."""
        self._seed = seed

    def flag_current_maneuver(self):
        """Mark the active or most recently closed maneuver as user_flagged=1 in CSV and NPZ."""
        if self.ev is not None:
            self.ev["user_flagged"] = True
        elif self._pending_row is not None:
            self._pending_row[-2] = 1          # user_flagged is second-to-last column
            if self._obs_buf:
                self._obs_buf[-1]["user_flagged"] = 1
        else:
            self._flagged = True               # pre-arm: carry into next _open()

    def notify_crash(self):
        """Patch caused_crash=1 onto the active or pending maneuver row. Call before reset()."""
        if self.ev is not None:
            self.ev["caused_crash"] = True
        elif self._pending_row is not None:
            self._pending_row[-1] = 1   # caused_crash is the last column

    def log_step(self, obs, reward, action=None):
        self.step += 1
        self.buf.append(obs)
        self._last_action = int(action) if action is not None else -1

        ego_y  = float(obs[0][2])
        ego_vx = float(obs[0][3])
        ego_vy = float(obs[0][4])
        lane   = _lane_idx(ego_y)
        dc     = abs(ego_y - lane * LANE_WIDTH)

        if self.cur_lane is None:
            self.cur_lane = lane

        # IDLE
        if self.state == "IDLE":
            # keep pre-drift baselines fresh until movement starts
            self._refresh_idle(obs, ego_y, ego_vx, lane)

            if abs(ego_vy) > VY_TRIGGER or dc > SETTLE_Y:
                self._open(obs, ego_y, ego_vx, ego_vy, lane)
                self.state      = "ACTIVE"
                self.settle_cnt = 0

        # ACTIVE
        if self.state == "ACTIVE":
            prev_lane_track = self.ev["lane_track"]
            self._tick(obs, ego_y, ego_vx, ego_vy, lane, reward)

            if self.ev["lane_track"] != prev_lane_track:
                # Boundary just crossed, log this transit immediately, then
                # reopen from the new lane so every crossing gets its own row.
                new_lane = self.ev["lane_track"]
                self._close(ego_vx, new_lane, reward)
                self._open(obs, ego_y, ego_vx, ego_vy, new_lane)
                self.settle_cnt = 0
            else:
                # no crossing this step, wait for settlement
                active_lane = self.ev["lane_track"]
                dc_active   = abs(ego_y - active_lane * LANE_WIDTH)
                grace       = (self.step - self.ev["last_crossing_step"]) >= 2
                settled     = dc_active < SETTLE_Y and abs(ego_vy) < VY_TRIGGER * 0.6 and grace
                self.settle_cnt = self.settle_cnt + 1 if settled else 0

                if self.settle_cnt >= SETTLE_STEPS:
                    self._close(ego_vx, active_lane, reward)
                    self.state      = "IDLE"
                    self.settle_cnt = 0
                    self.cur_lane   = active_lane

    def _refresh_idle(self, obs, ego_y, ego_vx, lane):
        """Record rear vx per lane while idle, so we have a pre-drift baseline when merging starts."""
        self._idle_ego_vx = ego_vx
        for off in [-1, 0, 1]:
            ly = (lane + off) * LANE_WIDTH
            if ly < 0:
                continue
            _, vx = _closest(obs, ly, "rear", ego_y)
            if vx is not None:
                self._idle_vx[ly] = vx

    def _open(self, obs, ego_y, ego_vx, ego_vy, lane):
        direction = "R" if ego_vy >= 0 else "L"
        t_lane    = lane + (1 if direction == "R" else -1)
        t_y       = t_lane * LANE_WIDTH
        c_y       = lane   * LANE_WIDTH

        # pre-drift baselines; fall back to current obs if vehicle wasn't visible during idle
        pre_spd = self._idle_ego_vx if self._idle_ego_vx is not None else ego_vx
        bvx_t   = self._idle_vx.get(t_y) or _rear_vx(obs, t_y, ego_y)
        bvx_c   = self._idle_vx.get(c_y) or _rear_vx(obs, c_y, ego_y)

        # is there a slower vehicle directly ahead? fvx negative = slower than ego
        fd, fvx = _closest(obs, c_y, "front", ego_y)
        was_ot  = (fd < 0.20 and fvx is not None and fvx < -0.02)

        init_gap_t, _ = _closest(obs, t_y, "rear", ego_y)
        init_gap_c, _ = _closest(obs, c_y, "rear", ego_y)
        n_vehicles     = sum(1 for r in obs[1:] if float(r[0]) > 0.5)

        # consume any pre-armed flag
        flagged        = self._flagged
        self._flagged  = False

        self.ev = dict(
            step0              = self.step,
            start_lane         = lane,
            direction          = direction,
            t_lane             = t_lane,
            t_y                = t_y,
            c_y                = c_y,
            ego_y              = ego_y,
            pre_spd            = pre_spd,
            cur_vx             = ego_vx,
            was_ot             = was_ot,
            min_gf             = float("inf"),
            min_gr             = float("inf"),
            init_gf            = fd,           # front gap at open
            init_gap_t         = init_gap_t,   # rear gap in target lane at open
            init_gap_c         = init_gap_c,   # rear gap in current lane at open
            n_vehicles         = n_vehicles,
            peak_vy            = abs(ego_vy),
            max_drift          = abs(ego_y - c_y),
            min_rw             = float("inf"),
            brake              = False,
            brake_mag          = 0.0,
            evaded             = False,
            reversals          = 0,
            bvx_t              = bvx_t,
            bvx_c              = bvx_c,
            # running min rear gap per lane, catches cut-offs where the victim only appears after crossing
            min_gap_t_seen     = init_gap_t,
            min_gap_c_seen     = init_gap_c,
            lane_track         = lane,
            last_crossing_step = -999,
            total_crossings    = 0,
            caused_crash       = False,
            user_flagged       = flagged,
            obs_before         = np.array(obs, dtype=np.float32),
            obs_last           = np.array(obs, dtype=np.float32),
            action             = self._last_action,
        )

    def _tick(self, obs, ego_y, ego_vx, ego_vy, lane, reward):
        ev = self.ev

        # boundary crossing detection
        prev_y  = ev["ego_y"]
        right_b = (ev["lane_track"] + 0.5) * LANE_WIDTH
        left_b  = (ev["lane_track"] - 0.5) * LANE_WIDTH
        if ego_y > right_b and prev_y <= right_b:
            ev["lane_track"] += 1
            ev["last_crossing_step"] = self.step
            ev["total_crossings"]    += 1
        elif ego_y < left_b and prev_y >= left_b and ev["lane_track"] > 0:
            ev["lane_track"] -= 1
            ev["last_crossing_step"] = self.step
            ev["total_crossings"]    += 1

        ev["obs_last"]  = np.array(obs, dtype=np.float32)
        ev["cur_vx"]    = ego_vx
        ev["ego_y"]     = ego_y
        ev["min_rw"]    = min(ev["min_rw"],    reward)
        ev["peak_vy"]   = max(ev["peak_vy"],   abs(ego_vy))
        ev["max_drift"] = max(ev["max_drift"], abs(ego_y - ev["start_lane"] * LANE_WIDTH))

        # direction reversal tracking (count only, no ZZ flag, avoids vy oscillation FP)
        if abs(ego_vy) > VY_TRIGGER:
            new_dir = "R" if ego_vy > 0 else "L"
            if new_dir != ev["direction"]:
                ev["direction"] = new_dir
                ev["reversals"] += 1
                new_t = lane + (1 if new_dir == "R" else -1)
                ev["t_lane"]         = new_t
                ev["t_y"]            = new_t * LANE_WIDTH
                ev["init_gap_t"], _  = _closest(obs, ev["t_y"], "rear", ego_y)
                ev["min_gap_t_seen"] = ev["init_gap_t"]   # reset min for new target
                ev["bvx_t"]          = self._idle_vx.get(ev["t_y"]) or _rear_vx(obs, ev["t_y"], ego_y)

        fd, _ = _closest(obs, ev["t_y"], "front", ego_y)
        ev["min_gf"] = min(ev["min_gf"], fd)

        # evasion only tracked for target lane (current-lane followers may be overtaking)
        self._check_rear(obs, ego_y, ev["t_y"], "bvx_t", "min_gap_t_seen", check_evade=True)
        self._check_rear(obs, ego_y, ev["c_y"], "bvx_c", "min_gap_c_seen", check_evade=False)

    def _check_rear(self, obs, ego_y, lane_y, bvx_key, min_gap_key, check_evade=True):
        ev = self.ev
        curr_gap, curr_vx = _closest(obs, lane_y, "rear", ego_y)

        ev[min_gap_key] = min(ev[min_gap_key], curr_gap)
        min_gap_seen = ev[min_gap_key]

        bvx = ev[bvx_key]
        if bvx is None and curr_vx is not None:
            # vehicle wasn't visible during idle, capture late baseline
            ev[bvx_key] = curr_vx
        elif bvx is not None and curr_vx is not None:
            ego_gain    = ev["cur_vx"] - ev["pre_spd"]
            actual_drop = (bvx - curr_vx) - ego_gain
            if actual_drop > BRAKE_THRESH:
                ev["brake"]     = True
                ev["brake_mag"] = max(ev["brake_mag"], actual_drop)

        ev["min_gr"] = min(ev["min_gr"], curr_gap)

        # Evasion (not working)
        if (check_evade
                and not ev["was_ot"]
                and curr_gap < float("inf")
                and min_gap_seen < EVADE_INIT_MAX
                and curr_gap > min_gap_seen + EVADE_GAP_JUMP):
            ev["evaded"] = True

    def _close(self, ego_vx, end_lane, reward):
        ev    = self.ev
        start = ev["start_lane"]
        dur   = self.step - ev["step0"]
        dspd  = ego_vx - ev["pre_spd"]
        delta = end_lane - start

        if delta == 0:
            # use crossings, not drift distance
            label = "Half_Merge" if ev["total_crossings"] >= 1 else "Aborted"
        elif abs(delta) == 1:
            label = "Lane_Change"
        else:
            label = "Multi_Lane"

        # within-event zigzag: swivelled back and forth (3+ crossings, 2+ reversals)
        within_zz = ev["total_crossings"] >= 3 and ev["reversals"] >= 2 and not ev["was_ot"]
        zz = within_zz or self._check_zz(ev["direction"], ev["was_ot"], dspd)

        self.recent.append(dict(
            step=self.step, dir=ev["direction"],
            start=start, end=end_lane, was_ot=ev["was_ot"],
        ))

        min_rw = ev["min_rw"] if ev["min_rw"] < float("inf") else reward

        row = [
            self.episode, ev["step0"],
            label, ev["direction"],
            start, end_lane, dur,
            round(ev["pre_spd"],   4),
            round(ego_vx,          4),
            round(dspd,            4),
            int(ev["was_ot"]),
            _fmt(ev["min_gf"]),
            _fmt(ev["min_gr"]),
            _fmt(ev["init_gf"]),
            _fmt(ev["init_gap_c"]),
            _fmt(ev["init_gap_t"]),
            ev["n_vehicles"],
            round(ev["peak_vy"],   4),
            int(ev["brake"]),
            round(ev["brake_mag"], 4),
            int(ev["evaded"]),
            int(zz),
            ev["reversals"],
            round(min_rw,          4),
            int(ev["user_flagged"]),   # index -2
            int(ev["caused_crash"]),   # index -1 (always last)
        ]
        assert len(row) == len(CSV_HEADERS), \
            f"Row/header mismatch: {len(row)} vs {len(CSV_HEADERS)}"

        # store the rolling obs buffer for scene reconstruction
        self._obs_buf.append({
            "episode":     self.episode,
            "step0":       ev["step0"],
            "obs_before":  ev["obs_before"],
            "obs_last":    ev["obs_last"],
            "action":      ev["action"],
            "user_flagged": int(ev["user_flagged"]),
            "obs_seq":     list(self.buf),   # up to BUFFER_LEN recent obs
        })

        # buffer the row so notify_crash() can patch it before flush
        self._flush_pending()
        self._pending_row = row
        self.ev = None

    def _flush_pending(self):
        if self._pending_row is None:
            return
        with open(self.filepath, 'a', newline='') as f:
            csv.writer(f).writerow(self._pending_row)
        self._pending_row = None

    def _save_obs_snapshots(self):
        """Append this episode's obs snapshots to <filepath>_snapshots.npz, keyed by (episode, step0)."""
        if not self._obs_buf:
            return

        ep    = np.array([s["episode"]     for s in self._obs_buf], dtype=np.int32)
        step  = np.array([s["step0"]       for s in self._obs_buf], dtype=np.int32)
        bef   = np.stack([s["obs_before"]  for s in self._obs_buf])
        aft   = np.stack([s["obs_last"]    for s in self._obs_buf])
        acts  = np.array([s["action"]      for s in self._obs_buf], dtype=np.int32)
        flags = np.array([s["user_flagged"] for s in self._obs_buf], dtype=np.int32)

        # right-align sequences so index -1 is always the most recent obs
        seqs, seq_lens = _pack_obs_sequences(
            [s["obs_seq"] for s in self._obs_buf], BUFFER_LEN
        )

        snap_path = self.filepath.replace(".csv", "_snapshots.npz")

        if os.path.exists(snap_path):
            with np.load(snap_path, allow_pickle=False) as ex:
                ep    = np.concatenate([ex["episode"].copy(),    ep])
                step  = np.concatenate([ex["step"].copy(),       step])
                bef   = np.concatenate([ex["obs_before"].copy(), bef])
                aft   = np.concatenate([ex["obs_after"].copy(),  aft])
                acts  = np.concatenate([ex["action"].copy(),     acts])

                # handle NPZ files written before user_flagged/obs_seq were added
                n_old = len(ex["episode"])
                if "user_flagged" in ex:
                    flags = np.concatenate([ex["user_flagged"].copy(), flags])
                else:
                    flags = np.concatenate([np.zeros(n_old, dtype=np.int32), flags])

                if "obs_seq" in ex:
                    seqs     = np.concatenate([ex["obs_seq"].copy(), seqs])
                    seq_lens = np.concatenate([ex["seq_len"].copy(), seq_lens])
                else:
                    obs_shape = seqs.shape[2:]
                    old_seqs  = np.zeros((n_old, BUFFER_LEN, *obs_shape), dtype=np.float32)
                    old_lens  = np.zeros(n_old, dtype=np.int32)
                    seqs      = np.concatenate([old_seqs, seqs])
                    seq_lens  = np.concatenate([old_lens, seq_lens])

        np.savez(
            snap_path,
            episode=ep, step=step,
            obs_before=bef, obs_after=aft,
            action=acts, user_flagged=flags,
            obs_seq=seqs, seq_len=seq_lens,
        )
        self._obs_buf = []

    def _check_zz(self, direction, was_ot, speed_delta):
        """True if a recent maneuver went the opposite direction within ZIGZAG_WIN steps (cross-event ZZ)."""
        opp = "L" if direction == "R" else "R"
        for m in reversed(self.recent):
            if self.step - m["step"] > ZIGZAG_WIN:
                break
            if m["dir"] == opp:
                if was_ot or m.get("was_ot", False):
                    continue
                if speed_delta > 0.03:
                    continue
                return True
        return False

    def _reset_state(self):
        self.step         = 0
        self.buf          = deque(maxlen=BUFFER_LEN)
        self.state        = "IDLE"
        self.settle_cnt   = 0
        self.cur_lane     = None
        self.ev           = None
        self.recent       = deque(maxlen=8)
        self._idle_vx     = {}    # lane_y_abs -> rear vx during idle
        self._idle_ego_vx = None
        self._pending_row = None  # last closed row, held so notify_crash() can patch it
        self._obs_buf     = []    # one dict per closed event, flushed to NPZ at episode end
        self._flagged     = False # pre-armed flag for the next _open()
        self._last_action = -1


def _lane_idx(y):
    return int(round(float(y) / LANE_WIDTH))


def _closest(obs, lane_y_abs, direction, ego_y):
    """Closest vehicle in lane_y_abs, in the given direction (front/rear)."""
    rel_lane_y = lane_y_abs - ego_y   # convert to ego-relative frame
    best_d, best_vx = float("inf"), None

    for row in obs[1:]:
        p, x, y, vx = row[0], row[1], row[2], row[3]
        if float(p) < 0.5 or abs(float(y) - rel_lane_y) > LANE_TOL:
            continue
        fx = float(x)
        d  = abs(fx)
        if direction == "front" and fx > 0 and d < best_d:
            best_d, best_vx = d, float(vx)
        elif direction == "rear"  and fx < 0 and d < best_d:
            best_d, best_vx = d, float(vx)

    return best_d, best_vx


def _rear_vx(obs, lane_y_abs, ego_y):
    _, vx = _closest(obs, lane_y_abs, "rear", ego_y)
    return vx


def _fmt(v):
    return round(v, 4) if v < float("inf") else -1


def _pack_obs_sequences(seq_list, max_len):
    """Pack variable-length obs sequences into a fixed (N, max_len, *obs_shape) array, right-aligned."""
    if not seq_list:
        return np.zeros((0, max_len, 1, 1), dtype=np.float32), np.zeros(0, dtype=np.int32)

    obs_shape = None
    for seq in seq_list:
        if seq:
            obs_shape = np.array(seq[0]).shape
            break
    if obs_shape is None:
        obs_shape = (5, 5)  # fallback default

    packed  = np.zeros((len(seq_list), max_len, *obs_shape), dtype=np.float32)
    lengths = np.zeros(len(seq_list), dtype=np.int32)

    for i, seq in enumerate(seq_list):
        n = min(len(seq), max_len)
        if n > 0:
            packed[i, -n:] = np.array(seq[-n:], dtype=np.float32)
        lengths[i] = n

    return packed, lengths

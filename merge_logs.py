"""Run me after eval_fast.py. It just stitches the per-env _eval_tmp_* logs
into one maneuver_log.csv + snapshots npz (and deletes the temp files)."""
import os
import csv
import numpy as np
from semantic_logger import CSV_HEADERS

N_ENVS = 16
OUT_CSV = "maneuver_log.csv"
OUT_NPZ = "maneuver_log_snapshots.npz"

# merge CSVs
ep_offset = 0
merged_rows = []

for i in range(N_ENVS):
    fname = f"_eval_tmp_{i}.csv"
    if not os.path.exists(fname):
        continue
    with open(fname, 'r') as f:
        rows = list(csv.reader(f))[1:]  # skip header
    if rows:
        max_ep = max(int(r[0]) for r in rows)
        for row in rows:
            row[0] = str(int(row[0]) + ep_offset)
            merged_rows.append(row)
        ep_offset += max_ep + 1
    os.remove(fname)
    print(f"  merged {fname} ({len(rows)} rows)")

with open(OUT_CSV, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(CSV_HEADERS)
    w.writerows(merged_rows)
print(f"Saved {len(merged_rows)} rows -> {OUT_CSV}")

# merge NPZ snapshots
ep_offset = 0
all_ep, all_step, all_bef, all_aft, all_acts = [], [], [], [], []

for i in range(N_ENVS):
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
    np.savez(OUT_NPZ,
             episode=np.concatenate(all_ep),
             step=np.concatenate(all_step),
             obs_before=np.concatenate(all_bef),
             obs_after=np.concatenate(all_aft),
             action=np.concatenate(all_acts))
    print(f"Saved snapshots -> {OUT_NPZ}")
else:
    print("No snapshot files found.")

print("Done.")

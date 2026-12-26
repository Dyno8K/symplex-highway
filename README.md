# SYMPLEX-EXT: real-time norm induction for an RL highway agent

Watch a driving agent, press a key when it does something you don't like, and get back readable if-then
rules that train the next agent to stop doing it.

This is the public version of the code from my BSc dissertation (University of Bristol, 2026, supervised by
Dr. Oliver Ray). It extends SYMPLEX (Deane and Ray, AAMAS 2025), which learns rules from expert examples.
Here there is no expert, just a person flagging bad driving as it happens.

![The flagging window, paused on the frame being marked](flagging.png)

## Result

| | Crash rate |
|---|---|
| Without the rules | 0.60 |
| With the rules | 0.23 |

Both agents had the same settings and 5 million training steps. The rates are smoothed averages from the
end of training, from one run of each, so treat them as a proof of concept.

## How it works

A DQN drives in [highway-env](https://github.com/Farama-Foundation/HighwayEnv). You watch it live and
flag maneuvers that are legal but obviously bad: cutting into a tiny gap, zig-zagging, merging into a
closing rear gap. Each flagged scene gets rebuilt and rolled forward under action masks to make a "safe"
version (the counterfactual). RIPPER then learns if-then rules from the flagged-vs-safe contrast, and
those rules go back in as per-step reward penalties for the next training run. So the loop closes: a
human flags a bad moment, a rule comes out of it, the rule shapes the reward for the next agent.

This repo is just the code for that loop. It is meant to be read and extended, not run out of the box.
Trained weights and flagged datasets are not included (see "What is not here").

## The loop

```
train.py            ->  trained DQN (models/*.zip, not shipped)
  DQN + curriculum +          |
  RuleShapingWrapper          v
                      run.py            live eval + pygame flagging
                          |   SPACE flag, scrub the replay, ENTER pin the frame, R save
                          v
              flagged_scenes.pkl  +  maneuver_log.csv / _snapshots.npz
                          |              (written by semantic_logger.py)
                          v
              norm_builder.ipynb  (calls scene_reconstructor.py to rebuild the
              load -> confirm E+ ->     scene and roll it forward under the DQN with
              reconstruct E- ->         forbidden-action masks -> the E- examples)
              RIPPER -> export
                          |
                          v
                     norms.json   (the rules RIPPER learned)
                          |
                          v
              back into train.py, RuleShapingWrapper applies the penalties
```

## Files

| File | What it does |
|---|---|
| `train.py` | Trains the DQN. `CurriculumCallback` ramps the collision penalty over training, `RuleShapingWrapper` loads `norms.json` and applies the per-step penalties. Used for both the baseline and the norm-conditioned run. |
| `run.py` | Live eval plus the flagging UI (pygame). SPACE to flag, arrow keys to scrub the replay, ENTER to pin the causal frame, R to save. Writes `flagged_scenes.pkl`. Point `MODEL_PATH` at whichever model you want to watch. |
| `semantic_logger.py` | State machine that turns the raw obs stream into one row per lane change (gap metrics, speed delta, brake detection, zig-zag, caused_crash, user_flagged). Also keeps the rolling obs buffer. This is what makes RIPPER's features readable. Imported by `run.py` and `eval_fast.py`. |
| `scene_reconstructor.py` | Rebuilds an approximate scene from a saved obs frame and rolls it forward under the DQN with forbidden-action masks to make the safe counterfactuals (E-). Holds the denormalisation constants and the lookback-escalation logic. Imported by `norm_builder.ipynb`. |
| `stats.py` | `TensorboardCallback`: logs episode length, reward, speed, crashes. Tiny but `train.py` needs it. |
| `norm_builder.ipynb` | The induction workflow: load and match flagged data, confirm E+, reconstruct E-, search the CSV for similar safe scenes, discretise into bands, run RIPPER (`wittgenstein`), export to `norms.json`. This is the core of the project. |
| `norms.json` | The rules RIPPER learned, in the condition vocabulary `RuleShapingWrapper` understands. Output of the notebook, input to training. |
| `maneuver_log.csv` + `maneuver_log_snapshots.npz` | Small paired example of the logger output, so you can open the notebook and see the data format right away. |

Extras, not part of the core flag -> induce -> shape loop:

| File | What it does |
|---|---|
| `eval_fast.py` + `merge_logs.py` | Headless batch eval across parallel envs to mass-produce `maneuver_log.csv` / `.npz` with no flagging UI. Handy for generating logs at scale. Points at `models/DQN004_5MIL.zip`. |
| `rules.ipynb` | Exploratory decision-tree analysis on the DQN004 logs. It confirmed which features matter (rear gap, speed delta, peak lateral velocity) but is not part of the deployed pipeline. Kept as a research trail. |

## norms.json

A rule is a set of conditions ANDed together. If they all hold on a step, the penalty gets added to the
reward. Separate rules are independent and their penalties stack. The two active rules are the clean
RIPPER findings. The third stays in but inactive, as a documented example of an artefact I reviewed and
threw out.

| Rule | Condition | Penalty | Active |
|---|---|---|---|
| `ripper_tiny_rear_gap` | rear gap < 0.08 (~8 m behind) | -0.20 | yes |
| `ripper_tiny_front_gap` | front gap < 0.08 (~8 m ahead) | -0.20 | yes |
| `ripper_left_merge_close_front` | left lane change AND front gap < 0.25 | -0.15 | no (E- direction-bias artefact) |

`order_index` and `active` are there so rules can be layered over several flag-induce-retrain rounds.

## Setup

Python 3.13. CPU torch is enough for eval and reconstruction:

```
python -m venv venv
venv\Scripts\activate                                     # Linux/Mac: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` is the verified working set (checked end-to-end by a headless smoke test of the whole
pipeline). It installs a bit newer than the dissertation versions, which is fine. If you bump highway-env
past 1.10.2, check `scene_reconstructor.py` first. It works around a few API quirks (the `velocity` setter
going read-only, `target_lane_index` persisting, the `lmap([0,40],[-1,1])` vx normalisation), and those are
the spots that break.

## Running it (only if you want to execute, not just read)

1. Make a venv, install the deps above.
2. Train with `python train.py`, or drop a model where `run.py`'s `MODEL_PATH` points.
3. Watch and flag: `python run.py`. The drive window opens. SPACE on a bad maneuver, scrub with the
   arrows, ENTER on the causal frame, R to save. This writes `flagged_scenes.pkl` and marks rows in
   `maneuver_log.csv`.
4. Induce: open `norm_builder.ipynb`, run the cells top to bottom. It reconstructs counterfactuals, runs
   RIPPER, and exports to `norms.json`.
5. Retrain: `python train.py` again (it loads `norms.json`). Compare against a baseline trained with an
   empty `norms.json`.
6. `tensorboard --logdir ./logs/` for the curves. `norm_fire_log_*.csv` shows how often each rule fires,
   which should drop as the agent learns to avoid the penalised behaviour.

## What is not here

`.gitignore` skips `models/`, `flagged_scenes.pkl`, `venv/`, `__pycache__/`. So a fresh checkout has the
code but no weights or flagged data, which is the point. `flagged_scenes.pkl` is the same story: only
needed if you want to replay an exact worked E+ set instead of flagging your own.

## Getting a model

The flag -> induce loop can't run without a trained DQN: both `run.py` and the reconstruction in
`norm_builder.ipynb` load one. For testing, the easy path is `DQN004_5MIL.zip` (the baseline the whole
induction was built on). Drop it in `models/` and both `run.py` and the notebook pick it up. It is not
included here (about 47 MB). Otherwise
train your own with `python train.py` and repoint `MODEL_PATH`.

## Known limitations (good first things to fix)

- E- gap features are hardcoded to "large" instead of measured off the actual counterfactual rollout, so
  RIPPER's gap rules are really driven by E+ having small gaps, not by genuine contrast.
- E- direction bias: the "no lane change" alternatives go straight, which pushed RIPPER toward treating
  left merges as violations (the artefact rule that got curated out). A more varied E- set, including
  safe left merges, would fix it.
- The gap rules only look at distance along the road, so a close car in another lane can trigger them too.
- Reconstruction is approximate. Vehicles snap to lane centres, only the 5 obs-window cars exist, and
  highway-env exposes no full-state serialisation.
- RIPPER is propositional. It can't express relational rules ("don't merge if the car behind is faster
  than you"). That needs first-order ILP, which was the original SYMPLEX route via ACUITY / ALEPH.
- 37 E+ / 57 E-, no held-out split. The rules are validated by whether they make physical sense, not by
  generalisation metrics.

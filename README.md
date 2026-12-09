# Rescue-drone navigation with PPO (MSML 642)

A quadrotor learns, with PPO, to fly to a rescue target at a **known position**
inside collapsed-building rubble. Three courses test different kinds of
constrained geometry:

| course | the hard part |
|---|---|
| `scattered_debris` | ~20 blocks up to 3 m tall, little free space at flying height |
| `narrow_channel` | a roofed, winding tunnel barely wider than the drone |
| `aperture_field` | the target lies under a debris slab, reachable only through a few holes |

The simulator is written directly on PyBullet: a 0.5 kg quadrotor driven by four
rotor forces, a cascaded velocity -> attitude controller (the policy commands a
3-D velocity, at most 1.8 m/s), 48 Hz control, 240 Hz physics.

Phase 3 puts the three courses side by side in one field with **three drones and
three targets** (one per course); any drone may rescue any target, and an episode
succeeds only when all three are rescued.

## Results

Final models, flown with exploration noise off, on layouts never used in training or
for any choice of model or setting. 95% Wilson confidence intervals.

| course | success [95% CI] | crash | timeout | episodes | test layouts (seed bases) |
|---|---|---|---|---|---|
| scattered_debris (with safety filter) | **84.4%** [81, 88] | 0.4% | 15.1% | 450 | 400, 500 |
| narrow_channel | **99.2%** [96, 100] | 0.8% | 0.0% | 126 | 100, 200 |
| aperture_field | **78.4%** [76, 81] | 15.5% | 6.1% | 1024 | 100, 200 |

What the policy observes (sensor v2/v3): 106 range rays out to 8 m, its velocity,
attitude, body rates, heading and position, the straight-line direction and distance
to the target, a 6 x 16 x 16 memory map built from its own rays during the
episode, and the **shortest collision-free path distance** to the target (from a
Dijkstra field over the known layout). Sensor v3 (scattered_debris and
aperture_field) also gets that path's **direction**. Both path inputs are
privileged: they come from the simulator's knowledge of the layout.

The scattered_debris result uses a **velocity safety filter** that is part of the
controller: before each step it caps the commanded speed toward any surface its own
64 short range rays see (`v . u <= 6 (d - 0.25)`). It was added after training; the
policy never trained with it. Without it the same policy scores 75.1% [71, 79]
(crash 12.4%) on the same 450 episodes.

The reward's progress term pays the decrease in path distance each step
(`10 (d_prev - d_now)`); it is not potential-based shaping.

### Three drones in the combined field (Phase 3)

The courses sit side by side, 8.4 m apart (24.8 m x 8 m), separated by a wall up to
2.4 m (aperture | scattered) and a full wall with one 1.5 m x 1.6 m doorway at the
tunnel mouth (scattered | channel). Three drones are dropped at random courses'
start boxes; each heads for the remaining target nearest to it along the shortest
path, re-chosen whenever a target is rescued. Drones sense only with their own
rays (which hit the other drones); there is no communication. Timeout 2400 steps
(50 s).

The final controller is a **hybrid**:

- inside a course, the drone is flown by that course's final model above (unchanged);
- on legs toward a target in another course, a **hand-written path follower** flies it
  toward the point 1.5 m ahead on its shortest path, at 1.26 m/s, with the safety filter on;
- a drone entering the channel keeps the path follower until it reaches the channel's
  start box, then holds for 0.5 s and gets a fresh memory map before the channel model
  takes over.

The path follower and the hand-off use the planned path (privileged); only the
in-course flying is learned.

| controller (fresh layouts, seed bases 500-507, 256 episodes) | all 3 rescued [95% CI] | targets rescued (of 3) | drones crashed (of 3) |
|---|---|---|---|
| the three course models alone, no transit controller | 13.3% [10, 18] | 1.73 | 1.61 |
| **hybrid (final)** | **85.2%** [80, 89] | 2.77 | 0.86 |

Multi-agent training with independent PPO (`ppo3d/train_multi.py`) was tested as an
ablation: it raised the no-transit result to 31.2%, but inside the hybrid it scored
80.9%, no better than the course models (p = 0.14).

## Layout

```
ppo3d/                 simulator, environment, policy, PPO and tools
  scenes.py            the three courses as box lists, by seed and difficulty
  geodesic.py          voxel occupancy + Dijkstra path-distance field
  drone_env.py         quadrotor physics, rays, memory map, reward, safety filter
  policy.py            actor-critic (CNN map encoder + MLP) and observation normaliser
  vecenv.py            one process per environment
  ppo.py               PPO, curriculum, held-out checkpoint selection
  train.py             training entry point (also `watch` for GUI playback)
  evaluate.py          noise-off evaluation on unseen layouts (the reported numbers)
  check_env.py         feasibility check with a non-learned path-following controller
  record.py            headless GIF recording; filmstrip.py turns GIFs into figures
  warm_start_v3.py     converts a sensor-v2 checkpoint to v3 (new inputs zero-weighted)
  multi_env.py         the combined field: three courses, three drones, three targets
  evaluate_multi.py    noise-off evaluation in the combined field, incl. the hybrid controller
  train_multi.py       independent PPO in the combined field (the Phase 3 ablation)
  multi_vecenv.py      one process per combined-field environment, for train_multi.py
models/                the three final policies (network + observation normaliser)
configs/final_models.json   per result: model, evaluation settings, test seeds, recorded result
reference/             recorded per-episode test results (three courses + combined field)
SHA256SUMS             checksums of models/, reference/ and configs/
scripts/reproduce.py   re-runs the final models and compares with reference/
scripts/verify_checksums.py
scripts/demo.py        flies one episode per course, then one three-drone episode, and narrates them
tests/                 unit tests
```

## Setup

Python 3.10. CPU is enough for evaluation; PyBullet stepping is the bottleneck.
The combined field also needs SciPy (shortest paths over its larger grid).

```
python -m venv .venv
.venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions the results were produced with. For a CPU-only
machine install torch from the CPU index
(`pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`) first.

## Check and reproduce

All commands run from the repository root.

```
python -m unittest discover -s tests -v      # ~10 s
python scripts/verify_checksums.py           # models and reference data are intact
python scripts/demo.py                       # one narrated episode per course + one three-drone episode (~1 min)
python scripts/reproduce.py --quick          # 1 of 8 layout seeds per test set (~5 min)
python scripts/reproduce.py                  # full test sets, 1,856 episodes (~30-45 min, 8 processes)
python scripts/reproduce.py --only multi_drone   # the three-drone result alone (~10 min)
```

`reproduce.py` re-runs each final result on its recorded test set and compares every
episode with `reference/`: the verdict, and every recorded column (steps, start
distance, closest approach, contacts, filter use; for the combined field, targets
rescued, which drone rescued which target and when, crashes). It then checks the
outcome rates against `configs/final_models.json`, prints the largest difference per
column and exits 0 only if everything matches. Evaluation is deterministic, so on the
pinned versions every value matches exactly.

One model at a time, by hand:

```
python ppo3d/evaluate.py models/scattered_debris.pt --scene scattered_debris --shield-k 6 --shield-dmin 0.25 --seed-base 400 --out s400.csv
python ppo3d/evaluate.py models/narrow_channel.pt --scene narrow_channel --seed-base 100 --out c100.csv
python ppo3d/evaluate.py models/aperture_field.pt --scene aperture_field --reps 4 --seed-base 100 --out a100.csv
```

(and seed bases 500 / 200 / 200). The three-drone result:

```
python ppo3d/evaluate_multi.py --shield 6,6,6 --seed-base 500 --pool 8 --reps 4 \
    --subgoals carrot --route goal --transit scripted --handoff 2 --settle 24 --reset-map --out m500.csv
```

Leave out the options from `--subgoals` on for the three course models alone (13.3%).
Watch a model fly: `python ppo3d/train.py watch
--scene aperture_field` (PyBullet GUI), or record a GIF:
`python ppo3d/record.py --scene aperture_field --controller policy --outdir videos`.

## Seeds and data splits

Each course layout is generated from a seed; an environment worker with seed `s`
builds layouts `s * 10000 + i`.

| use | worker seeds |
|---|---|
| training | 0-7 |
| in-training held-out check (checkpoint selection) | 300-307 |
| test, narrow_channel and aperture_field | 100-107, 200-207 |
| test, scattered_debris (fresh set, used for no choice) | 400-407, 500-507 |
| combined field: design choices (selection) | 300-307 |
| combined field: one intermediate check | 400-407 |
| combined field: test (fresh set, used for no choice) | 500-507 |

In the combined field each worker seed builds 8 combined layouts, each dropped 4 times.

## Training

Each final model came from a chain of runs, each resumed from the previous one's
selected checkpoint (`--resume`). Checkpoints were selected by noise-off evaluation,
never by training-time success. Full difficulty is 1.0; the curriculum starts the
drone close to the target and moves the start back as success rises.

narrow_channel (sensor v2):

```
python ppo3d/train.py --scene narrow_channel --sensor v2 --envs 8 --steps 15000000 --out runs/channel
# model = runs/channel/ppo3d_narrow_channel_best_s9.pt (1.06M steps)
```

aperture_field:

```
python ppo3d/train.py --scene aperture_field --sensor v2 --envs 8 --steps 8000000 --out runs/ap1
python ppo3d/train.py --scene aperture_field --sensor v2 --envs 8 --aux 0.3 --steps 11000000 \
    --resume runs/ap1/ppo3d_aperture_field_best_s9.pt --out runs/ap2      # copy ap1's best_s*.pt into ap2 first
python ppo3d/warm_start_v3.py runs/ap2/ppo3d_aperture_field.pt runs/ap3/start.pt
python ppo3d/train.py --scene aperture_field --sensor v3 --envs 8 --aux 0.3 --no-curriculum --no-restore \
    --eval-every 250000 --steps 15000000 --resume runs/ap3/start.pt --out runs/ap3
# model = runs/ap3/ppo3d_aperture_field_best_eval.pt (13.77M steps)
```

scattered_debris:

```
python ppo3d/train.py --scene scattered_debris --sensor v2 --envs 8 --steps 10000000 --out runs/sc1
python ppo3d/train.py --scene scattered_debris --sensor v2 --envs 8 --aux 0.3 --no-curriculum --no-restore \
    --eval-every 250000 --steps 10100000 --resume runs/sc1/ppo3d_scattered_debris_best_s9.pt --out runs/sc2
python ppo3d/warm_start_v3.py runs/sc2/ppo3d_scattered_debris_best_eval.pt runs/sc3/start.pt
python ppo3d/train.py --scene scattered_debris --sensor v3 --envs 8 --aux 0.3 --no-curriculum --no-restore \
    --eval-every 250000 --steps 14100000 --resume runs/sc3/start.pt --out runs/sc3
python ppo3d/train.py --scene scattered_debris --sensor v3 --envs 8 --aux 0.3 --no-curriculum --no-restore \
    --eval-every 250000 --lr 1e-4 --rollout 512 --steps 16900000 \
    --resume runs/sc3/ppo3d_scattered_debris_best_eval.pt --out runs/sc4
python ppo3d/train.py --scene scattered_debris --sensor v3 --envs 8 --aux 0.3 --no-curriculum --no-restore \
    --eval-every 250000 --lr 1e-4 --rollout 512 --lam-prox 0.75 --d-safe 0.5 --aux-wall 0.4 \
    --steps 17650000 --resume runs/sc4/ppo3d_scattered_debris_best_eval.pt --out runs/sc5
# model = runs/sc5/ppo3d_scattered_debris_best_eval.pt (15.92M steps), evaluated with --shield-k 6 --shield-dmin 0.25
```

`--aux 0.3` starts 30% of training episodes at the places the policy was failing
(under the slab or above a hole; near the target or low among the blocks). The
scattered_debris practice-start region was widened before the `--lr 1e-4` stage and
the code ships the wider version, so the first two scattered stages do not rerun
bit-for-bit. Training uses GPU if available; expect ~1,500-2,300 steps/s with 8
environment processes.

### Phase 3 ablation (independent PPO in the combined field)

The final three-drone result uses no multi-agent training. The ablation's two runs:

```
# run 1: the three course policies, warm-started from models/, all trained
python ppo3d/train_multi.py --out runs/multi_ippo --envs 8 --rollout 256 --steps 5000000 --eval-every 1000000
# run 2: course policies frozen, a fourth "transit" policy trained for legs between courses
python ppo3d/train_multi.py --out runs/multi_transit --route goal --freeze 0,1,2 --envs 8 --rollout 256 \
    --steps 5000000 --eval-every 1000000
```

Each saves `ippo_best_eval.pt`, picked by a held-out check on seeds 300-307. Evaluate one
with `python ppo3d/evaluate_multi.py --ippo runs/multi_ippo/ippo_best_eval.pt ...` (same
options as above; the reported run-1 checkpoint is from 2M drone-steps). These
checkpoints are not shipped, and retraining will not reproduce them bit-for-bit.

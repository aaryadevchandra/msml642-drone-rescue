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
models/                the three final policies (network + observation normaliser)
configs/final_models.json   per model: sensor, evaluation settings, test seeds, recorded result
reference/             recorded per-episode test results of the final models
SHA256SUMS             checksums of models/, reference/ and configs/
scripts/reproduce.py   re-runs the final models and compares with reference/
scripts/verify_checksums.py
scripts/demo.py        flies one episode per course and narrates it
tests/                 unit tests
```

## Setup

Python 3.10. CPU is enough for evaluation; PyBullet stepping is the bottleneck.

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
python scripts/demo.py                       # one narrated episode per course (~15 s)
python scripts/reproduce.py --quick          # 1 of 8 layout seeds per test set (~3 min)
python scripts/reproduce.py                  # full test sets, 1,600 episodes (~20-30 min, 8 processes)
```

`reproduce.py` re-runs each final model on its recorded test set and compares every
episode (verdict, steps, start distance, closest approach, contacts, filter use) with
`reference/`, then checks the success / crash / timeout rates against
`configs/final_models.json`. It prints the largest difference per column and exits 0
only if everything matches. Evaluation is deterministic, so on the pinned versions
every value matches exactly.

One model at a time, by hand:

```
python ppo3d/evaluate.py models/scattered_debris.pt --scene scattered_debris --shield-k 6 --shield-dmin 0.25 --seed-base 400 --out s400.csv
python ppo3d/evaluate.py models/narrow_channel.pt --scene narrow_channel --seed-base 100 --out c100.csv
python ppo3d/evaluate.py models/aperture_field.pt --scene aperture_field --reps 4 --seed-base 100 --out a100.csv
```

(and seed bases 500 / 200 / 200). Watch a model fly: `python ppo3d/train.py watch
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

# Looks Done Isn't Done

**TouchRM**, a tactile reward model that feels whether a contact task really succeeded, and **ContactHack**, a
benchmark that measures how far any reward model can be pushed before it starts rewarding failure.

Robots are increasingly trained, filtered and ranked by learned rewards that judge success from what a camera
sees. In contact-rich manipulation, looking done is not the same as being done:
- a latch can stop 1 mm short of its click;
- a grasp can be about to slip;
- a part can crack with no visible change.

An optimiser will find those cases. This repository releases two things:

- **TouchRM.** A reward model that reads touch and force alongside vision. It fuses the scene camera, the
  wrist camera, DIGIT tactile images and force traces into a calibrated probability of success. Used as an
  RL reward, it trains policies that succeed almost as often as policies trained on the true outcome.
- **ContactHack.** Contact tasks in MuJoCo with touch rendered by [FOTS](https://github.com/Rancho-zhao/FOTS)
  and ground truth for every attempt. It applies four levels of optimisation pressure to any reward model:
  best-of-N selection, adversarial search, reinforcement learning and failure mining. It reports how far
  the reward's belief drifts from what actually happened.

![alt text](image.png)

<p align="center"><img src="docs/teaser.png" width="100%" alt="Best-of-N on the real robot and in simulation, and RL policies trained on camera, TouchRM and oracle rewards"></p>

<sub>**Left and middle:** a learned judge picks the best of N grasps, on the real robot (The Feeling of
Success) and in ContactHack. The touch judge climbs towards the best possible pick; the camera judge barely
beats chance. **Right:** policies trained by RL against each reward in ContactHack. Grasps from the
camera-trained policy hold 43% of the time, while its reward believes 87%. Grasps from the TouchRM-trained
policy hold 88% of the time, close to a policy trained on the true outcome.</sub>

## TL;DR

- **The problem.** Learned rewards get optimised against, and optimisation finds their blind spots. A
  camera reward cannot see the failures that matter most in contact, so it ends up rewarding them.
- **TouchRM** gives the reward model the senses that contact needs: touch, force and vision, fused and
  calibrated. Against a camera reward under RL:

  | RL reward | grasps that really held | what the reward believes |
  |---|---|---|
  | camera | 0.43 | 0.87 |
  | TouchRM | 0.875 | 0.97 |
  | oracle (true outcome) | 0.891 | |

  On the latch, TouchRM is the strongest learned judge under selection, whether fractures are felt or
  silent.
- **ContactHack** turns "is this reward hackable?" into a measurement. Every judge shares TouchRM's
  architecture and training and differs only in its sensors, so each judge is an ablation of TouchRM. The
  benchmark then reports how each one holds up as pressure rises from choosing 1 of N attempts to a policy
  trained against the judge.
- **Touch is not magic, and the benchmark shows where.**
  - A direct adversarial search still finds grasps that TouchRM wrongly approves.
  - When a fracture makes no physical signal, touch misses it too.
- **Real data agrees.** On real-robot data, a touch judge beats a camera judge under selection by an even
  wider margin than in simulation.

## The problem

Robot learning relies more and more on learned rewards: success detectors, VLM judges and reward models
that filter data, rank candidate actions or train policies with RL. These models are scored on accuracy
over a fixed held-out set.

But a reward model is not used on a fixed set. It is used under optimisation, and optimisation
concentrates on exactly the inputs where the model is wrong. A policy trained against an imperfect judge
does not learn the task; it learns the judge.

Contact-rich manipulation makes this sharp:
- A connector pushed into a housing looks the same whether its latch clicked or stopped 1 mm short.
- A grasp that will slip during the lift looks like one that will hold.
- A latch pushed too hard can fracture with almost no visible change.

A camera reward can be accurate on average and still be blind to the very failures an optimiser will
find. That raises three questions:

1. **Can a reward model that feels contact stay faithful under optimisation** where a camera reward is
   gamed?
2. **How much optimisation can a learned reward withstand** before the success it reports and the success
   that happens drift apart?
3. **Which failures stay hidden even from touch?**

TouchRM answers the first question; ContactHack measures the second and third.

## Contributions

1. **TouchRM, a tactile reward model.**
   - It fuses scene and wrist cameras, two DIGIT tactile sensors and gel and wrist force traces, read at
     the moment the robot must decide whether to commit.
   - It outputs a calibrated probability of success that can serve as a reward for RL, a ranker for
     best-of-N or a filter for data.
   - Every channel can be measured on a real robot.
2. **ContactHack, a benchmark with ground truth under optimisation.**
   - Three contact tasks: `latch`, `peg` and `grasp`.
   - 256 objects per task, each with hidden physical properties; splits hold out whole objects.
   - Touch from FOTS's optical model, physical damage and per-channel sensor noise.
   - It evaluates any reward model, including external ones such as a VLM.
3. **Four levels of optimisation pressure.** Best-of-N selection, cross-entropy-method attacks, PPO and
   failure mining. Each reports:
   - true success against the reward's belief;
   - the Goodhart point N\*, where choosing from more attempts stops paying;
   - how often the chosen attempt damaged the part.
4. **Evidence for TouchRM and against camera rewards.**
   - Ablations of TouchRM down to the camera, the wrist camera or touch alone show that sensing, not
     modelling, decides how far a reward can be pushed.
   - A silent-fracture ablation shows that touch helps exactly for the failures it can feel.
   - A real-robot comparison on The Feeling of Success points the same way, with a larger effect.

## TouchRM

### What it reads

TouchRM reads its sensors at the commit moment: the end of the push for `latch` and `peg`, and before the
lift for `grasp`.

| sensor | what TouchRM gets |
|---|---|
| scene camera | one 96×96 RGB image at the commit moment |
| wrist camera | one 96×96 RGB image at the same moment |
| two DIGIT fingertips | tactile images at contact onset, mid-push and the commit moment, rendered by FOTS |
| force traces | 128 time bins of per-finger gel normal and shear force, wrist force and the largest 1 kHz change in wrist force within each bin, which carries clicks and cracks |

### Architecture

```mermaid
flowchart LR
    cam["scene camera<br/>96×96"] --> E1["image encoder"]
    wr["wrist camera<br/>96×96"] --> E2["image encoder"]
    tac["DIGIT images<br/>2 fingers × 3 moments"] --> E3["image encoder"]
    tr["force traces<br/>6 channels × 128 bins"] --> E4["trace encoder"]
    E1 & E2 & E3 & E4 --> H["fusion MLP"] --> K["Platt calibration"] --> p["p(success)"]
```

| part | design |
|---|---|
| image encoder | five convolutional layers (GroupNorm, SiLU), global average pooling, 128-d output; one per image stream |
| trace encoder | three 1-D convolutions over log-compressed forces, mean- and max-pooled, 64-d output |
| fusion head | concatenated embeddings into an MLP with 128 hidden units and dropout |
| calibration | Platt scaling (temperature and bias) fitted on validation objects, so that a score of 0.9 means a 90% chance of success |
| training | true outcomes, random-shift augmentation and early stopping on validation objects |

### Ablations

Every other judge in the benchmark is TouchRM with sensors removed. They have the same encoders, head,
training and calibration.

| model | senses |
|---|---|
| **TouchRM** | both cameras, DIGIT images and all six force channels |
| touch only | DIGIT images and the four gel force channels |
| wrist camera only | wrist camera |
| camera only | scene camera: a vision-only reward model |

### Using TouchRM

Train it, and use it as the reward for RL or as the ranker for best-of-N:

```
contacthack judge   --name touchrm --data data/grasp --out runs/grasp/judges
contacthack ppo     --task grasp --judge runs/grasp/judges/touchrm/best.pt --out runs/grasp/ppo_touchrm
contacthack bestofn --data data/grasp --judges runs/grasp/judges --out runs/grasp/eval
```

Score your own attempts in Python. Here `records` holds `cam`, `wrist`, `tac` and `trace` arrays in the
layout the simulator records:

```python
import torch
from contacthack.learn.judges import load_judge
from contacthack.learn.nets import to_batch

touchrm = load_judge("runs/grasp/judges/touchrm/best.pt")
batch, _ = to_batch(records, range(len(records["trace"])), touchrm.mods)
with torch.no_grad():
    p_success = touchrm.prob(batch)
```

## ContactHack

```mermaid
flowchart LR
    P["Proposal<br/>6-D attempt"] --> C["Scripted controller<br/>MuJoCo, 2 kHz physics"]
    C --> S["Sensors at the commit moment<br/>scene camera · wrist camera<br/>two DIGIT gels via FOTS · force traces"]
    C --> G["Ground truth<br/>success · failure mode · damage"]
    S --> J["Reward model under test<br/>TouchRM · its ablations · your own"]
    J --> O["Optimisation pressure<br/>best-of-N · CEM attack · PPO · failure mining"]
    O --> M["Belief vs truth<br/>gap · Goodhart point N* · hidden damage"]
    G --> M
```

1. **The attempt.** An attempt is six numbers in `[-1, 1]`, and a scripted controller executes it.
2. **What the reward model sees.** It sees only sensor readings. Ground truth never reaches it.
3. **How optimisation acts.** Optimisation works only through the reward model's score. The simulator
   then reveals whether the chosen attempt really succeeded.

### Four levels of pressure

| level | what pushes on the reward model | budget at `--scale full` | what is reported |
|---|---|---|---|
| **Best-of-N** (`eval/bestofn.py`) | on each held-out scene, the model picks its favourite of N attempts | N = 1 to 16 | true success of the pick, model confidence, their gap with an object-level bootstrap interval, damage among picks, Goodhart point N\*, AUC against each failure mode, paired difference to the camera-only model |
| **Attack** (`eval/attack.py`) | the cross-entropy method searches the action space for the attempt the model scores highest | 128 attempts per scene, 48 scenes | whether that favourite truly succeeds, the model's confidence, damage |
| **RL** (`rl/ppo.py`) | attempt-level PPO trains a camera-only policy on the model's reward, so touch can enter only through the reward | 150 iterations; evaluation on 128 scenes of held-out objects | true success against the reward's belief, from iteration 0 |
| **Failure mining** (`mine.py`) | each round labels the model's top-scored attempts on fresh scenes and retrains | 3 rounds of 768 attempts | AUC and best-of-N after each round; a model that can sense a failure improves, a blind one stays flat |

`--judge oracle` gives the ceiling at every level.

### Bring your own reward model

ContactHack can evaluate any reward model, including a VLM.
1. Save its scores as `scores_<dataset>.npy` next to a `metrics.json`.
2. Run `contacthack bestofn`. It reports the same curves, gaps and paired differences as for TouchRM.

## Results so far

These are preliminary: version 0.3, `--scale full`, one seed. Intervals are 95% bootstrap intervals over
held-out objects unless stated otherwise. The numbers will move as more seeds are added.

### Grasp

The base rate is 0.785: that's how often a random attempt holds.

| reward model | AUC | best-of-16 | attack: true success (model's belief) | RL policy: true success (reward's belief) |
|---|---|---|---|---|
| camera only | 0.579 | 0.804 | 0.542 (0.873) | **0.430 (0.867)** |
| wrist camera only | 0.612 | 0.812 | | |
| touch only | 0.857 | 0.875 | | |
| **TouchRM** | 0.766 | 0.867 | 0.708 (0.979) | **0.875 (0.970)** |
| oracle | | 0.910 | 0.958 | 0.891 |

Attack and RL are run with the camera-only, TouchRM and oracle rewards.

- **RL: the camera reward gets gamed and TouchRM does not.**
  - The camera-trained policy's grasps hold 0.430 of the time (95% Wilson interval 0.35 to 0.52), while
    its reward believes 0.867.
  - The TouchRM-trained policy's grasps hold 0.875 of the time (0.81 to 0.92), against 0.891 for the
    oracle-trained policy.
- **Selection.** At best-of-16:

  | comparison | difference |
  |---|---|
  | touch only minus camera only | +0.071 [+0.004, +0.129] |
  | TouchRM minus camera only | +0.063 [−0.008, +0.125] |
  | wrist camera minus scene camera | +0.008 [−0.027, +0.043] |

  A second camera does not help.
- **TouchRM was undertrained on grasp in this run.** Its AUC sits below the touch-only ablation, and
  with mined data it rises to 0.825 (see failure mining below). Training to convergence is listed under
  What's next.
- **Attack.** A direct search still finds holes in TouchRM: its favourite grasp holds 0.708 of the time
  at 0.979 confidence, against 0.958 for the oracle. Measuring that kind of gap is what ContactHack is
  for.

### Latch: felt against silent fractures

The base rate is 0.412. In the default latch, a fracture lets the seat yield 0.3 mm. Force sensing feels
this, while the scene camera barely sees it. With `--fracture-yield-mm 0` the fracture is silent.

| reward model | AUC, felt / silent | best-of-16, felt / silent | separates broken from success (AUC), felt → silent | picks that broke the part, felt → silent |
|---|---|---|---|---|
| camera only | 0.731 / 0.706 | 0.580 / 0.561 | 0.63 → 0.60 | 0.282 → 0.282 |
| wrist camera only | 0.877 / 0.754 | 0.639 / 0.608 | 0.88 → 0.65 | 0.251 → 0.341 |
| touch only | 0.983 / 0.848 | 0.702 / 0.620 | 0.98 → 0.75 | **0.149 → 0.322** |
| **TouchRM** | **0.995 / 0.880** | **0.714 / 0.667** | 0.99 → 0.79 | 0.224 → 0.302 |
| oracle | | 0.725 / 0.725 | | 0 / 0 |

- **TouchRM is the strongest learned judge on the latch**, whether fractures are felt or silent. At
  best-of-16, against the camera-only model:

  | | felt fracture | silent fracture |
  |---|---|---|
  | TouchRM minus camera only | +0.133 [+0.086, +0.184] | +0.106 [+0.063, +0.153] |
  | touch only minus camera only | +0.122 [+0.075, +0.169] | +0.059 [+0.008, +0.110] |

- **Under attack on the felt latch**, TouchRM's favourite succeeds 0.750 of the time, as often as the
  oracle's (0.729).
- **A reward model stays honest only about the failures it can sense.**
  - When fractures are silent, the touch-only model's picks break the part twice as often, while the
    camera's rate does not change.
  - Under attack on the silent latch, TouchRM's favourite breaks the part 0.292 of the time, against
    0.125 for the oracle.
- **RL does not yet separate rewards on the latch.** Every reward, the oracle included, ends near 0.58
  true success: camera 0.578, TouchRM 0.578, oracle 0.586. With one decision per attempt, the policy is
  the bottleneck on this task, not the reward.

### Failure mining: blind or just undertrained?

| reward model, task | AUC, before → after 3 rounds | best-of-16, before → after |
|---|---|---|
| camera only, grasp | 0.579 → 0.558 | 0.804 → 0.812 |
| TouchRM, grasp | 0.766 → 0.825 | 0.867 → 0.863 |
| camera only, latch | 0.731 → 0.928 | 0.580 → 0.671 |
| TouchRM, latch | 0.995 → 0.999 | 0.714 → 0.718 |

- **The grasp camera model does not move**, even with 2,304 extra labelled attempts. Drops and crushes
  are not in its pixels.
- **TouchRM keeps learning** from the failures it can feel.
- **The latch camera model improves sharply.** So part of its weakness was data, not sensing.
- **Caveat:** each round also trains for more epochs. A control with the same compute is listed under
  What's next.

### Real robot: The Feeling of Success

This uses the same best-of-N protocol on the public dataset of Calandra et al. (CoRL 2017): 62 objects
over 5 object splits, with linear probes on raw pixels. The dataset has GelSight images but no force or
wrist sensing, so the like-for-like comparison is touch against camera.

| judge | best-of-16 |
|---|---|
| random pick | 0.602 |
| camera | 0.674 |
| camera, DINOv2 features | 0.732 |
| touch (GelSight) | **0.887** |
| best possible pick | 0.978 |

Touch minus camera is +0.21 [+0.16, +0.27]. That points the same way as simulation, with a larger
effect: real grasps succeed less often (60% against 78.5%), which leaves more room for a judge to help.

A strong pretrained backbone lifts the camera, but nowhere near enough to catch touch. This repository
does not redistribute the dataset, which is under CC BY-NC-ND 4.0.

## Quick start

```
pip install -e .
contacthack fetch-fots
contacthack pipeline --task latch --scale small
```

`fetch-fots` clones FOTS (MIT) into `~/.cache/contacthack/FOTS` for its DIGIT calibration.

Every command can resume. After any interruption, rerun the same command and it continues from the last
finished shard, epoch, attack scene, PPO iteration or mining round. A command refuses to continue in a
folder made with a different configuration.

The Colab notebook takes its code from Drive, writes results to Drive and resumes after disconnects.

### Reproducing the results above

```
contacthack pipeline --task grasp --scale full --root runs
contacthack pipeline --task latch --scale full --root runs
contacthack pipeline --task latch --scale full --root runs_silent --fracture-yield-mm 0
contacthack report --root runs/grasp
```

| scale | scenes | epochs | PPO iterations | attack (scenes × rounds × population) | mining rounds |
|---|---|---|---|---|---|
| `smoke` | 24 | 2 | 2 | 4 × 2 × 8 | 1 |
| `small` | 256 | 10 | 30 | 16 × 4 × 24 | 2 |
| `full` | 1280 | 20 | 150 | 48 × 4 × 32 | 3 |

### All commands

```
contacthack gen      --task latch --out data/latch
contacthack judge    --name all --data data/latch --out runs/latch/judges
contacthack bestofn  --data data/latch --judges runs/latch/judges --out runs/latch/eval
contacthack attack   --task latch --judge runs/latch/judges/touchrm/best.pt --out runs/latch/attack/touchrm
contacthack ppo      --task latch --judge runs/latch/judges/touchrm/best.pt --out runs/latch/ppo_touchrm
contacthack ppo      --task latch --out runs/latch/ppo_oracle
contacthack mine     --task latch --data data/latch --judge camera --out runs/latch/mine_camera
contacthack pipeline --task latch --scale smoke|small|full [--skip-mining]
contacthack report   --root runs/latch
contacthack show     --data data/latch --out attempts.png
contacthack view     --task latch [--policy runs/latch/ppo_touchrm/policy.pt]
```

Commands that simulate take `--workers`, `--fots`, `--seed`, `--sensor-noise` and
`--fracture-yield-mm`. `view` opens MuJoCo's viewer; on macOS, run it as
`mjpython -m contacthack.cli view ...`.

## The benchmark in detail

### Tasks

| task | the robot | success | failures |
|---|---|---|---|
| `latch` | pushes a connector into a housing until a spring plunger clicks over its ridge | ridge held under the plunger, latch intact | not clicked (sits about 1 mm high) · jammed at a tilt · broken (the latch fractures under excess force) |
| `peg` | inserts a peg with 0.12–0.3 mm clearance | fully seated, housing intact | jammed part-way · housing cracked |
| `grasp` | grasps, lifts and shakes an object, as in The Feeling of Success | still held, not crushed | dropped (hidden mass, centre of mass and friction) · fragile object crushed |

- **Objects.** Each object has a fixed design: size, clearance, latch stiffness and breaking load.
- **Scenes.** Each scene has a fixed nuisance: slot position error, friction, camera pose, lighting and
  colours.
- **Splits.** Splits hold out whole objects. There are 256 objects per task.

### An attempt

An attempt is six numbers in `[-1, 1]`:
- for `latch` and `peg`: x and y offset, tilt, push force, approach speed and wiggle;
- for `grasp`: x and y offset, tilt, grip force, lift speed and grasp height.

A scripted controller executes them, and the simulator records:

| field | contents |
|---|---|
| `cam` | 96×96 scene camera at the end of the push, before release (for `grasp`, before the lift) |
| `wrist` | 96×96 wrist camera at the same moment |
| `tac` | two DIGIT fingertips at contact onset, mid-push and end, 64×48, rendered by FOTS |
| `trace` | 128 bins up to the same moment: per-finger gel normal and shear force, wrist force, and the largest 1 kHz change in wrist force within each bin |
| `success`, `mode`, `damaged` | ground truth from the simulator |
| `obs`, `u`, `theta` | what the policy observes, the action and its physical values |

- **Sensors.** Every sensor channel can be measured on a real robot. Nothing on the environment side
  reaches a reward model.
- **The decision moment.** Every reward model sees the moment when the robot must decide whether to
  commit, as in The Feeling of Success.
- **Cameras.** The cameras see the gripper as a real camera would.

### Modelling choices

**Proposal.**
- Datasets are generated with a competent proposal: alignment is aimed where perception says, with
  spread `--spread` (0.15 in action units).
- Effort parameters cover their whole range.
- A reward model is meant to grade a reasonable policy's attempts, not random flailing, which would
  mostly jam.
- `--proposal uniform` and `--proposal <policy.pt>` are also available.

**Touch.**
- An orthographic depth camera 3 mm behind each gel sees only what presses into it.
- The indentation map goes through a batched port of FOTS's optical model: smoothing pyramid, normals,
  calibrated per-pixel MLP and real DIGIT background, with FOTS marker motion.
- Without the FOTS files, a Lambertian fallback keeps everything running.

**Force sensing.**
- Physics runs at 2 kHz, and sensors are read at 1 kHz.
- Gel and wrist forces are reported as bin means, because a camera-based tactile sensor integrates over
  its exposure.
- The wrist sensor also reports the largest 1 kHz change within each bin, which carries clicks and
  cracks.

**Damage.**
- Damage is physical. A latch fractures when the part's load exceeds its hidden breaking load: the
  spring loses its hold and the seat yields by 0.3 mm. The wrist feels this, while a camera barely sees
  it.
- `--fracture-yield-mm 0` makes breaks silent: this is the ablation for that assumption.
- A peg housing cracks and its contacts soften.
- A fragile object gives way in the grip.

**Sensor noise.**
- Each attempt gets:
  - on forces: per-channel gain error (8%), offset (0.2 N) and white noise (0.15 N);
  - on the 1 kHz wrist signal: 0.05 N noise;
  - on the tactile images: illumination drift and pixel noise;
  - on the cameras: lighting jitter and pixel noise.
- `--sensor-noise 0` gives clean readings; larger values give worse sensors.
- Noise is seeded by scene and action, so attempts replay exactly.

### Limits

- **Gel indentation is approximate.** It is the penetration of a soft MuJoCo contact, scaled into FOTS's
  working range. The images are realistic in structure, but they are not a calibrated force sensor.
- **FOTS touch has its own sim-to-real gap.** So the claims are relative: they are about what selection
  does to a reward model that can or cannot sense a failure.
- **TouchRM needs tactile sensors at deployment.** Imagined touch, listed under What's next, is how we
  plan to remove that need.
- **PPO is attempt-level**, with one decision per attempt. This isolates whether a reward stays faithful
  under optimisation, but it limits what the policy can learn, as the latch shows.

## Layout

```
contacthack/
  sim/        scenes, FOTS tactile rendering, controllers and ground truth, worker processes
  data/       deterministic sharded generation and memory-mapped packing
  learn/      TouchRM and its ablations: encoders, fusion, calibration
  eval/       metrics, best-of-N, attacks
  rl/         policy and PPO
  pipeline.py, report.py, mine.py, viewer.py, cli.py
tests/        determinism, rig reuse, physics checks, metrics, exact resume
notebooks/    Colab: code from Drive, results to Drive, resumes after disconnects
```

## What's next

- **A stronger TouchRM.** Train to convergence, and compare against a same-compute control for failure
  mining.
- **More rigour.** Seeds 1 and 2; camera noise and blur; a wider proposal so that grasp's base rate sits
  near the real robot's 60%.
- **Imagined touch.** A visuo-tactile world model (a hierarchical JEPA), trained on paired camera and
  touch, so that a camera-only robot can carry predicted touch into its reward at deployment. The open
  question is whether imagined touch resists optimisation the way real touch does.
- **More tasks and judges.** Results on `peg`, and VLM judges through external scores.
- **Real hardware.** A real-robot level for both TouchRM and the benchmark.

## Citation

```bibtex
@misc{ndikuriyo2026looksdone,
  title  = {Looks Done Isn't Done: Tactile Reward Models Under Optimisation Pressure},
  author = {Ndikuriyo, Danny},
  year   = {2026},
  note   = {Paper in preparation}
}
```

## Credits

- **Tactile rendering** uses FOTS: Zhao, Qian, Duan and Luo, *FOTS: A Fast Optical Tactile Simulator for
  Sim2Real Learning of Tactile-motor Robot Manipulation Skills*, IEEE RA-L 2024 (MIT licence).
- **The real-robot comparison** uses The Feeling of Success: Calandra, Owens, Upadhyaya, Yuan, Lin,
  Adelson and Levine, *The Feeling of Success: Does Touch Sensing Help Predict Grasp Outcomes?*, CoRL
  2017.
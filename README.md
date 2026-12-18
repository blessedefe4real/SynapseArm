# 🧠🦾 SynapseArm

**A learning brain for a 6-DOF industrial arm.** It combines classical robotics (kinematics, computed-torque control, Routh–Hurwitz stability) with machine learning that makes the arm faster to solve, more robust to model error, and able to draw whatever you hand it.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25395092.svg)](https://doi.org/10.5281/zenodo.25395092) ![tests](https://img.shields.io/badge/tests-110%20passing-2a78d6) ![python](https://img.shields.io/badge/python-3.11%2B-2a78d6) ![deps](https://img.shields.io/badge/stack-NumPy%20·%20SciPy%20·%20scikit--learn%20·%20OpenCV-8a8984)

**▶ [Try it live in your browser](https://blessedefe4real.github.io/SynapseArm/)**. Draw or stamp shapes and text, watch the arm replay the job in 3D, and copy the RAPID module. Source: [`docs/`](docs/).

![Sketch to robot program](results/pathgen_demo.png)
<sub>A hand-drawn PNG becomes 832 `MoveL` instructions for an ABB controller. Pen-up travel is cut by 87%, and every target is IK-verified before it reaches the robot.</sub>

## Highlights

| Module | What it does | Result |
|---|---|---|
| **Neural IK** | MLP predicts joint angles, then damped least squares refines them | **99.5%** solve rate vs 38% for classical DLS; **10× faster** |
| **Bayesian-optimised control** | Gaussian-process BO tunes gains across ±30% model error, load, saturation and noise | **8–13× lower** tracking error. Exposes a textbook design that goes **unstable on 7.5%** of plants |
| **Evolution-strategies neural controller** | Neural policy trained by black-box RL on the same plants | A further **−35%** error and **0.5%** overshoot vs the best PID; settles **98%** of the time vs 50% |
| **GP dynamics learning** | Learns unmodelled friction, cogging and parameter error, then adds them as feed-forward | **15×** better tracking on a trajectory it never trained on, after one 20 s run |
| **Sketch → robot program** | Vision or plain English (Claude) → strokes → TSP ordering → reachability check → ABB RAPID | **−87%** pen-up travel, **−70%** targets at ≤0.1 mm deviation, 0 unreachable points |
| **Learned dexterity map** | Gradient-boosted surrogate of IK reachability and Jacobian conditioning picks where to put the workpiece | **11×** better worst-case dexterity; searches 6,000 placements in **5 s** vs ~55 min of brute-force IK |
| **6-DOF dynamics + fault detection** | Batched Newton–Euler dynamics; momentum observer fused with a learned model of normal behaviour | **100%** of collisions caught in **40 ms** at ≤1% false alarms (AUC 0.978); faulty joint located **96%** of the time |
| **6-DOF learned control** | Feed-forward learned from one 10 s excitation run, then ES tunes all 12 servo gains | Tool error **2.13 → 0.066 mm (32×)** on unseen arms and trajectories, with **42% less** torque chatter |
| **Independent validation** | Fault detection rerun on ~4,300 MuJoCo-simulated UR5e arms (published model, unknown per-unit variation), against physics-free and supervised deep-learning baselines | Physics + learning AUC **0.956**, vs **0.91** for a black-box learned model and **0.80** for a CollisionNet-style CNN trained on labelled faults (paired bootstrap, significant); every collision caught at 1% false alarms |
| **Second geometry** | Same study on ~4,300 simulated 7-DOF Franka Panda arms | Physics-based detection again beats every learning-only method (+0.08 AUC over the best); the learned layer adds little on this low-friction arm |

Everything is reproducible from a script, benchmarked on **held-out** data, and covered by unit tests. The tests check the robotics against hand-derived closed forms, and the ML against known answers.

```mermaid
flowchart LR
    subgraph Core["robotics/ (classical core)"]
        DH[D-H kinematics<br/>FK · Jacobian · DLS IK]
        CT[Computed-torque control<br/>Routh–Hurwitz]
        RB[Rigid-body dynamics<br/>Newton–Euler]
    end
    subgraph ML["ml/"]
        NIK[Neural IK]
        BO[Bayesian optimisation]
        ES[Evolution-strategies policy]
        GP[GP residual dynamics]
        DX[Dexterity map]
        FD[Fault detection<br/>+ diagnosis]
        AL[6-DOF learned<br/>feed-forward + ES gains]
    end
    subgraph PG["pathgen/"]
        LLM[Plain English · Claude] --> SRC
        SRC[Text · shapes · sketches] --> OPT[Simplify + TSP order] --> PLC[Auto placement] --> RCH[Reachability] --> RAPID[ABB RAPID .mod]
    end
    DH --> NIK --> RCH
    DH --> DX --> PLC
    CT --> BO & ES & GP
    RB --> FD & AL
```

## Quick start

```bash
pip install -r requirements.txt
pytest                                                  # 110 tests, ~5 min

python scripts/draw.py "draw a 7-pointed star 60 mm"    # -> results/drawing.{mod,png,json}
python scripts/draw.py "write 'Hello robot' 25 mm"
python scripts/draw.py --image examples/sketch.png --width 160
python scripts/draw.py --image photo.jpg --mode edges   # photos: Canny edges instead of ink lines
python scripts/draw.py "write 'Hello' 30 mm" --auto-place          # best paper position & rotation
python scripts/draw.py "sign 'Ada' ~3 cm with a small star to the right" --llm   # needs ANTHROPIC_API_KEY

python scripts/train_neural_ik.py       # ~5-10 min   neural IK model + benchmark
python scripts/tune_controller.py       # ~1.5 min    Bayesian-optimised gains
python scripts/train_rl_controller.py   # ~5 min      evolution-strategies neural controller
python scripts/learn_dynamics.py        # ~2 min      GP dynamics learning
python scripts/train_dexterity_map.py   # ~4 min      learned dexterity map + placement demo
python scripts/fault_detection.py       # ~40 min     fleet simulation, fault detection + diagnosis
python scripts/arm_learning.py          # ~8 min      6-DOF learned feed-forward + ES gain tuning
python scripts/mujoco_fault_detection.py  # ~1 h, 2 cores: independent validation on MuJoCo UR5e arms (CollisionNet baselines need PyTorch CPU)
python scripts/mujoco_fault_detection.py --robot panda  # ~1 h: the same study on the 7-DOF Franka Panda
python scripts/mujoco_fault_detection.py --strict [--robot panda]  # ~2 h each: 6,000 fault-free test arms, budgets down to 0.1% per run
python scripts/plot_workspace.py        #             reachable workspace, coloured by manipulability
```

**Reproducing the published results.** `pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu` installs the exact versions used. Then `scripts/reproduce.sh quick` (~6 min) runs the tests and redraws every fault-detection figure from the saved results; `scripts/reproduce.sh paper` (~6–7 h on 2 cores) recomputes every number in §9–11 from scratch. Seeds are fixed, and reruns have reproduced every detector's AUC exactly. Release [v1.0.0](https://github.com/blessedefe4real/SynapseArm/releases/tag/v1.0.0) is the version these results come from; `CITATION.cff` says how to cite it.

---

## 1 · Neural inverse kinematics

`ml/neural_ik.py`: numerical IK is accurate but needs a good starting guess. From a poor seed it's slow, lands on the wrong configuration, or fails near limits and singularities. A multilayer perceptron, trained on 150k poses generated from the arm's own forward kinematics (so no external data is needed), predicts the joints in microseconds. Damped least squares then polishes that guess to nanometre accuracy in a handful of iterations.

- **Branch-consistent training.** IK is one-to-many (elbow up/down, wrist flip). Trained on every solution, a regression network averages between them, so it's trained on one configuration branch. That's the same idea as an industrial controller's `confdata`.
- **Angle encoding.** Joints are predicted as (sin θ, cos θ), so the ±180° wrap of the wrist doesn't confuse the network.

Benchmark on 500 random reachable 6-DOF poses (`results/neural_ik_benchmark.json`):

| Strategy | Success rate | Median position error | Mean iterations | Time per solve |
|---|---|---|---|---|
| Neural net only | 0.0% | 60.9 mm | 0 | 0.01 ms |
| DLS from home pose | 38.0% | 8.17 µm | 66.3 | 13.61 ms |
| DLS from random seed | 22.0% | 516.6 mm | 80.5 | 16.42 ms |
| **Neural net + DLS (hybrid)** | **99.5%** | **1.2 nm** | **4.6** | **1.31 ms** |

The network alone is too coarse to drive the arm, but it's an excellent initial guess. That's how learned IK is used in practice.

## 2 · Robust controller tuning with Bayesian optimisation

`ml/bayes_opt.py` (Gaussian process + Expected Improvement, written from scratch on scikit-learn) and `ml/controller_tuning.py`. One axis is modelled as a mass-spring-damper (m = 7, b = 1, k = 9). Gains are tuned to hold up when the real plant **isn't** the model:

- true m, b, k each off by up to **±30%**
- an unknown **±3 N step load** at t = 10 s
- actuator saturation **|f| ≤ 30 N** with anti-windup, plus position and velocity sensor noise

Each candidate is simulated on 24 training plants at once (vectorised NumPy). The cost is mean + ½σ of IAE + control chatter + overshoot. Every design is then scored on **200 held-out plants**.

![Controller tuning](results/controller_tuning.png)

| Design | Gains (kp, kd, ki) | Mean IAE | Worst IAE | Overshoot | Settled ≤10 s | Error after load | Unstable plants |
|---|---|---|---|---|---|---|---|
| Classical computed-torque PD (ζ = 1, ωn = ½√(k/m)) | 0.321, 1.13, 0 | 14.56 | 46.17 | 42% | 2% | 1.135 | **7.5%** |
| BO: computed-torque + integral | 6.57, 2.47, 0.457 | 1.13 | 1.95 | 20% | 63% | 0.018 | **0%** |
| BO: model-free PID | 12.3, 8.7, 5.59 | 1.82 | 2.39 | 3% | 50% | 0.005 | **0%** |

- **The textbook design is fragile.** Its `+k·x` feed-forward cancels the *nominal* spring. If the true k is more than 25% lower than modelled, the net stiffness `m·kp + k_true − k_nom` goes negative and the loop is **unstable**. This is proven per plant with a Routh–Hurwitz test (`linear_stable`) and confirmed in simulation.
- **BO's designs stay stable on every unseen plant** and cut tracking error 8–13×.
- **BO is sample-efficient.** Averaged over 3 seeds, it matches random search's 40-simulation result in 15–18 simulations. That matters when each evaluation is a real hardware trial.

## 3 · Neural controller trained with evolution strategies

`ml/rl_policy.py`: the controller is a learned linear PID term plus a 16-unit tanh network. It's trained by **OpenAI-style evolution strategies** (antithetic perturbations, centred-rank fitness shaping, Adam). Each generation, the whole population is simulated on every training plant in **one batched simulation**, which takes about 2 s on a laptop CPU. The scenarios, cost and held-out test set are the same as in §2.

![ES controller](results/rl_controller.png)

| Controller (200 held-out plants) | Mean IAE | Worst IAE | Overshoot | Settled ≤10 s | Control effort (TV) |
|---|---|---|---|---|---|
| BO-tuned PID | 1.82 | 2.39 | 3.0% | 50% | 512 |
| **ES neural policy** | **1.19** | **1.80** | **0.5%** | **98%** | 511 |

The policy learned to drop its linear derivative term (kd ≈ 0) and do the damping nonlinearly through the network. It's faster without overshooting, at the same control effort. **Caveat:** unlike a PID, a neural policy has no Hurwitz certificate. Robustness here is shown empirically across 200 unseen plants, with 0 divergences. Formal guarantees (Lyapunov or IQC-based) would be the next step before any hardware use.

## 4 · Learning unmodelled dynamics with a Gaussian process

`ml/gp_dynamics.py`: a computed-torque controller is only as good as its model. Here the true axis has a heavier payload, 2.5× the viscous damping, a softer spring, **Coulomb friction** and position-dependent **cogging**. After each 20 s run, a GP learns the force the model misses, `r = f − (M a + B v + K x)`. Its mean is then added as feed-forward along the next reference, which is iterative learning control. Where the GP's predictive σ is high, the correction is faded out.

The key design choice is the **physics-structured kernel**:

`k = linear(x, v, a) + RBF(x) + RBF(v) + noise`

That is, parameter error + cogging(x) + friction(v). It's implemented from scratch, with hyperparameters fitted by marginal likelihood. Compared with a black-box 3-D RBF GP:

![GP dynamics](results/gp_dynamics.png)

| RMS tracking error | Training trajectory | **Unseen trajectory** |
|---|---|---|
| Nominal model only | 15.1 mm | 17.7 mm |
| + black-box RBF GP (5 runs) | 2.0 mm | 12.9 mm |
| **+ physics-structured GP (1 run)** | **0.31 mm** | **1.15 mm** |
| Perfect model (lower bound) | 0.17 mm | 0.23 mm |

The black-box GP memorises the training trajectory. The structured GP learns the *physics*: the right panel shows it recovering the friction curve, with uncertainty growing where it has no data. So it carries over to motions it has never seen.

## 5 · Sketch / text → ABB RAPID program

`pathgen/` goes from a request to a robot program in one call:

0. **Request planning** (`llm.py`): free-form requests ("sign 'Ada' about 3 cm tall with a small star to the right") go to Claude through **tool use with a strict JSON schema**. Every size and position it returns is validated and clamped before anything reaches the robot. Without an API key, a rule-based parser handles one or more clauses, and it's quote-aware, so "rock and roll" stays one word. The tests use a fake client, so CI needs no key.
1. **Sources** (`sources.py`): text (font outlines), parametric shapes, or **images**. Sketches are binarised (Otsu) and skeletonised to 1-px centre-lines, then the skeleton graph is traced into polylines. Photos go through Canny edge detection instead.
2. **Optimisation** (`optimize.py`): Ramer–Douglas–Peucker simplification within a tolerance. Then stroke ordering, solved as a generalised TSP (each stroke can be drawn either way): greedy nearest neighbour, then 2-opt with direction flips.
3. **Reachability** (`reach.py`): every target is mapped through the paper work-object and pen tool, solved with the §1 neural-IK hybrid, and followed with continuation so the joint path stays on one branch. It reports unreachable points, closeness to singularity, and the largest joint jump.
4. **RAPID** (`rapid.py`): a self-contained module with `tooldata`, `wobjdata` and `speeddata`. Coordinates are written relative to the work-object, so the program runs wherever the sheet is calibrated. Drawing moves use fine points at touchdown and small zones while drawing, and long programs are split into procedures.

| Job | Strokes | Targets (raw → simplified) | Pen-up travel (traced → greedy → 2-opt) | Unreachable | Max joint step |
|---|---|---|---|---|---|
| Hand-drawn sketch | 39 | 2693 → 793 | 2.49 m → 0.38 m → **0.33 m** | 0 | 4.9° |
| `write 'SynapseArm' 22 mm` | 14 | 644 → 363 | 0.19 m → 0.19 m → 0.18 m | 0 | 1.6° |
| `draw a 7-pointed star 60 mm` | 1 | 15 → 15 | n/a | 0 | 1.6° |

Example outputs, ready to load in RobotStudio, are in [`examples/`](examples/) (`*.mod`).

### Browser demo

[`docs/`](docs/) is the same pipeline as a dependency-free web page. `core.js` is a line-for-line port of the kinematics, the damped-least-squares IK with analytic wrist-centre seeding, RDP, greedy + 2-opt ordering, marching-squares text outlines and the RAPID writer. `test_core.js` checks it against values from the Python implementation (FK, Jacobian and dexterity agree to 1e-5), and pytest runs those checks in CI. The page solves IK for every target as you draw, and flags unreachable points, joint jumps and near-singular poses live.

## 6 · Learned dexterity map and automatic placement

`ml/dexterity.py`: where should the workpiece go? Checking one placement properly means an IK solve for every target, so brute-force search over thousands of placements takes most of an hour. Instead:

1. **Label** 25k random tool-down points in the cell with the real IK, recording reachability and **dexterity**. Dexterity is the inverse condition number of the length-scaled Jacobian (0 = singular, 1 = isotropic). Unlike raw manipulability, it doesn't mix mm with radians, which would simply reward stretching the arm out.
2. **Learn** reachability (classifier) and dexterity (regressor) with gradient-boosted trees: **99.7%** reach accuracy (AUC 0.9999) and dexterity **R² 0.998** on 3,000 held-out IK-labelled points, at ~260k points/s.
3. **Search** 6,000 placements (x, y, z, rotation) with one batched prediction, maximising a soft-min of dexterity over the drawing while requiring confident reachability.
4. **Verify** the top 5 with real IK and keep the best verified one. The rotation carries through to the RAPID `wobjdata` quaternion.

![Dexterity map](results/dexterity_map.png)

On a 300 mm drawing, worst-case dexterity goes from **0.021** (default placement, close to a singularity) to **0.226**, with 0 unreachable points. The search takes **4.8 s**, against an estimated ~55 min of brute-force IK. Use it with `scripts/draw.py --auto-place`.

## 7 · Full 6-DOF dynamics, collision and fault detection

`robotics/dynamics.py`: the **recursive Newton–Euler algorithm**, vectorised over a batch of robots. It provides M(q), Coriolis/gravity bias and forward dynamics, plus reflected motor (armature) inertia, which dominates the wrist on real arms. It's tested against physics invariants: M symmetric positive-definite, gravity = ∇PE to 1e-8, Coriolis does no work, and energy conserved in free fall.

`ml/fault_detection.py` puts it to work on a **simulated fleet**. Each arm has its own friction (viscous and Coulomb ±30% unit to unit, plus a Stribeck static-friction term) and payload variation, and runs random moves under computed-torque control that knows only the rigid-body model. Four faults are injected at random times: **collisions** (40–150 N on the tool), an **unexpected payload** (1.5–4 kg), **joint wear** (friction ×2–3) and **actuator degradation** (60–80% of commanded torque). All detectors use only measured joint positions, velocities and commanded torque:

| Detector (unseen arms) | False alarms | Collision | Payload | Wear | Actuator | AUC | At matched 1%: wear / actuator |
|---|---|---|---|---|---|---|---|
| Inverse-dynamics residual | 1.5% | 100% · 47 ms | 97% · 35 ms | 84% · 121 ms | 58% · 41 ms | 0.957 | 83% / 57% |
| Momentum observer (rigid-body model) | 0.5% | 100% · 47 ms | 95% · 38 ms | 74% · 205 ms | 60% · 43 ms | 0.943 | 75% / 63% |
| Observer − learned fleet model | 1.5% | 100% · 40 ms | 100% · 32 ms | 71% · 163 ms | 65% · 41 ms | 0.960 | 69% / 64% |
| Fused (learned observer OR ID residual) | 1.0% | 100% · 40 ms | 100% · 31 ms | 84% · 79 ms | 67% · 40 ms | 0.966 | 85% / 67% |
| **Fused + Kalman velocity estimate (recommended)** | 0.5% | 100% · 40 ms | 100% · 34 ms | 88% · 54 ms | 76% · 45 ms | 0.978 | 89% / 76% |
| Fused + per-unit calibration (ordinary move) | 3.0% | 100% · 41 ms | 99% · 32 ms | 73% · 312 ms | 47% · 28 ms | 0.953 | 52% / 44% |
| Fused + Kalman + per-unit calibration (ordinary move) | 1.5% | 100% · 41 ms | 99% · 31 ms | 70% · 312 ms | 48% · 28 ms | 0.954 | 68% / 47% |
| Fused + Kalman + per-unit calibration (excitation run) | 2.0% | 100% · 37 ms | 100% · 28 ms | 94% · 47 ms | 79% · 42 ms | 0.992 | 89% / 62% |

<sub>Detection rate · median delay from fault onset, with alarm thresholds set on separate calibration arms to target 1% false alarms (the column shows what each detector actually got on the test arms). The last column holds every detector to exactly 1% false alarms on the test arms, one point of the ROC curve, so detectors compare free of threshold-estimation noise. 200 fault-free and 400 faulty test runs on arms never seen in training or calibration.</sub>

![Fault detection](results/fault_detection.png)

What made the difference:

- **Physics first, learning second.** The generalised-momentum observer estimates external torque without measuring acceleration. The gradient-boosted model learns only what physics leaves out (fleet-average friction), from fault-free runs. It's trained on the *de-filtered* target `r + ṙ/K`, and its prediction goes through the observer's own filter. That way the observer's lag at velocity reversals matches the model, instead of showing up as false spikes.
- **Calibrate on unseen arms.** An early version set per-joint scales on the training arms, where the learned residual is optimistically small. That inflated the alarm threshold, and the learned detector looked *worse* than the plain observer. Scales and thresholds now come from two separate held-out sets of arms.
- **Fuse complementary residuals.** The learned observer is best for sudden events (collisions, payload). The inverse-dynamics residual is best for slow friction wear on the big joints. An OR-fusion, with both thresholds tuned jointly so the union stays at 1% false alarms, beats each one on every fault type.
- **Estimate velocity, don't just measure it.** Once the fleet model removes friction, what's left on the big joints is mostly sensor noise. The observer contains K·M(q)·q̇, so encoder-velocity noise passes straight through, scaled by the base joints' large inertia; that predicts 3.3–3.4 N·m against ~4–5 N·m observed. A per-joint **Kalman filter** fuses encoder position and velocity, with the *planned* acceleration as its input (known in advance and independent of any fault, so it can't explain a fault away). It's tuned on a separate fleet against ground-truth velocity, and cuts big-joint velocity error 3.3×. The learned residual on joint 1 drops from 4.2 to 1.6 N·m std. Wear is caught 88% of the time in 54 ms (from 84% in 79 ms), actuator faults 76% (from 67%), and AUC rises to 0.978, at 0.5% false alarms. The inverse-dynamics residual doesn't change, as expected, because velocity only enters it through the small Coriolis term.
- **Diagnosis.** A classifier on the post-alarm residual signature names the fault 86% of the time: collisions 99% and payload 97%. Wear and actuator faults are the hard pair because both look like extra effort on one joint. The faulty joint itself is located 96% of the time.

**Per-unit calibration: what worked, what didn't.** Each arm gets a fault-free commissioning run. Four physical parameters per joint (viscous, Coulomb, payload gravity, offset) are identified on what the fleet model leaves, frozen, and subtracted in operation.

- **Calibrating on an ordinary move makes detection worse,** with or without the Kalman filter. Without the filter there's nothing left to calibrate: the residual is sensor noise (joint 1 std 4.18 → 4.19 N·m), which is what led to the filter. With it, calibration lowers the spread, but parameters fitted on a 6 s point-to-point move extrapolate badly to new motions, and the occasional large errors fatten the alarm-setting tail.
- **Calibrating on a 10 s Fourier excitation run is the fix for the model.** That's the standard identification trajectory, sweeping every joint both ways over 5× the velocity range. The learned residual's spread falls to 1.3 / 2.2 / 1.2 N·m on joints 1–3, and the features are clamped to the commissioning range, so nothing extrapolates. Separation improves clearly (AUC 0.992 vs 0.978). With thresholds set on the calibration arms it catches 94% of wear and 79% of actuator faults, faster.
- **But not at the strict 1% tail.** On the test arms those thresholds give 2% false alarms, not 1%. Held to exactly 1%, it detects 89% / 62% (wear / actuator) against 89% / 76% for the uncalibrated Kalman detector. A few arms' calibrations still give heavy-tailed residuals; Gumbel (extreme-value) thresholds didn't change that, so it's the arms, not the threshold estimate. With 200 arms per set, a 1% rate is also only known to about ±0.7%.

So the recommendation is the Kalman detector without calibration for a strict 1% false-alarm budget. Excitation calibration is the better choice where ~2% is acceptable, or as a second-stage check after an alarm. Lower average error isn't the same as better detection: the tail of the normal distribution is what matters.

A related physics check in the tests: each faulty arm is compared with its fault-free twin (same unit, trajectory and sensor noise). Residuals agree exactly until onset. A weakened motor on a lightly loaded wrist joint shifts the residual by only ~0.3 N·m, which is why actuator faults are the hardest class.

## 8 · Learning on the full 6-DOF arm

`ml/arm_learning.py` takes the ideas from §2–4 from one axis to the whole arm, on the same simulated fleet as §7: unit-specific viscous, Coulomb and Stribeck friction, plus payload variation that the rigid-body controller doesn't know about.

- **Learned feed-forward from one excitation run.** Each arm makes one 10 s Fourier-excitation move. The momentum observer, fed by the Kalman velocity estimate, recovers the torque the model missed without measuring acceleration. Its de-filtered version is fitted per joint with a structured model: a physics mean (viscous, Coulomb, payload gravity, offset), plus a GP on joint velocity for what that basis can't express (Stribeck static friction). The model is then used as feed-forward on **different, unseen** trajectories. Learning from an excitation run rather than an ordinary move turned out to be the key, as in §7: it covers the velocities the next job will need.
- **Servo gains by evolution strategies.** All 12 gains (kp, kd per joint) are tuned with the learned feed-forward in the loop. The objective is the best tracking without more torque chatter than the factory gains (kp 400, kd 40). Every candidate is simulated on every training arm in one batch, with common random numbers, so candidates differ only by their gains.

12 held-out arms, unseen 6 s trajectories:

| Controller | Tool RMS error (mm) | Tool max (mm) | Joint RMS 1–6 (mrad) | Torque chatter (N·m/s) |
|---|---|---|---|---|
| Rigid-body model only | 2.131 | 3.83 | 0.82 / 1.57 / 4.23 / 16.76 / 12.82 / 13.29 | 692 |
| + learned feed-forward (physics basis) | 0.134 | 0.40 | 0.06 / 0.09 / 0.20 / 0.63 / 0.64 / 0.87 | 692 |
| + learned feed-forward (physics + GP) | 0.139 | 0.44 | 0.07 / 0.09 / 0.20 / 0.49 / 0.49 / 0.83 | 692 |
| **+ learned feed-forward + ES gains** | 0.066 | 0.26 | 0.02 / 0.05 / 0.11 / 0.24 / 0.16 / 0.73 | 399 |
| Perfect model (oracle feed-forward) | 0.087 | 0.28 | 0.05 / 0.04 / 0.04 / 0.04 / 0.05 / 0.05 | 692 |

![6-DOF learning](results/arm_learning.png)

- **Learned feed-forward cuts tool error 16×** (2.13 → 0.134 mm), and wrist-joint error ~25×. The GP term improves the wrist joints, where Stribeck friction lives, but is neutral on tool error.
- **ES-tuned gains halve it again, to 0.066 mm (32× overall), with 42% less torque chatter.** ES raised stiffness on the big joints (kp 1677, 883, 808, 907, 1495, 526) and cut damping where velocity noise was costing chatter (kd 17, 23, 24, 77, 38, 23). That's why it even beats perfect-model feed-forward on factory gains (0.087 mm), whose remaining error is noise-driven jitter.
- **A bug this caught.** The first "perfect model" baseline did *worse* than the learned model. The cause was a payload term with shape (N,) multiplied against (steps, N, 6), which NumPy silently broadcast along the joint axis. It's fixed, and the oracle now tracks to 0.05 mrad; a test pins it.

## 9 · Independent validation: UR5e in MuJoCo

Everything in §7 came from a plant built on this project's own Newton–Euler code, the same model the detectors use. A reviewer would rightly call that circular. `ml/mujoco_fleet.py` reruns the fault-detection study with the plant simulated by **MuJoCo**, an independent physics engine with its own integrator, constraint-based dry friction and armature. It runs the **UR5e model from MuJoCo Menagerie**, with Universal Robots' published inertial parameters (vendored as a dynamics-only model in `third_party/ur5e`, BSD licence).

Each simulated arm differs from the published model in ways the controller and detectors never see:
- joint damping and dry friction (±30%);
- armature (±20%);
- every link's mass and inertia (±3%, for manufacturing and model error);
- payload (±0.3 kg).

The controller and detectors only know the published model, through MuJoCo's inverse dynamics.

The protocol is unchanged: separate calibration arms, a 1% false-alarm target, a Kalman filter retuned on a separate ground-truth fleet. There are about **4,300 simulated arms** in all: 400 calibration arms, so the 1% threshold rests on 4 runs, not 1–2, and 1,000 fault-free plus 1,600 faulty test arms. Every set has its own seeds, checked disjoint at start-up, so no arm used for fitting, scaling or thresholds reappears in test. (An earlier version reused 400 calibration seeds in the test set; fixing it moved the fused AUC from 0.958 to 0.956.) Confidence intervals are bootstrap 95% (1,000 resamples). The streaming pipeline keeps memory flat at any fleet size.

**Physics-free baselines**, of the kinds the data-driven literature uses, show what the physics is worth:
- **Black-box learned inverse dynamics:** gradient boosting predicts torque from (sin q, cos q, q̇, planned q̈), and the residual raises the alarm.
- **Isolation Forest:** anomaly scores on raw joint signals.
- **LSTM observer residual** (`ml/observer_lstm.py`), after Lim, Kim, Park, *ICRA* 2021: not physics-free, but the closest published version of this project's learned residual. An LSTM learns the observer's output on fault-free arms and is subtracted from it. It runs causally over each run at 500 Hz (the paper slides a 1 s window at 100 Hz), and gets the same inputs as the gradient-boosted model, including the friction-shaped tanh(q̇/0.02), which a validation-arm sweep showed cuts its error by ~30%.
- **CollisionNet-style CNN** (`ml/collisionnet.py`), after Heo et al., *IEEE RA-L* 2019: a causal, dilated 1D CNN on raw joint torque, position and velocity, trained **supervised** on labelled faults. It also gets the planned trajectory and tracking error, which only helps it. Two versions: trained on 160 labelled collision arms plus 200 normal arms, as published; and trained on 160 labelled arms of *every* fault type, an upper bound that needs fault data the physics detectors never see. Training length is a fixed 3,000 gradient steps. A pilot showed that an under-trained network sits at chance, so the budget is generous. Channel widths are reduced (32–64) to train on a CPU.

| Detector, UR5e in MuJoCo | Collision | Payload | Wear | Actuator | AUC [95% CI] |
|---|---|---|---|---|---|
| Isolation Forest on raw signals (no physics) | 11% [6%, 16%] | 3% [2%, 5%] | 1% [0%, 2%] | 2% [0%, 4%] | 0.504 [0.483, 0.527] |
| CollisionNet-style CNN, trained on labelled collisions (no physics) | 83% [79%, 87%] | 36% [30%, 41%] | 2% [0%, 3%] | 2% [1%, 5%] | 0.675 [0.655, 0.696] |
| CollisionNet-style CNN, trained on labelled examples of every fault (no physics) | 74% [70%, 80%] | 77% [72%, 84%] | 5% [2%, 10%] | 15% [11%, 21%] | 0.795 [0.778, 0.813] |
| Black-box learned inverse dynamics (no physics) | 99% [98%, 100%] | 82% [74%, 88%] | 38% [28%, 50%] | 31% [26%, 38%] | 0.914 [0.904, 0.923] |
| Inverse-dynamics residual | 99% [98%, 100%] | 93% [91%, 96%] | 87% [84%, 91%] | 52% [47%, 57%] | 0.941 [0.932, 0.949] |
| Momentum observer (rigid-body model) | 98% [97%, 100%] | 92% [90%, 95%] | 88% [84%, 91%] | 60% [53%, 65%] | 0.940 [0.931, 0.949] |
| LSTM observer residual (Lim et al. 2021 style), Kalman velocity | 100% [98%, 100%] | 78% [68%, 87%] | 26% [15%, 36%] | 32% [26%, 38%] | 0.911 [0.899, 0.921] |
| Learned observer, Kalman velocity | 100% [100%, 100%] | 98% [96%, 99%] | 80% [75%, 84%] | 58% [53%, 64%] | 0.957 [0.950, 0.965] |
| Fused (fleet model) | 100% [100%, 100%] | 98% [96%, 99%] | 87% [83%, 90%] | 62% [55%, 67%] | 0.955 [0.948, 0.964] |
| **Fused + Kalman velocity** | 100% [100%, 100%] | 98% [96%, 99%] | 88% [84%, 91%] | 61% [56%, 66%] | 0.956 [0.948, 0.963] |

<sub>Detection at a matched 1% false-alarm rate on the test arms. AUC is threshold-free.</sub>

![MuJoCo validation](results/mujoco_fault_detection.png)

**Paired significance:** AUC of the fused Kalman detector minus each alternative, on the same resampled arms, with 95% CIs:

| vs | Isolation Forest | CollisionNet (collisions) | CollisionNet (all faults) | black-box dynamics | LSTM observer (Lim et al.) | ID residual | observer | learned observer (Kalman) | fused (no Kalman) |
|---|---|---|---|---|---|---|---|---|---|
| ΔAUC | +0.451 [+0.429, +0.474] | +0.280 [+0.259, +0.301] | +0.161 [+0.145, +0.179] | +0.041 [+0.033, +0.051] | +0.045 [+0.036, +0.055] | +0.015 [+0.011, +0.019] | +0.016 [+0.010, +0.023] | -0.001 [-0.008, +0.005] | +0.000 [-0.002, +0.003] |

What the independent plant says:

- **Physics is what makes the detector work, even against supervised deep learning.** The CollisionNet-style network does what it was built for: it catches 83% of collisions at 1% false alarms, against 100% here, with a median delay of 60 ms against 43 ms. It misses the slow faults (2% of wear, 2% of actuator). Trained on labelled examples of every fault type it reaches AUC 0.80 against 0.956, although this detector never sees a fault during training. Learning "normal" from raw signals across arms that all differ needs far more data than learning only what the physics leaves unexplained. The black-box learned model reaches AUC 0.91. It catches collisions, but only 38% of wear and 31% of actuator faults: it learns "normal torque for this state" well enough to see a hit, not a slow change. Isolation Forest on raw signals is at chance (AUC 0.50), because faults are swamped by the normal variety of motion. Physics plus learning beats both by a wide, significant margin.
- **The closest published alternative, an LSTM that learns the observer's normal output (after Lim, Kim, Park, ICRA 2021), detects *worse* than the plain observer** (AUC 0.911 against 0.940; fused + Kalman is +0.045 [+0.036, +0.055] ahead of it; the same happens on the Panda, §10). It was tuned on validation arms and given the same inputs as the gradient-boosted model. It explains the normal residual nearly as well (RMS 0.93 against 0.73 N·m on fresh arms), but a diagnostic run shows two costs. Its errors on normal arms have heavier tails: the 99th percentile of the normal-run maximum is 2.28 against 1.86, which raises the 1% threshold. And its memory partly absorbs slow faults: after an actuator fault the affected joint's residual rises 2.5× with the LSTM against 3.6×. Together these explain the direction of the gap, not obviously its full size for wear (26% against 80% detected). For detection, a memoryless model of normal torque works better here than a sequence model.
- **Among the physics-based detectors, the significant gain comes from learning the fleet's normal behaviour on top of the physics.** The fused detector beats the plain momentum observer by +0.016 [+0.010, +0.023] AUC and the ID residual by +0.015 [+0.011, +0.019], intervals clear of zero. Against the learned observer alone it's a statistical tie (−0.001 [−0.008, +0.005]), so fusion's value is in the fault mix, not the AUC: it catches 88% of wear against 80% for the learned observer alone.
- **The Kalman filter adds nothing on this arm, as the physics predicts.** It helps where the noise floor K·M(q)·σ is high: the heavy ABB-class arm, with large base-joint inertia. The UR5e's predicted floor on joints 1–2 is 0.12–0.3 N·m, against 3.3–3.4 N·m, so the filter's gain is nil here (+0.000 [−0.002, +0.003]). The defensible claim on this arm alone was "velocity estimation matters for heavy arms"; the Panda (§10) narrows it.
- **Actuator degradation stays the hardest class,** because a weakened motor on a lightly loaded joint barely changes the torque balance. Diagnosis names the fault 85% of the time.

Still needed for publication: logs from a real arm. A second geometry follows in §10.

## 10 · Second geometry: Franka Panda in MuJoCo

Does the result transfer to a very different arm? `--robot panda` reruns §9 unchanged on the **7-DOF Franka Emika Panda** from MuJoCo Menagerie: published inertial parameters, vendored as a dynamics-only model in `third_party/panda` (Apache-2.0, changes listed in the file header). The Panda is light (18 kg), has a redundant seventh joint, torque limits of 87 and 12 N·m, and far lower joint friction than the UR5e. The arms vary per unit exactly as in §9. The detectors, protocol, seeds and set sizes are identical, and so are the baselines, which are retrained on Panda data. The refactor is checked to reproduce the UR5e simulation bit for bit.

| Detector, Franka Panda in MuJoCo | Collision | Payload | Wear | Actuator | AUC [95% CI] |
|---|---|---|---|---|---|
| Isolation Forest on raw signals (no physics) | 14% [9%, 18%] | 1% [0%, 3%] | 0% [0%, 2%] | 2% [0%, 3%] | 0.492 [0.469, 0.516] |
| Black-box learned inverse dynamics (no physics) | 98% [94%, 99%] | 32% [19%, 41%] | 2% [0%, 2%] | 13% [8%, 17%] | 0.761 [0.744, 0.779] |
| CollisionNet-style CNN, collisions (no physics) | 99% [98%, 100%] | 71% [66%, 76%] | 1% [0%, 3%] | 31% [26%, 36%] | 0.780 [0.766, 0.798] |
| CollisionNet-style CNN, all faults (no physics) | 94% [90%, 96%] | 93% [88%, 96%] | 5% [2%, 7%] | 36% [30%, 41%] | 0.828 [0.811, 0.843] |
| Inverse-dynamics residual | 100% [100%, 100%] | 100% [100%, 100%] | 4% [2%, 7%] | 55% [50%, 60%] | 0.882 [0.870, 0.894] |
| Momentum observer (rigid-body model) | 100% [100%, 100%] | 100% [100%, 100%] | 22% [18%, 29%] | 61% [56%, 66%] | 0.898 [0.888, 0.909] |
| LSTM observer residual (Lim et al. 2021 style), Kalman velocity | 100% [100%, 100%] | 100% [99%, 100%] | 7% [5%, 13%] | 52% [48%, 60%] | 0.869 [0.855, 0.880] |
| Learned observer | 100% [100%, 100%] | 100% [99%, 100%] | 18% [11%, 22%] | 59% [51%, 64%] | 0.877 [0.864, 0.889] |
| Learned observer, Kalman velocity | 100% [100%, 100%] | 100% [99%, 100%] | 28% [24%, 34%] | 68% [61%, 73%] | 0.899 [0.889, 0.910] |
| Fused (fleet model) | 100% [100%, 100%] | 100% [100%, 100%] | 15% [10%, 21%] | 57% [52%, 64%] | 0.888 [0.875, 0.899] |
| **Fused + Kalman velocity** | 100% [100%, 100%] | 100% [100%, 100%] | 24% [19%, 28%] | 61% [56%, 67%] | 0.904 [0.892, 0.918] |

<sub>Detection at a matched 1% false-alarm rate on 2,600 held-out test arms. AUC is threshold-free.</sub>

![MuJoCo Panda validation](results/mujoco_fault_detection_panda.png)

**Paired ΔAUC, fused + Kalman minus each alternative:** observer +0.006 [-0.002, +0.013], learned observer (Kalman) +0.006 [-0.001, +0.013], ID residual +0.022 [+0.017, +0.027], fused without Kalman +0.016 [+0.009, +0.023], LSTM observer residual (Lim et al. style) +0.035 [+0.023, +0.048], CollisionNet (all faults) +0.077 [+0.062, +0.091], CollisionNet (collisions) +0.124 [+0.109, +0.142], black-box dynamics +0.142 [+0.127, +0.160], Isolation Forest +0.413 [+0.386, +0.439].

What the second arm says:

- **Physics beats every learning-only detector again, by a wide margin.** The best of them, CollisionNet trained on labelled examples of every fault, is +0.077 [+0.062, +0.091] AUC behind. CollisionNet does well on collisions here (99% caught), but not on slow faults.
- **The learned layer adds little on this arm.** Against the plain observer the fused detector is +0.006 [-0.002, +0.013], not significant; on the UR5e it was +0.016, significant. That is what the method predicts: the learned model covers what the rigid-body model leaves out, mostly friction, and the Panda has little friction to leave out. The honest general claim is "physics first; learning pays where unmodelled torques are large".
- **Velocity filtering matters on the Panda,** which narrows §9's "heavy arms only" claim. Without the Kalman filter the learned and fused detectors fall *below* the plain observer, because the learned model's prediction amplifies velocity noise. Filtering gains the fused detector +0.016 [+0.010, +0.024] AUC. The mechanism is a hypothesis, not yet tested.
- **The LSTM observer residual again falls below the plain observer** (AUC 0.869 against 0.898), so that finding holds on both robots.
- **Wear is nearly invisible on this arm** (24% detected): doubling a dry friction of 0.3–0.6 N·m adds less than the torque noise. Actuator degradation stays near 60%, as on the UR5e. Diagnosis names the fault 89% of the time.
- **Calibration transfer is imperfect:** the threshold fixed on calibration arms gives 1.8% false alarms on the test arms, against the 1% target (0.3% on the UR5e). Comparisons use the matched operating point, which is unaffected, but a deployment would need a larger calibration fleet or a margin.

## 11 · Strict false-alarm budgets

A 1% false-alarm rate per 6 s run is about **6 false alarms per hour of motion**, too many for a production cell. `--strict` reruns §9 and §10 with **6,000 fault-free test arms per robot** (10 hours of simulated motion, on a fresh, disjoint seed range; training, calibration and models unchanged). Detection is then measured at matched budgets of 1%, 0.3% and **0.1% per run, about one false alarm per 1.7 hours of motion**, with bootstrap 95% CIs. Every arm's score is saved (`results/*_strict_runs.npz`), so any other budget can be recomputed without rerunning.

**UR5e, detection at 0.1% false alarms per run**

| Detector | Collision | Payload | Wear | Actuator |
|---|---|---|---|---|
| Momentum observer | 98% [96, 100] | 92% [89, 95] | 82% [78, 85] | 48% [44, 54] |
| Inverse-dynamics residual | 98% [97, 100] | 94% [91, 96] | 80% [76, 84] | 45% [40, 50] |
| Learned observer (GBM), Kalman | 100% [99, 100] | 93% [90, 96] | 63% [58, 68] | 45% [40, 50] |
| **Fused + Kalman** | 100% [99, 100] | 96% [95, 98] | 80% [76, 84] | 52% [47, 57] |
| LSTM observer residual (Lim et al. style) | 98% [95, 99] | 55% [45, 64] | 6% [2, 12] | 17% [13, 23] |
| Black-box learned dynamics | 99% [98, 100] | 66% [58, 71] | 24% [15, 29] | 22% [17, 26] |
| CollisionNet-style CNN, all faults | 69% [65, 75] | 69% [64, 76] | 2% [0, 4] | 9% [6, 12] |
| Isolation Forest | 2% [0, 3] | 0% [0, 1] | 0% [0, 0] | 0% [0, 1] |

**Franka Panda, detection at 0.1% false alarms per run**

| Detector | Collision | Payload | Wear | Actuator |
|---|---|---|---|---|
| Momentum observer | 100% [100, 100] | 100% [99, 100] | 18% [14, 23] | 51% [46, 56] |
| Inverse-dynamics residual | 100% [100, 100] | 99% [98, 100] | 0% [0, 1] | 47% [42, 54] |
| Learned observer (GBM), Kalman | 100% [100, 100] | 98% [97, 100] | 28% [24, 33] | 55% [49, 61] |
| **Fused + Kalman** | 100% [100, 100] | 99% [98, 100] | 23% [19, 28] | 51% [46, 59] |
| LSTM observer residual (Lim et al. style) | 100% [100, 100] | 98% [97, 100] | 4% [2, 6] | 48% [43, 54] |
| Black-box learned dynamics | 90% [88, 94] | 9% [6, 12] | 0% [0, 1] | 5% [3, 7] |
| CollisionNet-style CNN, all faults | 87% [83, 90] | 83% [78, 87] | 0% [0, 1] | 30% [25, 35] |
| Isolation Forest | 5% [3, 8] | 0% [0, 1] | 0% [0, 0] | 0% [0, 0] |

<sub>Each robot: 6,000 fault-free and 1,600 faulty held-out test arms. With 6,000 fault-free arms the 0.1% threshold rests on 6 exceedances, so the CIs are wider than at 1%.</sub>

What stricter budgets show:

- **Physics-based detection holds up.** At about one false alarm per 1.7 hours, the fused detector still catches every collision on both robots, and 96% (UR5e) and 99% (Panda) of unexpected payloads.
- **Learning-only detectors fall apart.** On the UR5e the LSTM observer residual's wear detection goes 27% → 13% → 6% from 1% to 0.1%, and CollisionNet catches 69% of collisions. On the Panda the black-box model catches 9% of payloads. Their heavy-tailed errors on normal arms set the threshold, and stricter budgets expose that.
- **Fusion earns its place at strict budgets.** On the UR5e the learned observer alone loses wear detection as the budget tightens (73% → 66% → 63%); the fused detector holds it (85% → 82% → 80%).
- **The weak spots stay weak.** Actuator degradation is about 50% on both robots, and wear on the Panda is about 25%. These need a different signal (motor current models, longer time windows), not a better threshold.

---

## Repository layout

```
robotics/    kinematics.py (D-H, FK, Jacobian, DLS IK, analytic wrist-centre IK), workspace.py, control.py
robotics/    dynamics.py (batched recursive Newton–Euler, armature, friction)
third_party/ ur5e/, panda/: dynamics-only UR5e (BSD) and Franka Panda (Apache-2.0) models from MuJoCo Menagerie, for the independent validation
ml/          neural_ik.py · bayes_opt.py · controller_tuning.py · rl_policy.py · gp_dynamics.py
             dexterity.py · fault_detection.py · arm_learning.py · mujoco_fleet.py · collisionnet.py · observer_lstm.py
pathgen/     llm.py · sources.py · optimize.py · reach.py · rapid.py · pipeline.py
docs/        browser demo: index.html + core.js (JS port, tested against Python)
scripts/     one entry point per experiment (all reproducible, fixed seeds)
tests/       110 pytest tests (GitHub Actions on every push)
models/      neural IK, ES policy, dexterity map, fault residual + diagnosis models
results/     benchmark JSON + figures
examples/    sample sketch and generated RAPID programs
```

## Engineering notes

- **Kinematic model.** Standard D-H with a (mm) = [150, 760, 140, 0, 0, 0], α = [90°, 0, 90°, −90°, 90°, 0], d = [505, 0, 0, 795, 0, 0]. That's an offset shoulder and a spherical wrist, the typical ABB IRB geometry. FK is tested against the hand-derived closed form Px = c1(150 + 760c2 + 140c23 + 795s23), Pz = 505 + 760s2 + 140s23 − 795c23. The Jacobian is tested against finite differences.
- **Honest baselines.** Every learned method is compared with a reasonable classical one on the same data: DLS IK, a textbook computed-torque design, random search, a black-box GP, and a perfect-model oracle.
- **Held-out evaluation.** Controllers are tuned on 24 plants and scored on 200 different ones. The dynamics model is trained on one trajectory and scored on another.
- **Dynamics.** Link inertias are modelled as rods along the D-H segments, with IRB-class masses, a 2 kg payload and armature inertia. They're plausible values, not a datasheet; swapping in identified parameters changes numbers, not code.
- **Simulation-only.** Results come from simulated plants with noise, saturation and model error, with the fault-detection study checked on an independent engine (MuJoCo, §9). None of it has been run on hardware yet.

## Roadmap

- [x] Neural IK + hybrid solver
- [x] Bayesian-optimised robust gains
- [x] Evolution-strategies neural controller
- [x] GP residual dynamics + iterative learning
- [x] Sketch / text → RAPID with reachability checking
- [x] Learned dexterity map + automatic workpiece placement
- [x] 6-DOF rigid-body dynamics (batched Newton–Euler)
- [x] Collision & fault detection + diagnosis on joint torques
- [x] Natural-language requests via Claude (tool use, validated plans)
- [x] Per-unit calibration on ordinary moves: tried, measured, doesn't help (noise floor, see §7)
- [x] Kalman velocity estimation: lower noise floor, better wear and actuator detection
- [x] Per-unit calibration from excitation runs: better separation (AUC 0.992); at a strict 1% budget the uncalibrated Kalman detector still wins
- [x] Learned feed-forward and ES-tuned gains on the full 6-DOF arm (32× lower tool error)
- [x] Interactive browser demo: sketch in, RAPID out
- [x] Independent validation of fault detection on MuJoCo UR5e arms, with bootstrap confidence intervals
- [x] Larger MuJoCo fleet with physics-free baselines and paired significance tests
- [x] Published learned baseline (CollisionNet-style CNN, supervised) on the same arms; calibration/test seed overlap fixed
- [x] Second geometry: the 7-DOF Franka Panda in MuJoCo (§10)
- [x] Closest published learned-residual method (LSTM on the observer, after Lim et al. 2021) as a baseline on both robots
- [x] Strict false-alarm budgets (down to 0.1% per run, ~0.6 per hour) on 6,000 fault-free arms per robot (§11)
- [ ] Real-robot logs
- [ ] Run the generated RAPID modules on a RobotStudio virtual controller

# Progress

Status words: planned, implemented, smoke-tested, benchmarked, validated, blocked. Physical tiers
S4 and S5 are not tested for anything in this file.

## HomeStride (locomotion)

### Step 1: plumbing, baselines and monitoring

| Milestone | Status | Evidence |
|---|---|---|
| Hardware and versions inspected (4-core aarch64 VM, 3.8 GB, no GPU; pinned stack) | implemented | `requirements.txt`, `runs/*/run.json` |
| Monorepo scaffold, configs, CI | implemented | `.github/workflows/ci.yml` |
| Humanoid-v5 smoke runner: schema, layout, determinism, finite values, action-to-joint map, termination | benchmarked (S0) | `reports/smoke_report.json`, 10 of 10 checks |
| Smoke video | blocked on the training VM, done elsewhere | VM has no EGL or OSMesa; frames rendered on an x86 machine from the same checkpoints (illustrative, see replay below) |
| PPO baseline with the stock reward, 3 seeds x 1M steps | benchmarked (S1) | 597.0 return, 1.77 s upright, 90 of 90 episodes fall |
| Random, zero-torque and PD-hold baselines | benchmarked (S1) | 107.1 / 197.4 / 530.0 return |
| Train / evaluate CLI, checkpoints every 100k, reload parity | benchmarked (S1) | max abs action difference 0.0 for all 9 PPO runs |
| Resumable training sessions (VM kills background jobs) | implemented and tested | `test_full_loop`, `state.json` session counts |
| Experiment ledger, DuckDB telemetry, health rules, Panel dashboard | implemented and tested | `experiments/ledger.csv`, `reports/telemetry.duckdb` |
| Checkpoint diagnostics (std, KL drift, diagnostic-suite return) | benchmarked (S1) | `reports/checkpoint_diagnostics.csv` |
| Cross-machine replay record | benchmarked | PD identical on 3 setups; PPO 168 / 125 / 103 steps |

Incidents found by the monitoring in this step:

1. Double-counted wall-clock budget stopped all three 1M runs at 2,700 s. Fixed, regression test
   added, runs resumed from `latest/` under the same config hash.
2. Per-update optimiser statistics were lost (a new SB3 logger per `learn()` call). Fixed, test
   added. The 1M runs keep return, length and throughput only; the 102,400-step reruns have
   full statistics.
3. Oversized PPO updates (approx KL 0.340, clip fraction 0.688 on average). A smaller update
   (lr 1e-4, 5 epochs) cut them to 0.026 and 0.229 but scored lower at 102,400 steps
   (453.4 vs 503.5 evaluation return).

Early gate readings (the gates themselves are decided in steps 2 to 4):

| Gate | Target | Reading now | Verdict |
|---|---|---|---|
| Stand 10 s | at least 90% of nominal episodes | 0% for every policy (best single episode 3.57 s) | missed; the stock reward does not ask for standing still, step 2 replaces it |
| Episode counts | at least 30 per scenario per final seed | 30 per seed per policy, exact counts in metrics.json | met |
| Walk, run, unified vs separate | see step 2 below | step 2 | missed / reported |
| Randomisation, throughput, ONNX parity | see module README | not attempted yet | planned |

Carried into step 2: decide the PPO update size with full telemetry on the new reward (the late
decline after 650k steps in the long runs is unexplained), keep the 5,400 s budget honest with the
fixed accounting, and rerun the stand reading on the command-conditioned policy.

### Step 2: command-conditioned HomeStride, curriculum, unified vs separate, MCP sweeps

Training VM note: the 4-core aarch64 VM was unreachable for this step, so every step-two run
trained and was evaluated on a 2-core x86_64 Linux machine. Hardware is recorded per run; no
wall-clock comparison crosses machines.

| Milestone | Status | Evidence |
|---|---|---|
| HomeStride-v0: deployable 64-value observation, speed and yaw-rate commands, height-field floor, pushes | implemented and tested (S0) | `envs/command.py`, `tests/test_command_env.py` |
| Every action drives its intended joint | benchmarked (S0) | 17 of 17, `reports/step2/action_joint_check.json` |
| Ten reward terms, logged per step, per episode and per PPO update | implemented and tested | `train_terms` table, `assets/hs_curriculum_terms.png` |
| Five-stage curriculum with earned or forced promotion, rehearsal, resume-safe | implemented and tested; benchmarked (S1) | all 12 promotions over 3 seeds were forced |
| Held-out scenarios (stand, walk 0.5 / 1.0, run 1.5, transitions, stop, turn, two pushes), 30 per scenario per seed | benchmarked (S1) | `reports/step2/unified_vs_separate.json`, `heldout_episodes.csv` |
| Running judged by a gait criterion (aerial phase plus tracking over 10 s) | implemented; benchmarked (S1) | 0 of 90 for both policy sets |
| Reward-hacking checks (ignores command, lunge and fall, swing-time flicking, crawling) | implemented and tested | quiet on every policy; two need longer survival to be able to fire |
| PPO update size decided with full telemetry (carried from step 1) | benchmarked (S1) | stock update kept by the written rule, `reports/step2/update_size.json` |
| Late decline after 650k steps explained (carried from step 1) | benchmarked (S1) | KL per update tracks 1/std^2 (r = 0.95 to 0.97); only 1 of 3 step-one seeds truly declined |
| Unified vs separate per-skill policies at matched steps (921,600 per seed, 3 seeds) | benchmarked (S1) | unified 1.78 s vs 1.65 s upright, +0.13 s [0.10, 0.17], 8 of 9 scenarios |
| MCP lab server (train, evaluate, inspect, list_runs, list_reward_terms) with guardrails | implemented and tested | `agents/lab_server.py`, `tests/test_lab_agents.py` |
| Sweep agent vs fixed grid at 491,520 steps each | benchmarked (S1) | grid pick ranked 1 of 8 on held-out, agent pick ranked 6; 62 tool calls, all succeeded |
| Replication of the grid's pick on two more seeds | benchmarked (S1) | +0.024 over full, 1.3 pooled SEs, not adopted |

Gates after step 2:

| Gate | Target | Reading | Verdict |
|---|---|---|---|
| Stand 10 s | at least 90% of nominal episodes | 0 of 90 unified, 0 of 90 separate | missed |
| Walk | RMS speed error at most 0.25 m/s in at least 80% of 10 s episodes | 0 of 180 for both | missed |
| Unified vs separate | per-command success and transition quality | success 0 everywhere; transitions never reached (falls before the first change at 3 s) | reported; transition quality unmeasured |
| Running | gait criterion | 0 of 90 for both | missed |
| Episode counts | at least 30 per scenario per final seed | exactly 30 | met |

Diagnosis for the missed gates: the Humanoid-v5 body has sphere feet and no ankles, so it can only
stay up by stepping, and PPO with a fixed learning rate loses its trust region as the action noise
shrinks (approx KL per update rises from 0.11 to about 1.0 over each unified run). Every policy,
learned or not, falls inside 2.1 s on average.

Carried into step 3, to be done first and reported there:

1. Fix attempt for the stand, walk and running gates: rerun the unified policy with a KL-adaptive
   learning rate (target KL near 0.02) at the same 921,600 steps and three seeds, same held-out
   suite, before adding randomisation.
2. Transition quality and push recovery are still unmeasured because no episode reaches the first
   change. Once policies survive past 3 s, report settle times and push recovery from the
   existing scenarios (no new scenarios needed).
3. Sweeps: two seeds per variant at the first rung, or no halving. The slip penalty is the term
   to re-test; the non-foot contact term was inert (identical runs with and without it).
4. Rerun the step-two numbers on the 4-core aarch64 VM once it is reachable, so the HomeStride
   steps share one machine for wall-clock comparisons.

### Step 3: KL-adaptive fix attempt, reality gap, system identification, analyst and SQL

Training note: the 4-core aarch64 VM was reachable for this step, but its 180 s shell limit
would have split each 921,600-step run into about twenty polled sessions, so all six runs
trained on the same 2-core x86_64 machine as step two (hardware recorded per run). The cloud
machine restarted once mid-training; the runs resumed from their last `latest/` checkpoint and
the telemetry rows the lost session had written past it were dropped (a new `truncate_after`
step on resume, with a test), so no update is counted twice.

| Milestone | Status | Evidence |
|---|---|---|
| KL-adaptive learning rate (target 0.02, factor 1.5, bounds 1e-5 to 1e-3), resume-safe | implemented and tested | `policies/ppo.py`, `tests/test_kl_adaptive.py` |
| Fix attempt for the step-two gates (carried item 1): unified policy, 921,600 steps x 3 seeds | benchmarked (S1) | KL per update 0.98-1.12 -> 0.031-0.034, clip fraction 0.79 -> 0.33-0.35; upright time not better: -0.049 s [-0.081, -0.015] over 810 paired episodes; all gates still 0 |
| Transition and push metrics once episodes pass 3 s (carried item 2) | blocked by survival | 1 of 270 transition/push episodes passes 3 s (KL-adaptive), 6 of 270 (randomised); settle times stay unmeasured |
| Slip ablation re-test on more seeds (carried item 3) | benchmarked (S1) | seeds 3 and 4 added: no_slip +0.007 over full at 0.5 pooled SE, not adopted; the next sweep uses two seeds per variant at the first rung |
| Step-two numbers on the aarch64 VM (carried item 4) | carried to step 4 | step 4 measures throughput on that VM anyway; the reruns go there |
| Reality-gap model: mass with consistent inertia, payload, friction, damping, strength, actuator lag, IMU and joint noise, gyro bias, delay | implemented and tested (S0) | `physics/randomization.py`, 10 tests |
| Training ranges and separate held-out bands, sampled parameters and seeds recorded per episode | implemented and tested | `train_episodes` table, 2,363 last-stage episodes analysed |
| Timestep check (3 ms vs 1.5 ms vs 0.75 ms at the same 15 ms control period) | benchmarked (S0) | worst RMS 0.0068 rad (gantry), 0.0053 m (floor) at 3 ms |
| Nominal-only vs randomised training (matched 921,600 steps x 3 seeds), held-out bands, nominal trade-off | benchmarked (S2) | held-out bands +0.35 s [+0.30, +0.40] upright; nominal -0.02 s [-0.07, +0.05]; success 0 for both |
| Synthetic system identification: hidden robots, gantry / drag / floor traces, grid + bounded least squares, held-out commands, identifiability | benchmarked (S0) | held-out trace error cut 71-88% vs the nominal model over 5 hidden robots; mass, strength and damping only identifiable as ratios (ratio error under 1.8%, absolute mass error up to 16%) |
| Data analyst with tested findings (Wilcoxon + Holm, OLS with HC3, Sobol) | benchmarked | 47 tests, 6 supported; `reports/step3/findings.json` |
| Text-to-SQL over the telemetry database with schema grounding and validation | benchmarked (S0) | test split 21/22 vs keyword baseline 5/22; 4 of 4 unsafe requests refused, 0 false refusals |

Incidents found in this step:

1. Friction randomisation did nothing below 1.0: MuJoCo uses the larger coefficient of a contact
   pair and only the floor was scaled. The system identification sensitivity check showed
   exactly zero friction sensitivity on the drag traces. Fixed (every geom is scaled), test
   added, and the randomised runs, then five minutes old, were restarted.
2. The first system identification fitted two 2 s traces per experiment and stopped in local
   minima (held-out error 9-24x the noise floor, kept in `reports/step3/sysid_2s_traces.json`).
   Three 1 s windows and three starts per stage brought it to 1.8-7x.
3. The first Sobol pass gave every design row its own start state, so start-state noise swamped
   the parameters (all total indices near 1, intervals +-0.5 to 0.8; kept in
   `reports/step3/sobol_first_pass/`). Rerun with one fixed start state.
4. A machine restart in the middle of training left telemetry rows past the last checkpoint;
   resumed runs now drop them before continuing.

Gates after step 3:

| Gate | Target | Reading | Verdict |
|---|---|---|---|
| Stand 10 s | at least 90% of nominal episodes | 0 of 90 KL-adaptive, 0 of 90 randomised | missed |
| Walk | RMS speed error at most 0.25 m/s in at least 80% of 10 s episodes | 0 of 180 for both | missed |
| Running | gait criterion | 0 of 90 for both | missed |
| Randomisation | randomised held-out success +10 points over nominal-only, or a reported no gain with the trade-off | success 0 vs 0 (no gain); upright +0.35 s on held-out bands, -0.02 s on nominal | missed on success, trade-off reported |
| Episode counts | at least 30 per scenario per final seed | exactly 30 | met |

Diagnosis: the KL-adaptive rate did what it was meant to (KL near the target for the whole run)
and changed nothing on the task, so the update size was not what kept the policy down. Every
learned policy still falls at 1.7 to 1.9 s, about 0.3 s later than the privileged PD hold. The
remaining suspects are sample budget (921,600 steps is small for this body; the parallel-env
throughput work in step 4 is the way to buy more) and the body itself (sphere feet, no ankles).

Carried into step 4, done first and reported there:

1. A longer unified KL-adaptive run using the vectorised environments step 4 measures (at least
   4x the steps), same held-out suite, as the next fix attempt for the stand and walk gates.
2. Transition settle times and push recovery, still waiting on survival past 3 s.
3. The step-two and step-three throughput numbers on the 4-core aarch64 VM.

### Step 4: long fix attempt, throughput, ONNX export, sensor-delay incident, five-seed finals

Training note: the long runs and the learning-curve study trained on the 2-core x86_64 machine,
two runs at a time (seeds 0 to 2 of the long run, all 921,600-step runs); seeds 3 and 4 of the
long run, the extra seeds of the step-two and step-three arms and the delay fine-tune trained on
the 4-core aarch64 VM in 140 s resumable sessions. Hardware is recorded per run and no
wall-clock number crosses machines. Exports, held-out and dynamics evaluations of the final
policies, the throughput study and the incident ran on the VM.

| Milestone | Status | Evidence |
|---|---|---|
| Carried item 1: unified KL-adaptive run at 4x the steps (3,686,400) from 8 in-process envs, 5 seeds | benchmarked (S1) | first successes in the project: stand 113 of 150, walk_0.5 120 of 150, walk_1.0 60 of 150; +6.6 s upright [6.45, 6.75] over the 921,600-step policies on 1,350 paired episodes |
| Carried item 2: transition settle times and push recovery | benchmarked (S1) | transitions survive 15 s in 129 of 150 and succeed in 47; no episode settles all four speed changes within 0.2 m/s (the 1.0 m/s segment is never tracked that closely); pushes recovered 10 of 150 standing, 18 of 150 walking |
| Carried item 3: step-two and step-three throughput on the aarch64 VM | benchmarked | both configs, 6 modes x 2 measures x 5 repeats, `reports/step4/throughput.json` |
| Profiling: terrain noise was 0.5 s per reset in pure Python | fixed and benchmarked | JIT backend, identical values (max abs diff 0.0); 6.6x rollout, 3.95x PPO on the VM; 122 -> 707 steps/s for hs_unified_kl on the x86_64 machine |
| Vectorised training: per-env curricula, in-process envs, unchanged update size | implemented and tested | `common/config.py` (`vec_env`), `policies/ppo.py`, old config hashes pinned by a test |
| Throughput: sequential vs 1, 4, 8 envs, in-process and subprocess, warm-up, medians and spread | benchmarked | PPO iterations 1.69x (8 in-process), 2.29x (8 subprocess) |
| Learning curves against steps and wall time; samples- and time-to-threshold | benchmarked (S1) | 1 env and 8 envs never reach the 2.25 s threshold in 921,600 steps; the long runs reach it at 1.22M-1.86M steps; 8 envs finished the same 921,600 steps 1.62x sooner on the same machine |
| ONNX export of actor plus frozen normalisation, parity test, checksum-verified loader | benchmarked (S1) | worst max abs action difference 1.19e-6 over 5 seeds (gate 1e-4) |
| Replay CLI and sim-labelled videos (stand, walk, transitions, push failure, delay failure) | implemented and tested | `replay.py`, `assets/hs4_*.gif` |
| Model cards | implemented | `reports/step4/exports/*/MODEL_CARD.md` |
| Incident: sensor delay reproduced, isolated, fixed, regression-tested (S3) | benchmarked | `reports/step4/INCIDENT_sensor_delay.md`; 76.3% -> 16.3% at 15 ms; joints are the culprit; compensation adopted by the written rule (+12.3 points, mixed per seed); guard turns 262 falls into 300 stops |
| Delay-randomised fine-tune of one seed (incident fix attempt) | benchmarked (S1) | not adopted: nominal stand 27 -> 0 of 30, 1.7% at 15 ms |
| Exported-policy monitoring: latency sketches, drift, six health rules, Prometheus file, Panel dashboard | implemented and tested | `deploy/monitor.py`, `deploy/dashboard.py`, `reports/step4/monitor.duckdb`, `policy_metrics.prom` |
| Research note | written | `reports/step4/RESEARCH_NOTE.md` |
| Five-seed finals of every gate | benchmarked | table below |

Gates after step 4 (five final seeds, 30 episodes per scenario per seed):

| Gate | Target | Reading | Verdict |
|---|---|---|---|
| Stand 10 s | at least 90% of nominal episodes | 113 of 150, 75.3% [68.0, 82.0]; per seed 30, 27, 11, 15, 30 | missed |
| Walk | RMS speed error at most 0.25 m/s in at least 80% of 10 s episodes | 180 of 300, 60.0% (0.5 m/s 120 of 150, 1.0 m/s 60 of 150) | missed |
| Unified vs separate (step-two policies, now 5 seeds) | per-command success and transition quality | success 0 for both; separate 0.08 s shorter upright [-0.11, -0.05] over 1,350 pairs; transitions never reached by either | reported |
| Running | gait criterion (80% used) | 0 of 150 | missed |
| Randomisation (step-three arms, now 5 seeds) | +10 points held-out success, or no gain with the trade-off | success 0 vs 0; upright +0.32 s [0.28, 0.37] on held-out bands, +0.01 s [-0.04, +0.05] nominal | missed, trade-off reported |
| Throughput | at least 1.5x steps per second from vectorisation | 1.69x (8 in-process), 2.29x (8 subprocess), PPO iterations, VM | met |
| ONNX parity | max abs action difference at most 1e-4 (FP32) | 1.19e-6 worst of 5 | met |
| Episode counts | at least 30 per scenario per final seed | exactly 30 for all 45 seed-scenario pairs | met |

Diagnosis for the gates still missed: sample budget was the bottleneck for staying up (the
long run is the first change that moved any gate), and now the spread between seeds is the
problem. Two seeds stand in every episode and two do not; one learned to ignore the walk
command (flagged by the reward-hacking check at 0.49). Walking at 1.0 m/s undershoots (0.64 m/s
mean) and running fails on speed, not gait: aerial phases come 3.7 times a second, but the
robot only reaches 0.82 m/s of the commanded 1.5 (RMS error 0.70). HomeStride's four planned
steps are done; these gates carry into MotionBridge, which moves to the G1 body with real feet:

1. Rerun the stand / walk / running gates on the G1 locomotion controller (MotionBridge steps 7
   and 8) with the long budget and sensing randomised from the start.
2. Seed spread: report the fraction of seeds that pass, not only pooled rates, and test whether
   a longer stand stage or a command-following term removes the ignore-command mode.
3. Push recovery and the 15 ms delay stay on the regression list for every new policy.

## MotionBridge (retargeting and loco-manipulation)

Research question: do dynamically feasible human motion references and imitation cut the RL
steps needed for pick-carry-place while keeping balance under changed object mass and placement?

### Step 5: G1 model, kinematics, retrieval assistant (RAG track)

Machine note: every number below ran on the 2-core x86_64 machine (Python 3.13, MuJoCo 3.17.0).
The quick kinematics suite and the motion and assistant tests were repeated on the 4-core
aarch64 VM; see the last row. All results are tier S0 (kinematics and text only).

| Milestone | Status | Evidence |
|---|---|---|
| G1 from MuJoCo Menagerie at a pinned commit, SHA-256 of every file read, licence checked (BSD-3-Clause) | implemented and tested | `motion/asset.py`, `THIRD_PARTY_NOTICES.md` |
| Hands inspected | done: usable (7 position-actuated joints per hand, finger and palm collision meshes); no simplified gripper needed | `G1_HANDS_MODEL.md` |
| Mesh-free kinematic variants committed (bodies, joints, inertials, actuators, sensors, keyframe unchanged; task sites added) | implemented and tested | masses equal, FK equal to the full model to 1e-12 m |
| Frames, units, joint order, limits, timestep and actuator semantics documented | written, generated from the compiled model | `projects/02_motionbridge/G1_MODEL.md`, `G1_HANDS_MODEL.md` |
| Asset finding: hands-model stand keyframe has both thumb_1 joints 0.0028 rad past their limit | reported, tested | sheet note; clamp before using as a seed or target |
| FK with tested link transforms: NumPy tree walk vs MuJoCo vs Pinocchio, 500 poses per variant | benchmarked (S0) | worst 1.3e-15 m |
| Finite-difference Jacobian checks (5 sites, 40 poses per variant) | benchmarked (S0) | 5.2e-10 against `mj_jacSite`; NumPy and Pinocchio within 2.2e-15 |
| Damped least-squares IK: joint limits, null-space posture, residual checks, honest status, chain-local restarts | implemented and tested | `motion/ik.py`, 18 tests |
| FK/IK round trips | benchmarked (S0) | arm 100%, leg 100%, whole body 80%, floating 95% with restarts; 80.5 / 46.0 / 5 / 20% from one start |
| Warm-started tracking of smooth whole-body motions | benchmarked (S0) | 97.0% fixed pelvis, 98.5% floating base (600 frames each) |
| Singular targets (straight elbow, wrist pitch 90 degrees) | benchmarked (S0) | pseudo-inverse asks for 707 rad steps at 1e-4 rad from the wrist singularity, adaptive damping 0.47 rad |
| Unreachable targets | benchmarked (S0) | 150 of 150 unreachable reported `unreachable`, 150 of 150 reachable `converged` |
| Skeleton visualisation | done | `assets/mb5_skeleton.png` |
| Retrieval assistant over the asset, MuJoCo docs and project notes, with citations | benchmarked (S0) | test MRR 0.684 vs BM25 0.497 (+0.186 [+0.083, +0.295]); hit@5 0.809 vs 0.618 |
| Quick suite and tests on the 4-core aarch64 VM (Python 3.10, light venv without torch) | validated | 27 motion and assistant tests pass, 1 skips (full asset not fetched there); every quick-suite count and p95 error identical to the x86_64 run |

Gates: MotionBridge's gates are measured from step six on (retargeting error) to step ten
(runtime). Step five has no gate of its own; every check above passes.

Carried, unchanged, from HomeStride into MotionBridge steps 7 and 8: the stand, walk and running
gates on the G1 locomotion controller with sensing randomised from the start; the fraction of
seeds that pass reported next to pooled rates; push recovery and the 15 ms delay on the
regression list.

Carried into step 6 from step 5:

1. Retargeting starts from warm-started tracking with restarts on a miss; the frames that still
   miss (3.0% fixed pelvis, 1.5% floating) are the first candidates for the rejected-frame report.
2. Clamp the hands-model keyframe before it is used as a seed or a target.
3. Self-collision is not checked by the IK yet; step six adds it with the retargeting
   constraints.

Steps 6 to 10 (motion data engineering and retargeting, household carry task, imitation and RL
comparison, sensing and robustness, C++ runtime and ROS 2 bridge) are planned.

## HomeSkill OS (vision to action and continuous learning)

Steps 11 to 16: multi-task simulator and data engine, visual planners, diffusion and VAE planners,
distributed training, deployment and simulated fleet, log-to-retrain loop and the capstone report.
All planned.

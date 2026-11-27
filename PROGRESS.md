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

### Steps 3 and 4

| Step | Content | Status |
|---|---|---|
| 3 | KL-adaptive rerun (carried), domain randomisation, held-out dynamics, synthetic system identification; data analyst and text-to-SQL over telemetry | planned |
| 4 | Vectorised throughput, ONNX export and parity, replay CLI, model card, incident report, final 5-seed gates | planned |

## MotionBridge (retargeting and loco-manipulation)

Steps 5 to 10: humanoid model and kinematics, motion data engineering and retargeting, household
carry task, imitation and RL comparison, sensing and robustness, C++ runtime and ROS 2 bridge.
All planned.

## HomeSkill OS (vision to action and continuous learning)

Steps 11 to 16: multi-task simulator and data engine, visual planners, diffusion and VAE planners,
distributed training, deployment and simulated fleet, log-to-retrain loop and the capstone report.
All planned.

# homeskill-os

[![ci](https://github.com/ranjithguggilla/homeskill-os/actions/workflows/ci.yml/badge.svg)](https://github.com/ranjithguggilla/homeskill-os/actions/workflows/ci.yml)

I want home robots that stay on their feet, carry things across a room and get better from their
own mistakes, and I want every claim about them backed by a number someone else can rerun.
HomeSkill OS is the open platform I am building toward that, one measured step at a time, in
simulation first. It has three modules that share one Python package:

- HomeStride, locomotion: one command-conditioned policy that stands, walks and attempts to run.
- MotionBridge, retargeting and whole-body loco-manipulation on a humanoid model.
- HomeSkill OS proper, vision to action and a log-to-retrain loop.

The repo now holds two HomeStride steps. Step one built the plumbing: a smoke runner that proves
Humanoid-v5 behaves as documented, a PPO baseline with the stock reward, three no-learning
baselines, an append-only experiment ledger, DuckDB telemetry for every PPO update and every
evaluation episode, and a monitoring dashboard with health rules. Step two, written up first
below, replaces the stock task with HomeStride-v0: the same body, driven by a speed and yaw-rate
command, seeing only signals a real robot can measure, trained on a reward whose ten terms are
logged one by one, through a five-stage curriculum. It also adds an MCP server that exposes the
lab (train, evaluate, inspect) as tools, and a sweep agent that uses those tools to run the
reward ablations, raced against a plain fixed grid on the same budget.

The short version of step two: none of the policies stands for ten seconds yet, so every
locomotion gate reads 0%, and I can now say why with numbers rather than guesses. The fixed
learning rate turns into an ever larger step as the policy's action noise shrinks (approx KL per
update rises about tenfold over a run and tracks 1/std^2 with a correlation of 0.95 to 0.97).
The unified policy outlasts the three separate per-skill policies on 8 of 9 held-out scenarios
at the same step budget, by 0.13 s on average. And the sweep agent lost to the plain grid on the
held-out data, while a replication on two more seeds showed the grid's winning ablation was
mostly one lucky seed.

Everything here is simulation. Each result carries a validation tier (S0 unit or synthetic, S1
nominal simulation, S2 unseen dynamics or a second simulator, S3 software-in-the-loop timing).
Physical tiers S4 (lab robot) and S5 (real home) are not tested, and nothing in this repo sends
commands to a real robot. See [HARDWARE_TESTING.md](HARDWARE_TESTING.md) if you own one and want
to help.

## Step two results: command-conditioned HomeStride

Numbers in this section come from `metrics.json` (block `homestride_step2`) and
`reports/step2/*.json`. All of step two trained and evaluated on a 2-core x86_64 Linux machine
(7.8 GB, no GPU), because the 4-core aarch64 VM from step one was unreachable that day. Every
`run.json` and ledger row names its hardware and library versions, and no wall-clock number below
is compared across the two machines. That machine ran Python 3.13.18, PyTorch 2.15.0 (CPU),
NumPy 2.5.3 and pandas 3.0.5 with the pinned Gymnasium 1.4.0, MuJoCo 3.17.0, Stable-Baselines3
2.9.2 and DuckDB 1.5.6. `requirements.txt` keeps the step-one library pins. Panel 1.10.1
on current PyPI requires Python 3.12 or newer, so CI installs those pins on Python 3.12.
Tier S1 throughout (nominal simulation); S4 and S5 are not tested.

### The environment and what was checked first

HomeStride-v0 keeps the Humanoid-v5 body, actuators, 0.015 s control period and the 1.0 m torso
termination, and swaps the floor plane for a height field (flat unless a scenario asks for
bumps). The policy sees 64 numbers: the command (forward speed, yaw rate), gravity in the torso
frame, torso angular velocity, a torso linear-velocity estimate (simulator value for now, flagged
for the sensing step), 17 joint angles relative to the reset pose, 17 joint velocities, the
previous action and two foot-contact bits. No torso height, no world position, no contact forces.
A test checks that the torso height is nowhere in the vector.

Every one of the 17 actions was pulsed alone through `qfrc_actuator`: 17 of 17 drive exactly their
own joint with force gear x 0.4 and zero leak into other joints (`reports/step2/action_joint_check.json`).

The reward has ten terms, each logged per episode and per PPO update in the `train_terms` table:
alive, forward/lateral speed tracking and yaw-rate tracking (both `exp(-err^2 / 0.25)`), upright,
action smoothness, effort, foot slip, non-foot contact, joint-limit margin and a swing-time term
that only pays while the command asks for motion. There is no forward-progress term at all, so a
zero command rewards standing still.

### Carried from step one: why the long runs flattened, and the update size

The step-one telemetry already showed oversized updates; step two has full statistics on every
update of every run, and the answer is clear. With a fixed learning rate, the same parameter step
costs more KL when the policy's action noise is smaller. On the three unified runs the mean action
std falls from 0.35 to about 0.21 over 921,600 steps while approx KL per update climbs from 0.11
to between 0.98 and 1.12, and the clip fraction from 0.58 to 0.79. Across all 450 updates of each
run, approx KL correlates with 1/std^2 at 0.97, 0.97 and 0.95.

![KL against 1/std^2](assets/hs_kl_vs_std.png)

Re-reading the step-one curves with a block bootstrap on the slope: only seed 0 truly declines
after 650k steps (-43.9 return per 100k steps, 95% interval [-55.2, -29.6]); seed 1 is flat
(+1.5, [-3.1, 12.9]) and seed 2 is inconclusive (-7.9, [-17.3, 3.4]). So "the return drops late"
was one seed, but "every update gets bigger as training goes on" holds for all of them.

![Step-one return after 650k steps](assets/hs_late_decline.png)

Before the long runs I compared three update sizes on the sweep task (commands 0 or 0.5 m/s, full
reward, 143,360 steps, seeds 0 and 1) and wrote the rule down first: best mean development score,
unless another setting is within one standard error and has lower KL.

| PPO update | Dev score (2 seeds) | Per seed | Mean approx KL | Mean clip fraction | Training episode, last 10 updates |
|---|---|---|---|---|---|
| lr 3e-4, 10 epochs | 0.0216 (SE 0.0064) | 0.0167, 0.0265 | 0.116 | 0.593 | 1.61 s |
| lr 1e-4, 5 epochs | 0.0112 (SE 0.0034) | 0.0079, 0.0145 | 0.024 | 0.203 | 1.52 s |
| lr 3e-4, 10 epochs, target_kl 0.02 | 0.0000 | 0.0, 0.0 | 0.027 | 0.190 | 1.46 s |

The rule picked the stock update: the calmer settings were more than one SE behind at this
budget. The dev score multiplies the fraction of 10 s survived by a tracking factor, so it is
tiny for every policy here; it ranks, it does not certify anything. Given the KL result above,
the stock choice wins early and pays for it later, which is why step three starts with a KL-adaptive
learning rate on the full 921,600-step budget rather than another 143k-step comparison.

![Update-size study](assets/hs_update_size.png)

### Unified policy against separate per-skill policies (matched steps)

One unified policy trained through the curriculum for 921,600 steps per seed. The separate set is
three specialists (stand, 0.5 m/s, 1.0 m/s) at 307,200 steps each, the same 921,600 in total, run
behind a switcher that picks the specialist nearest the current command. Three seeds each.
Wall time per seed: unified 2,957 / 2,307 / 2,823 s, separate set 2,774 / 2,145 / 2,647 s (two
runs shared the two cores, so treat these as rough). The held-out suite has nine scenarios, 30
episodes per scenario per seed, seeds 3,000,000 and up, never seen in training.

| Scenario | Unified successes | Separate successes | Unified seconds (per seed) | Separate seconds (per seed) | PD hold seconds | RMS speed error unified / separate (m/s) |
|---|---|---|---|---|---|---|
| stand | 0/90 | 0/90 | 1.83 (1.70, 2.07, 1.71) | 1.79 (1.95, 1.68, 1.75) | 1.46 | 0.52 / 0.62 |
| walk_0.5 | 0/90 | 0/90 | 1.85 (1.82, 1.92, 1.82) | 1.61 (1.60, 1.73, 1.50) | 1.40 | 0.62 / 0.61 |
| walk_1.0 | 0/90 | 0/90 | 1.76 (1.64, 2.00, 1.63) | 1.81 (1.85, 1.86, 1.72) | 1.54 | 0.81 / 0.63 |
| run_1.5 | 0/90 | 0/90 | 1.59 (1.54, 1.61, 1.63) | 1.37 (1.47, 1.15, 1.50) | 1.42 | 1.05 / 0.99 |
| transitions | 0/90 | 0/90 | 1.74 (1.72, 1.78, 1.71) | 1.73 (1.82, 1.63, 1.74) | 1.54 | 0.53 / 0.67 |
| stop | 0/90 | 0/90 | 1.77 (1.71, 1.99, 1.60) | 1.73 (1.80, 1.62, 1.77) | 1.47 | 0.80 / 0.63 |
| turn | 0/90 | 0/90 | 1.87 (1.88, 2.01, 1.74) | 1.42 (1.33, 1.45, 1.48) | 1.44 | 0.62 / 0.79 |
| push_stand | 0/90 | 0/90 | 1.80 (1.88, 1.85, 1.66) | 1.73 (1.90, 1.60, 1.68) | 1.48 | 0.48 / 0.69 |
| push_walk | 0/90 | 0/90 | 1.82 (1.69, 1.98, 1.79) | 1.63 (1.57, 1.65, 1.66) | 1.54 | 0.58 / 0.67 |

Random actions last 0.38 s and zero torque 0.60 s on the same scenarios. Over all 810 episodes the
unified policy stays up 1.78 s against 1.65 s for the separate set, a difference of 0.13 s
(episode bootstrap 95% interval [0.10, 0.17]), and it is ahead in all three seed pairs (1.73 vs
1.70, 1.91 vs 1.60, 1.70 vs 1.64). The biggest gap is turning (1.87 vs 1.42 s), which makes sense:
the specialists never saw a yaw command.

Two things limit what this table can say. First, every episode in every scenario ends in a fall,
and the per-seed means are all under 2.1 s, so the speed errors are measured over well under a second, and the
scenarios that change something at 3 s or 5 s (transitions, stop, turn reversal, both pushes)
never reach the change. They currently measure the first segment only; transition quality and
push recovery are unmeasured, not zero. Second, the unified policy hops more (2.3 aerial events
per second at 1.5 m/s against 0.8 for the specialists), but it never survives the 10 s the
running criterion needs, so that is not running.

![Unified vs separate](assets/hs_unified_vs_separate.png)

The curriculum never earned a promotion. All twelve promotions across the three seeds were
forced when a stage used up its fifth of the budget (about every 184k steps), because the earn
rule needs 60% of the episode length survived. The reward terms show where the signal went:
tracking fell from 34% to 15% of the absolute episode reward as faster commands arrived, while
alive and upright stayed near 32% each.

![Curriculum and reward terms](assets/hs_curriculum_terms.png)

Checkpoints every 102,400 steps, scored on the development suite, are best at or within 0.001 of
the first checkpoint (dev score 0.077, 0.035 and 0.072 for seeds 0 to 2) and end lower (0.037,
0.013, 0.051), with large swings in between. More training did not buy more standing time here,
which fits the growing-update picture, though 20 dev episodes per checkpoint are too few to
read much into any single point.

![Checkpoint trend](assets/hs_checkpoints.png)

### Gates after step two

| Gate | Target | Measured | Verdict |
|---|---|---|---|
| Stand 10 s | at least 90% of nominal episodes | unified 0% of 90, separate 0% of 90 | missed |
| Walk | RMS speed error at most 0.25 m/s in at least 80% of 10 s episodes | 0% of 180 for both (0.5 and 1.0 m/s) | missed |
| Unified vs separate | per-command success and transition quality | success 0 everywhere; unified 0.13 s longer, 8 of 9 scenarios; transitions never reached | reported, inconclusive on transitions |
| Running | 10 s at 1.5 m/s, RMS at most 0.3 m/s, at least one aerial phase per second | 0% of 90 for both | missed |
| Episode counts | at least 30 per scenario per final seed | exactly 30 per scenario per seed | met |

Diagnosis for the misses, and the fix attempt planned for step three: the body has no ankles
(sphere feet), so it can only stay up by actively stepping, and PPO with a fixed learning rate
loses its trust region as the action noise shrinks. Step three reruns the unified policy with a
KL-adaptive learning rate (target KL near 0.02, adjusted per update) at the same 921,600 steps
before adding randomisation, and keeps this table as the bar to beat.

### MCP lab and the sweep agent against a fixed grid

`robot_learning.agents.lab_server` is a FastMCP server with five tools: `list_reward_terms`,
`train` (create or resume a run with some reward weights changed, optionally pausing at a step
count), `evaluate` (dev or held-out scenarios), `inspect` (KL, clip fraction, explained variance,
episode-length trend, latest per-term reward, non-finite check) and `list_runs`. The guardrails
live in the tools: only known reward terms, weights in [0, 10], at most 1M steps, slug run names
inside the sweep folder, and a run cannot be resumed under a different config.

Two sweeps drive it through `fastmcp.Client`, over the same eight reward variants (full, and full
minus one of upright, smoothness, effort, slip, non-foot contact, limits, swing time), with the
same 491,520 total steps and one training seed per variant. The grid trains every variant to
61,440 steps and keeps the best dev score. The agent runs three rounds of successive halving
(all eight to 20,480, the best four to 61,440, the best two to 143,360), and after each round it
inspects telemetry, rejects variants with non-finite statistics or a reward-hacking flag, and
breaks near-ties with the episode-length trend. It is a deterministic planner, not a language
model, so it needs no network and reruns identically.

| Sweep | Pick | Steps on the pick | Held-out score of the pick | Rank of that variant among the 8 grid policies on held-out | Tool calls (all succeeded) | Training wall time |
|---|---|---|---|---|---|---|
| fixed grid | no slip penalty | 61,440 | 0.078 (SE 0.007) | 1 | 18 | 1,719 s |
| agent | full reward | 143,360 | 0.018 (SE 0.004) | 6 | 44 (14 train, 15 evaluate, 14 inspect, 1 list) | 1,713 s |

On held-out data the grid won. The agent's first round at 20,480 steps was noise: it dropped
"no swing time" (later second best on held-out) and kept "no limits" (last). The clearest sign
of how noisy single-seed scores are: the full reward trained twice to the same 61,440 steps, once
by the grid and once by the agent (different session boundaries, so a different random stream),
scored 0.008 and 0.073 on the dev suite.

So before acting on the grid's pick I replicated it, with the rule written first: switch only if
the variant beats the full reward by more than two pooled seed-level standard errors.

| 61,440 steps, held-out score | Seed 0 | Seed 1 | Seed 2 | Mean (SE) |
|---|---|---|---|---|
| full reward | 0.006 | 0.027 | 0.029 | 0.021 (0.008) |
| no slip penalty | 0.078 | 0.031 | 0.025 | 0.045 (0.017) |

The gap (0.024) is about 1.3 pooled SEs, so the full reward stays. The grid's win was mostly its
seed-0 run. The term worth keeping an eye on is the slip penalty, which pushed dev scores down in
both the grid and the replication. The non-foot contact term did nothing at all: with
termination at 1.0 m torso height, no knee or hand touches the floor before an episode ends, so
"full" and "no contact penalty" produced identical runs, step for step.

The reward-hacking checks (ignores the command, lunges and falls, foot flicking for swing-time
reward, crawling) stayed quiet on every policy. That is not much comfort yet: two of them need
episodes that survive a walking command for several seconds, and nothing does. They are tested
on synthetic cases in `tests/test_command_eval.py` so they are ready when policies get there.

![Sweeps](assets/hs_sweeps.png)

What the agent comparison taught me is about budgets more than agents: successive halving needs
the first rung to be long enough that rankings mean something, and at one seed per variant
neither sweep can separate effects of this size. Step three's sweep (randomisation ranges) will
use two seeds per variant at the first rung or not halve at all.

## Step one results

All numbers in this section come from `metrics.json`, `reports/*.json` and `reports/*.csv`, produced on a
4-core aarch64 Linux VM (3.8 GB RAM, no GPU) with the pinned versions in `requirements.txt`.
Evaluation uses 30 fixed held-out scenario seeds (1,000,000 to 1,000,029), deterministic actions
and the full 1,000-step limit. Training never sees these seeds.

### PPO with the stock reward against the no-learning baselines (tier S1)

| Policy | Episodes | Return (mean, 95% CI) | Seconds upright | Forward speed (m/s) | Falls | Stand 10 s |
|---|---|---|---|---|---|---|
| random actions | 30 | 107.1 [99.0, 115.4] | 0.35 | 0.082 | 30 / 30 | 0% |
| zero torque | 30 | 197.4 [196.4, 198.4] | 0.60 | 0.116 | 30 / 30 | 0% |
| PD hold, privileged | 30 | 530.0 [507.3, 553.8] | 1.52 | 0.306 | 30 / 30 | 0% |
| PPO, 1M steps, 3 seeds | 90 | 597.0 [564.6, 632.3] | 1.77 | 0.466 | 90 / 90 | 0% |

Per seed, the PPO policies score 683.0, 571.8 and 536.3 (seconds upright 2.09, 1.71, 1.52).
Across seeds the mean return is 597.0 with a standard deviation of 76.5. Intervals in the table
are episode-level bootstraps (2,000 resamples); with three seeds the seed-level interval is wide
and I report the per-seed values instead of pretending it is tight.

The honest reading: after one million steps and about 63 minutes per seed, PPO beats a stiff PD
controller that reads the simulator's joint state directly, but only by 0.25 s of standing time
on average, and seed 2 is level with it. Every single episode still ends in a fall within about
3.6 s, so the 10-second stand gate for HomeStride reads 0% today. The stock Humanoid-v5 reward
pays 5 per step for staying up plus forward progress, and the policies learned to lunge forward
(0.47 m/s against 0.31 for PD) while spending 25.3 units of control cost per episode against 0.93
for PD. A higher return is not standing, which is exactly why the next step replaces this reward.

![Evaluation on the nominal suite](assets/eval_comparison.png)

![Share of episodes still upright over time](assets/upright_survival.png)

### Learning curves against steps and wall time

![PPO learning curves](assets/learning_curves.png)

Training return climbs fast for 200k steps, then crawls, and from about 650k steps it drifts
down. The health rules flag all three main runs with a return plateau at the end (the mean of
the last 30 updates is 57, 3 and 44 points below the 30 before them). Checkpoints every 100k
steps, scored on a separate five-episode diagnostic suite, peak at 600k steps (815 mean return
over the three seeds) and end at 544 at one million. The policy's action standard deviation
shrinks steadily from 0.34 to 0.19, and the KL divergence between consecutive checkpoints grows
from 10 to 41 nats on a fixed batch of states, so the policy keeps changing a lot even as it
stops improving.

![Checkpoint diagnostics](assets/checkpoint_diagnostics.png)

### What the monitoring caught

The first long runs exposed two bugs in my training loop and a configuration problem. I kept
all three in the record rather than quietly rerunning.

1. Double-counted budget. Training runs in resumable sessions of about 150 s (the VM kills
   background jobs when a shell call ends). The whole-run wall-clock budget was being reduced by
   prior session time twice, so all three runs stopped at 2,700 s of a 5,400 s budget, near
   715k to 747k steps. I fixed it, added a regression test
   (`test_run_budget_counts_prior_sessions_once`) and resumed each run from its last saved state
   under the same config hash. The ledger rows say so.
2. Lost optimiser statistics. Because each session calls `learn()` one iteration at a time,
   Stable-Baselines3 built a fresh logger on every call and the approx-KL, clip fraction, value
   loss and explained variance of every update were gone before I read them. The 1M-step runs
   therefore only have return, episode length and throughput per update (1,465 updates logged,
   0 with optimiser stats). The fix pins one logger per session and logs after each update; a
   test now requires optimiser stats on every update, including the first one after a resume.
3. Oversized updates. To get real update statistics I reran the same configuration for 102,400
   steps on three seeds. The health rules fired from the sixth update on: approx KL averaged
   0.340 per update and the clip fraction 0.688, against alert thresholds of 0.05 and 0.35.
   That pattern says each update moves the policy far outside PPO's trust region. A smaller
   update (learning rate 1e-4 and 5 epochs instead of 3e-4 and 10) cut KL to 0.026 and clip
   fraction to 0.229 with zero alerts.

| 102,400 steps, 3 seeds | Mean approx KL | Mean clip fraction | Health alerts | Final training return | Nominal eval return | Seconds upright |
|---|---|---|---|---|---|---|
| lr 3e-4, 10 epochs | 0.340 | 0.688 | 270 | 440.3 | 503.5 [481.4, 527.5] | 1.51 |
| lr 1e-4, 5 epochs | 0.026 | 0.229 | 0 | 409.0 | 453.4 [433.1, 475.3] | 1.40 |

The smaller update is better behaved but not better at this budget: its evaluation return is
50 points lower and it barely moves forward (0.064 m/s). So the alerts were real, and fixing the
symptom did not buy speed in the first 100k steps. Whether the calmer optimiser avoids the late
decline seen in the long runs is the open question I carry into the next step, where the
command-conditioned reward gets its own 1M-step runs with full telemetry from the start.

![Update statistics for the two configurations](assets/training_health.png)

### Smoke checks, reload parity and replay (tiers S0 and S1)

| Check | Result |
|---|---|
| Observation shape and documented layout | 348 = 22 qpos + 23 qvel + 130 cinert + 78 cvel + 17 actuator forces + 78 contact forces |
| Action shape and bounds | 17, [-0.4, 0.4] |
| Same seed, same 200-step rollout | identical observations and rewards |
| Every action index drives its own joint | 17 of 17 (pulse test against a zero-action rollout) |
| Limp body terminates on a fall | yes, step 40, torso at 0.993 m (healthy range starts at 1.0 m) |
| Non-finite values in rollouts and evaluations | none in 360 evaluation episodes |
| Checkpoint loaded twice, same actions | max abs difference 0.0 on 300 states, identical episodes, all 9 PPO runs |

One thing worth knowing about Humanoid-v5: action 0 drives `abdomen_y`, which sits after
`abdomen_z` in the joint state. Indexing joints by action order silently swaps them, so the
smoke runner checks the mapping and the PD baseline reads it from the model.

Cross-machine replay is not exact for the learned policy. The same checkpoint on the same
scenario lasts 168 steps on the training VM (aarch64, MuJoCo 3.17.0, PyTorch 2.9.1), 125 steps
on an x86_64 machine with the same MuJoCo and 103 steps with MuJoCo 4.0.1. The PD baseline
replays to the step (118 everywhere). Small floating-point differences in the network push a
balance-critical rollout onto a different path, which is why every reported number names the
machine it came from (`reports/replay_check.json`). The frames below were rendered on the x86
machine, because the training VM has no offscreen OpenGL, so they are illustrative only.

![Rollout frames](assets/rollout_frames.png)

### Monitoring dashboard

`python -m robot_learning.dashboard` serves a Panel app over `reports/telemetry.duckdb`, with
training curves, update statistics, evaluation summaries, per-run tables, the health alerts and
the run registry.

![Dashboard](assets/dashboard_training.png)

### Cost and time

Each 1M-step seed took 3,798 s of wall time on average (about 264 environment steps per second
per process, three seeds sharing four cores), so one three-seed sweep is about 63 minutes of
the whole machine. The health rules flagged the oversized-update configuration at its sixth
update, roughly 45 s into a run. My assumption for planning: if half of the configurations I try
over the HomeStride steps are bad and get stopped at the first alert instead of running to the
end, each one saves about 62 minutes of machine time, so 20 tried configurations save roughly
10 hours of compute and waiting. At an assumed $0.15 per hour for a comparable 4-vCPU cloud
instance the compute bill is small; the waiting is what matters.

## Architecture

```
                 configs/{smoke,cpu,gpu}/*.yaml
                              |
                              v
  +-------------+     +----------------+     +-------------------------+
  | smoke runner|     |  train (PPO)   |     | evaluate (fixed seeds)  |
  | schema,     |     | resumable      |     | PPO checkpoints and     |
  | determinism,|     | sessions, ckpt |     | random / zero / PD      |
  | mapping,    |     | every 100k     |     | baselines, reload check |
  | termination |     +-------+--------+     +------------+------------+
  +------+------+             |                           |
         |            per-update rows               per-episode rows
         |                    v                           v
         |        runs/<id>/telemetry.duckdb   (runs, train_metrics, eval_episodes)
         |                    |
         |                    v  merge_into
         |          reports/telemetry.duckdb ----> Panel dashboard
         |                    |                    (curves, health alerts, tables)
         v                    v
  experiments/ledger.csv   benchmark: metrics.json, assets/*.png,
  (one row per run)        checkpoint diagnostics, health rules

  RobotBackend:  SimBackend (Gymnasium)  |  HardwareBackend (disabled unless enabled
                 + SafetyMonitor stop conditions on every step   + ticked checklist + transport)

  Step two: HomeStride-v0 and the MCP lab

   command (vx, yaw rate) ---+
   IMU, joints, prev action,  |   +-------------------+   10 reward terms per step
   foot contacts (64 values) -+-->| PPO policy (SB3)  |--> torques --> Humanoid body on a
                                  +-------------------+              height-field floor
         curriculum: stand -> slow walk -> command changes -> faster -> rough + pushes
                                         |
                runs/<id>/telemetry.duckdb: train_metrics + train_terms (per term, per update)
                                         |
   +-------------------- homestride-lab (FastMCP) ---------------------+
   | list_reward_terms | train | evaluate (dev / heldout) | inspect |  |
   +------------------------------------------------------------------+
          ^ fastmcp.Client                         ^ fastmcp.Client
   sweep agent (3 rounds, inspect,          fixed grid (8 variants x 61,440)
   reject flagged, halve)                   same 491,520 steps
          \_____________ experiments/sweeps/*_state.json, *.tools.jsonl __/
```

## Installation

Python 3.12 or newer. Panel 1.10.1 requires it. On Linux x86_64 install the CPU build of
PyTorch first; on aarch64 Linux and macOS the PyPI wheel of torch 2.9.1 is already CPU-only.

```bash
git clone https://github.com/ranjithguggilla/homeskill-os.git
cd homeskill-os
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu   # Linux x86_64 only
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

## Usage

1. Run the smoke checks (add `--video` on a machine with OpenGL; on headless Linux set
   `MUJOCO_GL=egl`).

   ```bash
   python -m robot_learning.smoke --seed 0 --video reports/smoke.mp4
   ```

2. Train. A full run is 1M steps; `--session-budget-s` lets it run in short sessions that
   resume from `runs/<id>/latest` with the same normaliser, optimiser and step count.

   ```bash
   python -m robot_learning.train --config configs/cpu/ppo_humanoid.yaml --seed 0
   python -m robot_learning.train --config configs/cpu/ppo_humanoid.yaml --seed 0 --session-budget-s 150
   ```

3. Evaluate the trained run and the baselines on the nominal suite.

   ```bash
   python -m robot_learning.evaluate --run ppo_cpu-s0 --suite nominal --check-reload
   python -m robot_learning.evaluate --baseline pd_stand --suite nominal
   ```

4. Merge telemetry, compute checkpoint diagnostics and write `metrics.json` plus the charts.

   ```bash
   python -m robot_learning.benchmark --suite nominal --checkpoint-diagnostics
   ```

5. Open the dashboard at http://localhost:5006.

   ```bash
   python -m robot_learning.dashboard --db reports/telemetry.duckdb
   ```

6. Step two: decide the PPO update size, write the configs, run both sweeps, train the unified
   and per-skill policies, evaluate on the held-out scenarios and build the report. The sweeps
   keep their state in `experiments/sweeps/` and resume where they stopped.

   ```bash
   for v in a b c; do for s in 0 1; do
     python -m robot_learning.train --config configs/cpu/hs_update_$v.yaml --seed $s; done; done
   for r in hs_update_a-s0 hs_update_a-s1 hs_update_b-s0 hs_update_b-s1 hs_update_c-s0 hs_update_c-s1; do
     python -m robot_learning.evaluate --run $r --suite dev; done
   python -m robot_learning.report_step2 update
   python scripts/make_step2_configs.py --update a
   python -m robot_learning.agents.sweep --kind grid  --parallel 2 --session-budget-s 7200
   python -m robot_learning.agents.sweep --kind agent --parallel 2 --session-budget-s 7200
   python -m robot_learning.agents.replicate --variants full no_slip --seeds 1 2
   for s in 0 1 2; do
     python -m robot_learning.train --config configs/cpu/hs_unified.yaml --seed $s
     for k in stand walk05 walk10; do
       python -m robot_learning.train --config configs/cpu/hs_skill_$k.yaml --seed $s; done
     python -m robot_learning.evaluate --run hs_unified-s$s --suite heldout
     python -m robot_learning.evaluate --suite heldout --name separate-s$s \
       --switcher stand=hs_skill_stand-s$s,walk_0.5=hs_skill_walk05-s$s,walk_1.0=hs_skill_walk10-s$s
   done
   for b in random zero pd_hold; do python -m robot_learning.evaluate --baseline $b --suite heldout; done
   python scripts/late_decline.py
   python -m robot_learning.report_step2 all
   ```

   The step checkpoints of the unified runs are scored with
   `python -m robot_learning.evaluate --run hs_unified-s0 --checkpoint step_102400 --suite dev`, and
   the grid's eight policies with `--runs-root runs/sweeps --suite heldout` before the report.

7. Serve the lab to any MCP client over stdio (it trains and evaluates in the current folder).

   ```bash
   python -m robot_learning.agents.lab_server
   ```

`homeskill <command>` is a shortcut for the same commands (`homeskill sweep`, `homeskill lab`). `python scripts/tune_pd_gains.py`
reruns the PD gain grid on tuning seeds 0 to 4, and `python scripts/replay_check.py` records a
cross-machine replay.

## Configuration

Runs are described by YAML files. Unknown keys are errors, and every key except the seed goes into
the config hash, so a run cannot be resumed under a changed config.

| Key | Meaning | cpu value |
|---|---|---|
| `name` | run family; run ids are `<name>-s<seed>` | `ppo_cpu` |
| `total_timesteps` | environment steps per seed | 1,000,000 |
| `n_envs` | parallel environments | 1 |
| `checkpoint_every` | steps between checkpoints | 100,000 |
| `wall_clock_budget_s` | hard stop for the whole run, over all sessions | 5,400 |
| `torch_threads` | PyTorch threads per process | 1 |
| `ppo.learning_rate`, `n_steps`, `batch_size`, `n_epochs` | PPO update size | 3e-4, 2048, 256, 10 |
| `ppo.gamma`, `gae_lambda`, `clip_range`, `ent_coef` | PPO targets and clipping | 0.99, 0.95, 0.2, 0.0 |
| `ppo.net_arch`, `log_std_init` | actor and critic layers (tanh), initial log std | [256, 256], -1.0 |

HomeStride-v0 configs (`configs/cpu/hs_*.yaml`, `configs/smoke/homestride.yaml`) add two keys:
`env_kwargs` (`mode`: `unified` for the curriculum, or `stand`, `walk_0.5`, `walk_1.0`,
`mixed_slow`; optional `weights` overriding reward weights; optional `max_steps`) and
`ppo.target_kl` (null by default). Both are left out of the config hash when unset, so the
step-one hashes did not change. The unified config is 921,600 steps with a checkpoint every
102,400; each per-skill config is 307,200.

`configs/smoke` is the 4,096-step CI run, `configs/cpu/ppo_humanoid_telemetry*.yaml` are the two
102,400-step runs from the table above, and `configs/gpu` is a 10M-step, 16-environment setup
that has not been run yet. `HOMESKILL_LEDGER_DATES=1` fills the ledger's date column; the
published ledger leaves it empty.

## Output structure

```
runs/<run_id>/                 (gitignored)
  run.json state.json          config, hashes, versions, hardware, session state
  telemetry.duckdb             this run's tables
  checkpoints/step_N/          model.zip + vecnormalize.pkl every 100k steps
  latest/ final/               resume point and final policy
  eval_<suite>.json            evaluation summary and reload parity
  hs_eval_<suite>.{json,csv}   HomeStride scenario summary and per-episode rows
  eval_step_N/                 the same for a step checkpoint
runs/sweeps/<run_id>/          sweep runs (grid-*, agent-*, rep-*), same layout
reports/
  telemetry.duckdb             merged runs, train_metrics, train_terms, eval_episodes
  step2/                       update_size, sweeps, unified_vs_separate, kl_vs_std,
                               checkpoint_trend, late_decline, action_joint_check (.json) and
                               heldout_episodes.csv (every held-out episode of every policy)
experiments/sweeps/            grid and agent state, tool-call logs, replicate.json
  smoke_report.json            every smoke check with details
  checkpoint_diagnostics.csv   std, KL and diagnostic return per checkpoint
  pd_gain_grid.csv             PD baseline tuning grid
  replay_check.json            cross-machine replay records
experiments/ledger.csv         one row per experiment, sixteen fixed columns
metrics.json                   everything the README quotes
assets/*.png                   README charts
```

## Project structure

```
src/robot_learning/
  common/      seeding, config, provenance, ledger, telemetry, paths
  envs/        humanoid.py (schema, actuator map), smoke.py, backend.py (RobotBackend,
               SafetyMonitor, SimBackend, HardwareBackend), command.py (HomeStride-v0)
  agents/      lab_server.py (MCP tools), sweep.py (agent and grid), replicate.py
  policies/    ppo.py (SB3 adapter, resumable training, LoadedPPO), baselines.py
  evaluation/  scenarios, rollout, metrics, health, checkpoints, dashboard, command_eval
  policies/    command_baselines.py (random, zero, PD hold, per-skill switcher)
  smoke.py train.py evaluate.py benchmark.py dashboard.py report.py report_step2.py cli.py
projects/01_homestride/README.md   module question, milestones and gates
configs/  scripts/  tests/  experiments/  reports/  assets/
PROGRESS.md  HARDWARE_TESTING.md  THIRD_PARTY_NOTICES.md
```

Later steps add `physics/`, `motion/`, `data_engine/`, `fleet/`, a C++ runtime and a ROS 2
bridge; [PROGRESS.md](PROGRESS.md) tracks each milestone.

## Technical details

The environment is Gymnasium's Humanoid-v5: 17 torque actuators with gears between 25 and 300,
a 0.003 s physics step with frame skip 5 (0.015 s control period, 1,000 steps per episode) and
termination when the torso leaves 1.0 to 2.0 m. The reward is 5 per healthy step, plus 1.25 times
forward velocity, minus 0.1 times squared action and a small contact-force penalty.

PPO is Stable-Baselines3 2.9.2 with separate 256x256 tanh actor and critic, a state-independent
log standard deviation starting at -1, observation and reward normalisation (VecNormalize, clip
10) and no entropy bonus. Evaluation uses the mean action and the frozen normaliser statistics
from the checkpoint. A resumed session reloads the model, the normaliser, the optimiser and the
100-episode return window, and reseeds the environment with `seed + 1000 * session` so sessions
do not replay the same episodes.

The PD baseline computes `tau = kp (q_ref - q) - kd qdot` on the actuated joints, divides by gear
and clips to the action range. It reads joint state from the simulator, so it is a privileged
reference, not a deployable controller. On a 6 by 5 gain grid over tuning seeds 0 to 4, every
setting with low damping (kd 2 or 5) held the body up for 1.33 to 1.35 s whatever the stiffness,
while heavy damping did worse (down to 0.54 s). The actuators saturate before stiffness matters,
so the cheapest setting (kp 50, kd 2) is the default.

Health rules (after five warm-up updates): approx KL above 0.05, clip fraction above 0.35,
explained variance below 0, any non-finite value, an update slower than half the run's median
speed, and a return plateau over the last 60 updates. Checkpoint diagnostics compute the KL
divergence between consecutive checkpoints as a closed-form diagonal-Gaussian KL on up to 2,000
states visited by the final policy on the diagnostic suite (seeds 2,000,000 to 2,000,004).

The ledger has sixteen fixed columns (experiment id, date, hypothesis, baseline id, code commit,
seed, hardware, config hash, data hash, validation tier, training steps, wall time, metrics path,
artifact path, outcome, notes). Empty fields stay empty; the code commit is empty for these runs
because they ran before the history was created, and `run.json` keeps a hash of the source tree
instead. The ledger refuses S4 and S5 rows.

HomeStride-v0 (step two). The torso quaternion is normalised before use, because Humanoid-v5's
reset noise is added straight to `qpos` and leaves it slightly off unit length; a test caught
this when the gravity vector in the observation did not have unit length. Speeds are tracked in the heading frame
(yaw only), so a tilted torso does not count as moving. Foot slip is the squared horizontal speed
of a foot that is in contact, from finite differences of its position. The swing-time term is
`sum((t_air - 0.3) x touchdown)` while the command is not zero. The curriculum keeps the last 20
episodes of the current stage and promotes when they survive 60% of their length with RMS
speed error under 0.35 m/s, or when the stage has used a fifth of the run's steps; half of all
episodes rehearse earlier stages. Its state is saved with each checkpoint and restored on
resume. Uneven ground is OpenSimplex noise at a 1.5 m feature size with up to 3 cm of relief,
flat within 1 m of the start; pushes are horizontal forces on the torso for seven control steps.

Scenario success rules are in the docstring of `evaluation/command_eval.py` and were written
before any run was scored. Speed errors skip the first second after every command change. The
sweep dev score is `min(seconds, 10)/10 x max(0, 1 - RMS/0.5)` per episode, averaged.

Prior work: Schulman et al., Proximal Policy Optimization Algorithms (arXiv 1707.06347, 2017);
Rudin et al., Learning to Walk in Minutes Using Massively Parallel Deep RL (CoRL 2021);
Radosavovic et al., Real-world humanoid locomotion with reinforcement learning (Science Robotics,
2024); Peng et al., DeepMimic (SIGGRAPH 2018); van Marum et al., Revisiting Reward Design and Evaluation for Robust Humanoid Standing
and Walking (arXiv 2404.19173, 2024); Li, Jamieson et al., Hyperband (JMLR 2018) for the
successive-halving idea the agent uses. Engineering references: the Gymnasium Humanoid
documentation, the MuJoCo programming guide and the Model Context Protocol specification.

## Testing

```bash
ruff check src tests scripts && ruff format --check src tests scripts
pytest --cov=robot_learning
```

86 tests, 93% line coverage, about 90 s on a 2-core CPU (the MCP sweep tests train real tiny
runs through the tools). Step one's tests cover the schema and actuator map, seeded determinism,
every safety stop condition and its latching, the hardware gate, ledger guards, telemetry merges,
each health rule firing and staying quiet, bootstrap intervals, the full train, resume, evaluate,
reload-parity, benchmark and dashboard loop, and regressions for both training-loop bugs. Step two
adds the HomeStride observation contract (torso height must not be in it), the per-action joint
check, reward-term logging and weight scaling, command schedules and pushes, terrain, earned and
forced curriculum promotions and their survival across a resume, every scenario's success rule,
each reward-hacking flag firing and staying quiet, the switcher, the MCP tool guardrails, a
train / evaluate / inspect round trip through the server, both sweeps run to the end and resumed
from a session too short to do anything, the agent's rejection and tie-break rules, the
update-size and replication decision rules, and the step-two report on synthetic run folders.
CI runs lint and tests on every push and pull request; on `main` it also runs the smoke checks,
a 4,096-step PPO run, reload parity, the baselines and the report, then a 1,024-step HomeStride
run with its scenario evaluation, and uploads all of it as an artifact.

## Credits

The Humanoid model and environment come from Gymnasium (Farama Foundation, MIT), simulated with
MuJoCo (Apache-2.0). PPO is from Stable-Baselines3 (MIT). The MCP server and client use FastMCP
(Apache-2.0) and the terrain uses OpenSimplex (MIT). No external dataset is used. Full list in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT, see [LICENSE](LICENSE). Copyright Ranjith Guggilla.

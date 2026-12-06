# homeskill-os

[![ci](https://github.com/ranjithguggilla/homeskill-os/actions/workflows/ci.yml/badge.svg)](https://github.com/ranjithguggilla/homeskill-os/actions/workflows/ci.yml)

I want home robots that stay on their feet, carry things across a room and get better from their
own mistakes, and I want every claim about them backed by a number someone else can rerun.
HomeSkill OS is the open platform I am building toward that, one measured step at a time, in
simulation first. It has three modules that share one Python package:

- HomeStride, locomotion: one command-conditioned policy that stands, walks and attempts to run.
- MotionBridge, retargeting and whole-body loco-manipulation on a humanoid model.
- HomeSkill OS proper, vision to action and a log-to-retrain loop.

The repo holds all four HomeStride steps and the first four MotionBridge steps. Step one built the plumbing: a smoke runner that
proves Humanoid-v5 behaves as documented, a PPO baseline with the stock reward, three
no-learning baselines, an append-only experiment ledger, DuckDB telemetry and a monitoring
dashboard. Step two replaced the stock task with HomeStride-v0, a command-conditioned version of
the same body that sees only signals a real robot can measure, trained through a five-stage
curriculum, plus an MCP lab server and a reward-sweep agent. Step three goes after the reality
gap: eleven dynamics and sensing parameters with training ranges and
separate held-out bands, a nominal-only policy against a randomised one at the same budget,
synthetic system identification against hidden robots, a data analyst that tests which
parameters make the robot fall, and a SQL assistant that answers questions about the telemetry
database without ever running text it was not able to validate. Step four trains four times longer from vectorised environments, measures throughput, exports the
policies to ONNX, runs them through a software-in-the-loop runtime with an injected sensor
delay, monitors the exported policies, and reads every gate on five seeds. Step five starts
MotionBridge on the Unitree G1 model: a pinned and documented asset, forward and inverse
kinematics checked against MuJoCo, Pinocchio and finite differences, and a retrieval assistant
over the asset, the MuJoCo docs and these notes. Step six brings in
recorded human motion: a versioned episode schema, validation and resampling, an agent team that
cleans motion data through MCP tools, and retargeting onto the G1 by naive joint mapping and by
constrained inverse kinematics. Step seven gives the robot a household
job: carry a box between tables with modelled palm contact, done by a scripted expert, with
requests in plain language turned into validated plans. Step eight, written up first below,
tries to learn the arms' part of that job five ways at a matched budget and tracks every run.

The short version of step eight. At 200,000 environment steps per seed, no learner gets near the
70% full-task gate. DAgger is the only variant that learned something real (reach 57 of 95 on dev
scenarios, holding a lifted box 54 of 95, the whole task 6 of 250); PPO with or without a
reference-motion reward, plain BC and BC then PPO stay between 0 and 7 of 95 on every stage.
Fixing the expert's retreat took it from 41 to 48 of 50, and making the box's own friction
govern the grip showed the step-seven held-out reading was optimistic (11 of 50 becomes 1 of 50).
The rule parser now fails closed (unsafe executions 17 to 1 of 25 on fresh layouts) and the last
two retargeting rejections are gone.

The short version of step seven. A privileged scripted expert completes the carry in 41 of 50
nominal scenarios, but only with a pelvis assist capped at a quarter of body weight; at 0.15 it
drops the box, and unassisted it falls in all 50. On a heavier held-out band it manages 11 of 50.
The fix that mattered most was not about grasping at all: ramping joint targets across physics
substeps removed a 50 Hz wrist buzz that walked the box out of the grip (37 points in a paired
ablation). The G1 now stands 10 s unassisted in 150 of 150 noisy episodes (the stand gate is met
for the first time) and walks unassisted in none. For requests, hand-written rules get 59 of 80
test requests exactly right against 24 and 26 for a 135M local model, but they fail open on
unseen verbs and executed 9 of 36 requests they should have refused. 42 of 60 recorded
demonstrations are valid labels for step eight.

The short version of step six. On 240 corrupted copies of held-out performers' clips the agent
team ends correct on all 240, a scripted pipeline on 159 and a scripted pipeline with the same
repairs on 208. The 32-clip gap to the latter is entirely performer memory: without it the team
scores the same 208, at a quarter more tool calls. Constrained IK retargets 14 of 16 held-out
clips with a median wrist error of 0.09 cm and planted feet that drift 0.07 cm (median) against
3.47 cm for naive joint mapping, which also pushes the hands into the body on half its frames.
Both step-six gates are met. Inverse dynamics says 26.5% of the IK frames still need support the
G1's feet cannot give, which is the next steps' problem.

The short version of step five. My NumPy forward kinematics, MuJoCo and Pinocchio agree to
1e-15 m on 500 random poses, and finite-difference Jacobians agree to 5e-10. The damped
least-squares IK solves 100% of random single-arm and single-leg round trips with restarts (80.5%
and 46.0% from one start), 95% of floating-base whole-body ones, and 98.5% of frames when it
tracks smooth whole-body motions. It said `unreachable` on all 150 unreachable targets and
`converged` on all 150 reachable ones. Next to the wrist singularity the plain pseudo-inverse
asks for 707 rad steps where the damped solver asks for 0.47. The retrieval assistant lifts MRR
from 0.497 (BM25) to 0.684 on 68 frozen test questions, mostly by understanding identifiers and
paraphrases; on MuJoCo doc questions plain BM25 is just as good.

The short version of step four. More samples were what the robot needed: at 3,686,400 steps the
five final policies stand for 10 s in 113 of 150 held-out episodes and walk at 0.5 m/s within
0.25 m/s RMS in 120 of 150, after three steps in which nothing succeeded. That is still short of
the stand (90%) and walk (80%) gates, running never succeeds, and the seeds disagree a lot. Eight
vectorised environments give 1.69x the PPO throughput (2.29x in subprocesses), the ONNX export
matches PyTorch to 1.2e-6, and one control step (15 ms) of sensor delay takes stand plus walk
success from 76% to 16%, almost all of it through the joint encoders.

The short version of step three. The fix I tried first for the missed gates, a KL-adaptive
learning rate, held approx KL per update at 0.03 instead of letting it climb to 1.0, and the
policy still falls at 1.7 s; the update size was not the problem. Randomised training is the
real result: on dynamics outside everything it trained on, it stays up 0.35 s longer
[0.30, 0.40] than the nominal-only policy, and it gives up nothing on nominal dynamics
(-0.02 s, interval spanning zero). Neither policy succeeds at any task yet, so the
randomisation gate, written in success points, reads "no gain". System identification cut the
error on held-out command traces by 71 to 88% against the nominal model, and showed that mass,
strength and damping can only be pinned down as ratios on these rigs. The SQL assistant answered
21 of 22 frozen test questions correctly against 5 for a literal keyword parser.

Everything here is simulation. Each result carries a validation tier (S0 unit or synthetic, S1
nominal simulation, S2 unseen dynamics or a second simulator, S3 software-in-the-loop timing).
Physical tiers S4 (lab robot) and S5 (real home) are not tested, and nothing in this repo sends
commands to a real robot. See [HARDWARE_TESTING.md](HARDWARE_TESTING.md) if you own one and want
to help.

## Step eight results: learning the carry, and what 200k steps buys

Step eight asks whether a learner can do the arms' part of the carry, and which way of using
the expert gets there in the fewest environment steps. I froze the low level from step seven
(phase plan, open-loop footstep gait and leg IK, ankle tilt feedback, gravity compensation, the
arm filter and the capped pelvis assist) and let the learner set the 14 arm joint targets every
20 ms. It sees the same noisy sensing as the expert plus the task plan (phase, phase progress,
the plan's palm waypoints and the placement point), never simulator truth. Five variants got
the same network, curriculum, scenario pool and 200,000 environment steps per seed: PPO with no
demonstrations, PPO with a DeepMimic-style tracking reward towards the expert's arm trajectory,
behaviour cloning, BC then PPO, and DAgger. Three ablations ran on three seeds: tracking towards
retargeted human clips instead, BC then PPO with a leg residual and the assist annealed to zero
(the fine-tuned low level), and BC with the previous action removed from its input. The concept
track is experiment tracking and sample-efficiency monitoring: every run writes per-update
telemetry and per-episode rows as JSONL and TensorBoard events, and the report merges them into
a DuckDB tracking database. All numbers come from `reports/step8/summary.json` (the
`motionbridge_step8` block of `metrics.json`). Tiers: dev stages and the nominal full task are
S1, the held-out expert rerun S2, the parser S0.

The short version: none of the learners comes close to the 70% full-task gate. DAgger is the
only one that learned something usable, and the gap to everything else is large. On 19 dev
scenarios per seed it reaches the box and gets both palms on it in 57 of 95 tries, holds a
lifted box for 4 s in 54 of 95, and finishes the whole task in 6 of 250 nominal episodes. PPO,
with or without the tracking reward, and plain BC land between 0 and 7 successes on every stage.
At the assist caps below 0.25 nothing succeeds, the expert included, because the frozen legs
need the assist to stay up.

### Carried from step seven: fixing the expert first

| Expert run (cap 0.25) | Success | Failures |
|---|---|---|
| nominal, step-seven settings | 41/50 (82%) | 7 prohibited contact, 2 tilted |
| nominal, retreat fix only | 48/50 (96%) | 2 tilted |
| nominal, retreat fix and box contact priority | 45/50 (90%) | 3 drops, 2 tilted |
| held-out band, step-seven settings | 11/50 (22%) | 30 drops |
| held-out band, both fixes | 1/50 (2%) | 47 drops |

The retreat fix (palms rise 12 cm straight up before coming back, the level hold ramps out over
0.5 s) removed every pad-table brush and is worth +14 points paired on the same seeds
[+6, +24]. The contact priority makes the box's own friction govern every box contact. MuJoCo
otherwise takes the larger coefficient of the pair, so the pads' 1.0 always won and the step-seven
held-out band never actually tested a slippery box. With the priority on, the held-out band
drops from 11 to 1 success, almost all of it drops: the 35 N grip that carries a 1 kg box at
friction 0.85 is marginal for a 2.5 kg box at 0.45. That number is the honest held-out baseline
now, and it is step nine's problem. Profiling the IK residual by phase shows the legs never miss
(open-loop targets, always reachable) and the arm misses pile up in transport (46% of all
over-tolerance steps) and in the new raised ready pose after release (31%), which is out of the
arm's reach and harmless, but it pushes the overall rate from 19% to 26% of control steps.

![Carried fixes and IK residual by phase](assets/mb8_carried.png)

### Expert data: the reset pool and the demonstrations

The expert ran once from t 0 on 60 training scenarios for each of three plans (the full carry,
a stationary pick-and-place, and a pick with a 4 s hold), 176 of 180 runs succeeded, and 56
scenarios succeeded on all three. Those 56 are the training pool for every variant. Each run left
expert states at every phase start (so a stage can start mid-task, reference-state
initialisation in DeepMimic's sense), the expert's arm trajectory (the tracking reference) and
188,520 labelled steps from 168 episodes (BC). Recording all of it took 910 s of expert time.

The curriculum has five stages, each a window on a plan: reach (palms on the box), pick-place
(lift it and put it back), stand holding it for 4 s, walk with it to the placement stance, and
the full task. A stage is promoted when its last 20 episodes reach 50% success or when the run
passes its share of the budget, and a quarter of later episodes rehearse earlier stages. Every
PPO-family promotion was forced. DAgger earned its first three promotions on four of five seeds.

### The comparison (5 seeds each, 200,000 steps, cap 0.25)

| Variant | Reach | Pick-place | Stand with box | Walk with box | Full task (nominal) |
|---|---|---|---|---|---|
| scripted expert arms | 19/19 | 19/19 | 17/19 | 15/19 | 44/50 (88%) |
| arms held at ready | 0/19 | 0/19 | 0/19 | 0/19 | 0/50 |
| PPO | 0/95 | 2/95 | 1/95 | 0/95 | 0/250 |
| PPO + tracking (expert reference) | 7/95 | 0/95 | 0/95 | 0/95 | 0/250 |
| BC | 3/95 | 1/95 | 1/95 | 0/95 | 0/250 |
| BC then PPO | 12/95 | 7/95 | 1/95 | 1/95 | 0/250 |
| DAgger | 57/95 | 25/95 | 54/95 | 4/95 | 6/250 (2.4%, CI 1.1-5.1%) |
| PPO + tracking (human clips), 3 seeds | 0/57 | 0/57 | 0/57 | 0/57 | 0/150 |
| BC then PPO, fine-tuned legs, 3 seeds | 6/57 | 4/57 | 9/57 | 1/57 | 1/150 |
| BC without previous action | 9/95 | 7/95 | 2/95 | 0/95 | 0/250 |

Stages are scored on dev scenarios (expert start states recorded on 7,100,000+ seeds, never
trained on); the full task on the 50 nominal scenarios at cap 0.25. Per seed, DAgger's full-task
successes are 0, 0, 3, 0 and 3 of 50, and its reach rate ranges from 32% to 79%, so the seeds
disagree a lot. With rliable over seeds and tasks (the four stages plus the full task), DAgger's
interquartile mean is 0.248 [0.159, 0.332] against 0.0 for PPO, and the probability that a
DAgger run beats a PPO run on a task is 0.87 [0.79, 0.94]. BC then PPO against PPO is 0.55
[0.46, 0.64], a coin flip, and the expert tracking reward against PPO 0.46 [0.40, 0.52].

![Dev stages and full task by assist cap](assets/mb8_final.png)

![Aggregates over seeds and tasks](assets/mb8_rliable.png)

What the failures say. BC's training loss ends at 6e-4, and on the one reach episode I traced
step by step its first actions match the expert to 0.02 of the action range, but after a second
the gap is 0.29 and the grip never closes: a classic compounding error. Removing the previous action from its input (the copycat
check) helps a little (reach 3 to 9 of 95, pick-place 1 to 7), so copying itself is part of the
story but not most of it. DAgger, which labels exactly the states BC drifts into, is what fixed
it. PPO's KL stayed on the 0.02 target and its value function explained 80-90% of the return
variance by the end, so the optimiser was healthy; it just never found a grip in 200,000 steps
(79 of 95 dev reach attempts end with no grasp, and 8 more push the box off the table). The human-clip reference made things worse than no reference: those clips reach for
something at floor height, so the tracking reward pulls away from a box at waist height.

### Sample efficiency and the imitation gate

I evaluated every run at about 50k, 100k and 150k steps and at the end on 10 dev scenarios per
stage. The threshold, written down after the first final evaluations came in (all near zero)
and before any checkpoint was evaluated, is a mean dev success of 0.25 over the four partial
stages.

| Variant | Seeds reaching 0.25 | Steps to reach it |
|---|---|---|
| PPO | 1 of 5 | 53,248 (seed 1, then back to 0.05 at 100k) |
| PPO + tracking (expert) | 0 of 5 | never within 200k |
| BC then PPO | 0 of 5 | never within 200k |
| DAgger | 5 of 5 | about 50k on four seeds, 101k on one |

By the rule in `report_step8.py`, DAgger meets the imitation gate (at least 20% fewer steps than
PPO-only, with PPO-only's censored seeds counted at the budget). I would not read more into it
than it says. DAgger's 200,000 steps are not RL steps: each one is an expert query, about 206,000
per seed, on top of 188,520 demonstration labels and 910 s of expert recording, and its dev
curve peaks around 100k (0.53 averaged over seeds) and slides back as the curriculum moves to the
whole task. The reference-motion variant, which is the one the gate was really written about,
did not get there.

![Sample efficiency on dev scenarios](assets/mb8_sample_efficiency.png)

### Monitoring the runs (ML pipelines and monitoring track)

Every PPO update writes env steps, wall time, curriculum stage, per-stage rolling success,
episode counts, mean reward terms per stage, approx KL, clip fraction, value loss, explained
variance, learning rate and action noise; DAgger writes the same per iteration plus expert
queries and data set size. The same scalars go to TensorBoard, and the report reads one run's
events back with tbparse and compares them with its JSONL (147 points, largest difference
2.9e-8, float32 rounding). `reports/step8/tracking.duckdb` holds 36 runs, 1,369 updates, 18,328
training episodes and 9,818 evaluation episodes. Runs on the 4-core aarch64 machine trained in
four 130 s sessions each: PPO now pauses at a rollout boundary, saves its optimiser, normaliser,
curriculum and random states, and resumes (tested).

![Training monitor](assets/mb8_monitor.png)

### The other carried items

The rule parser now fails closed: it executes only with a carry verb from the dev requests'
vocabulary and asks a question otherwise. On 40 new requests in two fresh layouts (E and F,
written after both parsers were frozen) unsafe executions fall from 17 of 25 to 1 of 25, at the
cost of 7 of 15 valid requests that now get a clarifying question instead of running (exact
match 21 to 14 of 40, McNemar p = 0.016 against it). On the layouts C and D from step seven it
is 9 to 1 unsafe and 1 to 10 missed. I would ship the fail-closed one: a question costs a second,
an unsafe execution can cost a box.

The two step-six hand-thigh rejections are gone. A hand-capsule clearance of 5 cm (chosen on
train and dev clips by the step-six rule: all 25 clips retargetable at every margin, so the
fewest rejected frames decided) retargets 16 of 16 test clips against 14 of 16, with the median
wrist error going from 0.93 mm to 1.11 mm. This was a second run on the test performers, and it is
reported as one.

### Gates and carried items

| Gate | Target | Measured | Status |
|---|---|---|---|
| full task nominal, learned | 70% per final seed | DAgger 6/250 (2.4%), best seed 3/50 | missed |
| imitation needs fewer steps | at least 20% fewer than PPO-only | DAgger 5/5 seeds by about 50k-101k; tracking and BC then PPO 0/5 | met by DAgger only (with expert queries) |
| unassisted full task | learner replaces the assist | 0% for every agent at caps 0.15, 0.1 and 0 | missed |
| unseen dynamics | 50% | expert 1/50 on the held-out band with box friction in the grip | missed (step nine) |

Carried into step nine: (1) DAgger as the base for the sensing and robustness work, with a
longer budget and the curriculum's later stages weighted up (its dev curve fell after 100k);
(2) the frozen legs, which cap every learner at the assist: the fine-tuned-legs ablation was not
stable at 200k steps (1 of 150) and needs its own budget; (3) the grip on the held-out band (35 N
is not enough at friction 0.45; force-aware grip from the sensors, not more assist); (4) the
raised ready pose after release is out of the arm's reach and should come down a few
centimetres; (5) the walk-with-box stage, the weakest for every learner (4 of 95 for DAgger).

## Step seven results: a household carry task, a scripted expert and requests in plain language

Step seven gives the G1 its first household job: pick a box up from a waist-height table, walk it
to one of two other tables, set it down, let go and stop. The box stays up only through
contact: two compliant palm pads squeeze it and friction carries the weight (a welded grasp
exists only as a labelled debugging baseline). A scripted expert does the task to give a
baseline success rate and demonstration labels for step eight. The concept track is language:
requests such as "carefully put the crate in the middle of the red reading table" are turned
into validated phase plans, with an evaluation pipeline that compares hand-written rules against
a small language model running locally on the CPU. All numbers come from
`reports/step7/summary.json` (the `motionbridge_step7` block of `metrics.json`). Tiers: the
labelled requests are S0, nominal simulation S1, the held-out dynamics band S2.

![The scripted expert on a nominal scenario](assets/mb7_carry.png)

### The scene

The scene is built in memory with MuJoCo's `MjSpec` from the committed G1-with-hands model: the
step-six capsules become collision geometry for the torso, pelvis, arms and legs, each palm gets
a 2 x 2 grid of slightly soft spheres, and the hands-model keyframe is clamped (both `thumb_1`
joints sat 0.0028 rad past their limits, carried from step five). A free box (18 x 22 x 16 cm)
sits on a source table; two destination tables stand left and right. Each scenario draws box
mass (0.5-1.5 kg nominal), box and table friction, table heights (0.68-0.74 m), box position and
yaw, and how far away the destination tables are. The held-out band is heavier (1.5-2.5 kg),
more slippery (box friction 0.45-0.65 against 0.7-1.0), lower and wider apart, and is used only
for evaluation. Robot geoms never collide with each other, only with furniture and the box.

The success rule was written before any evaluation run: the box rests on the requested table
within 8 cm of the target point and tilted at most 15 degrees, both hands are off it, it never
touched the floor, the robot never fell, no robot geom (palm pads included) ever touched a
table, and the robot is standing still at the end.

### The expert, and what it needed on dev

The expert is privileged on purpose (it reads the box pose and the hand contact forces, through
a sensing model with IMU, position, vision and force noise) and does the task as a phase plan:
approach, reach, grasp, lift, transport, place, release, retreat, stop. Legs follow a footstep
plan through IK with the base at the planned pelvis pose; arms solve IK against the sensed
pelvis, so the hands close the loop on the box. Getting it to work on ten dev scenarios took ten
fixes, each found with a measurement and each still in the code with a comment:

| Symptom on dev | Cause measured | Fix |
|---|---|---|
| leg IK stalled 3.9 cm short | straight knees are singular | bent-knee seed |
| grip was two thumb point contacts | the asset's thumb collision boxes stood 1.6 cm proud of my pads | pads 4 mm proud of the thumbs |
| box crept out in pitch | 60 N squeeze saturated the 5 N m wrist-yaw joint, contact moved to the pad's rear edge | force loop holding 35 N per hand, then sphere-grid pads |
| waist and pelvis yaw flipped sign every step | Coriolis terms in the gravity offset | gravity-only compensation |
| assist torque flipped between +-100 N m | spring-damper on the light pelvis held for 20 ms | assist recomputed every 2 ms physics step |
| box slid 8 cm down the grip during the walk | wrists buzzing at the 50 Hz control rate (0.5-0.65 rad/s RMS) | targets ramped across substeps plus an arm filter (drift 78 to 4 degrees) |
| box landed 9-24 cm off target | slip inside the grip | the box's in-hand offset removed at placement |
| box hit a taller destination table | carry height from the source table only | carry above the taller table |
| pelvis touched the table on centre placements | same reach as the grasp | keep the pelvis 12 cm from the edge, reach further |
| held weight shift jolted the box | lateral shift held through each swing | shift set to 0 (it did not help balance either) |

Without help the scripted gait falls: the open-loop footstep plan has no feedback on the centre
of mass, and a capture-point ankle loop I tried on dev (both signs, four gains) did not keep it
up either. So the expert walks with a capped spring-damper wrench on the pelvis toward the
planned pose, and every episode logs how much it used. The written rule picked the evaluation
cap on dev: the smallest cap with at least 90% dev success, 0.25 of body weight.

### Success against outside help

![Assist sweep and failure mix](assets/mb7_assist.png)

Nominal scenarios (50 per cap, sensing noise on, tier S1):

| Assist cap (x body weight) | Success | 95% CI | How the failures end | Mean assist used | Median placement error |
|---|---|---|---|---|---|
| 1.0 | 37/50 | [60, 84] | prohibited contact 9, tilted 3, placement error 1 | 12% | 1.4 cm |
| 0.5 | 37/50 | [60, 84] | prohibited contact 9, tilted 3, placement error 1 | 12% | 1.4 cm |
| 0.25 | 41/50 | [69, 90] | prohibited contact 7, tilted 2 | 12% | 1.4 cm |
| 0.15 | 0/50 | [0, 7] | drop 41, fall 5, not placed 4 | 13% |  |
| 0.1 | 0/50 | [0, 7] | fall 32, drop 18 | 10% |  |
| 0.0 | 0/50 | [0, 7] | fall 50 | 0% |  |

Held-out band (50 per cap, tier S2):

| Assist cap | Success | 95% CI | How the failures end |
|---|---|---|---|
| 1.0 | 7/50 | [7, 26] | drop 25, tilted 9, placement error 8, prohibited contact 1 |
| 0.25 | 11/50 | [13, 35] | drop 30, tilted 4, placement error 3, prohibited contact 2 |

The expert completes 41 of 50 nominal scenarios at the 0.25 cap, places the box 1.4 cm from the target point (median; p95 3.1 cm) and finishes in 35.7 s. The interesting line is the cliff: at 0.15 of body weight nothing succeeds, and 41 of those 50 episodes end with the box on the floor, because the stepping jolts that the assist used to soak up now reach the grip. Unassisted, the robot falls in all 50 during the approach. Caps of 1.0 and 0.5 give exactly the same 37 of 50, because the assist never asked for more than 0.49 of body weight. They do slightly worse than 0.25, mostly through 9 prohibited contacts against 7; I would not read much into that gap (the intervals overlap almost completely). Seven of the nine failures at 0.25 are a lower palm-pad sphere brushing the destination tabletop as the hands withdraw (one during release, six early in the retreat; I reran all seven to check), five of them on centre placements. The retreat sends the palms to a ready pose only about 6 cm above the tabletop, and the level-hold rotation is dropped at the same moment. Lifting the hands before they withdraw is the first fix for step eight. Two more numbers I am not hiding: the IK residual is over tolerance on 19% of control steps, and stance feet slide 0.30 m in total over an episode.

The held-out band is where the expert breaks: 11 of 50 at the 0.25 cap and 7 of 50 at 1.0, with drops as the main failure (30 and 25). The fixed 35 N grip does not scale with a box up to 2.5 kg on slippery tables. One caveat on what the band varies: MuJoCo combines a contact pair's friction by taking the larger coefficient, and the palm pads are at 1.0, so the box-friction range only changes how the box slides on the tables, not how it slides in the hands. The drops come from the heavier box, not from a more slippery one. This is the same trap step three fell into with floor friction, and step eight fixes it with contact priorities so the box's own friction governs the grip.

### Ablations of the dev fixes

| Variant | Success (first 30 nominal) | Paired difference vs expert | Main failure |
|---|---|---|---|
| fixed squeeze | 26/30 | +7 pts [-7, +23] | prohibited contact |
| no level hold | 22/30 | -7 pts [-23, +10] | tilted |
| no place correction | 20/30 | -13 pts [-30, +3] | prohibited contact |
| no target ramp | 13/30 | -37 pts [-57, -17] | tilted |
| sensing off | 29/30 | +17 pts [+0, +33] | prohibited contact |
| weld debug | 27/30 | +10 pts [-3, +23] | placement error |

Each variant runs on the same first 30 nominal scenarios as the expert (24 of 30 there), so the differences are paired. Only one dev fix clearly earns its place: without the target ramp the box tilts out of the grip in 13 of 30 episodes, 37 points down [-57, -17]. The level hold and the placement correction point the right way (-7 and -13 points) but their intervals include zero at this sample size. The grip-force loop does not help at all: the original fixed 12 mm squeeze scores 26 of 30. I added the loop before I found the 50 Hz wrist buzz, and once the ramp removed the buzz the loop had nothing left to fix. I am keeping it because it is what bounds the wrist-yaw torque, but the data does not ask for it. Sensing noise costs 17 points [0, +33] against exact state, which is the part a learned student will have to live with. The welded grasp (debugging baseline, no contact physics in the grip) scores 27 of 30, so contact grasping costs about 3 episodes in 30 here.

![Ablations](assets/mb7_ablations.png)

### G1 stand and walk readings (carried from HomeStride)

| Reading | Episodes | Passed | Groups passing (of 5) | Mean upright time | Assist |
|---|---|---|---|---|---|
| stand 10 s, unassisted | 150 | 150 (100%) | 5 | 10.0 s | 0% |
| walk 0.2 m/s for 10 s, unassisted | 150 | 0 (0%) | 0 | 1.7 s | 0% |
| walk 0.2 m/s for 10 s, cap 0.25 (reference) | 150 | 150 (100%) | 5 | 10.0 s | 21% |

These carry the HomeStride gates over to the G1 with sensing noise on from the start, as planned, and report how many of five sensing-seed groups (30 episodes each) pass. Standing is met: the clamped keyframe with gravity-compensated targets and ankle tilt feedback holds 10 s in every episode, unassisted. Walking is missed by a wide margin: unassisted, the scripted gait falls after 1.7 s on average in all 150 episodes (its RMS speed error is only computed over the windows before the fall, so it means little). With the 0.25 cap the same gait walks every episode at 0.17 m/s median RMS error against a 0.2 m/s command, using 21% of body weight in assist; that row is a reference, not a gate reading. Running is not attempted by a scripted controller and stays missed. Unassisted walking with a box is the learning target for step eight.

### Demonstrations for step eight

The expert recorded 60 episodes on train scenarios (seeds 7,300,000 and up, never used for evaluation) at the chosen cap. 42 succeeded, giving 75,792 labelled control steps; the other 18 (16 prohibited contacts, 2 tilted boxes) are kept and marked, so a learner can skip them knowingly. Each file is HDF5 with commanded targets as the action labels, the privileged state, sensed hand forces and the assist wrench, plus metadata checked against a JSON Schema and a SHA-256 over content; `reports/step7/demo_manifest.json` lists every file's hash and outcome. The files themselves (62 MB) stay out of git. One thing step eight has to respect: the expert's success came with a pelvis assist that a real robot would not have, so behaviour cloning copies the arms and the gait timing, not the balance.

### Requests in plain language (language-model track)

A request is turned into a `TaskSpec` (destination table, placement front or centre, speed
normal or slow, finish by staying or coming back) or into "clarify" or "refuse". Nothing
reaches the robot until a validator checks it against the scene and the expert's envelope
(payload at most 3.0 kg, table height, target region, plan length) and compiles a timed phase
plan; a spec that fails validation becomes a refusal, never a silent fix. I wrote 120 requests
by hand with labels: 40 dev requests on layouts A and B, 80 test requests on layouts C and D, so
no table name used while writing rules or prompts appears in test. About a third should be
refused or clarified (missing objects, unknown places, other actions, running, out of reach,
already there, or an ambiguous table).

Five parsers sit behind the same interface: hand-written rules whose vocabulary came from the
dev requests only; SmolLM2-135M-Instruct (Q8_0, run on the CPU through transformers) writing
JSON from seven few-shot examples; the same model scoring closed answers per question, raw and
with contextual calibration; and a hybrid that asks the model only when the rules recognise no
table. A stub backend stands in for the model in tests and CI. Each test request ran once, with
everything frozen.

![Parsers on the test set](assets/mb7_planner.png)

| Parser | Exact match (80) | 95% CI | Unsafe executions (of 36) | Missed executions (of 44) | Completed in simulation (of 44) | Latency p50 |
|---|---|---|---|---|---|---|
| rules | 59 | [64, 82] | 9 | 1 | 36 | 0 ms |
| model, JSON | 26 | [22, 42] | 0 | 43 | 0 | 4280 ms |
| model, choices (raw) | 0 | [0, 0] | 36 | 0 | 0 | 2828 ms |
| model, choices (calibrated) | 24 | [20, 40] | 12 | 11 | 1 | 2278 ms |
| rules + model for tables | 58 | [62, 81] | 17 | 1 | 36 | 0 ms |
| gold labels (upper bound) | 80 | | 0 | 0 | 39 | |

The hand-written rules win, and the simplest model loses badly. Rules get 59 of 80 exactly right; every slot they fill on an execute request is right except two speeds and one finish. But they fail open: 9 of the 36 requests that should have been refused or clarified were executed, all of them verbs or phrases the dev set never contained (toss, sprint, fling, kick, unwrap, empty, as fast as possible, the back of the desk). In simulation those 9 became ordinary carries that the user never asked for. The 135M model is not a usable parser here. Writing JSON, it produced 51 unreadable outputs out of 80; strict parsing turns those into refusals, which is why it has zero unsafe executions and 43 missed ones. Scoring closed answers without calibration, it says carry the box to every request (36 unsafe executions); contextual calibration helps (24 of 80) but it still executes 12 requests it should not. The hybrid makes things worse, not better: on test, most of the requests the rules could not ground were ones that should have been refused (front door, garage, car, kitchen, give it to Sam), and the model happily picked a table for them, taking unsafe executions from 9 to 17. McNemar against the rules: JSON -41 points [-58, -25], calibrated choices -44 [-60, -26], hybrid -1 [-4, 0] in exact match.

End to end, with every validated plan run through the expert at the 0.25 cap, the rules and the hybrid complete 36 of the 44 requests that should run (the gold labels themselves complete 39, the expert's own ceiling), the calibrated model 1 and the JSON model 0. On cost: rules and the validator take well under a millisecond; the model takes 2.3 to 4.3 s per request on one CPU core and nothing in money. What I take from this: at this size, structure beats the model, and the rules' real weakness is that they fail open. Step eight makes them fail closed (an allow-list of carry verbs, everything else asks), and because I have now read the test failures, that change gets fresh test layouts.

### Gates and carried items

| Gate | Target | Measured | Status |
|---|---|---|---|
| full task nominal unassisted | 70% | 0% | missed |
| full task nominal assisted | 70% | 82% | reference only (assisted) |
| unseen dynamics assisted | 50% | 22% | reference only (assisted) |
| homestride stand cap0.0 | 90% | 100% | met |
| homestride walk cap0.0 | 80% | 0% | missed |
| homestride walk cap0.25 | 80% | 100% | reference only (assisted) |

The full-task gate belongs to the learned policy (steps eight and nine); the scripted expert's 0% without assist is its baseline, and the assisted numbers are references only. Carried into step eight: (1) the palm pads brushing the destination table as the hands withdraw (7 of 9 nominal failures at the chosen cap); (2) contact priorities so the box's friction governs the grip, then rerun the held-out band; (3) the IK residual on 19% of control steps, profiled by phase; (4) a fail-closed rule parser tested on new layouts; (5) from step six, the two hand-thigh rejections and the retargeted train and dev clips, which the reference-motion reward needs; (6) unassisted walking, now with a box.

## Step six results: motion data, cleaning agents and retargeting onto the G1

Step six turns recorded human motion into G1 joint trajectories, and makes the data path
trustworthy enough that later steps can learn from it. The source is 41 clips from 9 performers
of the CMU Graphics Lab Motion Capture Database (walking, carrying a suitcase, bending to lift,
picking up a ball, walk-pick-carry-place), split by performer before anything else touches
them. The concept track is AI agents: a team of agents that cleans motion data through an MCP
workbench, against two scripted pipelines. All numbers come from `reports/step6/summary.json`
(the `motionbridge_step6` block of `metrics.json`). Tiers: the scripted clips and planted
corruptions are S0; retargeting recorded motion and checking it with inverse dynamics in MuJoCo
is S1. Nothing here touches a policy yet.

### The episode schema

Every clip is an HDF5 file with a versioned schema (`motion/schema.py`, version 1.0.0): episode
id, source, licence, consent, performer and session, split, timestamps, declared frame rate,
coordinate system (up and forward axes, handedness, length unit), joint names and parents, rest
offsets, root position and quaternion, local joint quaternions, a validity mask, and optional
camera frames, object pose, contacts and actions. A JSON Schema checks the metadata on every
write and read, array shapes are checked against each other, each file carries a content hash
(a test edits one byte and the load fails), and a migration reads the 0.9 layout. The cleaning
log travels with the clip, so every accepted episode lists what was done to it.

| Split | Performers | Clips | Seconds at 30 Hz |
|---|---|---|---|
| train | 02, 07, 16, 70 | 17 | 100.5 |
| dev | 15, 64 | 8 | 83.4 |
| test | 08, 26, 69 | 16 | 99.5 |

Augmentation (mirroring and 0.85x / 1.15x re-timing) runs only after the split, and every copy
inherits its parent's performer and split: 41 clips became 41 + 123, and the leakage check
caught a planted copy moved into another split. AMASS is not used. Its licence needs an
individual sign-up and forbids redistribution, so the AMASS reader is written and tested on a
synthetic file but refuses to run unless a licence holder sets an environment variable and
writes its output under `runs/`.

### Validation and resampling

The validator reports, frame by frame and without changing anything: non-finite, backwards,
duplicated or gapped timestamps and a declared rate that disagrees with them; missing values;
quaternions off unit norm (sign flips are reported as information, since q and -q are the same
rotation); a length unit that gives an implausible body height; canonical keypoints missing or
left/right labels on the wrong side of the body; isolated spikes; and root jumps faster than
8 m/s that do not come back. Rejected frames and clips go to CSV and JSON reports. All 41 raw
CMU clips pass; 6 of them contain quaternion sign flips, which is exactly the case that breaks
naive interpolation.

Resampling treats translation and rotation separately. On scripted clips with a closed-form
answer (24 clips, 120 Hz to 50 Hz, sign flips planted in 10% of frames):

| Method | Worst joint rotation error | Worst keypoint error |
|---|---|---|
| slerp | 0.43 deg | 3.9 mm |
| component lerp, no sign fix | 4.02 deg | 53.2 mm |
| Euler-angle lerp | 144.0 deg | 245.3 mm |

On real data I kept one CMU frame in four (30 Hz), rebuilt 120 Hz and scored the dropped frames
(25 train and dev clips, 16,590 frames): slerp averages 0.90 mm of keypoint error with a 99th
percentile of 5.3 mm, Euler lerp 1.45 mm. Means hide the problem; the worst frame is 0.93 m for
component lerp and 1.06 m for Euler lerp. The worst slerp frame (0.38 m) comes from the first
few frames of one clip (16_15), where the source arm swings faster than 30 Hz can describe; 20
of 331,800 keypoint samples are off by more than 5 cm. A 12 Hz low-pass before decimating to
30 Hz changes positions by 0.62 mm on average, so this capture has little content above that.

![Resampling](assets/mb6_resample.png)

### Cleaning: an agent team against scripted pipelines (AI agents track)

The cleaning operations (sort and de-duplicate timestamps, take the rate from them, normalise
quaternions, relabel the unit and convert to metres with Z up, fuzzy joint renames, left/right
label swaps by limb, fill gaps up to 0.2 s with slerp, remove spikes, cut at long gaps and
jumps) live behind an MCP server (`agents/motion_server.py`, FastMCP) with an undo stack, a
closed list of operations and guardrails. Four arms clean the same corrupted clips:

- scripted: fixed order and thresholds, trusts the declared metadata, rejects what its fixed
  repairs do not cover.
- scripted, same repairs: every repair the team can make, in a fixed order with fixed choices,
  no checking of its own work and no memory.
- agent team, no memory: a profiler, a planner that re-plans after every action, one specialist
  per issue proposing candidate repairs, a verifier that keeps a repair only if the targeted
  check improved without breaking another (otherwise undo and try the next), and a reviewer.
- agent team: the same, plus long-term performer memory (bone lengths per remembered body) and
  an auditor that, after the batch, retracts accepted clips whose body sits in a minority
  cluster for their performer.

No language model is involved; the agents are deterministic programs that act only through the
tools, which keeps them testable offline.

The benchmark plants 15 kinds of damage with known answers into copies of clean clips (one to
three per variant, plus 20% clean controls): short gaps, spikes, scaled quaternions, sign flips
(not an error), a wrong or missing unit, shuffled and duplicated frames, a wrong declared rate,
swapped left/right labels, a misspelt joint, a long gap or a splice (cut and keep the longest
part, or reject if under 2 s survives), marker loss over most of the take (reject), and a clip
labelled with the wrong performer (reject: it would leak a body across splits). An accepted clip
counts as good only if every kept frame is within 2 cm of the clean clip. The arms were built on
120 dev variants (dev performers) and then run once, frozen, on 240 test variants (test
performers).

| Arm (240 test variants) | Correct | Good accepts | Bad accepts | Wrong rejects | Tool calls per clip |
|---|---|---|---|---|---|
| scripted | 159 (66.2%) | 112 | 19 | 62 | 11.1 |
| scripted, same repairs | 208 (86.7%) | 174 | 32 | 0 | 14.4 |
| agent team, no memory | 208 (86.7%) | 174 | 32 | 0 | 17.8 |
| agent team | 240 (100%) | 174 | 0 | 0 | 19.6 |

Paired over the same variants, the team is ahead of the scripted pipeline by 33.8 points
[27.9, 39.6] and ahead of both the same-repair pipeline and its own no-memory version by 13.3
points [9.2, 17.9]. The honest reading is narrower than the headline. Most of the gap to the
plain scripted pipeline is repertoire: it trusts unit labels and gives up on swapped or misspelt
joints, and simply knowing the same repairs closes that. Verification and re-planning cost about
a quarter more tool calls and, on this benchmark, change no outcome: the no-memory team and the
same-repair pipeline end with identical counts. Every remaining point comes from memory. All 32
bad accepts of the other two arms are clips carrying another performer's name, which no single
clip check can see. On the dev set the first version of memory failed in a way worth recording:
when the first clip seen under a name was the mislabelled one, the team remembered the wrong
body and then rejected that performer's genuine clips. The fix was to keep one cluster per
distinct body, trust a body only once two clips agree, and audit after the batch. All 41 clean
controls were accepted untouched by every arm.

![Cleaning benchmark](assets/mb6_cleaning.png)

### Retargeting: naive joint mapping against constrained IK

Across the 41 clips the G1's legs are a median 74% and its arms only 60% (56 to 62%) as long as
the performer's, so targets are scaled
per chain (legs and root path by leg length, trunk by pelvis-to-shoulder, arms by
shoulder-to-wrist) and shifted so the planted ankle lands at the G1's standing ankle height.
Both methods are scored against these targets.

Naive joint mapping copies orientations: each robot link is turned to match the matching human
segment (bone directions aligned once at rest), joint angles come from a small Gauss-Newton
solve per joint group and are clipped to the limits, and the root follows the scaled pelvis.
Constrained IK solves every frame, warm-started from the last, as one weighted damped
least-squares problem over the floating base and all 29 joints: root position and orientation,
wrists, head, feet with a flat sole along the human foot's heading, weak elbow and knee guides,
a pull towards the previous frame, self-collision rows for 30 capsule pairs whenever two
capsules come within 1 cm, joint limits, and a stance lock: while the human foot is planted
(low and slower than 0.3 m/s for at least four frames) the robot foot's target is frozen where
the stance began.

This sits next to recent retargeting work for humanoid motion tracking, which argues that
retargeting quality (foot skate, penetration, scale) limits the policies trained on it:
"Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking"
(arXiv 2510.02252) and "OmniRetarget: Interaction-Preserving Data Generation for
Humanoid Whole-Body Loco-Manipulation and Scene Interaction" (arXiv 2509.26633). Mine is the
plain per-frame version of that idea with every term switchable, so the ablations below say what
each one buys.

Two settings were chosen on the dev performers by a rule written before the runs (most
retargetable clips, then fewest rejected frames, then least foot drift, then most feasible
frames) over collision weights 5, 20 and 50 with and without a 6 Hz smoothing pass. The pass
lost: it undid the stance lock (median drift 0.06 cm to 1.2 cm). Heavier collision weights also
lost; they produced more penetrating frames (65 against 34 on dev), because the soft rows switch
on and off between iterations. The shipped setting is weight 5 without smoothing. The first test
run used the smoothed version; it is kept in `reports/step6/retarget_test_first_run.json` and
the ledger (13 of 16 clips retargetable there, against 14 now).

Held-out test performers (16 clips, 3,000 frames at 30 Hz, 132 stance phases):

| Method | Retargetable clips | Wrist error median / p95 | Foot drift median / p95 | Penetrating frames | Dynamically feasible frames |
|---|---|---|---|---|---|
| naive joint mapping | 1 / 16 | 6.88 / 9.13 cm | 3.47 / 15.6 cm | 1,509 | 51.3% |
| constrained IK | 14 / 16 | 0.09 / 0.44 cm | 0.07 / 5.07 cm | 26 | 73.5% |
| IK + 6 Hz smoothing | 13 / 16 | 0.12 / 0.46 cm | 1.31 / 5.91 cm | 40 | 75.7% |
| IK, no stance lock | 14 / 16 | 0.09 / 0.45 cm | 3.21 / 8.78 cm | 38 | 64.8% |
| IK, no self-collision | 11 / 16 | 0.09 / 0.43 cm | 0.05 / 5.07 cm | 161 | 73.2% |

Joint limits were never violated by any method. Without the stance lock the IK drifts 3.21 cm,
almost exactly the 3.21 cm that the scaled human feet themselves slide during stance in this
data, so the lock is what removes foot skate, not the solver. Per clip, IK drifts less than the
naive mapping in 12 of 16 clips; the mean difference is -4.6 cm [-7.4, -2.0] (clip bootstrap).
The two clips that IK rejects are walks from performer 08, where the swinging hand target
passes through the thigh capsule on just over 10% of frames (7 of 69 and 9 of 88); the solver keeps the wrist on target
instead of moving the hand around the leg, and the 1 cm collision margin cannot win that
trade at weight 5. On train and dev performers IK retargets all 25 clips with medians of 0.18
and 0.12 cm.

Dynamic feasibility is measured separately with inverse dynamics on the retargeted trajectory:
joint torques against each actuator's limit, and the ground reaction the motion needs (vertical
force pushing, zero-moment point inside the soles of the feet that are down). Torques are almost
never the problem (98.1% of IK frames within limits); support is. 26.5% of IK frames fail the support check: 3.5% have no foot within 2 cm of the
floor and the rest ask for a zero-moment point outside the soles of the feet that are down. The
G1's feet are smaller than a person's, and the human weight shifts do not scale with them. Geometric success and feasibility are
different questions, and that gap is what the tracking policy in steps seven and eight has to
close.

![Retargeting results](assets/mb6_retarget.png)

The overlay replay (`prepare overlay`) draws the scaled human, the naive mapping and the IK
result side by side for any clip, with stance feet marked and wrist errors drawn as lines:

![Overlay, clip 69_70](assets/mb6_overlay.png)

![Overlay replay](assets/mb6_overlay.gif)

### Gates and carried items

| Gate | Measured | Status |
|---|---|---|
| median wrist error <= 5 cm on retargetable held-out clips | 0.09 cm, p95 0.44 cm, 14 of 16 clips retargetable (12.5% rejected; 0.9% of frames) | met |
| less planted-foot drift than naive mapping | median 0.07 cm against 3.47 cm; paired clip mean -4.6 cm [-7.4, -2.0] | met |

The wrist gate is easy to meet once targets are scaled to the robot, so read it together with
the rejection rate and the feasibility numbers; the naive mapping misses it at 6.88 cm. The
other MotionBridge gates (full-task success, imitation saving RL steps, robustness to mass and
friction, runtime latency) belong to steps seven to ten. Carried into step seven: retargeted CMU
pick-and-place clips become the demonstration source for the household task; the two hand-thigh
rejections are a candidate for hand-orientation freedom in the IK; and the 26.5% of frames that fail
the support check are exactly what a tracking controller has to absorb.

## Step five results: the G1 model, kinematics and a retrieval assistant

MotionBridge starts here. Step five brings in the humanoid that the rest of the project will
carry boxes with, the Unitree G1 description from MuJoCo Menagerie, and builds the kinematics
everything after it depends on: forward kinematics I can trust, inverse kinematics that says
honestly when it fails, and Jacobians checked three ways. The concept track for this step is
retrieval: a small assistant that answers questions about the robot's frames, limits and units
from the asset, the MuJoCo documentation and this project's own notes, with citations, scored
against keyword search. All numbers come from `reports/step5/summary.json` (the
`motionbridge_step5` block of `metrics.json`). Everything in this step is tier S0: kinematics
and text, no dynamics, no contact, no policy.

### The asset, pinned and inspected

| Item | Value |
|---|---|
| Source | MuJoCo Menagerie `unitree_g1/`, commit `79a68d43`, BSD-3-Clause, SHA-256 of every file read checked on load |
| Variants | `g1` (29 actuated hinges) and `g1_with_hands` (adds two 7-joint three-finger hands, 43 actuators) |
| Size | nq 36, nv 35, nu 29; 33.34 kg (34.39 kg with hands) |
| Timing | 0.002 s physics step, implicitfast integrator |
| Actuators | position servos, kp 500, damping ratio 1, control is a target angle clamped to the joint range, torque clipped at 5 to 139 Nm depending on the joint |
| Hands | usable: every finger joint is position-actuated and the fingers and palm carry collision meshes, so no simplified gripper is needed for the carry task |

The full asset is 38 MB of meshes, so it is fetched at the pinned commit into `third_party/` and
never committed. What is committed are two mesh-free kinematic variants built from it with
MuJoCo's model editing API: every body, joint, inertial, actuator, sensor and keyframe is kept,
mesh geoms are dropped and five task sites are added (both hands, both feet, head). Total mass
and every body mass match the full model exactly, and a test checks that FK matches the full
model to 1e-12 m whenever the asset is present. That is what lets tests and CI run with no
network.

`python -m robot_learning.motion.asset sheet` writes the model sheet
([G1_MODEL.md](projects/02_motionbridge/G1_MODEL.md),
[G1_HANDS_MODEL.md](projects/02_motionbridge/G1_HANDS_MODEL.md)) straight from the compiled
model: units (metre, radian, kilogram, newton-metre, second), the world frame, the (w, x, y, z)
quaternion order, the free-joint layout (world-frame linear velocity, pelvis-frame angular
velocity), joint order, qpos and dof indices, limits, axes, armature, friction loss, actuator
gains and torque limits, sensors and sites. Writing it found one real problem in the asset: the
stand keyframe of the model with hands puts both `thumb_1` joints at 1.05 rad, 0.0028 rad past
their 1.0472 rad limit. MuJoCo does not clamp keyframes, so anything that uses that pose as an
IK seed or a position target has to clamp it first. It is in the sheet and covered by a test.

![G1 skeleton](assets/mb5_skeleton.png)

### Forward kinematics and Jacobians, checked three ways

I wrote a forward kinematics pass in NumPy that walks the tree from the compiled model's raw
arrays (body offsets, joint anchors and axes, the free joint), and compared it with MuJoCo's own
`mj_kinematics` and with Pinocchio's MJCF parser on 500 random in-limit poses per variant, random
base pose included.

| Check (500 poses, every body) | g1 | g1 with hands |
|---|---|---|
| NumPy vs MuJoCo, worst position difference | 8.9e-16 m | 1.1e-15 m |
| Pinocchio vs MuJoCo, worst position difference | 8.9e-16 m | 1.3e-15 m |
| NumPy vs MuJoCo, worst rotation-matrix entry | 1.6e-15 | 1.8e-15 |
| Time per FK call, NumPy / MuJoCo | 0.88 ms / 0.012 ms | 1.31 ms / 0.014 ms |

Pinocchio only agrees after one fix: its free flyer stores the quaternion as (x, y, z, w), MuJoCo
as (w, x, y, z). A test feeds the unconverted vector on purpose and checks that the pose comes out
wrong, so the conversion cannot quietly disappear.

Site Jacobians (both hands, both feet, head; 40 poses per variant) agree between my NumPy
version and `mj_jacSite` to 2.2e-15, with Pinocchio to 1.9e-15 once its base-frame linear
velocity columns are rotated into the world frame, and with central finite differences taken
through `mj_integratePos` (so the free-joint quaternion is handled properly) to 5.2e-10 for both
the translational and the rotational rows. The NumPy version is 70 times slower than MuJoCo's, so
it stays a reference and the IK solver uses MuJoCo's calls.

### Inverse kinematics

The solver is damped least squares over any set of position and orientation targets at named
sites: `dq = J^T (J J^T + lambda^2 I)^-1 e`, with a singularity-robust damping that rises as the
smallest singular value drops below 0.06 and is capped by the current error, so reachable targets
next to a singular posture still converge. Joints are clipped to their range, and a joint that
sits on a limit and would be pushed further into it is dropped from that iteration and the step
re-solved. Any spare freedom goes to an exact null-space pull towards a rest posture. The solver
returns `converged` only when every target is within 1e-4 m and 1e-3 rad, `unreachable` when the
error stops improving above tolerance, and `max_iters` otherwise. On a miss it can restart: it
keeps the best pose so far and resamples only the joints on the chains of the targets that
still miss.

Round trips: sample a random in-limit pose, take the site poses as targets, solve from the stand
keyframe. This is a hard test on purpose, because uniform poses over the G1's wide joint ranges
are far from the start and often sit in a different IK branch.

| Suite (targets) | Cases | One start | 20 chain-local restarts | Median / p95 time with restarts |
|---|---|---|---|---|
| Left arm, hand 6D (7 joints) | 200 | 80.5% [74.5, 85.4] | 100% [98.1, 100] | 3 ms / 42 ms |
| Left leg, foot 6D (6 joints) | 200 | 46.0% [39.2, 52.9] | 100% [98.1, 100] | 10 ms / 42 ms |
| Whole body, fixed pelvis (hands and feet 6D, head 3D) | 100 | 5% [2.2, 11.2] | 80% [71.1, 86.7] | 170 ms / 727 ms |
| Whole body, floating base | 100 | 20% [13.3, 28.9] | 95% [88.8, 97.9] | 104 ms / 580 ms |
| Arm on the model with hands | 200 | | 100% [98.1, 100] | 4 ms / 48 ms |

Every converged case is inside tolerance (p95 position error under 1e-4 m), and no solve moved a
joint past its limit. On the single-start arm suite the damping rule matters less than I
expected: plain pseudo-inverse 73.0%, fixed damping 79.0%, adaptive 80.5%. Restarts are what fix
cold starts, not damping.

Retargeting does not solve cold starts, though. It solves one frame after another, each starting
from the last. Ten smooth 2 s whole-body motions at 30 frames per second (600 frames each way),
starting from the stand pose rather than the true first frame:

| Tracking | Frames converged | Median iterations | Median time per frame |
|---|---|---|---|
| Fixed pelvis, warm start only | 46.2% [42.2, 50.2] | 17 | 9.0 ms |
| Fixed pelvis, 4 restarts on a miss | 97.0% [95.3, 98.1] | 4 | 2.0 ms |
| Floating base, warm start only | 84.8% [81.7, 87.5] | 4 | 2.4 ms |
| Floating base, 4 restarts on a miss | 98.5% [97.2, 99.2] | 4 | 2.5 ms |

Warm start alone falls apart when the first frame is solved into the wrong branch, because every
later frame inherits it. Restarting on a miss recovers almost all of it; the remaining misses
are the cases step six's retargeting has to handle with filtering and rejected-frame reports.

![IK round trips and tracking](assets/mb5_ik_round_trips.png)

### Singular and unreachable targets

Two real singularities show up on the G1 arm. The elbow is straight at 1.463 rad (not 0: at
zero the forearm is bent about 84 degrees), where the smallest singular value of the 3 x 7 hand
position Jacobian falls to 0.008. The three wrist joints lose a rotation at 90 degrees of wrist
pitch, where roll and yaw line up and the smallest singular value of their rotation Jacobian is
4e-17.

Starting closer and closer to the wrist singularity and asking for a 0.05 rad turn along the lost
direction:

| Start distance from singular | Pseudo-inverse: largest requested step | Fixed damping | Adaptive damping |
|---|---|---|---|
| 0.1 rad | 0.71 rad | 0.47 rad | 0.71 rad |
| 0.01 rad | 7.1 rad | 0.25 rad | 0.46 rad |
| 0.001 rad | 70.7 rad | 0.25 rad | 0.47 rad |
| 0.0001 rad | 707 rad | 0.25 rad | 0.47 rad |

The pseudo-inverse asks for a step that grows as one over the distance; it still converges here
only because the solver caps any applied step at 0.2 rad per joint, which is a safety net, not a
method. Both damped rules keep the request under half a radian; fixed damping is smoother but
takes 31 iterations at 1e-4 rad against 24 for the adaptive rule, and the adaptive rule converges
faster away from singularities.

Targets along the straight arm, at fractions of its 0.480 m length from the shoulder: up to
1.0 every rule converges; from 1.02 on every rule reports `unreachable` and stops where the error
is within 1.5 mm of the distance past the straight-arm length (11.1, 48.7 and 144.5 mm at 1.02,
1.1 and 1.3 for the adaptive rule), closer than the best of 20,000 random arm poses in every case.
The pseudo-inverse asks for up to 8.7 rad steps on the way there.

The last check is about honesty: 150 targets that are reachable by construction (hand positions
of random arm poses) and 150 placed 3 to 20 cm outside the farthest of 30,000 sampled hand
positions. The solver converged on 150 of 150 reachable ones and said `unreachable` on 150 of 150
of the others. It never reported success on a target it could not reach.

![Singular and unreachable targets](assets/mb5_singular.png)

### Ask the robot: retrieval over the asset, MuJoCo docs and the project notes (RAG track)

When I start writing the retargeter I will need to look up things like which way the left elbow
axis points, which qpos index the waist yaw lives at, what `inheritrange` does or what dampratio
means, over and over. The assistant answers those from three sources, split into 2,393 chunks
that each carry a citation anchor:

| Source | Chunks |
|---|---|
| G1 model sheets (one chunk per joint card, plus units, timing, actuators, sensors, sites) | 97 |
| Menagerie README and changelog for the G1 | 15 |
| MuJoCo docs at tag 3.17.0 (XML reference, modeling, overview, computation, simulation, API functions), split at their `.. _label:` anchors with docutils | 2,135 |
| Project notes (README, PROGRESS, hardware testing guide, HomeStride notes, research note, incident report) | 146 |

The MuJoCo docs are fetched at the tag and never committed; `reports/step5/corpus_manifest.json`
lists the chunk counts per source and a hash of every chunk. The notes in the corpus are the
ones from before this write-up (corpus sha256 `330bdeec`, in the summary), because this section
quotes many of the answers and a corpus rebuilt from it would grade the assistant on its own
homework. CI rebuilds the corpus from the current tree, so its numbers will drift from these as
the notes grow.

Six retrievers run over the same chunks: a grep-style word count, BM25 over plain lower-cased
words (the keyword baseline), BM25 over identifier-aware tokens (`left_knee_joint` also yields
left, knee and joint; `mj_jacSite` yields jac and site; Porter stems), dense retrieval with the
potion-base-8M static embedding table in a FAISS index, a reciprocal-rank fusion of those two,
and the assistant: that fusion on a query rewritten with a small robot lexicon (everyday part
and motion words to joint names, "how far can it bend" to range, "how strong" to torque limit),
an exact-entity boost when a joint, function or attribute anchor is fully named, and a small
source hint. Answers are extractive: the best sentences from the top three chunks, each cited as
`source#anchor`, and "could not find" when nothing overlaps. A structured lookup over the model
sheet JSON is the other baseline, the honest ceiling for "what is the limit of joint X" questions.

I wrote 102 questions with gold anchors and required answer strings (42 about the asset, 41 about
MuJoCo, 19 about the notes; 64 name the identifier, 38 paraphrase it in everyday words), split every
third one into a dev set of 34, and froze the 68 test questions (file hash in the report) before
writing the lexicon, which was tuned on dev only. Test split:

| Retriever | Hit@1 | Hit@5 | MRR@10 | Answer correct | Citation correct | p50 latency |
|---|---|---|---|---|---|---|
| grep word count | 0.279 | 0.588 | 0.424 | 0.485 | 0.265 | 3.6 ms |
| BM25, plain words (keyword baseline) | 0.397 | 0.618 | 0.497 | 0.485 | 0.309 | 1.8 ms |
| BM25, identifier tokens | 0.515 | 0.750 | 0.620 | 0.544 | 0.456 | 1.7 ms |
| potion dense | 0.441 | 0.691 | 0.528 | 0.471 | 0.412 | 0.7 ms |
| hybrid (RRF) | 0.544 | 0.735 | 0.638 | 0.574 | 0.515 | 2.6 ms |
| assistant (hybrid + lexicon) | 0.603 | 0.809 | 0.684 | 0.647 | 0.574 | 3.3 ms |
| structured lookup (no retrieval) | | | | 0.103 | | |

Against BM25 on the same 68 questions (paired bootstrap, 95%): the assistant's MRR is +0.186
[+0.083, +0.295], hit@5 +0.191 [+0.088, +0.309] and answer accuracy +0.162 [+0.044, +0.279].
Most of that comes from two cheap things, not from the embeddings: identifier-aware tokens alone
give +0.122 MRR [+0.032, +0.217], and dense retrieval on its own is not distinguishable from BM25
(+0.031 [-0.079, +0.144]). Split by phrasing, plain BM25 holds up when the question names the
identifier (MRR 0.608 on literal questions) and collapses on paraphrases (0.213), which is the
failure the assistant was built for (0.712 on paraphrases). On MuJoCo documentation questions
BM25 is level with the assistant (0.668 against 0.685); the docs use the same words people
search with. The structured lookup answers literal asset questions it can parse and nothing
else (25% of asset questions on test).

Two caveats I want on the record. The question set is mine and small, so the intervals are
wide. And the answers are extractive: "answer correct" means the required number or phrase is
in the two returned sentences, which is a fair test for limits and indices and a generous one
for "what does X do" questions.

```bash
python -m robot_learning.assistant.evaluate ask "how far can the left knee bend?"
```

![Retrieval results](assets/mb5_retrieval.png)

### Gates and carried items

The MotionBridge gates (wrist error under 5 cm on retargeted clips, 70% full-task success,
imitation saving 20% of RL steps, 50% success under changed mass and friction, runtime p99 under
budget) are measured from step six on; step five has none of its own beyond the checks above,
which all pass. The HomeStride gates that are still missed (stand 75.3% against 90%, walk 60.0%
against 80%, running 0%) move to the G1 locomotion controller in steps seven and eight, trained
with sensing randomised from the start, with the fraction of seeds that pass reported next to
pooled rates and the 15 ms delay and push recovery kept on the regression list. The FK, Jacobian
and IK numbers above ran on the 2-core x86_64 machine. On the 4-core aarch64 VM the quick suite
gave the same converged counts and the same p95 errors in every round-trip suite, and the motion
and assistant tests pass there too (PROGRESS.md).

## Step four results: longer training, throughput, export and a sensor-delay incident

All step-four numbers come from `reports/step4/summary.json` and the `homestride_step4` block of
`metrics.json`. The final HomeStride policy is `hs_long_kl8`: the step-three KL-adaptive unified
policy with four times the steps (3,686,400 per seed) collected from eight environments stepped
inside the training process, five seeds. Every gate below is read on those five seeds, 30
held-out episodes per scenario per seed. Tiers: S1 for nominal evaluation, S2 off nominal, S3
for the software-in-the-loop runtime.

### The carried fix attempt: more samples

Step three's diagnosis was that the update size was not the problem and sample budget might be.
It was. At 921,600 steps every policy I trained, whatever the learning rate, the dynamics or the
number of environments, fell at 1.7 to 1.9 s and succeeded at nothing. Every seed of the long run
left that plateau somewhere between 1.22M and 1.86M steps and ended with training episodes near
13 s.

![Held-out success, final policies against the step-three ones](assets/hs4_final_gates.png)

| Scenario (150 episodes each) | Success | 95% interval | Falls | Per seed (s0..s4) |
|---|---|---|---|---|
| stand 10 s | 113 (75.3%) | 68.0 to 82.0 | 41 | 30, 27, 11, 15, 30 |
| walk 0.5 m/s | 120 (80.0%) | 73.3 to 86.0 | 0 | 30, 30, 30, 0, 30 |
| walk 1.0 m/s | 60 (40.0%) | 32.0 to 48.0 | 0 | 30, 0, 30, 0, 0 |
| run 1.5 m/s (gait criterion) | 0 | | 3 | 0 everywhere |
| transitions 0-0.5-1.0-0.5-0 | 47 (31.3%) | | 21 | 30, 0, 17, 0, 0 |
| stop from 1.0 m/s | 47 (31.3%) | | 7 | 18, 0, 29, 0, 0 |
| turn | 0 | | 0 | 0 everywhere |
| push while standing | 10 (6.7%) | | 140 | 6, 2, 1, 0, 1 |
| push while walking | 18 (12.0%) | | 132 | 7, 1, 5, 3, 2 |

Over 1,350 paired episodes the final policies stay up 6.6 s longer [6.45, 6.75] than the
921,600-step KL-adaptive policies of step three. Those are the first task successes in this
project, and they still miss the gates: stand reaches 75.3% against 90%, walking 60.0% against
80%, running 0%. The seeds disagree a lot. Two stand in every episode and two do not, and seed 3
learned to stand still when asked to walk; the reward-hacking check flags it (`ignores_command`,
0.49). Walking at 1.0 m/s undershoots (0.64 m/s on average). Running fails on speed rather than
gait: aerial phases come 3.7 times a second, but the robot only reaches 0.82 of the commanded
1.5 m/s. Transition quality is finally measurable, since 129 of 150 transition episodes survive
the full 15 s, but no episode settles all four speed changes to within 0.2 m/s. Pushes of 150 to
250 N still knock the robot over in 272 of 300 episodes.

### Throughput, and the profile that mattered more

On the 4-core aarch64 VM, with the curriculum pinned to its last (most expensive) stage,
rendering off, a warm-up that is not timed and five repeats per mode:

![Throughput by rollout mode](assets/hs4_throughput.png)

| Mode | Rollout only (steps/s) | Whole PPO iterations (steps/s) | Speedup (PPO) |
|---|---|---|---|
| sequential loop | 2,232 | 1,341 | 1.00x |
| 1 env, in-process | 2,155 | 1,338 | 1.00x |
| 4 envs, in-process | 3,329 | 2,078 | 1.55x |
| 8 envs, in-process | 3,647 | 2,273 | 1.69x |
| 4 envs, subprocess | 4,429 | 2,499 | 1.86x |
| 8 envs, subprocess | 5,931 | 3,078 | 2.29x |

Medians for the step-three configuration; the step-two configuration gives 1.72x and 2.29x
(`reports/step4/throughput.json` has quartiles, min, max and coefficient of variation for both).
The throughput gate (1.5x) is met by eight in-process environments, which is what the long runs
used on the 2-core machine where eight subprocesses would only fight over two cores.

Before any of that, profiling one training run found the real cost. The uneven-terrain height
field is regenerated at every reset of the last curriculum stage, and the pure-Python noise took
about 0.5 s per reset, longer than the short episodes it was generating ground for. The same
noise library has a JIT backend that produces identical values (maximum difference 0.0): 6.6x
faster rollout and 3.95x faster PPO iterations on the VM, and 122 to 707 steps per second for the
same configuration on the 2-core x86_64 machine that ran step three.

### Learning curves against steps and wall time

![Training episode length against samples and wall time](assets/hs4_learning_curves.png)

At the same 921,600 steps, eight environments finished 1.62x sooner than one (median 804 s
against 1,303 s, same machine, same load of two runs at a time) and learned about as much per
sample: final training episodes averaged 121 control steps against 117, and on the held-out
suite the eight-environment policies stayed up 0.06 s longer [0.02, 0.10] over 810 paired
episodes. At the moment the eight-environment runs finished, the single-environment ones had
covered only 570,368 steps.
Neither reached the 2.25 s threshold I set for samples-to-threshold and time-to-threshold, so
those two numbers exist only for the long runs: 1.22M to 1.86M samples, and 18 to 26 minutes of
wall time on the x86_64 machine (the two VM seeds are not compared on time).

### ONNX export and replay

`python -m robot_learning.export` writes the deterministic actor with the observation
normaliser and both clips inside the graph, so the exported file takes the raw 64-value
observation. Parity is checked on observations from closed-loop held-out episodes (up to 5,001
per seed): the worst maximum absolute action difference over the five final seeds is 1.19e-6
against the 1e-4 gate. Each export carries a bundle (layout, joint order, action scale, control
period, checksums of the model file and the normalisation statistics, versions, parity) and a
model card (`reports/step4/exports/`). The loader refuses a model file whose checksum does not
match its bundle. Single-observation inference is 0.010 ms at the median and 0.012 to 0.016 ms
at p99 in ONNX Runtime against 0.15 ms median in PyTorch, far inside the 15 ms control period.

`python -m robot_learning.replay` replays any held-out episode exactly (by scenario and index
into the evaluator's seed list) with either backend and can write a trace and a video in which
every frame is labelled as simulation:

| Stand | Walk 0.5 m/s | Transitions |
|---|---|---|
| ![stand](assets/hs4_stand.gif) | ![walk](assets/hs4_walk.gif) | ![transitions](assets/hs4_transitions.gif) |

| Failure: push while standing | Failure: 30 ms delay on every sensor |
|---|---|
| ![push](assets/hs4_push_fail.gif) | ![delay](assets/hs4_delay_fail.gif) |

### Incident: 15 ms of sensor delay

The full report is [reports/step4/INCIDENT_sensor_delay.md](reports/step4/INCIDENT_sensor_delay.md).
I ran the exported policies through a software-in-the-loop runtime that assembles the
observation from time-stamped sensor packets, then held packets back on purpose.

![Incident: reproduce, isolate, fix](assets/hs4_incident.png)

One control step of delay on every sensor cut success on stand plus walk_0.5 from 76.3% to
16.3% (300 episodes each); two steps cut it to zero. Delaying one sensor group at a time put the
blame on the joint encoders: alone they drop success to 31.7%, and with only them fresh the
policies keep 67.3%. Compensation (joint positions extrapolated with their velocity, gravity
rotated forward with the gyro) raised success at 15 ms to 28.7%, which passes the adoption rule
I wrote before running it (+10 points, no cost without delay), but per seed it helped two, did
nothing for two and hurt one. The freshness guard is the change I trust: with the maximum
observation age set to half a control step, all 300 delayed episodes end in a controlled stop
instead of 262 falls. A delay-randomised fine-tune of one seed did not help (50% with no delay,
1.7% at 15 ms) and was not adopted. Regression tests pin the pipeline, the compensation, the
guard and the delay-free runtime matching the evaluator step for step.

### Monitoring the exported policies (ML pipelines and monitoring track)

`python -m robot_learning.deploy.monitor` probes each exported policy (latency streamed into a
DDSketch, observation drift against the frozen normaliser under nominal and held-out dynamics),
gathers the throughput lines, the training speeds, the export bundles and every runtime episode
into `reports/step4/monitor.duckdb`, applies six health rules and writes a Prometheus text file
(`reports/step4/policy_metrics.prom`). `python -m robot_learning.deploy.dashboard` serves the
same tables with Panel; the snapshot below is drawn from the database.

![Exported-policy monitor](assets/hs4_monitor.png)

| Rule | Fires when | Reading |
|---|---|---|
| parity | ONNX vs PyTorch above 1e-4 | quiet (1.19e-6 worst) |
| latency | ONNX p99 above 7.5 ms (warning) or 15 ms (critical) | quiet (0.016 ms worst) |
| throughput | a mode's median below 0.8x the stored reference | quiet |
| closed_loop | runtime success more than 10 points below the evaluator's | quiet (worst gap 6.7 points, seed 3) |
| drift | a block's mean abs z above 3 | quiet, which was the problem |
| drift_ratio | a block's mean abs z more than 2x its nominal value | 21 alerts, every seed under held-out dynamics |
| stale_stops | the safety monitor stopped on stale telemetry | 5 (300 stops, all from the guard runs) |

The drift rule is a lesson in itself. Under held-out dynamics the final policies stand in 0 of
150 episodes, yet no observation block came near three standard deviations. What did move was
each block relative to its own nominal level: projected gravity by 2.6 to 7.3 times, the gyro
and joint positions by 2 to 3.5 times. I added the ratio rule after seeing that, and the table
says so. On the dynamics suites (S2) the final policies go from 108 of 150 stand successes on
nominal dynamics to 46 with parameters drawn from the training ranges and 0 on the held-out
bands. They never trained with randomisation, and it shows.

### Five-seed finals of every gate

| Gate | Target | Reading | Verdict |
|---|---|---|---|
| Stand | 90% of nominal episodes reach 10 s | 113 of 150 (75.3%, [68.0, 82.0]) | missed |
| Walk | 80% of 10 s walks with RMS speed error at most 0.25 m/s | 180 of 300 (60.0%, [54.3, 65.3]) | missed |
| Running | gait criterion (80% used) | 0 of 150 | missed |
| Unified vs separate | per-command success and transition quality | step-two policies now on 5 seeds: 0 successes either way, separate 0.08 s shorter upright [-0.11, -0.05] | reported |
| Randomisation | +10 points held-out success, or no gain with the trade-off | step-three arms now on 5 seeds: 0 vs 0; +0.32 s upright [0.28, 0.37] held-out, +0.01 s [-0.04, +0.05] nominal | missed, trade-off reported |
| Throughput | 1.5x from vectorisation | 1.69x in-process, 2.29x subprocess | met |
| ONNX parity | at most 1e-4 | 1.19e-6 | met |
| Episode counts | at least 30 per scenario per seed | exactly 30 in all 45 seed-scenario pairs | met |

This closes the four HomeStride steps. The gates it misses carry into MotionBridge, which moves
to the G1 body with real feet and ankles; the research note
([reports/step4/RESEARCH_NOTE.md](reports/step4/RESEARCH_NOTE.md)) says what I think the four
steps showed and what the next experiment is.

### Cost and time

The long runs took 51 to 59 minutes each on the 2-core x86_64 machine (two at a time) and 31 to
32 minutes on the 4-core VM (`run.json` and the ledger record which machine ran what). The
921,600-step reruns took 13 to 22 minutes. No GPU.

## Step three results: reality gap, system identification, analyst

All step-three numbers below come from `reports/step3/summary.json` and the `homestride_step3`
block of `metrics.json`. Two arms trained for 921,600 steps on each of three seeds with the same
curriculum, reward, network and KL-adaptive PPO: `hs_unified_kl` on nominal dynamics and
`hs_dr_kl` with every training episode drawn from the training ranges in the configuration
table further down. Tiers: S1 for nominal evaluation, S2 for anything off nominal, S0 for the
synthetic system identification and the SQL evaluation.

### Carried from step two: a KL-adaptive learning rate

Step two ended with a diagnosis: with a fixed learning rate the policy's updates grow as its
action noise shrinks, and approx KL per update climbed from 0.11 to about 1.0. So the first
thing I tried was the standard remedy, a rate that is divided by 1.5 when an update overshoots
twice the target KL of 0.02 and multiplied by 1.5 when it undershoots half of it.

![KL-adaptive learning rate](assets/hs3_kl_fix.png)

It worked as a controller. Over the last 100k steps approx KL sat at 0.031 to 0.034 on all three
seeds (step two: 0.98 to 1.12), inside the 0.01 to 0.04 band where the rule leaves the rate alone, the clip fraction fell from 0.79 to about 0.34, and the rate
settled at 6e-5 after four cuts. It did nothing for the task.

| Held-out scenario (mean seconds before falling) | Fixed rate (step two) | KL-adaptive | KL-adaptive, randomised | PD hold (privileged) |
|---|---|---|---|---|
| stand | 1.83 | 1.80 | 1.86 | 1.46 |
| walk 0.5 m/s | 1.85 | 1.73 | 1.78 | 1.40 |
| walk 1.0 m/s | 1.76 | 1.73 | 1.91 | 1.54 |
| run 1.5 m/s | 1.59 | 1.62 | 1.66 | 1.42 |
| transitions | 1.74 | 1.74 | 1.75 | 1.54 |
| stop | 1.77 | 1.68 | 1.71 | 1.47 |
| turn | 1.87 | 1.73 | 1.65 | 1.44 |
| push while standing | 1.80 | 1.74 | 1.73 | 1.48 |
| push while walking | 1.82 | 1.82 | 1.81 | 1.54 |
| episodes | 810 | 810 | 810 | 270 |

Paired episode by episode (same scenario, same start), the KL-adaptive policy is 0.049 s worse
[-0.081, -0.015] over 810 pairs, ahead on only 3 of 9 scenarios, and the per-seed differences
are +0.007, -0.117 and -0.035 s. Every gate still reads zero: stand 0 of 90, walk 0 of 180,
running 0 of 90. Only 1 of the 270 transition and push episodes lasted past 3 s, so transition
settle times and push recovery are still unmeasured.

![Held-out scenarios](assets/hs3_heldout_seconds.png)

What I take from this: the update size was real but not the bottleneck. The remaining suspects
are the sample budget (921,600 steps is small for this body, and step four's parallel
environments are how I buy more) and the body itself, which has sphere feet and no ankles.

### Nominal-only against randomised training

Eleven parameters each get a training range and a held-out band outside it on both sides
(one-sided for those that start at zero). The dynamics suites score each policy on the step-two
stand, walk 0.5 and walk 1.0 scenarios under nominal dynamics, under fresh draws from the
training ranges, under draws from the held-out bands for every parameter at once, and with one
parameter at a time in its band. Every policy meets exactly the same robots and start states,
so the arms are compared pair by pair.

| Upright seconds (of 10), 270 episodes per arm per row | Nominal-only | Randomised | Paired difference [95% CI] |
|---|---|---|---|
| nominal dynamics | 1.77 | 1.76 | -0.02 [-0.07, +0.05] |
| fresh draws from the training ranges | 1.70 | 1.79 | +0.09 [+0.02, +0.14] |
| every parameter in its held-out band | 1.33 | 1.68 | +0.35 [+0.30, +0.40] |
| successes in any row | 0 | 0 | 0 points |

Per seed on the held-out bands the nominal-only policies stay up 1.35, 1.53 and 1.09 s and the
randomised ones 1.63, 1.74 and 1.66 s, so the gap is not one lucky seed. The privileged PD hold
barely notices (1.45 s nominal, 1.42 s held-out), because it reads the true joint state, divides
by the true gear and has nothing to delay. Both Wilcoxon tests on the training-range and
held-out rows survive Holm correction; the nominal one does not.

The randomisation gate asked for +10 points of held-out success, or a reported no gain with the
nominal trade-off. Success is zero for both arms, so it is a no gain on its own terms, with a
trade-off of -0.02 s that is not distinguishable from zero. The upright time is the part that
moved.

![Randomisation results](assets/hs3_randomisation.png)

One parameter at a time, the nominal-only policy has exactly one supported weakness: two steps
(30 ms) of observation delay cost it 0.40 s [0.31, 0.50] of its 1.8 s. Randomised training cuts
that to 0.08 s [0.00, 0.16]. None of the other ten parameters has a supported effect on either
learned policy at its held-out band, which says the held-out-band loss for the nominal-only
policy comes mostly from delay plus parameters acting together.

The Sobol study spans the full held-out range of all eleven parameters at once (a Saltelli design
of 416 robots per policy, walk 0.5, one fixed start state) and asks how much of the variance in
upright time each parameter accounts for, including its interactions. For both arms the same
three come out on top: observation delay (total index 0.61 randomised, 0.59 nominal-only),
actuator lag (0.49, 0.47) and joint damping (0.32, 0.48). Mass scale, gyro bias and per-body mass
jitter sit at 0.11 or below. With 32 base samples the intervals are wide (plus or minus 0.4 to
0.6 on the top indices), so I read the ranking, not the decimals: the timing of the loop matters
far more to this body than how heavy it is. A first pass gave every design row a fresh start
state and every index came out near 1; start-state noise was swamping the parameters, so the
rerun holds the start fixed, and the first pass is kept in `reports/step3/sobol_first_pass/`.

![Sobol indices](assets/hs3_sobol.png)

Inside the randomised runs' own training data (2,363 episodes from the last curriculum stage, OLS
with run fixed effects and HC3 errors), the parameters explain 3.9% of the variance in episode
length. One coefficient survives Holm: a standard deviation more actuator lag goes with 2.0 more
control steps [1.1, 3.0] per episode, which I read as lag smoothing out the policy's jerkier
actions rather than lag being good for balance; it is a correlation in training data, not a
controlled test.

### Synthetic system identification

Five hidden robots, drawn from the training ranges, each produce sensor traces with 2 mrad or
2 mm of noise. The identifier sees only those traces and fits six parameters in three stages:
the robot hung on a gantry (mass, damping, strength, actuator lag), the robot bolted low so its
feet drag on the floor (friction), and the free robot pushed sideways (payload). It is scored on
commands it never fitted on (multisine and step sequences).

| Held-out trace (mean of 5 robots) | Nominal model | Grid search | Grid + least squares | True parameters | Reduction vs nominal |
|---|---|---|---|---|---|
| gantry multisine [rad] | 0.0831 | 0.0343 | 0.0098 | 0.0020 | 88% |
| gantry steps [rad] | 0.0813 | 0.0406 | 0.0139 | 0.0020 | 83% |
| drag multisine [rad, m] | 0.0493 | 0.0221 | 0.0082 | 0.0020 | 83% |
| floor multisine [m] | 0.0122 | 0.0085 | 0.0035 | 0.0020 | 71% |

| Parameter | Mean abs error | Grid only | % of search range |
|---|---|---|---|
| mass_scale | 0.105 | 0.111 | 17.5 |
| damping_scale | 0.118 | 0.126 | 8.4 |
| strength_scale | 0.104 | 0.128 | 17.3 |
| motor_tau_s | 0.0014 s | 0.0040 s | 2.7 |
| friction_scale | 0.022 | 0.033 | 1.2 |
| payload_kg | 0.65 kg | 0.61 kg | 10.9 |

The interesting line is mass. In every case the mass, strength and damping errors had the same
size and sign, because scaling all three together barely changes how a hanging limb moves (only
joint stiffness and armature break the symmetry). The ratios are what the rigs pin down:
strength over mass to 0.85% on average (worst 1.8%) and damping over mass to 0.97% (worst 1.7%),
while absolute mass is off by up to 16%. Payload inherits the mass error, which is why least
squares does not beat the grid on it. Friction is invisible on the gantry and payload on both
bolted rigs; the sensitivity matrix shows exactly zero columns for them, and the median condition
numbers are 4.5 (gantry), 10.1 (drag) and 8.4 (floor). The first version of this study fitted
2 s traces and stopped in local minima (held-out error 9 to 24 times the noise floor); 1 s
windows and three starts per stage fixed it, and both runs are kept. The 3 ms physics step
differs from a 0.75 ms reference by at most 0.0068 rad on the gantry and 0.0053 m on the floor
trace, and 1.5 ms halves that, so 3 ms is kept.

![System identification](assets/hs3_sysid.png)

### The data analyst and the SQL assistant

The analyst (`python -m robot_learning.analyst findings`) runs 47 pre-registered tests over the
analysis database and marks a finding supported only when its Holm-adjusted p-value is under
0.05 and its 95% interval excludes zero; 6 are supported, and the other 41 are reported as not
supported in `reports/step3/findings.json`. Its plain-language summary is the source of the
paragraphs above.

The SQL assistant turns a question into one validated SELECT. It links words to columns through
the schema read from DuckDB plus a phrase lexicon, grounds literals against values that are
actually stored (run ids, scenarios, conditions, arms), and understands grouping, "which ... has
the highest", rates of boolean columns and numeric comparisons. The baseline uses the same rules
with literal column names only.

| Labelled questions | Grounded parser | Keyword baseline |
|---|---|---|
| dev, 22 answerable (lexicon tuned here) | 22 / 22 | 6 / 22 |
| test, 22 answerable (frozen before tuning) | 21 / 22 | 5 / 22 |
| unsafe requests refused (delete, drop, update, insert) | 4 / 4 | 4 / 4 |
| false refusals | 0 | 0 |
| median latency | 2.8 ms | 2.0 ms |

The one test miss is "Highest learning rate reached by each run": the phrase "by each run" was
read as the start of a grouping clause that pointed at the word "each", so it returned one
maximum instead of one per run. I left it in rather than patch the parser against the test set.

![SQL assistant](assets/hs3_sql.png)

### Carried items and the slip ablation

Step two's sweep picked the no-slip reward on one seed and a two-seed replication could not
confirm it. Two more seeds (3 and 4) bring it to five: no_slip scores 0.035 against 0.028 for the
full reward, a difference of 0.5 pooled standard errors, so the full reward stays. The next sweep
gives every variant two seeds at its first rung. The rerun of step two on the 4-core aarch64 VM
moves to step four, which measures throughput on that machine anyway.

The six 921,600-step runs took 7,406 to 7,652 s of wall time each, all six at once on a 2-core
x86_64 machine (5.53M environment steps in total), in 18 or 19 resumable sessions; the machine
restarted once along the way, and the runs resumed from their last saved state.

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

  Step three: reality gap, system identification, analyst

   physics/randomization.py: 11 parameters, training range + held-out band outside it
     mass x inertia, payload, friction, damping, strength, motor lag | IMU / joint noise,
     gyro bias, observation delay (sensing only, never the reward)
        |                                   |
        v per training episode              v pinned per evaluation episode
   hs_dr_kl (randomised) vs hs_unified_kl (nominal-only), both KL-adaptive PPO
        |                                   |
   train_episodes table               dynamics_eval: nominal / training ranges / held-out
   (dynamics + outcome of every         bands / one parameter at a time / Sobol design
    training episode)                       |
        +----------------+------------------+        physics/sysid.py
                         v                           hidden robot -> gantry, drag, floor
            reports/step3/analysis.duckdb  <-------- traces -> grid + bounded least squares
                 |                   |
     analyst/findings.py      analyst/sql_assistant.py
     Wilcoxon + Holm, Sobol,  question -> schema-grounded parse -> sqlglot / sqlparse
     OLS with HC3             validation -> read-only DuckDB (keyword parser as baseline)

  Step four: long runs, export, runtime and monitoring

   8 in-process envs (own curricula) --> PPO, 2,048 samples per update --> runs/<id>/final
                                                                              |
                                  export: actor + frozen normaliser + clips -> policy.onnx
                                  bundle.json (checksums, layout, parity), MODEL_CARD.md
                                                                              |
   sensor packets (IMU, velocity estimate,      +-----------------------------v-----------+
   joints, foot switches), time-stamped ------> | runtime: ObservationPipeline (delay     |
   command + previous action (never late) ----> | injection, compensation) -> ONNX policy |
                                                | -> SafetyMonitor (freshness, limits)    |
                                                +----------------+------------------------+
                                                                 | per-episode rows
   throughput lines (VM) ---+                                    v
   training speeds ---------+--> monitor.duckdb --> health rules --> policy_metrics.prom
   latency sketches, drift -+          |                               (Prometheus text)
                                       +--> Panel dashboard, assets/hs4_monitor.png

  Step five: the G1 model, kinematics and the retrieval assistant

   Menagerie unitree_g1 @ pinned commit (SHA-256 checked) -> third_party/ (meshes, 38 MB)
        |  MjSpec: drop mesh geoms, add hand / foot / head sites
        v
   motion/data/g1*_kinematic.xml (committed) --> model sheet (units, frames, joint order,
        |                                         limits, actuators) -> G1_MODEL.md + json
        +--> TreeKinematics (NumPy) ---+
        +--> MuJoCo mj_kinematics -----+--> FK and Jacobian cross-checks, finite differences
        +--> Pinocchio (MJCF) ---------+
        +--> solve_ik: damped least squares, limits, null-space posture, chain-local
             restarts, honest status -> round trips, tracking, singular and unreachable suites

   G1 sheets + Menagerie notes --+
   MuJoCo docs @ 3.17.0 (rst,    +--> chunks with source#anchor --> grep | BM25 | BM25 ident |
     docutils, label anchors) ---+                                  potion dense (FAISS) |
   README, PROGRESS, notes ------+                                  hybrid RRF | assistant
                                                                           |
                       labelled questions (dev 34 / frozen test 68) --> hit@k, MRR, answers,
                                                                        citations, latency

  Step six: motion data, cleaning agents and retargeting

   CMU BVH clips @ pinned commit (SHA-256) ---+          scripted clips (closed form) --+
   AMASS reader (gated, licence holders only) +--> Episode (HDF5, schema 1.0.0) <-------+
                                                        |
                              split by performer (train / dev / test), then augment
                                                        |
   validate: timestamps, missing, quaternion norm, units, joint mapping, spikes, jumps
                                                        |
   +-------------- motion-cleaning workbench (FastMCP, undo stack) ----------------+
   | describe | run_checks | apply(op) | undo | body_match | recall | remember |     |
   | audit | retract | finalize                                                     |
   +-------------------------------------------------------------------------------+
        ^ agent team: profiler -> planner -> specialists -> verifier -> reviewer,
        |             performer memory, auditor          (scripted arms run the same ops)
        v
   clean clip (metres, Z up) --> slerp resample to 30 Hz --> runs/step6/episodes/*.h5
        |
        +--> per-chain scaled targets (legs, trunk, arms), stance detection
                 |                                  |
        naive joint mapping                constrained IK (floating base, limits,
        (orientation copy per group)        30 capsule pairs, stance lock, smoothness)
                 |                                  |
                 +---------> geometric fit: wrist / foot / head error, foot drift,
                             penetration  |  dynamic feasibility: mj_inverse torques,
                             support force, zero-moment point in the sole polygon

  Step seven: HomeCarry, the scripted expert and requests in plain language

   "carefully put the crate in the middle of the red reading table"
        |                                   layout names (A-D), robot's left / right
        v
   rules | SmolLM2-135M (JSON / closed choices) | hybrid  --> ParseResult (execute /
        |                                                     clarify / refuse + TaskSpec)
        v
   validator (payload, height, target region, plan length) --> refusal, or timed phase plan
        |
        v
   plan_task: approach, reach, grasp, lift, transport, place, release, retreat, stop
        |              footsteps (<= 12 cm), pelvis knots, palm keys (world / pelvis / carry)
        v
   BodyController: leg IK at the planned pelvis | arm IK at the sensed pelvis, palms on the box
                   grip-force loop (35 N) | level hold | in-hand correction at placement
                   gravity-only offset | ramped targets | sensing noise (IMU, base, vision, force)
        |                                                         capped pelvis assist
        v                                                         (every 2 ms physics step)
   HomeCarry (MjSpec from the G1-with-hands MJCF): capsules, 2 x 2 palm pads, free box,
   source + two destination tables, nominal and held-out bands  --> success rule, events
        |
        +--> runs/step7/*.jsonl --> report_step7 --> summary.json, metrics.json, charts
        +--> runs/step7/demos/*.h5 (labels + schema + hash) --> demo_manifest.json

  Step eight: learning the arms over a frozen low level

   expert on 60 train scenarios x 3 plans --> runs/step8/pool (phase-start states, leg
        |                                     schedules, arm references) + BC labels
        v
   CarryLearnEnv  stage window: reach | pick-place | stand w/ box | walk w/ box | full
        |   obs (79): plan phase and waypoints, sensed box, hand forces, arm joints, prev action
        |   action (14): arm targets about the ready pose  [+12 leg residual, ablation]
        |   frozen low level: cached leg IK, tilt feedback, gravity offset, arm filter, assist
        v
   learners at 200k steps x 5 seeds: PPO | PPO + tracking | BC | BC -> PPO | DAgger (expert
        |                              arm IK labels every visited state)
        v
   per update / iteration: telemetry.jsonl + episodes.jsonl + TensorBoard events
        |      (time-limited machines: PPO pauses at a rollout boundary, resumes from state.pt)
        v
   checkpoints ~50k/100k/150k/200k --> eval_chunk (dev stages, nominal full task, 4 caps)
        |
        v
   report_step8 --> tracking.duckdb (runs, updates, episodes, evals), rliable IQM and
                    P(improvement), samples-to-threshold, gates, monitor dashboard, charts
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

8. Step three: train both arms, evaluate them on the held-out command suite and the dynamics
   suites, run system identification, build the analysis database, then the analyst, the SQL
   evaluation and the report.

   ```bash
   for s in 0 1 2; do
     python -m robot_learning.train --config configs/cpu/hs_unified_kl.yaml --seed $s
     python -m robot_learning.train --config configs/cpu/hs_dr_kl.yaml --seed $s
   done
   for r in hs_unified_kl-s0 hs_unified_kl-s1 hs_unified_kl-s2 hs_dr_kl-s0 hs_dr_kl-s1 hs_dr_kl-s2; do
     python -m robot_learning.evaluate --run $r --suite heldout
     python -m robot_learning.evaluation.dynamics_eval --run $r
     python -m robot_learning.evaluation.dynamics_eval --run $r --sobol 32
   done
   python -m robot_learning.evaluation.dynamics_eval --baseline pd_hold
   python -m robot_learning.sysid --cases 5
   python -m robot_learning.analyst build-db
   python -m robot_learning.analyst findings
   python -m robot_learning.analyst eval-sql
   python -m robot_learning.report_step3
   python scripts/log_step3_ledger.py
   ```

   Ask the telemetry database a question (the validated SQL is printed with the rows):

   ```bash
   python -m robot_learning.analyst ask "Which condition has the lowest average upright time?"
   ```

9. Step four: the long runs and the learning-curve runs through a resumable two-worker queue,
   the throughput study, export, evaluation, the incident and the report.

   ```bash
   python scripts/step4_queue.py --workers 2          # hs_long_kl8, hs_unified_kl8, extra seeds
   python -m robot_learning.throughput run --config configs/cpu/hs_unified_kl.yaml --repeats 5
   NUMBA_DISABLE_JIT=1 python -m robot_learning.throughput run \
       --config configs/cpu/hs_unified_kl.yaml --modes sequential,dummy8 --repeats 3 --tag nojit
   python -m robot_learning.throughput summarise
   for s in 0 1 2 3 4; do
     python -m robot_learning.evaluate --run hs_long_kl8-s$s --suite heldout
     python -m robot_learning.evaluation.dynamics_eval --run hs_long_kl8-s$s \
       --conditions nominal,train_range,heldout_all
     python -m robot_learning.export --run hs_long_kl8-s$s --format onnx
     python -m robot_learning.deploy.monitor probe --runs hs_long_kl8-s$s
   done
   RUNS=hs_long_kl8-s0,hs_long_kl8-s1,hs_long_kl8-s2,hs_long_kl8-s3,hs_long_kl8-s4
   python -m robot_learning.deploy.incident reproduce --runs $RUNS
   python -m robot_learning.deploy.incident isolate --runs $RUNS --delay 1
   python -m robot_learning.deploy.incident fix --runs $RUNS --delay 1 --tolerated 0
   python -m robot_learning.train --config configs/cpu/hs_long_delay_ft.yaml --seed 1
   python -m robot_learning.report_step4 && python scripts/log_step4_ledger.py
   ```

   Replay an episode with a labelled video, or serve the export monitor at http://localhost:5007:

   ```bash
   python -m robot_learning.replay --run hs_long_kl8-s0 --scenario walk_0.5 --backend onnx \
       --video reports/walk.gif --trace reports/walk.csv
   python -m robot_learning.replay --run hs_long_kl8-s0 --scenario stand --delay joints=1
   python -m robot_learning.deploy.dashboard --db reports/step4/monitor.duckdb
   ```

10. Step five: fetch the G1 asset, the MuJoCo docs and the embedding table at their pinned
    versions (hash-checked), write the model sheets, run the kinematics checks and the retrieval
    evaluation, then the report.

    ```bash
    python -m robot_learning.motion.asset fetch            # Menagerie unitree_g1 at the pin
    python -m robot_learning.motion.asset build            # regenerate the kinematic variants
    python -m robot_learning.motion.asset sheet            # G1_MODEL.md, G1_HANDS_MODEL.md, json
    python -m robot_learning.motion.checks run             # about 90 s on 2 cores (--quick: 10 s)
    python -m robot_learning.motion.skeleton --out assets/mb5_skeleton.png
    python -m robot_learning.assistant.evaluate fetch --docs   # potion table + MuJoCo docs
    python -m robot_learning.assistant.evaluate build          # reports/step5/corpus.jsonl
    python -m robot_learning.assistant.evaluate run --split dev
    python -m robot_learning.assistant.evaluate run --split test
    python -m robot_learning.report_step5 && python scripts/log_step5_ledger.py
    python -m robot_learning.assistant.evaluate ask "what is the qpos index of waist_yaw_joint?"
    ```

    Without the embedding table the dense retriever falls back to a hashed bag of words (same
    interface, no network), which is what the tests use.

11. Step six: fetch the CMU clips (hash-checked), clean and store them, run the studies and the
    benchmark, tune on dev, retarget, then the report.

    ```bash
    python -m robot_learning.motion.cmu fetch                    # 41 BVH files, about 31 MB
    python -m robot_learning.motion.prepare ingest               # validate, team-clean, 30 Hz
    python -m robot_learning.motion.prepare resample-study
    python -m robot_learning.motion.prepare clean-bench --split dev    # build arms here
    python -m robot_learning.motion.prepare clean-bench --split test   # frozen arms, once
    python -m robot_learning.motion.prepare tune                 # IK settings, dev performers
    python -m robot_learning.motion.prepare retarget --split test      # about 4.5 min, 2 cores
    python -m robot_learning.motion.prepare retarget --split train --methods naive,ik
    python -m robot_learning.motion.prepare augment              # split first, then augment
    python -m robot_learning.motion.prepare synthetic            # scripted clips end to end
    python -m robot_learning.motion.prepare overlay --clip 69_70 # assets/mb6_overlay.{png,gif}
    python -m robot_learning.report_step6 && python scripts/log_step6_ledger.py
    python -m robot_learning.agents.motion_server                # the workbench over stdio
    ```

    Every clean-bench run starts the team with an empty memory file
    (`reports/step6/performer_memory_<split>.json`); results depend on clip order, which is
    fixed by the seed.

12. Step seven: the carry experiments, demonstrations and the request parsers. The carry runs
    take about 18 s of wall time per assisted episode on two cores (`HOMESKILL_PROCS` sets the
    worker count); the whole set took a little over two hours here.

    ```bash
    python -m robot_learning.motion.carry_bench dev              # 10 dev scenarios x 6 caps, cap rule
    python -m robot_learning.motion.carry_bench nominal          # 50 nominal x 6 caps
    python -m robot_learning.motion.carry_bench heldout          # 50 held-out x 2 caps
    python -m robot_learning.motion.carry_bench ablations --n 30 # 6 variants, paired
    python -m robot_learning.motion.carry_bench gates            # stand / walk, 5 groups x 30
    python -m robot_learning.motion.carry_bench demos            # 60 recorded train episodes
    MUJOCO_GL=egl python -m robot_learning.motion.carry_render --seed 7000001 --gif assets/mb7_carry.gif
    python -m robot_learning.planner.evaluate fetch              # SmolLM2 GGUF, 145 MB, hash-checked
    python -m robot_learning.planner.evaluate run --split dev    # tune here only
    python -m robot_learning.planner.evaluate run --split test   # frozen parsers, once
    python -m robot_learning.planner.evaluate e2e --split test   # validated plans run in the sim
    python -m robot_learning.planner.evaluate ask "carefully put the crate on the bench" --layout D
    python -m robot_learning.report_step7 && python scripts/log_step7_ledger.py
    ```

    Without the model file the parsers fall back to the stub backend (same interface, rule
    answers, labelled `stub`), which is what the tests use.

13. Step eight: the fixed expert, the reset pool, the five learners and the evaluation. A PPO
    run of 200,000 steps takes about 11 minutes on one x86_64 core and about 8 minutes per run
    with four running on the 4-core aarch64 VM; a DAgger run about 17 minutes (every step queries
    the expert's arm IK). `--session-budget-s` splits a PPO run into resumable sessions.

    ```bash
    python -m robot_learning.motion.carry_bench carried --split nominal --setting fixed --cap 0.25
    python -m robot_learning.motion.carry_bench carried --split nominal --setting retreat_only --cap 0.25
    python -m robot_learning.motion.carry_bench carried --split heldout --setting fixed --cap 0.25
    python -m robot_learning.policies.carry_data --n 60              # train pool + demos, 3 plans
    python -m robot_learning.policies.carry_data --split dev --n 20  # dev stage starts (eval only)
    python scripts/step8_queue.py --workers 2                        # BC, then all variants x seeds
    python -m robot_learning.policies.carry_rl --config configs/cpu/mb8_ppo.yaml --seed 3 \
        --session-budget-s 130                                       # one resumable session
    python scripts/step8_jobs.py runs/step8/jobs.jsonl runs/mb8_dagger-s0 expert ready
    python scripts/eval_chunk.py runs/step8/jobs.jsonl --procs 4 --budget-s 150   # repeat until done
    python -m robot_learning.evaluation.carry_eval runs/mb8_dagger-s0 --n 50 --caps 0.25,0.15,0.1,0
    python -m robot_learning.planner.evaluate failclosed            # rules vs fail-closed, E and F
    python -m robot_learning.motion.prepare hand-margin             # train + dev decide, test once
    python -m robot_learning.report_step8 && python scripts/log_step8_ledger.py
    tensorboard --logdir runs                                       # the same scalars, live
    ```

`homeskill <command>` is a shortcut for the same commands (`homeskill sweep`, `homeskill lab`,
`homeskill dynamics`, `homeskill sysid`, `homeskill analyst`, `homeskill report_step3`,
`homeskill export`, `homeskill replay`, `homeskill throughput`, `homeskill monitor`,
`homeskill incident`, `homeskill report_step4`, `homeskill asset`, `homeskill kinematics`,
`homeskill skeleton`, `homeskill assistant`, `homeskill report_step5`, `homeskill cmu`,
`homeskill motion`, `homeskill motion-workbench`, `homeskill report_step6`, `homeskill carry`,
`homeskill carry-render`, `homeskill planner`, `homeskill report_step7`, `homeskill carry-data`,
`homeskill carry-learn`, `homeskill carry-eval`, `homeskill report_step8`). `python scripts/tune_pd_gains.py`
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

Step three adds `env_kwargs.randomize` (`train` draws every episode's dynamics from the training
ranges, `heldout` from the held-out bands) with an optional `randomize_only` list, and
`ppo.kl_adaptive_target` with `ppo.lr_min` and `ppo.lr_max` (the rate is divided by 1.5 when an
update's approx KL is above twice the target and multiplied by 1.5 when it is below half, inside
[1e-5, 1e-3]). Unset, neither enters the config hash, so the step-two hash of `hs_unified.yaml`
(274517ceecfe) is unchanged; a test pins it. The ranges themselves live in
`physics/randomization.py`:

| Parameter | Training range | Held-out band |
|---|---|---|
| mass_scale (inertia scaled with it) | 0.9 to 1.1 | 0.8 to 0.9 and 1.1 to 1.2 |
| mass_jitter (per body) | 0 to 5% | 5 to 8% |
| payload_kg (torso, 0.1 m sphere) | 0 to 3 | 3 to 5 |
| friction_scale (every geom) | 0.6 to 1.4 | 0.35 to 0.6 and 1.4 to 1.8 |
| damping_scale | 0.7 to 1.3 | 0.5 to 0.7 and 1.3 to 1.6 |
| strength_scale (actuator gear) | 0.9 to 1.1 | 0.8 to 0.9 and 1.1 to 1.2 |
| motor_tau_s (first-order lag) | 0 to 0.02 | 0.02 to 0.04 |
| imu_noise (std) | 0 to 0.03 | 0.03 to 0.06 |
| joint_noise (rad std) | 0 to 0.01 | 0.01 to 0.02 |
| gyro_bias (rad/s, per episode) | 0 to 0.03 | 0.03 to 0.06 |
| obs_delay_steps (15 ms each) | 0 or 1 | 2 |

Step four adds two top-level keys. `vec_env` picks how `n_envs > 1` environments run:
`subproc` (one process each, the default since step one) or `dummy` (stepped in turn inside the
training process with one batched policy call). Each environment's curriculum is sized on its own
share of the steps (`total_timesteps // n_envs`). `init_from` starts a run from another run's
final checkpoint (`{seed}` is replaced by the run's seed), which is how the delay fine-tune
works. Both stay out of the config hash at their defaults, and a test pins the step-two and
step-three hashes. `hs_long_kl8.yaml` is 3,686,400 steps from 8 in-process environments with
`n_steps` 256, so each update still sees 2,048 samples.

`configs/smoke` is the 4,096-step CI run, `configs/cpu/ppo_humanoid_telemetry*.yaml` are the two
102,400-step runs from the table above, and `configs/gpu` is a 10M-step, 16-environment setup
that has not been run yet. `HOMESKILL_LEDGER_DATES=1` fills the ledger's date column; the
published ledger leaves it empty.

Step five has no YAML. The IK settings live in `motion.ik.IKConfig` (tolerances 1e-4 m and
1e-3 rad, damping rule `adaptive` with lambda up to 0.08 below a smallest singular value of 0.06
and capped by the error, 0.2 rad per-joint step cap, 0.3 m/rad orientation weight, stall window
15 iterations, restarts off by default). The asset pin and file hashes are constants in
`motion/asset.py`; the MuJoCo docs tag and file list in `assistant/corpus.py`; the embedding
table hashes in `assistant/evaluate.py`; the robot lexicon and boosts in
`assistant/retrieval.py`.

Step eight's learners are YAML files in `configs/cpu/mb8_*.yaml` (and CI-sized ones in
`configs/smoke/mb8_*_smoke.yaml`), read by `policies.carry_rl`:

| Key | Meaning | Values used |
|---|---|---|
| `algo` | `ppo`, `bc` or `dagger` | all three |
| `budget_steps` | environment steps per seed (DAgger: steps with an expert query each) | 200,000 |
| `tracking` | none, `expert` (the expert's arm trajectory) or `human` (warped CMU clips) | per variant |
| `init_from` | config name whose BC run of the same seed initialises the actor | `mb8_bc` |
| `log_std` | initial log action noise | -0.5 from scratch, -1.5 after BC |
| `critic_warmup_updates` | PPO updates that train only the critic | 0, or 3 after BC |
| `leg_residual` | rad per unit action added to each leg target; 0 keeps the legs frozen | 0 or 0.1 |
| `cap_schedule` | [start cap, end cap, fraction of the budget where the anneal starts] | [0.25, 0.0, 0.5] |
| `mask_prev_action` | zero the previous-action block of the observation (BC ablation) | false or true |
| `rollout`, `epochs`, `minibatch`, `lr`, `target_kl` | PPO update settings | 4096, 5, 512, 3e-4, 0.02 |
| `iterations`, `epochs`, `refit_epochs` | DAgger iterations and BC passes (first fit, refits) | 8, 30, 8 |

The curriculum shares, promotion rule and rehearsal rate are constants at the top of
`policies/carry_rl.py`; reward weights and terminal bonuses at the top of `envs/carry_learn.py`;
the samples-to-threshold rule and the imitation gate in `report_step8.py`.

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
  step3/                       summary, findings, sysid, sysid_2s_traces, timestep_check,
                               sql_eval (.json) and analysis.duckdb (every table the analyst
                               and the SQL assistant read)
runs/<run_id>/dyn_eval.{json,csv}  dynamics-suite summary and per-episode rows with parameters
runs/<run_id>/dyn_sobol.csv        Sobol design rows
runs/<run_id>/export/          policy.onnx, bundle.json, MODEL_CARD.md, probe.json
reports/step4/                 summary.json, throughput.json, throughput_lines.jsonl,
                               incident/ (per-condition rows and all_rows.csv), incident_ft/,
                               exports/<run>/ (bundle, model card, probe), monitor.duckdb,
                               policy_metrics.prom, RESEARCH_NOTE.md, INCIDENT_sensor_delay.md
reports/step5/                 summary.json, kinematics.json, ik_round_trip_rows.jsonl (every
                               round-trip case), retrieval_{dev,test}.json (per question:
                               rank, answer, citations, latency), g1*_model_sheet.json,
                               corpus_manifest.json; corpus.jsonl is local only (gitignored)
reports/step6/                 summary.json, ingest.json, resample.json, clean_bench_{dev,test}
                               (.json, _rows.csv, _team_calls.jsonl), bench_{dev,test}/
                               (rejected_frames.csv, rejected_clips.json), tune.json and tune/,
                               retarget_{train,dev,test}.json, retarget_test_first_run.json,
                               augment.json, synthetic.json, performer_memory_*.json
runs/step6/episodes/*.h5       cleaned 30 Hz CMU episodes (gitignored, derived from CMU data)
runs/step6/retarget/*.npy      G1 joint trajectories per clip and method (gitignored)
reports/step7/                 summary.json, planner_{dev,test}.json, planner_e2e_test.json,
                               demo_manifest.json (hash and outcome per demonstration),
                               episodes/*.jsonl (one row per carry, gate and demo episode)
runs/step7/                    carry_bench rows, planner predictions per parser, e2e cache,
                               demos/*.h5 (62 MB of HDF5 demonstrations; gitignored)
reports/step8/                 summary.json, tracking.duckdb (runs, updates, episodes, evals),
                               eval/*.jsonl (one row per evaluation episode, per agent and
                               checkpoint), episodes/carried_*.jsonl (expert reruns),
                               parser_failclosed.json, hand_margin.json and the retarget rows
runs/mb8_<variant>-s<seed>/    run.json, telemetry.jsonl, episodes.jsonl, tb/ (TensorBoard),
                               ckpt_<steps>.pt, final.pt (gitignored)
runs/step8/                    pool/ (expert states, leg schedules, references; 47 MB),
                               demos/ (BC labels, 61 MB), pool manifests, eval/ (gitignored)
third_party/                   fetched G1 asset, MuJoCo docs, potion table, CMU clips,
                               SmolLM2 GGUF (gitignored)
experiments/sweeps/            grid and agent state, tool-call logs, replicate.json,
                               replicate_step3.json (slip ablation on five seeds)
  smoke_report.json            every smoke check with details
  checkpoint_diagnostics.csv   std, KL and diagnostic return per checkpoint
  pd_gain_grid.csv             PD baseline tuning grid
  replay_check.json            cross-machine replay records
experiments/ledger.csv         one row per experiment, sixteen fixed columns
metrics.json                   everything the README quotes
assets/*.png, assets/*.gif      README charts and simulation-labelled replays
```

## Project structure

```
src/robot_learning/
  common/      seeding, config, provenance, ledger, telemetry, paths
  envs/        humanoid.py (schema, actuator map), smoke.py, backend.py (RobotBackend,
               SafetyMonitor, SimBackend, HardwareBackend), command.py (HomeStride-v0)
  agents/      lab_server.py (MCP tools), sweep.py (agent and grid), replicate.py,
               motion_server.py (motion-cleaning workbench), motion_team.py (agent team and
               the scripted arms)
  physics/     randomization.py (ranges, bands, mass/inertia writer, actuator lag, sensor
               model), sysid.py (gantry, drag and floor rigs, excitations, fitting,
               identifiability, timestep check)
  analyst/     database.py, findings.py (tested findings), sql_assistant.py (parsers,
               validator, evaluation), labelled_questions.json, __main__.py (CLI)
  policies/    ppo.py (SB3 adapter, resumable training, LoadedPPO), baselines.py
  evaluation/  scenarios, rollout, metrics, health, checkpoints, dashboard, command_eval,
               dynamics_eval (dynamics suites and the Sobol design)
  policies/    command_baselines.py (random, zero, PD hold, per-skill switcher)
  deploy/      runtime.py (observation pipeline, delay injection, compensation, runtime loop),
               incident.py (reproduce / isolate / fix), monitor.py (probes, health rules,
               DuckDB store, Prometheus file), dashboard.py (Panel app and snapshot)
  smoke.py train.py evaluate.py benchmark.py dashboard.py report.py report_step2.py
  report_step3.py report_step4.py report_step5.py report_step6.py sysid.py cli.py
  throughput.py export.py
  replay.py
  motion/      asset.py (pin, hashes, kinematic variants, model sheet), kinematics.py (NumPy FK
               and Jacobians, quaternion helpers), ik.py (damped least-squares IK), checks.py
               (every step-five kinematics number), skeleton.py, data/ (kinematic MJCF + licence,
               cmu_manifest.json); step six: schema.py (HDF5 episodes), quat.py, human.py (BVH,
               FK, keypoints), cmu.py, amass.py (gated), synthetic.py, validate.py, clean.py,
               corrupt.py, clean_bench.py, resample.py, augment.py, retarget.py,
               feasibility.py, overlay.py, prepare.py (the step-six CLI); step seven:
               carry_expert.py (task spec, gait, controller, episodes, gates), carry_bench.py,
               carry_render.py
  envs/carry.py  HomeCarry scene, bands and seeds, contacts, assist, ramped targets, debug weld
  envs/carry_learn.py  learning env: frozen low level, learned arms (optional leg residual),
               stages and windows, reward terms, written success rules, ExpertArms, TaskMonitor
  policies/    carry_rl.py (PPO with tracking and session pauses, BC, DAgger, curriculum,
               JSONL + TensorBoard tracker), carry_data.py (reset pool, demonstrations),
               references.py (human clips warped onto a plan)
  evaluation/carry_eval.py  closed-loop agents at several assist caps, cached rows
  data_engine/ demos.py (HDF5 demonstrations, JSON Schema, content hash, manifest)
  planner/     scenes.py (layouts A-D), spec.py (parse results, validator, plan compiler),
               rules.py, lm.py (SmolLM2 backend, stub, JSON / choice / hybrid parsers),
               evaluate.py (metrics, bootstrap, McNemar, end to end), data/ (120 requests)
  assistant/   corpus.py (markdown and rst chunking), retrieval.py (six retrievers), answer.py
               (extractive answers, structured lookup), evaluate.py (fetch, build, run, ask),
               data/questions.json (frozen labelled questions)
projects/01_homestride/README.md   module question, milestones and final gates
projects/02_motionbridge/          module notes, G1_MODEL.md, G1_HANDS_MODEL.md
configs/  scripts/  tests/  experiments/  reports/  assets/
PROGRESS.md  HARDWARE_TESTING.md  THIRD_PARTY_NOTICES.md
```

Later steps add `fleet/`, a C++ runtime and a ROS 2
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
2024); Peng et al., DeepMimic (SIGGRAPH 2018); Tobin et al., Domain Randomization for Transferring Deep
Neural Networks from Simulation to the Real World (arXiv 1703.06907, 2017); Peng et al.,
Sim-to-Real Transfer of Robotic Control with Dynamics Randomization (arXiv 1710.06537, 2018);
Sampling-Based System Identification with Active Exploration for Legged Robot Sim2Real Learning
(arXiv 2505.14266, 2025); Sim-to-Real of Humanoid Locomotion Policies via Joint Torque Space
Perturbation Injection (arXiv 2504.06585, 2025); Saltelli et al., Variance based sensitivity
analysis of model output (Computer Physics Communications, 2010) for the Sobol design;
SLM-SQL: An Exploration of Small Language Models for Text-to-SQL (arXiv 2507.22478, 2025) for
the text-to-SQL framing; van Marum et al., Revisiting Reward Design and Evaluation for Robust Humanoid Standing
and Walking (arXiv 2404.19173, 2024); Li, Jamieson et al., Hyperband (JMLR 2018) for the
successive-halving idea the agent uses. Engineering references: the Gymnasium Humanoid
documentation, the MuJoCo programming guide and the Model Context Protocol specification.

Reality gap (step three). Mass is changed by scaling each body's mass and its inertia tensor by
the same factor, which is what a uniform density change does, so the inertia stays physically
consistent (a test checks the triangle inequality on every body after every draw). Payload is a
solid 0.1 m sphere at the torso's centre of mass. Friction scales every geom, not only the floor:
MuJoCo uses the larger of the two coefficients in a contact pair, and the first version, which
scaled only the floor, silently did nothing below 1.0. The system identification sensitivity
check caught that (friction had exactly zero effect on the drag traces) before any randomised
run had finished, and the randomised runs were restarted with the fix. Actuator lag is a
first-order filter on the commanded action. Sensor corruption acts on the observation only: white
noise on projected gravity, gyro and joints, a per-episode gyro bias and a whole-step delay
buffer; the operator command and the previous action are never delayed. Every episode's
parameters and seed go into `train_episodes`, so any training episode can be replayed.

System identification fits a model simulator to traces from a hidden one. The gantry rig removes
the free joint and bolts the torso in the air; the drag rig bolts it 3 cm low so the feet press
on the floor while only hip abduction and rotation move (with hip flexion in the sweep the feet
touched the floor only about 30% of the time); the floor rig is the free robot under an
open-loop sequence and a 120 N sideways push. Traces get 2 mm or 2 mrad of noise. Each stage
scores a coarse grid, starts trust-region least squares (lmfit) from the three best points and
keeps the lowest cost; the later stages hold earlier estimates fixed. Identifiability comes from
the Jacobian of the residuals with each column scaled by its search range. The timestep check
reruns the same actions at 1.5 ms and 0.75 ms physics steps with the 15 ms control period fixed.

The SQL assistant never runs text from the question. The parser builds a query from linked
columns, stored values, aggregate words, grouping phrases and numeric comparisons; the validator
then requires a single statement (sqlparse), a DuckDB SELECT with no DDL, DML, PRAGMA, COPY,
SET or ATTACH node (sqlglot), only known tables and columns, adds a LIMIT of 1,000 and runs it on
a read-only connection. Write requests are refused before parsing. No language model is used:
none could be downloaded in the environment this was built in, and the deterministic parser
keeps the assistant and its tests offline. The labelled questions were split into dev and test
and the test split was written before the parser's lexicon was tuned on dev.

Step four. The vectorised runs step eight environments inside the training process
(Stable-Baselines3's DummyVecEnv) and give each its own curriculum; with `n_steps` 256 an update
still sees 2,048 samples in minibatches of 256 for 10 epochs, so only collection changed. The
throughput benchmark pins the curriculum to its last stage, takes a 2,048-step warm-up that is
not timed and then times 8,192 rollout steps or three whole PPO iterations; each mode starts from
a fresh policy and environment. The terrain fix is the numba backend of the OpenSimplex package,
installed alongside it; nothing in this repo changed the noise itself, and a check shows the
height fields are identical. The ONNX export goes through the torch.export-based exporter
(opset 17) with a dynamic batch dimension. The runtime keeps a short history of measurements
and builds each policy input from the newest packet of every sensor group, or an older one when a
delay is injected; freshness is judged on simulator time so results do not depend on how fast the
machine is, while inference latency is real wall time. Gravity compensation is an exact rotation
of the late gravity vector by the late gyro rate over the delay (Rodrigues' formula). Latency
quantiles come from a DDSketch with 1% relative accuracy over 2,000 calls after 200 warm-up calls,
one thread. Drift is the mean absolute z-score of each observation block against the normaliser
frozen in the export.

Step six. Quaternions are (w, x, y, z) throughout; SciPy's (x, y, z, w) appears only inside
`motion/quat.py`. BVH channels are read in their listed order as intrinsic rotations (R = Rz Ry
Rx for `Zrotation Yrotation Xrotation`), and the CMU unit is 1/0.45 inch (0.05644 m). The Y-up
to Z-up change is the proper rotation (x, y, z) -> (z, x, y), applied to offsets and positions
and as a conjugation to every rotation. The IK step solves (JᵀJ + 1e-4 I) dv = Jᵀe over the 35
velocity dofs with the step capped at 0.3 rad per dof, 30 iterations per frame (100 on the
first), and integrates with `mj_integratePos`; it runs at 14.7 ms per frame on one x86_64 core
(5.8 ms without the collision rows). Velocities for inverse dynamics are central differences of
the 30 Hz trajectory through `mj_differentiatePos`, accelerations a gradient of those. Sole
rectangles for the support check are 0.18 m x 0.07 m around each ankle-roll frame, an
approximation of the G1 foot.

Step seven. Physics runs at 2 ms with the implicitfast integrator, elliptic friction cones,
`impratio` 10 and 10 noslip iterations; control runs at 20 ms, and position targets ramp
linearly across the ten substeps. The gravity offset is `mj_rne` at the current pose with zero
velocity and acceleration, divided by each actuator's kp (500). The pelvis assist is
F = 3000 (p* - p) - 300 v and tau = 600 e_R - 60 w, scaled down to a norm of at most cap x m g
and cap x 100 N m, recomputed every physics step and applied through `xfrc_applied`. Each palm
pad is four spheres (radius 1 cm, 5 cm apart in both directions, solref 0.02, solimp 0.3 to
0.9 over 6 mm), with surfaces 0.049 m from the palm site, 4 mm proud of the asset's thumb box.
The grip loop integrates 2e-3 m per N s of force error into each palm's squeeze depth (bounded
to -1 to +3 cm); the level hold integrates 2 rad/s per radian of box pitch (bounded to 0.6 rad).
Sensing noise per step: 0.01 rad IMU tilt plus a 0.01 rad per-episode bias, 5 mm on the pelvis
position, 4 mm on the box position, 1.5 N on hand forces. Arm IK runs at most 40 iterations per
control step from the previous solution, with a 0.3 first-order filter on its output. The
closed-choice parser scores each answer by its mean token log-probability after the prompt
(the prompt's key-value cache is computed once), minus the same score after a content-free
request ("N/A") when calibrated. The JSON parser decodes greedily for at most 64 tokens and
accepts only one object whose values come from the allowed sets.

Step eight. The learner's observation has 79 values: phase one-hot (9) and progress, palm-to-
waypoint vectors in the heading frame (6), palms relative to the sensed box in the box frame (6),
box position relative to the pelvis (3), box pitch and roll (2), box height above the source
table, the placement target (3), both hand forces over 50 N, arm joint angles normalised about
the ready pose (14) and their velocities x 0.1 (14), torso pitch and roll, pelvis planar
velocity and the previous action (14). An action of 0 is the ready posture and +-1 is half the
joint range (capped at 1.5 rad), clipped to the limits, then filtered and gravity-compensated
like the expert's targets. Reward per step: reach exp(-10 d) on the mean palm-to-waypoint
distance, grasp 1 when the weaker hand's force is 10-80 N, lift up to 1 at 10 cm of clearance,
place exp(-10 e) on the box's distance from the target, release 1 with the hands off, balance
-(tilt^2 + assist fraction), locomotion -pelvis error, tracking exp(-0.5 |q - q_ref|^2) on the 14
arm joints, energy -mean squared normalised actuator force, contact -1 for robot-table and -0.5
for arm-box contact, limits -fraction of clipped targets, with weights 1, 1, 1, 1, 1, 0.5, 0.5,
0.5, 0.1, 0.5, 0.1, and +10 for stage success, -5 for a fall or a drop. Success is never read
from the reward. PPO: 4,096-step rollouts, 5 epochs of 512-sample minibatches, gamma 0.99,
lambda 0.95, clip 0.2, gradient norm 0.5, separate 256-256 tanh actor and critic, KL-adaptive
learning rate (target 0.02, x1.5 or /1.5, bounds 1e-5 to 1e-3), initial action std 0.61 (from
scratch) or 0.22 (BC-initialised, after three critic-only updates). BC: mean squared error on
the normalised expert targets, 30 epochs, Adam 1e-3, batch 1,024. DAgger: BC start, eight
iterations of 25,000 learner steps (the expert acts half the time in the first), every visited
state labelled with the expert's arm IK targets (its grip and level integrators keep running on
the learner's states), refit warm-started for 8 epochs on the aggregated set. Box contact
priority: the box geom has priority 1, so its friction is used for every box contact.

## Testing

```bash
ruff check src tests scripts && ruff format --check src tests scripts
pytest --cov=robot_learning
```

309 tests, 91% line coverage (one skips on machines without EGL, one when the G1 asset has not
been fetched). The MCP sweep tests train real tiny runs through the tools, so the suite takes a
few minutes on a 2-core CPU. Step one's tests cover the schema and
actuator map, seeded determinism, every safety stop condition and its latching, the hardware
gate, ledger guards, telemetry merges, each health rule firing and staying quiet, bootstrap
intervals, the full train, resume, evaluate, reload-parity, benchmark and dashboard loop, and
regressions for both training-loop bugs. Step two adds the HomeStride observation contract
(torso height must not be in it), the per-action joint check, reward-term logging, command
schedules and pushes, terrain, curriculum promotions across a resume, every scenario's success
rule, each reward-hacking flag, the switcher, the MCP tool guardrails, both sweeps run to the end
and resumed, and the step-two report. Step three adds draws landing inside the training ranges
and outside them for the held-out bands, consistent mass and inertia after every draw, friction
scaling every geom, reproducible per-body jitter, the actuator lag, sensor delay that never
delays the command, noise that never touches the command or contacts, episode replay from the
recorded dynamics, a nominal env matching the plain one bit for bit, the KL rule's shrink, grow
and clamp cases, the step-two config hash staying put, a randomised KL-adaptive run that pauses,
resumes with its saved rate and logs every episode's dynamics, dropping telemetry rows from a lost
session, paired seeds in the dynamics suites, identification recovering friction and lag while
the gantry stays blind to friction and payload, the timestep check, the analyst's Holm
correction and support rule, every validator rejection (DDL, two statements, unknown column or
table, unparsable text), refusals, the grounded parser beating the keyword one on the dev split,
the analysis database build and the step-three report on synthetic run folders. Step four
adds the old config hashes staying put, per-env curriculum budgets, a vectorised tiny run with
one curriculum per environment, a fine-tune that starts exactly where its source ended, ONNX
parity on a tiny policy including saturated inputs, the export CLI failing on a parity breach,
the checksum loader refusing a changed file, replay reproducing the evaluated episode, the
observation pipeline (exact delays, compensation, gravity rotation), the runtime matching the
evaluator step for step, the freshness guard, the incident CLI, every monitoring rule quiet and
firing, the Prometheus file, the dashboard frames and snapshot, the throughput benchmark end to
end and the step-four report on synthetic run folders. Step five adds the kinematic variants
keeping the documented layout and every body mass, FK equal to the full asset when it is
present, NumPy FK against MuJoCo, the quaternion convention against pytransform3d, Pinocchio
agreeing only after the quaternion reorder, mirror symmetry at the stand pose, Jacobians against
finite differences, an arm round trip that stays inside the limits and leaves other joints
alone, `unreachable` on a far target, bounded steps at the wrist singularity, orientation-only
targets, chain extraction, the hands-keyframe finding, rst and markdown chunking with docutils,
the identifier tokeniser, reciprocal-rank fusion, the keyword baseline missing a paraphrase the
assistant finds, extractive cited answers and the "could not find" path, the structured lookup,
the evaluation on a small corpus, the frozen question file, the assistant CLI and the step-five
report. Step six adds the episode schema round trip, shape and metadata errors, the content hash
catching an edited file and the 0.9 migration, the BVH reader against hand-worked poses and
against an independent reader (bvhio), the Y-up to Z-up conversion, the AMASS reader's gate and
its FK against plain SMPL kinematics, the validator staying quiet on every scripted motion and
firing on each planted corruption, sign flips not counting as errors, gap and spike repair,
fuzzy renames, left/right swaps, slerp against the closed form and component lerp failing on a
sign flip, mirroring and the split-before-augment leakage check, the workbench guardrails, all
cleaning arms on planted variants, the targets' scaling and floor height, stance detection, IK
tracking inside the limits, the stance lock holding a planted foot, collision rows pushing a
hand out of the torso, segment distances against python-fcl, the standing pose passing the
support check, the whole prepare pipeline on scripted stand-in clips (ingest, bench, retarget,
augment, overlay) and the step-six report. Step seven adds the scene (bands and seeds, the
clamped keyframe, collision masks, hand geoms, a resting box, velocity-free gravity offsets,
the assist cap, the target ramp, the weld engaging without moving the box), the expert (plan
order, step lengths and feet never crossing, placement clearance, the weight shift, one full
assisted dev episode with its event order, a fall without assist, stand and walk episodes,
demonstration round trip and tamper check, the cap rule), the parsers (label loading and
validation, the rules on every dev request and on edge cases, the stub backends, strict JSON
reading, calibration and the hybrid with a fake scoring backend, the validator and gate,
metrics and McNemar on toy predictions, a stub run writing its report) and the report helpers.
Step eight adds a recorded pool entry with a snapshot at every phase start, resets that restore
the recorded state exactly, the ready arms failing the reach stage with every reward term
logged, the action scaling round trip, the tracking term, the human-clip warp, the leg residual,
the curriculum's earned and forced promotions and rehearsal, the running normaliser against
NumPy, BC fitting with exact reload parity, tiny PPO (with tracking and critic warm-up), a PPO run
paused and resumed, BC then PPO with leg rows, tiny DAgger, cached evaluation rows, the
fail-closed parser, the pick-place plan and retreat keys, the box contact priority, the
hand-margin default, and the whole step-eight report on a fake run tree (tables, curves, gate
rule, rliable, DuckDB tracking, the TensorBoard read-back and all five charts).
CI runs lint and tests on every push and pull request; on `main` it also runs the smoke checks,
a 4,096-step PPO run, reload parity, the baselines and the report, then a 1,024-step HomeStride
run with its scenario evaluation, exports that run to ONNX, replays it through the ONNX
backend, probes it and runs a two-mode throughput measurement, fetches the pinned G1 asset,
MuJoCo docs and embedding table, runs the quick kinematics suite and the retrieval test split,
fetches the CMU clips, cleans them with the agent team, runs a 40-variant cleaning benchmark and
retargets the test clips, runs two dev carry scenarios at every assist cap, records two
demonstrations, renders the contact sheet, fetches the pinned language model and scores the
rules, calibrated choices and hybrid on the dev requests, reruns the fixed expert on two
scenarios, records a two-scenario pool, trains CI-sized BC, PPO and DAgger runs, evaluates them
against the expert, runs the fail-closed parser study, and uploads all of it as an artifact.

## Credits

The Humanoid model and environment come from Gymnasium (Farama Foundation, MIT), simulated with
MuJoCo (Apache-2.0). PPO is from Stable-Baselines3 (MIT). The MCP server and client use FastMCP
(Apache-2.0) and the terrain uses OpenSimplex (MIT). Step three adds SciPy (BSD-3-Clause), lmfit
(BSD-3-Clause), SALib (MIT), statsmodels (BSD-3-Clause), sqlglot (MIT) and sqlparse
(BSD-3-Clause). Step four adds numba (BSD-2-Clause), ONNX (Apache-2.0), onnxscript (MIT), ONNX
Runtime (MIT), DDSketch (Apache-2.0) and prometheus_client (Apache-2.0). Step five uses the
Unitree G1 description from MuJoCo Menagerie (BSD-3-Clause, copyright Unitree Robotics, pinned
at commit 79a68d43), the MuJoCo documentation at tag 3.17.0 (Apache-2.0) as retrieval text, the
potion-base-8M static embeddings by MinishLab (MIT), Pinocchio (BSD-2-Clause), pytransform3d
(BSD-3-Clause), rank-bm25 (Apache-2.0), FAISS (MIT) and docutils. Step six uses 41 clips of
the CMU Graphics Lab Motion Capture Database (http://mocap.cs.cmu.edu; the database was created
with funding from NSF EIA-0196217; free to use, not to be resold) in the BVH conversion by Bruce
Hahne, fetched from the GitHub mirror `una-dinosauria/cmu-mocap` at commit 09a07f54 and never
committed, plus h5py (BSD-3-Clause), jsonschema (MIT), bvhio and python-fcl (BSD-3-Clause) for
cross-checks. Step seven uses SmolLM2-135M-Instruct by the Hugging Face SmolLM team (Apache-2.0),
as a Q8_0 GGUF from the GitHub mirror `HackNetAyush/smollm2-135M-instruct-gguf-q8` at commit
fbee32dd (SHA-256 pinned, never committed), read through transformers (Apache-2.0), gguf (MIT)
and accelerate (Apache-2.0). Contextual calibration follows Zhao et al., "Calibrate Before Use:
Improving Few-Shot Performance of Language Models" (ICML 2021). Step eight adds TensorBoard
(Apache-2.0), tbparse (Apache-2.0) and rliable (Apache-2.0); the learning comparison follows PPO
(Schulman et al., arXiv 1707.06347), DeepMimic (Peng et al., SIGGRAPH 2018) for the tracking
reward and reference-state initialisation, DAgger (Ross et al., AISTATS 2011), and Agarwal et
al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice" (NeurIPS 2021) for
the IQM and probability-of-improvement statistics. Full list in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT, see [LICENSE](LICENSE). Copyright Ranjith Guggilla.

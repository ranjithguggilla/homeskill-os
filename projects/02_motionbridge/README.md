# MotionBridge: retargeting and whole-body loco-manipulation

MotionBridge is the second module of HomeSkill OS. The question: do dynamically feasible human
motion references and imitation cut the RL steps needed for pick-carry-place on a humanoid,
while it keeps its balance when the object's mass and placement change? It runs on the Unitree
G1 model from MuJoCo Menagerie, pinned at one commit (see `THIRD_PARTY_NOTICES.md`).

```bash
python -m robot_learning.motion.asset fetch && python -m robot_learning.motion.asset sheet
python -m robot_learning.motion.checks run
python -m robot_learning.assistant.evaluate ask "which axis does left_elbow_joint turn about?"
python -m robot_learning.motion.cmu fetch && python -m robot_learning.motion.prepare ingest
python -m robot_learning.motion.prepare retarget --split test
```

The model sheets in this folder are generated from the compiled model and are the reference for
frames, units, joint order, limits and actuator semantics:
[G1_MODEL.md](G1_MODEL.md) (29 actuated joints) and [G1_HANDS_MODEL.md](G1_HANDS_MODEL.md)
(43, with two three-finger hands).

## Milestones

| Step | Content | Status |
|---|---|---|
| 5 | G1 asset pinned and documented, FK checked against MuJoCo and Pinocchio, finite-difference Jacobians, damped least-squares IK with limits and honest status, round trips, singular and unreachable targets, skeleton figure; retrieval assistant over the asset, MuJoCo docs and project notes | benchmarked (S0) |
| 6 | Versioned motion episode schema, validation, resampling, naive vs constrained retargeting, agent-team cleaning vs a scripted pipeline | benchmarked (S0, S1) |
| 7 | Household carry environment with modelled grasp contact, scripted expert, task requests to validated phase plans | benchmarked (S0, S1, S2) |
| 8 | PPO, DeepMimic-style tracking, BC, BC + PPO, DAgger at matched steps over a frozen low level; experiment tracking and sample-efficiency monitoring; carried expert fixes, fail-closed parser, hand clearance | benchmarked (S0, S1, S2) |
| 9 | Sensing, held-out payloads and friction, 50-trial evaluations, failure triage | planned |
| 10 | C++ runtime with ONNX Runtime, mock stop transitions, ROS 2 bridge, technical report | planned |

## Step-five numbers (tier S0)

| Check | Result |
|---|---|
| FK, NumPy vs MuJoCo vs Pinocchio, 500 random poses | worst 1.3e-15 m |
| Jacobians vs central finite differences | worst 5.2e-10 |
| IK round trips with restarts: arm / leg / whole body / floating base | 100% / 100% / 80% / 95% |
| IK tracking of smooth motions: fixed pelvis / floating base | 97.0% / 98.5% of 600 frames |
| Unreachable targets reported as unreachable | 150 of 150 (and 150 of 150 reachable converged) |
| Retrieval MRR@10 on 68 frozen questions, assistant vs BM25 | 0.684 vs 0.497 |

## Step-six numbers (tiers S0 and S1)

| Check | Result |
|---|---|
| Resampling, 120 -> 50 Hz against the closed form: slerp / component lerp / Euler lerp | 0.43 / 4.02 / 144.0 deg worst |
| Cleaning, 240 corrupted held-out variants: agent team / same-repair script / scripted | 240 / 208 / 159 correct |
| Retargeting, 16 held-out clips: IK / naive | 14 / 1 retargetable; wrist 0.09 / 6.88 cm; drift 0.07 / 3.47 cm |
| Dynamically feasible frames: IK / naive | 73.5% / 51.3% |

## Step-seven numbers (tiers S0, S1 and S2)

| Measurement | Value |
|---|---|
| Scripted expert, 50 nominal scenarios, assist cap 0.25 / 0.15 / 0 | 41 / 0 / 0 successes |
| Same expert, held-out band, cap 0.25 / 1.0 | 11 / 7 of 50 |
| Paired ablation, no target ramp | -37 points [-57, -17] on 30 scenarios |
| Demonstrations recorded / valid / labelled steps | 60 / 42 / 75,792 |
| G1 stand 10 s unassisted / walk unassisted, 150 episodes each | 150 / 0 |
| Requests, 80 test: rules / model JSON / model choices / hybrid exact | 59 / 26 / 24 / 58 |
| Unsafe executions (of 36): rules / hybrid | 9 / 17 |
| Executed in simulation and completed (of 44): rules / gold labels | 36 / 39 |

## Step-eight numbers (tiers S0, S1 and S2)

| Measure | Value |
|---|---|
| Expert, nominal at cap 0.25: step-seven settings / retreat fix / both fixes | 41 / 48 / 45 of 50 |
| Expert, held-out at cap 0.25 with box friction in the grip | 1 of 50 (was 11) |
| Learners, 5 seeds x 200k steps, dev reach (of 95): PPO / PPO+tracking / BC / BC then PPO / DAgger | 0 / 7 / 3 / 12 / 57 |
| Same, stand with a lifted box (of 95) | 1 / 0 / 1 / 1 / 54 |
| Same, full task at cap 0.25 (of 250) | 0 / 0 / 0 / 0 / 6 |
| rliable IQM over seeds x tasks: PPO / DAgger | 0.0 / 0.248 [0.163, 0.330] |
| Seeds reaching 0.25 mean dev stage success: PPO / DAgger | 1 of 5 / 5 of 5 (about 50k steps on four) |
| Fail-closed parser on layouts E, F: unsafe (of 25) / missed (of 15) | 1 / 7 (rules: 17 / 0) |
| Hand clearance 5 cm: test clips retargetable | 16 of 16 (was 14) |

## Gates (measured from step six on)

| Gate | Target | Status |
|---|---|---|
| Retargeting | median wrist error at most 5 cm on held-out clips, with p95 and rejection rate | met: 0.09 cm, p95 0.44 cm, 2 of 16 clips rejected |
| Foot drift | less planted-foot drift than naive joint mapping | met: 0.07 vs 3.47 cm median, paired -4.6 cm [-7.4, -2.0] |
| Full task | at least 70% nominal success over 50 trials per final seed | missed: best learner DAgger 6/250 (best seed 3/50) at cap 0.25; scripted expert 88% with the assist, 0% without |
| Imitation | at least 20% fewer RL steps to the same success than PPO alone | met by DAgger only (5/5 seeds, environment steps with expert queries); tracking reward and BC then PPO 0/5 |
| Robustness | at least 50% success under unseen mass, friction and pose | baseline: expert 1/50 with the 0.25 assist once box friction reaches the grip (step nine) |
| Runtime | p99 under budget, every mock stop transition verified | not yet measured |

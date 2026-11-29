# MotionBridge: retargeting and whole-body loco-manipulation

MotionBridge is the second module of HomeSkill OS. The question: do dynamically feasible human
motion references and imitation cut the RL steps needed for pick-carry-place on a humanoid,
while it keeps its balance when the object's mass and placement change? It runs on the Unitree
G1 model from MuJoCo Menagerie, pinned at one commit (see `THIRD_PARTY_NOTICES.md`).

```bash
python -m robot_learning.motion.asset fetch && python -m robot_learning.motion.asset sheet
python -m robot_learning.motion.checks run
python -m robot_learning.assistant.evaluate ask "which axis does left_elbow_joint turn about?"
```

The model sheets in this folder are generated from the compiled model and are the reference for
frames, units, joint order, limits and actuator semantics:
[G1_MODEL.md](G1_MODEL.md) (29 actuated joints) and [G1_HANDS_MODEL.md](G1_HANDS_MODEL.md)
(43, with two three-finger hands).

## Milestones

| Step | Content | Status |
|---|---|---|
| 5 | G1 asset pinned and documented, FK checked against MuJoCo and Pinocchio, finite-difference Jacobians, damped least-squares IK with limits and honest status, round trips, singular and unreachable targets, skeleton figure; retrieval assistant over the asset, MuJoCo docs and project notes | benchmarked (S0) |
| 6 | Versioned motion episode schema, validation, resampling, naive vs constrained retargeting, agent-team cleaning vs a scripted pipeline | planned |
| 7 | Household carry environment with modelled grasp contact, scripted expert, task requests to validated phase plans | planned |
| 8 | PPO, DeepMimic-style tracking, BC, BC + PPO, DAgger at matched RL steps; experiment tracking | planned |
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

## Gates (measured from step six on)

| Gate | Target | Status |
|---|---|---|
| Retargeting | median wrist error at most 5 cm on held-out clips, with p95 and rejection rate | not yet measured |
| Foot drift | less planted-foot drift than naive joint mapping | not yet measured |
| Full task | at least 70% nominal success over 50 trials per final seed | not yet measured |
| Imitation | at least 20% fewer RL steps to the same success than PPO alone | not yet measured |
| Robustness | at least 50% success under unseen mass, friction and pose | not yet measured |
| Runtime | p99 under budget, every mock stop transition verified | not yet measured |

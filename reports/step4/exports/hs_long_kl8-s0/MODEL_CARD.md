# Model card: hs_long_kl8-s0

Exported HomeStride locomotion policy for the Gymnasium Humanoid-v5 body in MuJoCo. Simulation
only: validation tiers S0 to S2 at most. Not tested on any physical robot (S4 and S5: not
tested). Never send these actions to hardware without the gated backend and the checklist in
HARDWARE_TESTING.md.

## What it is

- Actor of a PPO policy (hs_long_kl8), 3,686,400 environment steps, seed 0.
- Input: 64 deployable observations, float32, batch first, raw (normalisation is inside the
  graph). Layout: command 2, projected_gravity 3, base_ang_vel 3, base_lin_vel 3, joint_pos 17, joint_vel 17, prev_action 17, foot_contact 2.
- Output: 17 actions in [-1, 1], Humanoid-v5 actuator order, scaled by 0.4 to the
  motor control range. One action every 15 ms.
- File: `policy.onnx`, opset 17, 349,624 bytes, sha256 `bc3bd2a102d4fc306e585b1175a54fb844ef440c7a3a7c283a075ccf9b677300`.
- Frozen observation normalisation: mean and variance from training, eps 1e-08, clip 10.0
  (sha256 `a4eabd7afc3b33f7`).

## Parity

PyTorch vs ONNX Runtime on 5,001 observations from closed-loop held-out episodes: max
absolute action difference 8.34e-07 (gate 1e-4, passed).

## Held-out results (S1, nominal dynamics, 30 episodes per scenario)

| Scenario | Episodes | Success | Mean upright s |
|---|---|---|---|
| stand | 30 | 30 (100%) | 15.00 |
| walk_0.5 | 30 | 30 (100%) | 10.00 |
| walk_1.0 | 30 | 30 (100%) | 10.00 |
| run_1.5 | 30 | 0 (0%) | 10.00 |
| transitions | 30 | 30 (100%) | 15.00 |
| stop | 30 | 18 (60%) | 10.00 |
| turn | 30 | 0 (0%) | 10.00 |
| push_stand | 30 | 6 (20%) | 4.26 |
| push_walk | 30 | 7 (23%) | 4.43 |

## Intended use and limits

Research and benchmarking of humanoid locomotion learning in simulation. The body has sphere
feet and no ankles; behaviour does not transfer to any real robot as is. Known weaknesses:
sensor delay (one 15 ms step on every sensor cut stand plus walk success from 76% to 16% over the
five final seeds, two steps to 0%; see reports/step4/INCIDENT_sensor_delay.md), pushes, and
dynamics outside the nominal model. Commands outside 0 to 1.5 m/s forward and +-0.5 rad/s yaw
were never trained.

# Model card: hs_long_kl8-s4

Exported HomeStride locomotion policy for the Gymnasium Humanoid-v5 body in MuJoCo. Simulation
only: validation tiers S0 to S2 at most. Not tested on any physical robot (S4 and S5: not
tested). Never send these actions to hardware without the gated backend and the checklist in
HARDWARE_TESTING.md.

## What it is

- Actor of a PPO policy (hs_long_kl8), 3,686,400 environment steps, seed 4.
- Input: 64 deployable observations, float32, batch first, raw (normalisation is inside the
  graph). Layout: command 2, projected_gravity 3, base_ang_vel 3, base_lin_vel 3, joint_pos 17, joint_vel 17, prev_action 17, foot_contact 2.
- Output: 17 actions in [-1, 1], Humanoid-v5 actuator order, scaled by 0.4 to the
  motor control range. One action every 15 ms.
- File: `policy.onnx`, opset 17, 349,646 bytes, sha256 `02d601e4566e281e81b4f5f139b770abfdd29c7edfd00ce1d22e05b0b82d90e4`.
- Frozen observation normalisation: mean and variance from training, eps 1e-08, clip 10.0
  (sha256 `7bae16f92fd4b733`).

## Parity

PyTorch vs ONNX Runtime on 5,001 observations from closed-loop held-out episodes: max
absolute action difference 1.13e-06 (gate 1e-4, passed).

## Held-out results (S1, nominal dynamics, 30 episodes per scenario)

| Scenario | Episodes | Success | Mean upright s |
|---|---|---|---|
| stand | 30 | 30 (100%) | 15.00 |
| walk_0.5 | 30 | 30 (100%) | 10.00 |
| walk_1.0 | 30 | 0 (0%) | 10.00 |
| run_1.5 | 30 | 0 (0%) | 9.25 |
| transitions | 30 | 0 (0%) | 15.00 |
| stop | 30 | 0 (0%) | 10.00 |
| turn | 30 | 0 (0%) | 10.00 |
| push_stand | 30 | 1 (3%) | 3.87 |
| push_walk | 30 | 2 (7%) | 3.91 |

## Intended use and limits

Research and benchmarking of humanoid locomotion learning in simulation. The body has sphere
feet and no ankles; behaviour does not transfer to any real robot as is. Known weaknesses:
sensor delay (one 15 ms step on every sensor cut stand plus walk success from 76% to 16% over the
five final seeds, two steps to 0%; see reports/step4/INCIDENT_sensor_delay.md), pushes, and
dynamics outside the nominal model. Commands outside 0 to 1.5 m/s forward and +-0.5 rad/s yaw
were never trained.

# Hardware testing

Everything in this repository is trained and measured in simulation. If you own a compatible
humanoid and a safe place to test it, results from real hardware are welcome, and they will be
listed here as community S4 results, marked unverified until someone reproduces them.

Please read all of this before plugging anything in. A humanoid that falls can break itself, its
surroundings and the people near it.

## What exists today

- `robot_learning.envs.backend.HardwareBackend` is the single entry point for a real robot. It
  refuses to start unless it is constructed with `enable=True`, a safety checklist file in which
  every item is ticked, and a transport object you write for your robot (`read_observation()`
  and `damp()` at minimum).
- `SafetyMonitor` runs the stop conditions on every control step and latches once tripped:
  stale telemetry, invalid (non-finite or empty) observations, invalid or out-of-range actions,
  torso below the minimum height, missed control deadlines (three in a row by default) and lost
  communication. Every one of these is exercised in simulation by `tests/test_backend.py`.
- The policies published so far are trained on the Gymnasium Humanoid-v5 body, which is not a
  real robot. They are not meant to be deployed on hardware. Policies for the Unitree G1 model
  arrive in the loco-manipulation module; until then, hardware testing means testing the stop
  logic and the transport, not a learned gait.

## Required safety setup

1. A qualified operator who knows the robot and stays at the controls for the whole session.
2. A written risk assessment for the space and the test.
3. The manufacturer's joint, torque, speed and temperature limits configured in the robot's own
   firmware, not only in this code.
4. A physical emergency stop within the operator's reach, tested before every session.
5. An exclusion zone with a clear boundary, larger than the robot's reach plus a fall radius.
6. A gantry, harness or support frame for every test that can end in a fall.
7. Staged, low-energy tests first: damped joints, then single joints at reduced gains, then
   standing on the support frame, before anything else.
8. No children, pets or bystanders in the room.

## Test protocol

1. Copy `configs/hardware_checklist.example.md` to a private file, work through it
   with the robot powered off, and tick each item only when it is true.
2. Run the stop-condition drills with the robot suspended: unplug the telemetry link (expect
   `lost_communication`), feed a NaN observation from your transport (expect
   `invalid_observation`), and command an action outside the limits (expect `limit_violation`).
   Each must end in `damp()` within one control period.
3. Only after all drills pass, run a policy on the support frame with reduced action scaling.
4. Record everything: the transport log, the checklist, a video and the stop events.

Checklist template (save it as your own file and tick it):

```
- [ ] qualified operator present for the whole session
- [ ] risk assessment written and signed
- [ ] manufacturer limits set in firmware
- [ ] physical e-stop tested today
- [ ] exclusion zone marked and clear
- [ ] support frame or harness attached
- [ ] no children, pets or bystanders present
- [ ] stop-condition drills passed with the robot suspended
```

## Submitting results

Open an issue titled `[hardware] <robot model> <what you tested>` with: robot model and firmware
version, the commit hash you ran, your transport code or a link to it, the ticked checklist, the
stop-condition drill log, the episode logs and a short video. Results go into PROGRESS.md as
community S4, unverified, until they are reproduced on a second robot.

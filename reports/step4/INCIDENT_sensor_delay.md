# Incident report: one control step of sensor delay takes the final policies down

Validation tier S3 (software-in-the-loop on mocked simulator time). Physical tiers S4 and S5:
not tested. Every number below comes from `reports/step4/summary.json` (section `incident`) and
`reports/step4/incident/all_rows.csv`.

## Summary

The five final HomeStride policies (`hs_long_kl8-s0` to `-s4`) stand and walk well on nominal
dynamics, so I ran them through the exported runtime with a deliberately injected sensor
delay. One control step (15 ms) of delay on every sensor cut pooled success on the held-out
stand and walk_0.5 episodes from 76.3% to 16.3%; two steps (30 ms) cut it to 0 of 300. The joint
encoders are the group that matters: delaying only them drops success to 31.7%, while delaying
any one of the other groups costs at most 4 points. Joint-position extrapolation and IMU
rotation (the compensation written for this incident) raise success at 15 ms from 16.3% to
28.7%, which passes the adoption rule written before the fix runs, but only two of the five
seeds gain and one loses. The freshness guard turns every delayed episode into a controlled
stop (300 of 300) instead of a fall. A delay-randomised fine-tune of one seed did not fix it.

## What was injected

`deploy/runtime.py` assembles the policy input the way a robot runtime would: each sensor group
(IMU = projected gravity and gyro, the base velocity estimate, joint positions and velocities,
foot switches) arrives as a time-stamped packet, and the pipeline can hold any group back by
whole control steps. The command and the previous action come from the runtime itself and are
never delayed. The policy is the ONNX export (`load_bundle` refuses a file whose checksum does
not match its bundle). Each condition runs the evaluator's own held-out seeds: 30 stand and 30
walk_0.5 episodes per seed, 60 per seed and 300 per condition.

## Reproduce

| Delay on every sensor | Episodes | Success | Falls |
|---|---|---|---|
| 0 ms | 300 | 76.3% [71.3, 81.0] | 49 |
| 15 ms | 300 | 16.3% [12.3, 20.7] | 262 |
| 30 ms | 300 | 0.0% | 300 |
| 45 ms | 300 | 0.0% | 300 |

The delay-free row has the same success rate as the PyTorch evaluator on the same episodes for
four seeds (100%, 95%, 68.3% and 100% on stand plus walk_0.5) and is 6.7 points lower for seed 3 (18.3%
against 25.0%): the ONNX graph differs from PyTorch by at most 1.2e-6 per action, and over 15 s
of contact-rich walking that is enough to send a fragile policy down a different path. The
`closed_loop` monitoring rule allows 10 points and stayed quiet.

## Isolate

| Condition at 15 ms | Success |
|---|---|
| only the IMU late | 78.3% |
| only the velocity estimate late | 77.0% |
| only the foot switches late | 72.3% |
| only the joint encoders late | 31.7% |
| everything late except the IMU | 15.7% |
| everything late except the velocity estimate | 21.3% |
| everything late except the foot switches | 15.7% |
| everything late except the joint encoders | 67.3% |

Both directions point at the joints. With fresh joints and everything else late, the policies
keep 67.3% of their success; with only the joints late they keep 31.7%. One oddity worth
recording: seed 3, the one policy the reward-hacking check flags for ignoring the walk command,
walks its walk_0.5 episodes when only the IMU is late (28 of 30) and does not walk them with no
delay (0 of 30). I read that as a fragile policy rather than a benefit of delay.

## Fix attempts

1. Compensation (`ObservationPipeline(compensate=True)`): a late joint position is moved forward
   by its late velocity times the delay, and a late gravity direction is rotated forward with the
   late gyro (exact rotation, tested against dg/dt = -w x g). Adoption rule, written before the
   runs: adopt if success at the injected delay rises by at least 10 points and success at zero
   delay drops by at most 2. Result: 16.3% to 28.7% (+12.3 points), no cost at zero delay
   (76.3% both ways). Adopted under the rule. Per seed it is mixed: seed 0 +23 points, seed 2
   +55, seeds 1 and 3 unchanged at 0, seed 4 down 17. It is a runtime option, not a cure.
2. Freshness guard: the safety monitor's maximum observation age set to half a control step.
   Success is 0% by construction, but all 300 episodes end in a controlled stop on the first stale
   packet instead of 262 falls. This is the change I would actually ship for hardware: a robot
   that stops is recoverable, one that falls may not be.
3. Delay-randomised fine-tune (`configs/cpu/hs_long_delay_ft.yaml`, seed 1 only, 409,600 more
   steps with the delay drawn from 0 or 1 step): stand plus walk_0.5 success went to 50.0% with no
   delay (stand collapsed from 27 of 30 to 0 of 30) and 1.7% at 15 ms. Training episodes with the
   delay rose from about 190 to 260 control steps over the fine-tune, so it was learning, slowly,
   at a large price on nominal standing. Not adopted.

## Regression tests

`tests/test_step4_runtime_monitor.py`: the pipeline delays exactly the named group by exactly k
steps and nothing else; joint compensation is exact for constant velocity; gravity rotation
matches the kinematic equation and keeps unit length; a delay-free runtime episode equals the
evaluator's episode step for step; the freshness guard stops on the first stale tick with
`stale_telemetry` and never reports a fall. `tests/test_step4_train_export.py` runs the incident
CLI end to end on a tiny exported policy, including the guard.

## What changes next

The policies were trained with perfectly fresh observations and the joint encoders are their
weak point. The randomised arm of step three included the delay but at a quarter of the budget
that made the final policies work. MotionBridge's sensing step (time synchronisation, estimators,
masks) is where this gets a training-side answer: delay and encoder noise randomised from the
start of a long run, not bolted on in a short fine-tune.

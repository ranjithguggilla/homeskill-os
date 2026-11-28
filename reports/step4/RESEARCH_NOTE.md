# HomeStride research note: what four steps of humanoid locomotion learning showed

Simulation only (tiers S0 to S3). No physical robot was used; S4 and S5 are not tested. All
numbers come from `metrics.json` (blocks `homestride_step2` to `homestride_step4`) and
`reports/step4/summary.json`.

## Question

Can one command-conditioned PPO policy stand, walk and attempt running on a simulated humanoid,
keep doing it when physics and sensing change, and does vectorised rollout collection buy that
for less wall-clock time?

## Method in one paragraph

The body is Gymnasium's Humanoid-v5 in MuJoCo (17 torque-driven joints, sphere feet, no
ankles). HomeStride-v0 wraps it with a 64-value observation a real robot could measure, a
speed and yaw-rate command, ten logged reward terms, a five-stage curriculum and a height-field
floor. Training is PPO (Schulman et al., arXiv 1707.06347) from Stable-Baselines3 with a
KL-adaptive learning rate. Evaluation uses nine held-out command scenarios with written success
rules, 30 episodes per scenario and seed, seeds never used in training.

## PPO, spaces and the body

The action space is 17 continuous torques scaled to the motor range; PPO's Gaussian policy and
clipped objective handle it without trouble once the update size is controlled. Step two showed
the fixed learning rate losing its trust region as the action noise shrank (approx KL rising from
0.11 to about 1.0, tracking 1/std^2 with r = 0.95 to 0.97); step three's KL-adaptive rate held KL
near 0.03 and changed nothing on the task. The observation space is the harder design choice: no
torso height, no world position, no contact forces. That keeps the policy deployable and makes
the problem partially observed, which is part of why it took millions of steps.

## Hybrid dynamics

Walking is a hybrid system: contact sets switch at every footfall and the dynamics jump with
them. The Humanoid body makes this harsh, because sphere feet give a point contact with no
support polygon, so the robot cannot stand still in the static sense; it has to keep stepping.
That shows in the results: the final policies "stand" by stepping in place (0.09 m/s mean
forward speed on the stand scenario) and their pushed episodes fall 272 times out of 300.

## Sample budget was the bottleneck

At 921,600 steps every policy, with one environment or eight, fixed or adaptive learning rate,
nominal or randomised, fell at 1.7 to 1.9 s and succeeded at nothing. At 3,686,400 steps from
eight in-process environments, training episodes left the 2.25 s plateau between 1.2M and 1.9M
steps in every seed and ended near 13 s. On the held-out suite the five final seeds reach 10 s
in 113 of 150 stand episodes (75.3%), walk at 0.5 m/s within 0.25 m/s RMS in 120 of 150, at
1.0 m/s in 60 of 150, and run by the gait criterion in 0 of 150. They stay up 6.6 s longer
[6.45, 6.75] than the 921,600-step policies over 1,350 paired episodes. The seeds differ a lot:
two stand in every episode, one in 11 of 30, and one learned to ignore the walk command (the
reward-hacking check flags it at 0.49).

This matches the parallel-simulation line of work (Rudin et al., "Learning to Walk in Minutes
Using Massively Parallel Deep RL", CoRL 2021) at a much smaller scale: more samples, collected
cheaply, mattered more than any update-rule change I tried.

## Throughput

On the 4-core aarch64 VM, at the last curriculum stage with rendering off, whole PPO iterations
ran at 1,341 steps/s from one environment, 2,273 from eight in-process environments (1.69x) and
3,078 from eight subprocess environments (2.29x), medians of five repeats. The biggest single
speedup came from profiling, not vectorisation: generating the uneven-terrain height field took
0.5 s per reset in pure Python, and the JIT backend of the same noise library produces identical
values (max abs difference 0.0) 6.6x faster on rollout and 3.95x faster on whole iterations. On
the 2-core x86_64 machine the step-three runs had logged 122 steps/s; the same configuration
under the step-four code ran at 707.

## Reality gap

Step three's randomised training stayed up 0.32 s longer [0.28, 0.37] than nominal-only training
on held-out dynamics over five seeds, with no cost on nominal dynamics (+0.01 s, interval across
zero), but neither succeeded at anything, so the success gate reads no gain. The final policies
were trained on nominal dynamics only and show why that matters: 108 of 150 stand successes on
nominal dynamics, 46 with parameters drawn from the training ranges, 0 on the held-out bands
(1.1 s upright). Under the held-out bands three to six observation blocks per seed drift to 2 to 7
times their nominal mean |z|; the drift monitor's ratio rule catches that, while an absolute |z| > 3 rule
stayed quiet. Sensor delay is a sharper edge: one 15 ms step on every sensor cuts stand plus walk
success from 76% to 16%, and the joint encoders are the culprit (incident report).

## Limits of this benchmark

The body is a toy compared with any real humanoid: sphere feet, no ankles, idealised torque
actuators, a 15 ms control step, and no motor model beyond the first-order lag added in step
three. The command range is narrow (0 to 1.5 m/s, +-0.5 rad/s). Five seeds is the minimum the
plan allows and the seed-to-seed spread is large. The held-out scenarios are mine, written before
scoring but not drawn from any external benchmark. Wall-clock comparisons only hold within one
machine; the final seeds ran on two (three on the x86_64 machine, two on the VM) and are never
compared on time across them.

## Next experiment

Train from the start with sensing randomised (delay up to two steps, encoder noise) at the long
budget, on the Unitree G1 model with real feet and ankles that MotionBridge brings in. Measure
whether stand success survives a 15 ms delay, and keep the freshness guard either way.

## References

Schulman et al., Proximal Policy Optimization Algorithms, arXiv 1707.06347 (2017). Rudin et al.,
Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning, CoRL 2021.
Radosavovic et al., Real-world humanoid locomotion with reinforcement learning, Science Robotics
2024. Gymnasium Humanoid-v5 documentation; MuJoCo programming guide.

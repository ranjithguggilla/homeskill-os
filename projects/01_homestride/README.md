# HomeStride: unified humanoid mobility

HomeStride is the locomotion module of HomeSkill OS. The question it is built to answer: can one
command-conditioned PPO policy stand, walk and attempt running at commanded speeds, and keep
tracking well when physics and sensing change? And does vectorised rollout collection lower the
wall-clock cost at the same sample budget?

It runs on its own through the shared `robot_learning` package:

```bash
python -m robot_learning.smoke --video reports/smoke.mp4
python -m robot_learning.train --config configs/cpu/ppo_humanoid.yaml --seed 0
python -m robot_learning.evaluate --run ppo_cpu-s0 --suite nominal --check-reload
python -m robot_learning.benchmark --suite nominal
# step two
python -m robot_learning.train --config configs/cpu/hs_unified.yaml --seed 0
python -m robot_learning.evaluate --run hs_unified-s0 --suite heldout
python -m robot_learning.agents.sweep --kind agent --parallel 2
# step four
python -m robot_learning.train --config configs/cpu/hs_long_kl8.yaml --seed 0
python -m robot_learning.export --run hs_long_kl8-s0 --format onnx
python -m robot_learning.replay --run hs_long_kl8-s0 --scenario walk_0.5 --backend onnx
python -m robot_learning.throughput run --config configs/cpu/hs_unified_kl.yaml --repeats 5
```

## Milestones

| Step | Content | Status |
|---|---|---|
| 1 | Smoke runner, schema checks, PPO baseline with the stock reward, random / zero / PD baselines, ledger, DuckDB telemetry and dashboard | benchmarked (S1) |
| 2 | Command-conditioned environment and reward, curriculum, unified vs separate policies, running criterion, MCP lab and sweep agent | benchmarked (S1); stand, walk and running gates missed |
| 3 | KL-adaptive fix attempt, reality-gap model with held-out bands, nominal-only vs randomised, synthetic system identification, analyst and SQL assistant | benchmarked (S0 to S2); gates still missed, randomisation +0.35 s upright on held-out bands |
| 4 | Long run from 8 vectorised envs (the carried fix attempt), throughput study, ONNX export and parity, replay, model cards, sensor-delay incident, exported-policy monitoring, five-seed finals | benchmarked (S0 to S3); stand 75.3%, walk 60.0%, running 0% (missed); throughput 1.69x and ONNX parity 1.19e-6 (met) |

## Gates

Final readings after step four, five seeds of `hs_long_kl8` (3,686,400 steps each), 30 episodes
per scenario per seed. Earlier readings are in PROGRESS.md.

| Gate | Target | Final reading | Verdict |
|---|---|---|---|
| Stand | 10 s without falling in at least 90% of nominal episodes | 113 of 150 (75.3%) | missed |
| Walk | RMS speed error at most 0.25 m/s in at least 80% of 10 s episodes | 180 of 300 (60.0%) | missed |
| Unified vs separate | per-command success and transition quality | step-two policies, 5 seeds: no successes either way; separate 0.08 s shorter upright | reported |
| Run | aerial phase plus speed tracking | 0 of 150 (aerial phases present, speed 0.82 of 1.5 m/s) | missed |
| Randomisation | +10 points held-out success over nominal-only, or a reported no gain | 5 seeds: 0 vs 0, upright +0.32 s on held-out bands, +0.01 s nominal | missed, trade-off reported |
| Throughput | at least 1.5x steps per second from vectorisation | 1.69x in-process, 2.29x subprocess (8 envs, PPO iterations) | met |
| ONNX parity | max abs action difference at most 1e-4 (FP32) | 1.19e-6 | met |
| Final counts | at least 30 episodes per scenario per final seed, exact counts | exactly 30 everywhere | met |

The missed gates carry into MotionBridge on the G1 body (PROGRESS.md, step four).

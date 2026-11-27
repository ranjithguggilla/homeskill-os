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
```

## Milestones

| Step | Content | Status |
|---|---|---|
| 1 | Smoke runner, schema checks, PPO baseline with the stock reward, random / zero / PD baselines, ledger, DuckDB telemetry and dashboard | benchmarked (S1) |
| 2 | Command-conditioned environment and reward, curriculum, unified vs separate policies, running criterion, MCP lab and sweep agent | benchmarked (S1); stand, walk and running gates missed |
| 3 | Domain randomisation, held-out dynamics, synthetic system identification | planned |
| 4 | Vectorised throughput study, ONNX export and parity, incident report, final 5-seed gates | planned |

## Gates

| Gate | Target | Where it is decided |
|---|---|---|
| Stand | 10 s without falling in at least 90% of nominal episodes | step 2 reading: 0 of 90 (missed); fix attempt in step 3 |
| Walk | RMS speed error at most 0.25 m/s in at least 80% of 10 s episodes | step 2 reading: 0 of 180 (missed) |
| Unified vs separate | per-command success and transition quality | step 2: no successes; unified 0.13 s longer upright on 8 of 9 scenarios; transitions not reached |
| Run | aerial phase plus speed tracking | step 2 reading: 0 of 90 (missed) |
| Randomisation | +10 points held-out success over nominal-only, or a reported no gain | step 3 |
| Throughput | at least 1.5x steps per second from vectorisation | step 4 |
| ONNX parity | max abs action difference at most 1e-4 (FP32) | step 4 |
| Final counts | at least 30 episodes per scenario per final seed, exact counts | every evaluation |

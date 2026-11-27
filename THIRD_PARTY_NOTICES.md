# Third-party notices

This project depends on, and does not vendor, the following software. Their licences apply to
their code; this repository's own code is MIT licensed.

| Component | Use here | Licence |
|---|---|---|
| Gymnasium (Farama Foundation) | Humanoid-v5 environment and its MJCF model | MIT |
| MuJoCo (Google DeepMind) | physics simulation | Apache-2.0 |
| Stable-Baselines3 (DLR-RM) | PPO implementation | MIT |
| PyTorch | neural networks | BSD-3-Clause |
| DuckDB | telemetry store | MIT |
| Panel / Bokeh (HoloViz) | monitoring dashboard | BSD-3-Clause |
| FastMCP (Prefect) | MCP server and in-process client for the lab tools | Apache-2.0 |
| OpenSimplex | smooth noise for the uneven-terrain height field | MIT |
| NumPy, pandas, PyArrow, Matplotlib, PyYAML, imageio | numerics, tables, charts, video | BSD / PSF-style / MIT |

The Humanoid model ships inside the Gymnasium package (`gymnasium/envs/mujoco/assets/humanoid.xml`).
Step one uses it unchanged. HomeStride-v0 (step two) writes a copy at run time with one change,
the floor plane replaced by a height field so uneven ground can be switched on; bodies, joints,
actuators and the timestep are untouched. Robot models used in later modules (for example from MuJoCo Menagerie)
will be listed here with their pinned commit and licence when they are added.

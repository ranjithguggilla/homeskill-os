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
| SciPy | Wilcoxon tests, optimisation backend | BSD-3-Clause |
| lmfit | bounded least squares in system identification | BSD-3-Clause |
| SALib | Saltelli design and Sobol indices | MIT |
| statsmodels | OLS with HC3 errors in the analyst | BSD-3-Clause |
| sqlglot, sqlparse | SQL parsing and validation in the SQL assistant | MIT, BSD-3-Clause |
| numba | JIT backend for the terrain noise | BSD-2-Clause |
| ONNX, onnxscript | policy export format and exporter | Apache-2.0, MIT |
| ONNX Runtime | exported-policy inference | MIT |
| DDSketch | streaming latency quantiles | Apache-2.0 |
| prometheus_client | metrics text exposition | Apache-2.0 |

The Humanoid model ships inside the Gymnasium package (`gymnasium/envs/mujoco/assets/humanoid.xml`).
Step one uses it unchanged. HomeStride-v0 (step two) writes a copy at run time with one change,
the floor plane replaced by a height field so uneven ground can be switched on; bodies, joints,
actuators and the timestep are untouched. Step three's system identification writes two more
copies, with the free joint removed and the torso bolted at 2.0 m (gantry) or 1.26 m (drag),
and scales masses, inertias, friction, damping and gear in memory only. Robot models used in later modules (for example from MuJoCo Menagerie)
will be listed here with their pinned commit and licence when they are added.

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
| Pinocchio (`pin`) | second, independent FK and Jacobian implementation in the checks | BSD-2-Clause |
| pytransform3d | frame drawing in the skeleton figure, rotation convention test | BSD-3-Clause |
| rank-bm25 | BM25 keyword retrieval | Apache-2.0 |
| FAISS (`faiss-cpu`) | inner-product index for dense retrieval | MIT |
| docutils | reStructuredText parsing of the MuJoCo docs | public domain / BSD-2-Clause |
| PyStemmer, tokenizers, safetensors | stemming, WordPiece tokens, embedding table loading | MIT / BSD-3-Clause, Apache-2.0, Apache-2.0 |

## Models, assets and documents fetched at a pinned version (never committed in full)

| Item | Pinned at | Licence | How it is used |
|---|---|---|---|
| Unitree G1 description from MuJoCo Menagerie (`unitree_g1/`) | commit 79a68d43c43bf2a2b281495be4c0fe7759506db2, SHA-256 of every file read checked by `motion/asset.py` | BSD-3-Clause, copyright Unitree Robotics (licence text in `src/robot_learning/motion/data/LICENSE.unitree_g1`) | fetched into `third_party/`; two mesh-free kinematic variants derived from `g1.xml` and `g1_with_hands.xml` are committed under `src/robot_learning/motion/data/` (mesh geoms removed, five task sites added, everything else unchanged) |
| MuJoCo documentation (`doc/` of the MuJoCo repository) | tag 3.17.0 | Apache-2.0 | fetched into `third_party/`, split into retrieval chunks at build time; the chunk text is not committed (`reports/step5/corpus_manifest.json` lists per-source counts and a hash per chunk); short quoted sentences appear in `reports/step5/retrieval_*.json` answers with their source anchors |
| potion-base-8M static embeddings (MinishLab) | SHA-256 of `model.safetensors` and `vocab.txt` pinned in `assistant/evaluate.py`; bytes fetched from the npm package `counterparts-model-potion` 0.1.0, a byte copy of the published files | MIT | dense retrieval; never committed |

The Humanoid model ships inside the Gymnasium package (`gymnasium/envs/mujoco/assets/humanoid.xml`).
Step one uses it unchanged. HomeStride-v0 (step two) writes a copy at run time with one change,
the floor plane replaced by a height field so uneven ground can be switched on; bodies, joints,
actuators and the timestep are untouched. Step three's system identification writes two more
copies, with the free joint removed and the torso bolted at 2.0 m (gantry) or 1.26 m (drag),
and scales masses, inertias, friction, damping and gear in memory only. MotionBridge (step five on) uses the
G1 model listed above.

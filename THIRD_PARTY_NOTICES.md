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
| h5py | HDF5 episode files | BSD-3-Clause |
| jsonschema | episode metadata validation | MIT |
| bvhio | independent BVH reader, used only in a cross-check test | see its repository (github.com/Wasserwecken/bvhio) |
| python-fcl | capsule distances, used only in a cross-check test | BSD-3-Clause |
| transformers | loading and running the small language model on the CPU (GGUF read path) | Apache-2.0 |
| gguf | GGUF file reading and dequantisation, used by transformers | MIT |
| accelerate | required by transformers when it loads a GGUF file | Apache-2.0 |

## Models, assets and documents fetched at a pinned version (never committed in full)

| Item | Pinned at | Licence | How it is used |
|---|---|---|---|
| Unitree G1 description from MuJoCo Menagerie (`unitree_g1/`) | commit 79a68d43c43bf2a2b281495be4c0fe7759506db2, SHA-256 of every file read checked by `motion/asset.py` | BSD-3-Clause, copyright Unitree Robotics (licence text in `src/robot_learning/motion/data/LICENSE.unitree_g1`) | fetched into `third_party/`; two mesh-free kinematic variants derived from `g1.xml` and `g1_with_hands.xml` are committed under `src/robot_learning/motion/data/` (mesh geoms removed, five task sites added, everything else unchanged) |
| MuJoCo documentation (`doc/` of the MuJoCo repository) | tag 3.17.0 | Apache-2.0 | fetched into `third_party/`, split into retrieval chunks at build time; the chunk text is not committed (`reports/step5/corpus_manifest.json` lists per-source counts and a hash per chunk); short quoted sentences appear in `reports/step5/retrieval_*.json` answers with their source anchors |
| CMU Graphics Lab Motion Capture Database, BVH conversion by Bruce Hahne (41 clips, 9 performers) | GitHub mirror `una-dinosauria/cmu-mocap` at commit 09a07f54f3bbb58797325f009282d0b2048a2871, SHA-256 of every file in `src/robot_learning/motion/data/cmu_manifest.json` | free to use, including commercially; the data may not be resold (terms in the database's README) | fetched into `third_party/` by `motion.cmu fetch`; cleaned episodes go to `runs/` (gitignored); only derived numbers (bone lengths, errors, decisions) are committed |
| SmolLM2-135M-Instruct (Hugging Face SmolLM team), Q8_0 GGUF | SHA-256 4090835042df84521a580391915d5cfed516b911e203a1580f1d69aa7a4b9bf8, from the GitHub mirror `HackNetAyush/smollm2-135M-instruct-gguf-q8` at commit fbee32dd (git-lfs); the build machines cannot reach Hugging Face, so the file could not be compared with the original upload | Apache-2.0 (model and mirror) | request parsing in `planner/lm.py`; fetched into `third_party/smollm2/` by `planner.evaluate fetch`; never committed |
| potion-base-8M static embeddings (MinishLab) | SHA-256 of `model.safetensors` and `vocab.txt` pinned in `assistant/evaluate.py`; bytes fetched from the npm package `counterparts-model-potion` 0.1.0, a byte copy of the published files | MIT | dense retrieval; never committed |

The Humanoid model ships inside the Gymnasium package (`gymnasium/envs/mujoco/assets/humanoid.xml`).
Step one uses it unchanged. HomeStride-v0 (step two) writes a copy at run time with one change,
the floor plane replaced by a height field so uneven ground can be switched on; bodies, joints,
actuators and the timestep are untouched. Step three's system identification writes two more
copies, with the free joint removed and the torso bolted at 2.0 m (gantry) or 1.26 m (drag),
and scales masses, inertias, friction, damping and gear in memory only. MotionBridge (step five on) uses the
G1 model listed above, and step six adds the CMU clips as the source of human motion. AMASS is
not used: its licence needs an individual sign-up and forbids redistribution, so the AMASS
reader (`motion/amass.py`) stays gated until a licence holder points it at a local copy.
Step seven builds the HomeCarry scene in memory from the committed G1-with-hands kinematic
variant: it clamps the keyframe's two thumb joints into their limits, adds the step-six capsules
and palm pads as collision geometry, and adds a floor, three tables and a box; nothing in the
fetched asset is changed. The carry requests in `planner/data/` were written for this project.
Step eight adds no new data or model assets. It sets the box geom's contact priority in the same
in-memory scene, reuses the step-six retargeted CMU clips of train and dev performers only as
tracking references (never redistributed), and adds TensorBoard (Apache-2.0), tbparse
(Apache-2.0) and rliable (Apache-2.0) as Python dependencies. The requests for layouts E and F
in `planner/data/requests_test2.jsonl` were written for this project.

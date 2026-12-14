# Protect the Village (PtV) -- benchmark card

3D material-point-method inverse design: a fluid is released into a mountain valley that holds a village and a
retention basin; the designer places a few protective walls under a fixed construction budget so that the flow is
routed away from the village. One world, one task, three generalization axes (plus one experimental axis). Every
reported number is a **true-simulator rerun** (Taichi MLS-MPM, `ptv_sim` environment) of the decoded design; the
learned energy only steers the sampler ("soft guidance, hard evaluation").

## World and task

| Element | Spec |
|---|---|
| Domain | unit box `[0,1]^3`, z up, `n_grid = 64` (particle spacing 0.0078), world version `ptv-world-2026-08-17-liquid-v4` (`spec.py: WORLD_VERSION`) |
| Terrain | analytic height field: plateau rising east, torrent channel along `y = 0.5` aimed at the village |
| Village | 7 houses (physical obstacles), region `x in [0.055, 0.33], y in [0.33, 0.72]` |
| Retention basin | diked pond on the south flat, `x in [0.10, 0.42], y in [0.055, 0.28]` |
| Disaster | parts: dam-break surge; scale (and time): sustained storm inflow from an emitter; material: three-phase lane release |

Design variable: `gamma = {(x_k, y_k, yaw_k, half_len_k)}_{k<=K}` (walls only; wall height / embedding follow the
anchoring rule). Budget `sum_k 2 * half_len_k <= 0.58`, centres in `x in [0.24, 0.63]`, `K <= K_max`
(`design_space.py`: `K_MAX`, `LEN_RANGE`, `BUDGET`). Diffusion form: `[K_max, 5]` rows
`(x_hat, y_hat, cos yaw, sin yaw, len_hat)` in `[-1, 1]` with a validity mask.

Objective (true simulator, lower is better): **village water fraction** `village_peak` (also final / integral),
basin capture (higher is better), deep-penetration validity. The differentiable stand-in used only to steer the
sampler is `J_soft` (`objective.py`: soft box fractions, `peak_lse` on parts, `tail_mean` elsewhere)
plus the design regularizer `R` (budget + overlap).

## Axes and tiers

| `--axis` | Paper name | Train regimes (records) | Test tiers (`--tier`, 20 specs each) | T | K_max | Status |
|---|---|---|---|---|---|---|
| `parts` | topology | flood_k0 600, single_k1 1000, pair_k2 1000, composed_k3 400 (K <= 3) | `k4 k5 k6 k7 k8` (K_max = tier) | 170 | 8 | paper |
| `scale` | scale | same regimes at 1x inflow (N = 5040) | `2x 3x 4x 5x 6x` (N = 5040 * n) | 360 | 4 | paper |
| `material` | constitution | mat_single 600, mat_pair 1500 (single and binary materials) | `ternary` (+ `pair`, in-distribution) | 240 | 4 | paper |
| `time` | -- | flood_k0 .. composed_k3 at T = 150 | `T600` | 600 | 4 | experimental (not in the paper) |

Training data: 8,100 records on the three paper axes, 112 GB with the test specifications (the paper's figure). One
record holds `positions [T,N,3]`, `material [N]`, `active [T]`, `gamma [K,4]` and `boundary_nodes [K,57,3]`
(`spec.py`, `io.py`). The dataset is not shipped; it is regenerated from seeds with `generate.py records` (GPU reruns
differ at the 1e-6 level, CPU is bitwise). The 260 test specs ship in [`splits/`](splits/README.md)
(`scene_id = sha1(SceneSpec.to_json())[:16]`); the paper uses the first 5 sorted ids of each tier
(`splits/paper_instances.json`).

`generate.py gates` writes the dataset card with three acceptance gates: discriminability (the `village_peak` spread
against the +-0.02 raster noise floor), validity, and horizon (storm axes end at the horizon by construction, so
terminal-slope and time-integral terms are recorded).

## Method and paper settings (`configs/<axis>.yaml`)

GEM energy: the GEMv2 slice factor graph (`gem_v2.py`; relations flow / unit / pair / global, calibrations `/c_p`,
`/c_w`, `/(K-1)`, once; `benchmark.py: graph_spec()`), model preset `GEM-DS/192` (`models/registry.py`: DeepSets
encoder, width 192, 2 blocks, vec 8; 347,360 parameters).

| Setting | Value (paper: `tab:impl-train` / `tab:impl-inference`) |
|---|---|
| Training | DSM on trajectory + DSM on design (1.0) + InfoNCE (weight 0.5, temperature 1.0); cosine schedule, 100 levels; AdamW 1e-4, wd 1e-4, clip 1.0; 4 accumulated micro-steps of 32 frames x 512 particles; EMA 0.999; init jitter 1e-3; seed 0 |
| Curriculum | stage 1: 30,000 steps on K <= 2 (material: singles + pairs); stage 2: 5,000 steps on K = 3 (material: pairs), from stage 1 |
| Inference | P = 32, S = 120, R = 1, K_v = 8, T_pem = 0.4, resample every 10, lambda 2.0 cosine-late, rho 0.5, eta 1.0; **scale: P = 16, S = 100**; `peak_lse` on parts, `tail_mean` on scale / material |
| Verification | rerun the K_v = 8 submitted designs, report the best `village_peak`; random-search parity `random_k = 8` |

Checkpoints: `train.py` writes `model_ema.pt` / `model_raw.pt`, and `--ckpt` of `design.py` takes such a path. The
names `gem-ptv-parts`, `gem-ptv-scale`, `gem-ptv-material` (`gem.checkpoint.NAMES`) are the paper's pre-trained
weights, hosted at <https://huggingface.co/Embodied-Minds-Lab/Graph-Energy-Minimization>. `--ckpt gem-ptv-parts`
resolves to `$GEM_RUNS_ROOT/pretrained/gem-ptv-parts/model_ema.pt`; a missing file is downloaded there
(`pip install huggingface_hub`) and its sha256 is checked. Without `--ckpt`, `design.py` uses the checkpoint that a
default training run leaves behind (`$GEM_RUNS_ROOT/train/ptv-<axis>-GEM-DS-192-stage2-seed0/`), and the pre-trained
weights when there is none.

Data: the training records of the three axes (8,100 simulated scenes, about 112 GB) are hosted at
<https://huggingface.co/datasets/Embodied-Minds-Lab/Graph-Energy-Minimization> in the layout that `generate.py`
writes, so one axis can be fetched instead of regenerated:

```bash
hf download Embodied-Minds-Lab/Graph-Energy-Minimization --repo-type dataset \
    --include "parts/*" --local-dir data/ptv_v1          # parts 26 GB, scale 54 GB, material 32 GB
```
All PtV checkpoint layouts are loaded through `PtVBenchmark.load_legacy`.

## Commands

Run from the repository root. Each entry names its environment in the first docstring line
(`conda env create -f envs/gem.yml` for `train.py` / `design.py`, `conda env create -f envs/ptv_sim.yml` for
`generate.py` / `evaluate.py`), takes `--dry-run` (prints the resolved configuration or command line and runs nothing)
and `--help`. `train.py` runs `gem.train.Trainer` + `train_hooks.PtVTrainHooks` and `design.py` runs
`gem.sample.Sampler` + `sampler_hooks.PtVSamplerHooks` in-process; `generate.py` and `evaluate.py` run the
simulator-side modules (`python -m benchmarks.ptv.datagen`, `.axes.material`, `.testspecs`, `.gates_report`,
`.sim.rerun`) with every flag written out. Outputs default to `$GEM_DATA_ROOT/ptv_v1` (records) and
`$GEM_RUNS_ROOT/{train,designs,eval}/<run name>`, and carry a `config.yaml` with the resolved configuration. The roots
come from the environment, then an optional `site.env` at the repository root, then `<repo>/data` and
`<repo>/results` (`gem/paths.py`).

```bash
# data (ptv_sim)
python benchmarks/ptv/generate.py records --axis parts --regime all --out <ptv_v1 root>
python benchmarks/ptv/generate.py records --axis material --regime all --out <ptv_v1 root>
python benchmarks/ptv/generate.py test-specs --root <scratch> --write --run        # regenerate the test specs
python benchmarks/ptv/generate.py gates --root <ptv_v1 root> --out <card.md>       # dataset acceptance-gates card
# train (gem): defaults = configs/<axis>.yaml
python benchmarks/ptv/train.py --axis parts --stage 1
python benchmarks/ptv/train.py --axis parts --stage 2                              # init from stage 1 of the same run name
# design (gem): inference-time dials S (--steps) R (--recur) P (-P) K_v (--top); NFE = P*S*R
python benchmarks/ptv/design.py --axis parts --tier k8 --ckpt <model_ema.pt>
python benchmarks/ptv/design.py --axis parts --tier k8 --ckpt <model_ema.pt> --steps 120 --recur 2 -P 32 --top 8
# evaluate (ptv_sim): the GEM submission only by default
python benchmarks/ptv/evaluate.py --designs $GEM_RUNS_ROOT/designs/<run name>
python benchmarks/ptv/evaluate.py --designs <run dir> --methods gem,donothing,random --paper-only
```

`evaluate.py --methods` also accepts `stale` / `adapted` (the reference designs stored in the test specs) and, with
`--other-designs-root <root>`, any other method name whose design JSONs lie under
`<root>/<method>/<axis>/<tier>/<scene_id>.json`.

CPU smoke (the design step takes about 15 minutes and 3.5 GB of memory):

```bash
python benchmarks/ptv/design.py --axis parts --tier k4 --ckpt <model_ema.pt> --limit 1 -P 4 --steps 20 \
    --scaffold-frames 48 --device cpu --out <scratch>/design
conda activate ptv_sim
python benchmarks/ptv/evaluate.py --designs <scratch>/design --limit 1 --arch cpu --horizon-override 40 --out <scratch>/eval
```

`--horizon-override 40` marks the summaries `smoke`: the flood values are not comparable with the paper.

## Verifier

`gem.registry` resolves the verifier by name without importing the Benchmark class, so it loads in `ptv_sim`
without PyTorch. `PtVVerifier` (`sim/verifier.py`) reruns every design of one submission (a design JSON or a
`gem.verify.Submission`) in the true simulator and picks the best of K_v by `village_peak`; it writes
`<out_dir>/verify.json`:

```python
from gem.registry import get_verifier

res = get_verifier("ptv")().verify("<designs>/parts/k8/<scene_id>.json", "<eval>/<scene_id>")   # GPU, the paper protocol
res = get_verifier("ptv")().verify("<designs>/parts/k4/<scene_id>.json", "<eval>/<scene_id>",
                                   arch="cpu", horizon_override=40)                            # CPU smoke
print(res.metric, res.best_idx, res.best_value)
```

## Files

| Path | Role |
|---|---|
| `benchmark.py` | `PtVBenchmark`: `graph_spec`, `build_static` -> `GEMv2.build_static`, `legacy_energy` (a fresh GEMv2 from a preset), `load_legacy` (the PtV checkpoint layouts), `design_space` / `objective`, `instances` from `splits/`. `train.py` / `design.py` construct the hooks of the two modules below themselves |
| `gem_v2.py` | the GEMv2 energy (the slice factor graph) and its PtV feature constants; the slice encoders are in `models/encoders.py` |
| `train_hooks.py` | `RecordEntry` / `PtVPipeline`, the five `_neg_*` families, `PtVWindow`, `PtVTrainHooks` (noise_x / noise_z / negatives / loss_terms + the `gem.train.Trainer` data seam) |
| `sampler_hooks.py` | `instance_arrays`, `project_z` (-> `gem.sample.project_rows`), `load_scene_table`, `PtVSamplerHooks` (`prepare` -> `PtVScaffold`, `instance_info`, `init_candidates`, `rebuild`, `project_x`, `decode`, `final_fields`, `select`), `ptv_submission` |
| `common.py` | entry plumbing: config loading, the simulator-side command lines, shipped-spec roots, the output guard |
| `configs/{parts,scale,material,time}.yaml` | paper settings per axis, one comment per key |
| `splits/test/<axis>/<tier>/*.json`, `splits/paper_instances.json`, `splits/test/SHA256SUMS` | the 260 test specs + the paper's instance list |
| `generate.py train.py design.py evaluate.py` | the four entry points |
| `spec.py design_space.py objective.py io.py world.py` | record / scene contract (`scene_id`), design space, differentiable `J_soft` (torch), dataset I/O, the shared world geometry |
| `axes/` `datagen.py` `testspecs.py` `gates_report.py` | axis builders (`axes/time.py` experimental; `axes/melt_world.py` = the material-axis world), the train-record driver, the test specs, the dataset card |
| `references/` | the reference designs of the axes (`references/{time,scale,material}.py`) |
| `sim/` | env `ptv_sim`: `mpm.py` (Taichi MLS-MPM), `runner.py` (analytic-SDF scene helpers), `simulate.py` (`simulate_test`), `rerun.py` (true-simulator rerun of design submissions), `verifier.py` (`PtVVerifier`) |
| `backbones/` | `gns.py` (the GNS-family forward surrogate; its blocks are in `models/blocks.py`) and `scene_embed.py` (the surrogate as a frozen scene encoder) |

Tests: `tests/test_ptv_benchmark.py`, `tests/test_ptv_design_space.py`, `tests/test_ptv_energy.py`
(`python -m pytest tests`; they need neither data nor the simulator).

# Adding a benchmark

A benchmark is one new folder under [`benchmarks/`](../benchmarks) plus one line in each table of
[`gem/registry.py`](../gem/registry.py) -- the registry tables are the one place in `gem/` a benchmark touches; nothing
else in `gem/` or `models/` changes. A benchmark packaged outside this tree can skip even that line: it registers through
the `gem.benchmarks` entry-point group (`gem.registry.ENTRY_POINT_GROUP`) or with `gem.registry.register_benchmark(...)`
at runtime. Use the toy benchmark,
[`benchmarks/toy/`](../benchmarks/toy), as the template: it implements every protocol of
[`gem/benchmark.py`](../gem/benchmark.py) on the generic energy `gem.energy.FactorGraphEnergy`, runs on one CPU core in
a few minutes, and needs no download. Do not start from `benchmarks/ptv`: it brings its own energy class (GEMv2,
wrapped by `LegacyEnergyAdapter`) and its own checkpoint layout, and its entry points build the training and sampler
hooks directly (`train_hooks.py`, `sampler_hooks.py`) instead of through `Benchmark.windows` / `train_hooks` /
`sampler_hooks`.

Start by copying the template:

```bash
cp -r benchmarks/toy benchmarks/mybench
```

| File in `benchmarks/toy/` | What it holds | Environment |
|---|---|---|
| [`sim.py`](../benchmarks/toy/sim.py) | the true simulator (`make_scene`, `rollout`), the metric (`village_frac`, lower is better) and `ToyVerifier` | any; numpy only |
| [`benchmark.py`](../benchmarks/toy/benchmark.py) | `graph_spec`, `graph_config`, `ToyFeaturizer`, `ToyDesignSpace`, `ToyObjective`, `ToyTrainHooks`, `ToySamplerHooks`, `ToyBenchmark` | `gem` |
| [`configs/default.yaml`](../benchmarks/toy/configs/default.yaml) | the default settings of every entry point | |
| [`common.py`](../benchmarks/toy/common.py) | entry plumbing: YAML loading, run roots, the output guard, `--dry-run` | any |
| `generate.py`, `train.py`, `design.py`, `evaluate.py` | the entry points; the first docstring line names the environment | `gem` |
| [`README.md`](../benchmarks/toy/README.md) | the benchmark card | |
| `__init__.py` | empty | |

Then replace the toy's content piece by piece, in this order.

## 1. The simulator and the Verifier

The simulator is the ground truth; GEM never imports it. Put the world, the rollout and the metric into `sim.py`, and
a `Verifier` that reruns submitted designs:

```python
class MyVerifier:                         # gem.benchmark.Verifier
    benchmark = "mybench"                 # the registry name
    env = "gem"                           # the environment it is imported in (gem.registry.ENVS)
    metric = "my_metric"
    lower_is_better = True

    def verify(self, sub_path, out_dir, *, arch="cpu", horizon_override=None) -> VerifyResult:
        sub = Submission.load(sub_path)   # gem.verify: the ranked K_v designs + provenance
        ...                               # rerun every design, collect one metrics dict per design
        return VerifyResult(..., best_idx=best_of(metrics, self.metric, self.lower_is_better))
```

`ToyVerifier` is the complete version (it also writes `verify.json`). If the simulator lives in its own environment,
as Taichi does for *Protect the Village*, `sim.py` must import without PyTorch: import `gem.verify` and numpy only.

## 2. The factor graph

`graph_spec()` declares the relation types; `graph_config()` the lattice and window sizes:

```python
def graph_spec(k_max=8):
    d = 2
    rels = (
        RelationSpec("flow", "set", elem_dim=d + BASE_DIM + 2, cond_dim=FLOW_COND_DIM, pos_cols=(0, d), calibration="coverage"),
        RelationSpec("unit", "set", elem_dim=d + BASE_DIM + 2, cond_dim=UNIT_COND_DIM, pos_cols=(0, d), calibration="coverage"),
        RelationSpec("pair", "vector", cond_dim=PAIR_DIM, calibration="pairs"),
        RelationSpec("global", "vector", cond_dim=GLOBAL_DIM, calibration="once"),
    )
    return FactorGraphSpec("toy/deflector@1", dim=d, row_dim=5, k_max=k_max, relations=rels, window_h=8, window_stride=4)
```

`FactorGraphEnergy` realizes the norm form only, with the calibration law of each relation fixed (`coverage` for flow
and unit, `pairs` for pair, `once` for global); a spec that declares anything else is refused with
`NotImplementedError`. Windows must satisfy `win_h = 2 · win_stride`. The spec's hash covers every field and goes into
every checkpoint; a checkpoint trained on another declaration is refused. The `@1` suffix of the name is a readable
version: bump it when you change the declaration. See [method.md](method.md) for what the relations mean.

## 3. The Featurizer

The method owns the lattice, the windows, the pooling and the calibration; the benchmark owns every feature. A
`Featurizer` (protocol in `gem/benchmark.py`; tensor shapes in the docstring of `gem/energy.py:
_FactorGraphEnergyBody`) supplies:

| Method | Returns |
|---|---|
| `lattice(static)` | the partition-of-unity lattice: per-cell coverage, stride, `(jmin, n_slots)` |
| `element_features(static, X_win, t0)` | per (frame, particle) features `[Tw, N, F]` |
| `flow_cond(static, cell_ids, t0)` | conditioning of each flow factor |
| `unit_frames(static, rows, mask)` | the units' frames, differentiable in the design rows |
| `unit_membership(static, X_win, frames, k)` | smooth membership weight of each particle in unit `k` (exactly 0 outside its support) and its local coordinates |
| `unit_cond(static, frames, k, t0)` | conditioning of unit `k` |
| `pair_features(static, frames, a, b)` | features of unit pairs (the method symmetrizes them) |
| `global_features(static, rows, mask)` | scene-level features; must accept `K = 0` |

`ToyFeaturizer` also builds the per-instance `static` (`build_static(scene)`).

## 4. Design space and objective

| Protocol | Members | Toy |
|---|---|---|
| `DesignSpace` | `k_max`, `row_dim`, `noised_cols`; `encode` / `decode` (benchmark rows ↔ diffusion rows in [-1, 1]); `project` (the projection `Π_C`, applied after every sampler step); `renorm_noised`, `sample`, `check` | `ToyDesignSpace`; `project` is `gem.sample.project_rows` with the toy's length range and budget |
| `Objective` | `cost(x0_hat, z0_hat, zmask, cand)`: a differentiable stand-in of the metric on the Tweedie estimates, always MINIMIZED; `penalty(z0_hat, zmask, cand)` | `ToyObjective`: a soft village count; bounds and budget penalty |

## 5. Training hooks

`gem.train.Trainer` asks the benchmark for:

* `noise_x(w, sqrt_a, sigma, eps)` and `noise_z(...)`: forward noising of a `Window` (the helpers of `gem/diffusion.py`
  cover the common cases);
* `negatives(family, w, rng, idx=None)`: the corrupted configurations of the InfoNCE term (toy: `temporal`,
  `wrong_design`);
* `loss_terms()`: the recipe, a list of `gem.benchmark.LossTerm(kind, relations, weight, temp, level_range, readout,
  negatives)` with `kind` in `dsm_x`, `dsm_z`, `info_nce`;
* the data: either `Benchmark.windows(split, stage, seed)`, an endless stream of `Window`s, or the data seam that
  `ToyTrainHooks` implements (`sample_record`, `window`, `subsample_pool`, `log_fields`, `io_stats`, `describe`;
  documented at the top of [`gem/train.py`](../gem/train.py)).

## 6. Sampler hooks

`gem.sample.Sampler` asks for `outer_plans` (default `[{}]`), `population_split`, `init_candidates` (the initial
population, forward-noised to the top level), `rebuild` (return `None`), `project_x` (the trajectory part of
`Π_C`) and `select` (default `gem.sample.rank_finals`: the top `K_v` by the intensive composed energy). The toy adds
the optional `prepare`, `instance_info`, `decode` and `final_fields`.

## 7. The Benchmark class

`ToyBenchmark` ties the pieces together. Keep its attributes and methods:

| Member | Toy |
|---|---|
| `name`, `envs`, `verifier`, `visualizer` | `"toy"`, `{"learn": "gem", "sim": "gem"}`, `"benchmarks.toy.sim:ToyVerifier"`, a `"module:attr"` string for a `Visualizer` (optional; this release ships no visualizer module) |
| `add_args(parser)` | `--tier` (and `--data`); the method never learns benchmark flags |
| `graph_spec()`, `graph_config()`, `featurizer()`, `build_static(scene)` | sections 2-3 |
| `legacy_energy(preset)`, `load_legacy(ckpt)` | `None`: a benchmark on `FactorGraphEnergy` has no energy class or checkpoint layout of its own |
| `design_space()`, `objective()` | section 4 |
| `windows(...)`, `train_hooks(...)`, `sampler_hooks(...)` | sections 5-6 |
| `instances(tier, limit)` | the test split as `gem.benchmark.Instance(instance_id, tier, scene, ref, meta)`; the toy's is fixed in code (`TEST_SEEDS`), *Protect the Village* ships spec files in `benchmarks/ptv/splits/` |

A `Visualizer` (`gem/benchmark.py`: `visualize(sub_path, out_dir, **kwargs) -> Path`) is optional; none is shipped,
and `gem.registry.VISUALIZERS` is empty.

## 8. Register it

Add one line to each table of [`gem/registry.py`](../gem/registry.py) (`VISUALIZERS` only if you write one):

```python
BENCHMARKS["mybench"]  = "benchmarks.mybench.benchmark:MyBenchmark"
VERIFIERS["mybench"]   = "benchmarks.mybench.sim:MyVerifier"
ENVS["mybench"]        = {"benchmark": "gem", "verifier": "gem", "visualizer": "gem"}
```

A package outside this repository registers through the `gem.benchmarks` entry-point group instead; `gem.registry`
then reads the verifier and visualizer from the class attributes:

```toml
[project.entry-points."gem.benchmarks"]
mybench = "mybench.benchmark:MyBenchmark"
```

## 9. Configuration and entry points

[`configs/default.yaml`](../benchmarks/toy/configs/default.yaml) holds the settings of every entry, in sections
`generate`, `train`, `sampler` and `verify`; the keys are argparse destinations, and `S R P K_v` are mapped to
`--steps --recur -P --top` by `gem.cli`. Precedence: command line > checkpoint meta (noise schedule only) > YAML >
`gem.cli` defaults, and the resolved configuration is written as `config.yaml` next to every output. The entry points
are thin: their argument groups come from [`gem/cli.py`](../gem/cli.py) (`add_model_args`, `add_sampler_args`,
`add_train_args`, `parse_with_config`), they name the run with `gem.cli.run_name`, pass the output directory through
`gem.cli.guard_out` (it refuses paths under `GEM_PROTECTED_ROOTS` / `GEM_EVIDENCE_ROOTS` and is a no-op when neither
is set), and write submissions with `gem.cli.write_submission`. Keep `--dry-run` working.

## 10. Layering rules

[`tests/test_layering.py`](../tests/test_layering.py) enforces them:

* `benchmarks/mybench/` imports `gem.*`, `models.*`, `benchmarks.mybench.*` and third-party packages; never another
  benchmark (add a `"benchmarks/mybench"` row to the test's `ALLOWED` table);
* `gem/` imports no model and no benchmark, and learns about a benchmark only through the registry strings;
  `models/` imports only `gem.graph` and `gem.primitives` from this repository.

Two further conventions are not checked by a test: keep `__init__.py` empty (or PEP 562 lazy) so that nothing runs at
import, and keep simulator-side modules (`sim.py`, the verifier) importable without PyTorch when their environment
has none.

## 11. Tests

Run the checks the template already passes, then add your own:

```bash
python -m pytest tests            # or, without pytest:  python tests/run_all.py
python tests/test_layering.py     # every test file also runs as a plain script
```

* [`tests/test_toy_e2e.py`](../tests/test_toy_e2e.py) runs the toy's four entries end to end with tiny settings into
  a temporary directory; copy it for your benchmark.
* [`tests/test_ptv_energy.py`](../tests/test_ptv_energy.py) shows the energy-contract checks on the *Protect the
  Village* energy: exact subsampled gradients, continuity across patch boundaries, inert padding, the two readouts,
  double backpropagation, no global normalization, and the unit coverage law.

# toy -- the D=2 deflector world (CPU quickstart and benchmark template)

**What it is.** Particles fall under gravity through the unit box from a wide source band at the top; a design is
up to 8 straight *deflector* segments, one row each `(x, y, angle, length, active)`; particles that hit a segment slide
along it and drop off its end; the floor stops them. The objective is the fraction of particles that end up in the
protected zone at the bottom, the *village* box (`village_frac`, LOWER is better -- the analogue of Protect the Village's
flood metric). With no deflectors the flood hits the village (village_frac ~0.5 on the test scenes); a good design is a
roof or a shelf above it, within the total-length budget (0.9). Everything is numpy (`benchmarks/toy/sim.py`), one
rollout takes milliseconds, and nothing is downloaded.

**Why it exists:**

1. the **template** for a new benchmark: `benchmark.py` implements every protocol of `gem/benchmark.py` (`Benchmark`,
   `Featurizer`, `DesignSpace`, `Objective`, `TrainHooks`, `SamplerHooks`) and `sim.py` the `Verifier`, on the
   *generic* energy `gem.energy.FactorGraphEnergy` -- flow / unit as smooth-membership sets, pair / global as vectors,
   the norm form -- with no energy class and no checkpoint layout of its own (`legacy_energy` / `load_legacy` return
   `None`); see [docs/adding_a_benchmark.md](../../docs/adding_a_benchmark.md);
2. the **CPU quickstart**: the whole chain (generate, train, design, verify) runs in a few minutes on one CPU core
   with the `gem` environment (numbers below);
3. **compositional generalisation in miniature**: training records carry K <= 2 deflectors (regimes
   `flood_k0 / single_k1 / pair_k2`), the test tiers ask for K = 3 (`k3`) and K = 6 (`k6`) on 4 fixed scenes each
   (`benchmarks.toy.benchmark.TEST_SEEDS`); the energy never sees more than two units at once.

## The four commands

`gem` environment (`conda env create -f envs/gem.yml && conda activate gem`), from the repository root. Every entry
takes `--dry-run` (prints the resolved configuration, runs nothing), `--config` (another YAML) and `--out`. Defaults
come from `configs/default.yaml` (precedence: CLI > checkpoint meta (noise schedule only) > YAML > `gem.cli`
defaults); the resolved configuration is written as `config.yaml` next to every output. Without `--out`, `generate.py`
writes to `$GEM_DATA_ROOT/toy` and the other entries to `$GEM_RUNS_ROOT/{train,designs,eval}/<run name>`; the roots
come from the environment, then an optional `site.env` at the repository root, then `<repo>/data` and `<repo>/results`
(`gem/paths.py`).

```bash
OUT=results/toy                                                           # any directory
python benchmarks/toy/generate.py --out $OUT/data                                        # 96 records, K <= 2 (seconds)
python benchmarks/toy/train.py    --data $OUT/data --out $OUT/train --no-resume --threads 1   # GEM-Toy/32, 300 steps (~50 s)
python benchmarks/toy/design.py   --tier k6 --ckpt $OUT/train/model_ema.pt --out $OUT/designs --threads 1   # 4 instances, P=16 S=40 (~2.5 min)
python benchmarks/toy/evaluate.py --designs $OUT/designs --out $OUT/eval                 # true-sim rerun + baselines (seconds)
```

Outputs: `data/{manifest.json,records/*.npz,card.md}`; `train/{ckpt.pt,model_ema.pt,model_raw.pt,train_log.jsonl,
args.json,log.txt}` (the exports are gem envelopes, format `gem_fg_v1`, `cfg` = GraphConfig + `tau_emb` + spec hash);
`designs/submissions/<instance_id>.json` (`gem.verify.Submission`, the top K_v = 4 benchmark-form designs, the scene in
`extra`, provenance); `eval/<instance_id>/{verify.json,traj_best.npz}` + `eval/summary.json`.
Tier `k3` works the same way (`--tier k3`).

## Verifier

`evaluate.py` is a thin loop over the `Verifier` class, which `gem.registry` resolves by name. It is numpy only, so it
runs in every environment:

```python
from gem.registry import get_verifier

res = get_verifier("toy")().verify("<designs>/submissions/toy_k6_s1001.json", "<eval>/toy_k6_s1001")
print(res.metric, res.best_idx, res.best_value)
```

## Expected numbers and timings (1 CPU core, `--threads 1`)

`village_frac` on the four `k6` test scenes (lower is better), `evaluate.py`'s `summary.json["mean"]`:

| readout (mean over the 4 scenes; seeds 0 / 1 / 2) | GEM (K_v = 4) | random search (4 designs) | do nothing |
|---|---|---|---|
| best of 4 (verification-budget parity) | 0.141 / 0.328 / 0.199 | 0.203 / 0.289 / 0.203 | 0.523 |
| mean of the 4 | 0.328 / 0.450 / 0.375 | 0.402 / 0.477 / 0.378 | |

Three seeds (train / design / random seeds 0, 1, 2 on one dataset). GEM beats do-nothing on every seed (best-of-4 by
>= 0.195, mean-of-4 by >= 0.073) and its mean-of-4 is below random search's mean-of-4 on every seed (by 0.003-0.07);
best-of-4 against random best-of-4 is a wash (-0.06, +0.04, -0.004). See the caveat below for why the numbers are what
they are. Exact values depend on the PyTorch version and the hardware.

Wall time on an otherwise idle core: generate a few seconds, train ~50 s (300 steps), design ~140 s (4 instances x
P 16 x S 40 = 640 energy gradients each, ~34 s per instance), evaluate ~2 s.

## What the pieces are (read `benchmark.py` top to bottom; ~800 lines incl. docstrings)

| piece | class | notes |
|---|---|---|
| factor graph | `graph_spec()` | `toy/deflector@1`: dim 2, row_dim 5, k_max 8; flow / unit `set` (elem_dim 10 = local coords 2 + base 6 + w + tph), pair / global `vector`; windows 8 / 4 |
| generic config | `graph_config()` | `GraphConfig(patch_size=0.125, win_h=8, win_stride=4, unit_plateau=0.5, ...)` |
| features | `ToyFeaturizer` | PoU lattice over the unit square; per particle: velocity, speed, free-fall residual and its norm; unit windows in the segment's frame (reach 0.08); pair geometry (8); global = K / k_max, total length / budget, source x |
| design space | `ToyDesignSpace` | numpy rows <-> diffusion rows `(x_u, y_u, cos, sin, hl_u)` in [-1, 1]; `project` = `gem.sample.project_rows` with the toy's half-length range and budget |
| objective | `ToyObjective` | `cost` = soft village count on the last 12 frames of the Tweedie trajectory; `penalty` = bounds + budget excess (smooth_relu^2) |
| training hooks | `ToyTrainHooks` | `noise_x` / `noise_z` from `gem.diffusion`; negatives `temporal` (frames permuted) and `wrong_design` (the record's rows displaced inside the flood); loss terms below |
| sampler hooks | `ToySamplerHooks` | initial population = the do-nothing rollout + a sampled design, both forward-noised to the top level; frame 0 clean; unit-box clamp; rank by the intensive composed readout |
| verifier | `sim.ToyVerifier` | reruns every submitted design, best of K_v by `village_frac`; torch-free |
| data | `generate.py` -> `ToyPipeline` | `manifest.json` + `records/*.npz`; the test split is in code |

Loss recipe (`ToyTrainHooks.loss_terms`, a list of `gem.benchmark.LossTerm`): `dsm_x` on flow + unit, `dsm_z` on unit +
pair + global, `info_nce` on the total intensive energy (w 0.5, temp 1, both negatives), and a design InfoNCE (design
relations only, per-unit readout, temp 0.1, levels 1..20, `wrong_design` negatives).

## What it took to make a norm-form energy learn in 300 CPU steps (and what the numbers mean)

These are benchmark-side choices (features, windows, schedule, loss routing); `gem/` is untouched.

* **Small factors.** PtV's 0.25 patches / 32-frame windows give set factors with ~80 elements; the mean pooling then
  makes the per-coordinate score 1/80 of the factor-level sensitivity and Adam needs thousands of steps to build the
  scale. 0.125 patches and 8 / 4 windows keep the masses at ~2-12.
* **Physics above the noise floor.** The cosine schedule's lowest of 100 levels already adds sigma ~0.025 to positions;
  a frame of motion must be larger than that, so the world uses big frames (terminal speed ~0.09 / frame, a fall takes
  ~12 frames, T = 24) and the log-sigma schedule 0.03..0.5 (`TrainConfig.schedule="logsnr"`, carried by the checkpoint
  meta) puts half the levels at the physical scale. On the cosine schedule the flow term collapses to zero
  (measured: |grad_x E| ~ 0.005 after 600 steps).
* **A rectified residual feature.** The mean of a *linear* embedding of independent per-element noise cancels; the norm
  of the free-fall residual gives the DSM a linear path `E ~ (mean |r|)^2`.
* **Routing the DSM.** With the global relation in the trajectory DSM its pooled mean / std learns the Gaussian score of
  the noised cloud within ~100 steps (E_glob ~ 350 vs E_flow ~ 0.3) and the local terms never get a gradient; the toy
  takes `dsm_x` through flow + unit and `dsm_z` through unit + pair + global (`LossTerm.relations`).
* **Caveat.** 300 steps is enough for the flow term to learn free fall at the low levels (its DSM loss ~0.45 there)
  but NOT enough for the unit term to learn where a deflector must sit: the unit energy stays within ~0.03 of its zero
  floor whether a deflector is at a bend, displaced, or absent, and the design InfoNCE drives it to exactly 0 (the norm
  form's saddle). The K=6 designs therefore come from the guided trajectory (J bends it away from the village, the flow
  term keeps it smooth) plus the sampler's selection, and their advantage over 4 random designs is modest and noisy
  (table above, 3 seeds). The toy demonstrates the *pipeline* and the *contracts*, not the paper's numbers.

## Tests

```bash
python -m pytest tests/test_toy_e2e.py tests/test_layering.py     # or: python tests/test_toy_e2e.py
```

`tests/test_toy_e2e.py` runs the four entries end to end with tiny settings into a temporary directory;
`tests/test_layering.py` checks the import rules (a benchmark never imports another benchmark; `gem/` imports no
model and no benchmark).

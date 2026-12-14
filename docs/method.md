# GEM in two pages

This page maps the method of *Scaling Inverse Design with Graph Energy Minimization* onto the code in
[`gem/`](../gem). Paper references are the labels of the LaTeX source (`eq:...`, `tab:...`); code references are
`file: function`. The method package knows no network class and no benchmark: everything problem-specific enters
through the protocols of [`gem/benchmark.py`](../gem/benchmark.py), and the networks enter as modules built by
[`models/registry.py`](../models/registry.py) (see [adding_a_benchmark.md](adding_a_benchmark.md) and
[adding_a_model.md](adding_a_model.md)).

## 1. A problem is a factor graph

An instance `I` has unknowns `x = (γ, U)`: the design `γ` (for example `K` walls) and the trajectory `U` it induces.
Inverse design minimizes an objective `J(U(γ), γ)` (`eq:design_obj`). GEM maps the instance to a factor graph
`G = Φ(I) = (V, F)` with a deterministic, parameter-free structure map `Φ`. Each factor `f = (r_f, S_f)` applies a
relation type `r_f` to a scope `S_f` of variables (`def:family`, `eq:factorgraph`).

| Concept | Code |
|---|---|
| structure map `Φ` | `Benchmark.graph_spec()` declares the relation types as a `FactorGraphSpec`; `Benchmark.build_static(scene)` precomputes what the factors of one instance read (protocol in `gem/benchmark.py`, implemented by each benchmark) |
| relation vocabulary | `gem/graph.py`: `RELATIONS = ("flow", "unit", "pair", "global")`, also the summation order; `RelationSpec(name, kind, elem_dim, cond_dim, pos_cols, form, edge_types, calibration, folds_into, weight)`; `CODE_KEY` maps the paper names to the persisted keys `flow / mod / pair / glob` |
| identity of a factor graph | `FactorGraphSpec.hash()`, the sha1 of its canonical JSON, goes into the meta of the checkpoints `gem.train.Trainer` exports (`gem/checkpoint.py: make_meta`) and into the provenance of the `Submission`s that the toy and *Protect the Village* `design.py` write; `gem/energy.py: create_energy` refuses a `FactorGraphEnergy` checkpoint whose hash differs from the benchmark's spec |

The vocabulary of *Protect the Village* (`tab:impl-relations`):

| Relation | Scope | Instances per problem | `RelationSpec.kind` |
|---|---|---|---|
| flow | occupied (space patch, time window) | `O(N)` | `set` (pooled over the particles of the patch) |
| unit | (wall `k`, time window `w`) | `K · M` | `set` (pooled over the particles near the wall) |
| pair | wall pair `(j, k)` | `K` choose 2 | `vector` (relative geometry) |
| global | whole scene | 1 | `vector` (pooled statistics, budget use) |

## 2. Energy assembly and calibration

Every learned relation type `r` has one shared, noise-conditioned energy `E_θ^(r)`. The energy of a problem is the
weighted sum over its factors (`eq:gem_assembly`, `eq:assembly`):

```text
E_θ(x; G, τ) = Σ_{f ∈ F(G)} w_f(G) · E_θ^(r_f)(x_{S_f}; τ)
```

The weights are fixed by the structure and never learned (`def:calibration`): a family of overlapping scopes is
divided by its coverage, and a relation to `d` peers by `d`. For the benchmark's four relations this gives
(`eq:impl-calibration`):

```text
E = Σ_p E^flow_p / c_p  +  Σ_{k,w} E^unit_{k,w} / c_w  +  1/(K-1) · Σ_{j<k} E^pair_{jk}  +  E^glob
```

| Concept | Code |
|---|---|
| generic energy | `gem/energy.py: FactorGraphEnergy`. `energy_terms` returns `{code: (E, n_active)}` per relation in `RELATIONS` order; `_flow_energy` (partition-of-unity lattice with exact overlap coverage), `_unit_energy` (unit windows with the temporal coverage law), `_pair_energy` (symmetrised, divided by `K-1`), `_global_energy` (once) |
| factor energies | the norm form `E_f = ‖v_f‖²` of a head whose last layer starts at zero (the relation modules come from `models/heads.py`) |
| smooth primitives | `gem/primitives.py`: `pou_1d`, `window_1d`, `window_coverage`, `lattice_coverage`, `gate`, `tau_embedding` |
| extensive vs. intensive readout | `energy` returns the extensive `E` (it grows with the number of factors and is the descent direction) and `n_active`; `gem/energy.py: intensive(E, n_active) = E / max(n_active, 1)` is used whenever configurations of different structures are compared, i.e. resampling and ranking (`rem:readouts`) |
| exact gradients on a particle subset | `energy_subsampled(..., particle_idx)` keeps the flow factors that touch the subset (each with all its members) and every design-side factor, so the gradient at those particles and at the design rows equals the full one; training uses it with `n_sub` particles |
| benchmark-specific energies | `gem/energy.py: LegacyEnergyAdapter` puts an energy class that a benchmark brings itself (GEMv2 of *Protect the Village*, `benchmarks/ptv/gem_v2.py`) behind the same `EnergyModel` protocol without touching its numerics |
| choosing the path | `gem/energy.py: create_energy`: a checkpoint in the benchmark's own layout goes through the benchmark's `load_legacy` and the adapter; a gem envelope or freshly built modules give a `FactorGraphEnergy` |

## 3. Training

A clean configuration is perturbed as `x_τ = α_τ x + σ_τ ε`, and the vocabulary is fitted by denoising score matching
on the composed landscape (`eq:gem_training`, `eq:gem-dsm`):

```text
L_dsm(θ) = E_{G, x, τ, ε} ‖ ∇_{x_τ} E_θ(x_τ; G, τ) − c_τ ε ‖²,      c_τ ≡ 1
```

The assembled gradient regresses `ε` directly. The squared error is averaged separately over the trajectory and the
design coordinates, and the two blocks are summed with weight `w_d = 1`. A contrastive InfoNCE term ranks corrupted
configurations above the clean one at the same noise level, so the total loss is `L = L_dsm + β L_nce` with
`β = 0.5` (`sec:gem-learning`).

| Concept | Code |
|---|---|
| DSM through `∇E` | `gem/losses.py: dsm_loss`; second-order backpropagation (`create_graph=True`); optional relation subsets for the trajectory and the design block |
| InfoNCE on the intensive energy | `gem/losses.py: info_nce_two_pass`: negatives noised at the same `τ` with the same `ε`; a softmax pass without gradients, then one backward per candidate, so at most one candidate graph is alive |
| one micro-step | `gem/train.py: micro_step`: draw the particle subset and `τ`, DSM, InfoNCE with the benchmark's negatives (`TrainHooks.negatives`) |
| the loop | `gem/train.py: Trainer`: gradient accumulation, AdamW, gradient clipping, `EMA`, atomic `ckpt.pt` with resume, `model_ema.pt` / `model_raw.pt` exports; knobs in `TrainConfig` |
| the loss recipe | the benchmark's `TrainHooks.loss_terms()`, a list of `gem.benchmark.LossTerm(kind, relations, weight, temp, ...)`; `check_loss_weights` refuses a `TrainConfig` that contradicts it |
| noise schedules | `gem/diffusion.py`: `cosine_abar` (the paper's), `logsnr_abar` (log-spaced `σ`; the toy recipe), `make_abar`; the schedule is written into the checkpoint meta and read back by the sampler |

The paper's *Protect the Village* recipe (`tab:impl-train`) is the default of
[`benchmarks/ptv/configs/`](../benchmarks/ptv/configs): cosine schedule with 100 levels; stage 1 for 30,000 steps on
`K ≤ 2` scenes (on the `material` axis: single materials and material pairs) and stage 2 for 5,000 steps on the composed
`K = 3` split (`material`: the material pairs); AdamW at `1e-4`; 4 accumulated micro-steps of one 32-frame window with
512 particles; EMA 0.999; five negative families (wrong design, temporal shuffle, terrain sink, local corruption, unit
swap).

## 4. Inference: annealed, guided, projected descent

At test time the learned relations are instantiated on `G_test` and composed with the objective
(`eq:gem_total_energy`, `eq:gem-total`). A design regularizer `ρΩ` is composed alongside the objective:

```text
E_total(x; G_test, τ) = Σ_{f ∈ F(G_test)} w_f E_θ^(r_f)(x_{S_f}; τ) + λ J(x; G_test)
x_{τ⁻} = Π_C [ x_τ − η_τ ∇_x E_total(x_τ; G_test, τ) + σ_τ ξ ]
```

The update (`eq:gem_inference`, `alg:gem`) starts from noise and approaches `argmin_{x ∈ C} E(x; G, 0)`
(`eq:gem-infer`). In the code each update is a DDPM ancestral step on `ε̂ = ∇_z E` (`tab:impl-inference`):

1. **Guided step.** `gem/sample.py: guided_step` takes `ε̂ = ∇E` of the extensive energy. The objective `λ(τ) J` and the
   regularizer `ρ Ω` are evaluated on the Tweedie estimate `x̂_0 = (x − σ ε̂) / √ᾱ`, and their gradient is added to
   `ε̂` in `ε` units (`σ / √ᾱ`). `λ` follows `guidance_ramp`; the default `cosine-late` ramps it in over the last half
   of the schedule.
2. **Projection** `Π_C`, after the `x̂_0` estimate and after the step: `DesignSpace.project` on the design (for the
   row layout of *Protect the Village* and the toy, `gem/sample.py: project_rows`: box clamp, renormalization of the
   yaw's `(cos, sin)`, then budget scaling) and `SamplerHooks.project_x` on the trajectory.
3. **Recurrence `R`.** `gem/sample.py: renoise` sends the state back to the same level with `q(z_τ | z_{τ⁺})`, and the
   level is descended again, `R` times in total.
4. **Population `P` and resampling.** Every `resample_every` levels, `pem_weights` / `pem_resample` draw `P` members
   from `w = softmax(−Ē_total / T_pem)` (multinomial), where `Ē_total` is the intensive composed criterion read at the
   Tweedie estimate. `ess_min > 0` resamples only when the effective sample size falls below `ess_min · P`.
5. **Selection and verification `K_v`.** `rank_finals` (the default `SamplerHooks.select`) re-scores the final
   population by `Ē_total` and keeps the top `K_v`; `Sampler.submit` writes them as a `gem/verify.py: Submission`. The
   benchmark's `Verifier` reruns each submitted design in the true simulator and reports the best (`best_of`,
   `VerifyResult`).

`gem/sample.py: Sampler.run` drives the loop (plans × population × `S` levels × `R`), `SamplerConfig` holds the dials,
and `create_sampler` reads the noise schedule from the checkpoint meta. One instance costs `NFE = P · S · R`
energy-gradient evaluations. The four dials (`fig:it-concept`) and the paper's main-table values (`tab:impl-inference`):

| Dial | Flag | What it buys | Main tables |
|---|---|---|---|
| depth `S` | `--steps` | more noise levels: thinking longer | 120; 100 on `scale` |
| recurrence `R` | `--recur` | re-noise and descend again at the same level: revising | 1 |
| population `P` | `-P` | candidates in parallel; resampling clones the low-energy ones | 32; 16 on `scale` |
| verification `K_v` | `--top` | the lowest-energy designs are run in the true simulator | 8 |

The other main-table settings: resampling every 10 levels at `T_pem = 0.4`, `λ = 2.0` at its peak, `ρ = 0.5`.

## 5. Hand-off, checkpoints and the command line

| Concept | Code |
|---|---|
| the hand-off to the simulator | `gem/verify.py`: `Submission` (stdlib and numpy only, so the simulator environments read it), `to_ptv_design_json` / `from_ptv_design_json`, `best_of`, `VerifyResult` |
| checkpoints | `gem/checkpoint.py: find_checkpoint(name_or_path, legacy=bench.load_legacy)`: a registered name or a path; a gem envelope (`format`, `cfg`, `state`, `meta` with model, benchmark, `fg_spec_hash`, noise schedule, git) or a file in the benchmark's own layout that its `load_legacy` rebuilds (the checkpoints written by the *Protect the Village* trainer); `write_envelope`, `make_meta` |
| benchmark discovery | `gem/registry.py`: `BENCHMARKS`, `VERIFIERS` and `VISUALIZERS` (empty: no visualizer is shipped) as `"module:attr"` strings, `ENVS` (the environment each one is imported in), `get_verifier` (never imports the Benchmark class, so simulator environments stay free of PyTorch) |
| the command line | `gem/cli.py`: shared argparse groups (`add_model_args`, `add_sampler_args`, `add_train_args`), YAML configs (`load_yaml_config`, `parse_with_config`; precedence CLI > checkpoint meta for the noise schedule only > YAML > defaults), `run_name`, the output guard `guard_out`, `require_env` |
| data roots | `gem/paths.py`: `GEM_DATA_ROOT`, `GEM_RUNS_ROOT`, `GEM_CACHE` from the environment, then an optional `site.env` at the repository root, then `<repo>/data`, `<repo>/results`, `<repo>/results/cache` |

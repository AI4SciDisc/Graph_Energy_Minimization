# Adding a model

Models are named presets, as in DiT's `DiT_models`: a preset name is a choice of `--model`, part of the run-directory
name, and stored in the meta of every checkpoint `gem.train.Trainer` exports. Swapping the model never touches a
benchmark's folder, and `gem/` never imports `models/`: the entry point builds the modules and hands them to
`gem.create_energy`.

## The registry

[`models/registry.py`](../models/registry.py) holds three tables of `ModelPreset(name, encoder, hidden, vec_dim,
elem_layers, extra, expected_params, status)`:

| Table | Holds | Realized by |
|---|---|---|
| `MODELS` | energies of the family `gem_v2` (GEMv2, the energy class of *Protect the Village*) | the family builder that the owning benchmark registers when it is imported (`register_family_builder`; models never import a benchmark) |
| `FG_MODELS` | energies of the generic `gem.energy.FactorGraphEnergy` | `build_fg_modules(preset, spec)` -> `models/heads.py: build_relation_modules` |
| `SURROGATES` | the GNS-family forward surrogates (family `gns`), also usable as frozen scene encoders; not energies | `benchmarks/ptv/backbones/gns.py` |

Print them:

```bash
python -c "import models.registry as R; print(R.preset_table((R.MODELS, R.FG_MODELS, R.SURROGATES)))"
```

`GEM-DS/192` is the *Protect the Village* model of the paper and `GEM-Toy/32` the toy's. The graph-encoder presets
`GEM-GNS/84`, `GEM-IN/84`, `GEM-DPI/84` and `GEM-NRI/66` are parameter-matched to `GEM-DS/192` and marked
`experimental`: the paper's models are DeepSets. `expected_params` is asserted when a preset is built, so a silent
architecture change fails loudly.

## A new preset of an existing encoder

Register it in `models/registry.py`, next to the others, so that it exists before an entry point builds its
`--model` choices:

```python
register_model("GEM-DS/256", _p("GEM-DS/256", "deepsets", 256, extra={"tau_emb": 32, "scene_dim": 0},
                                status="experimental"))                    # family gem_v2: a GEMv2 energy
register_fg_model("GEM-Toy/64", _p("GEM-Toy/64", "deepsets", 64, vec_dim=4, extra={"tau_emb": 16},
                                   status="experimental"))                 # the generic FactorGraphEnergy
```

Fill in `expected_params` once you have built it (`models.registry.count_params`). Then train on any benchmark that
accepts the preset:

```bash
python benchmarks/toy/train.py --model GEM-DS/32 --data /path/to/toy_data --out /path/to/train
python benchmarks/ptv/train.py --axis parts --stage 1 --model GEM-DS/128 --out /path/to/train
```

## A new encoder

1. Implement the slice-encoder interface of `models/encoders.py: DeepSetsSliceEncoder`: the constructor
   `(elem_in, cond_in, hidden, vec_dim, elem_layers)`, `embed(feats, seg=None)` (per-element representation; the
   method does the pooling) and `head(pooled, cond)` (the norm-form vector; zero-initialize its last layer).
2. Register the class with `models.encoders.register_encoder(name, cls)` (the GEMv2 path) or add it to
   `models/heads.py: SET_ENCODERS` and `models.registry.FG_ENCODERS` (the generic path).
3. Add a row to `models.registry.ENCODER_TRAITS`. `register_model` refuses an encoder without one:

| Trait | Meaning | deepsets | gns / in / nri / dpi |
|---|---|---|---|
| `SUPPORTS` | the relation kinds `embed` accepts | `{"set"}` | `{"set"}` |
| `NEEDS_POSITIONS` | leading element columns that must be positions | 0 | 3 (they build a radius graph on `feats[..., :3]`) |
| `TWICE_DIFFERENTIABLE` | training backpropagates through `∇E` (`create_graph=True`), so the encoder must be twice differentiable | True | True |

`models.registry.check_compatible(preset, spec)` reads these traits and raises `ModelCompatError` when a relation of
the benchmark's `FactorGraphSpec` has a kind the encoder does not support, when a set relation's `pos_cols` do not
cover the positions the encoder reads (for example a graph encoder on a benchmark without positions), or, for the
`gem_v2` family, when the spec is not 3-D. `build_energy_modules` and `build_fg_modules` call it before building.

## A new family

A family is an energy (or surrogate) class with its own config that a benchmark brings itself. The benchmark that
owns the class registers how a preset becomes its config and module, at import time:

```python
models.registry.register_family_builder("gem_v2", config=gem_v2_config, model=_gem_v2_model, provider=__name__)
```

(`benchmarks/ptv/benchmark.py: register_model_families`, which also registers the `gns` family). The family names
are fixed in `models.registry.FAMILIES`; a new benchmark should use the generic path (`FG_MODELS`) instead.

## How `--model` reaches the entry points

1. The entry builds its parser with `gem.cli.add_model_args(parser, choices=...)`. The toy and *Protect the Village*
   pass `Bench.model_choices()` (the toy: the `FG_MODELS` plus the DeepSets presets of `MODELS`; *Protect the Village*:
   the `gem_v2` presets).
2. The value comes from the command line, else the `model:` key of the benchmark's YAML config, else the default.
3. Training builds the modules from the preset: the toy calls `build_fg_modules(preset, bench.graph_spec())` and
   `gem.create_energy(bench, None, modules=...)`; *Protect the Village* builds the GEMv2 config with the registered
   family builder and wraps the module in `gem.energy.LegacyEnergyAdapter`.
4. Design reads the architecture back from the checkpoint: *Protect the Village* through
   `gem.checkpoint.find_checkpoint(ckpt, legacy=bench.load_legacy)`, the toy from `meta["model"]` of its envelope.
5. Run directories carry the preset name with `/` replaced by `-`, for example `ptv-parts-GEM-DS-192-stage1-seed0`.

## Tests

```bash
python -m pytest tests            # or, without pytest:  python tests/run_all.py
```

`tests/test_ptv_benchmark.py` builds the *Protect the Village* presets and checks their factor-graph spec;
`tests/test_layering.py` enforces that `models/` imports only `gem.graph`, `gem.primitives` and `models.*` from this
repository.

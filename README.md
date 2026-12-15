<div align="center">

# Graph Energy Minimization (GEM)

**Scaling Inverse Design with Graph Energy Minimization**

Yu Yao, Yilun Du

[![arXiv](https://img.shields.io/badge/arXiv-2612.21795-b31b1b.svg)](https://arxiv.org/abs/2612.21795)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-yuyao--mit%2FGraph--Energy--Minimization-yellow)](https://huggingface.co/yuyao-mit/Graph-Energy-Minimization)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-112%20GB-yellow)](https://huggingface.co/datasets/yuyao-mit/Graph-Energy-Minimization)
[![SI](https://img.shields.io/badge/Supplementary-PDF-blue)](supplementary-information.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<table>
<tr>
<td align="center"><img src="assets/gem_parts.gif" width="100%"><br><b>More parts</b>: trained with at most 3 walls,<br>designs 8 walls</td>
<td align="center"><img src="assets/gem_scale.gif" width="100%"><br><b>Larger scale</b>: trained on 1x the flood,<br>designs for 3x</td>
<td align="center"><img src="assets/gem_material.gif" width="100%"><br><b>New materials</b>: trained on one or two materials,<br>designs for a three-material flow</td>
</tr>
</table>

<p align="center"><i>Protect the Village: GEM places the walls that keep a flood away from the village, on problems it never saw
during training. Every clip is a rollout of GEM's design in the true MLS-MPM simulator; one test instance per axis.</i></p>

Inverse design optimizes the inputs of a physical system for a desired outcome. GEM does not learn one monolithic
mapping from a problem to its solution. It learns a small vocabulary of reusable, noise-conditioned **energy
functions**, one per relation type, from small and tractable problems. A new problem is mapped to a factor graph, the
learned relations are instantiated on that graph and summed into one energy landscape together with the design
objective, and the design is found by minimizing this landscape. Problems with more parts, a larger scale or an unseen
combination of materials are handled by recomposing the same relations, without retraining.

<p align="center"><img src="assets/concept.png" width="90%"></p>

- Paper: [arXiv:2612.21795](https://arxiv.org/abs/2612.21795)
- Supplementary information of the paper: [`supplementary-information.pdf`](supplementary-information.pdf)
- A two-page map from the paper's equations to the code: [`docs/method.md`](docs/method.md)

This first release contains the complete Python implementation of the method, its networks, and the two benchmarks
needed to run it end to end. Baseline implementations, the figure and rendering pipelines, and cluster job scripts will
be added later.

## GEM and the baselines on one test instance

<p align="center"><img src="assets/parts_compare.gif" width="100%"></p>

The *parts* instance of the paper's qualitative figure (8 walls; the models were trained with at most 3). Each panel
is the true-simulator rollout of the design that a method submits; the value is the peak fraction of the flood
inside the village in that rollout (lower is better). Every baseline reads the scene through a learned surrogate (DPI-Net on this
panel): Backprop descends its gradient, CEM searches it with the cross-entropy method, COMs first makes it
conservative, DiffPhyCon denoises the design jointly with the trajectory, and CinDM composes diffusion models. The
paper reports all methods with four surrogate backbones over many instances.

## Repository layout

```text
gem/                  the method: factor graphs, energy assembly, training, guided sampling, verification hand-off
  graph.py            relation vocabulary and FactorGraphSpec
  energy.py           FactorGraphEnergy (calibrated sum of relation energies), create_energy
  losses.py           denoising score matching through the energy gradient, InfoNCE on the intensive energy
  train.py            Trainer (accumulation, EMA, resumable checkpoints)
  sample.py           Sampler: annealed, guided, projected descent with recurrence, population and resampling
  diffusion.py        noise schedules
  verify.py           Submission / VerifyResult, the hand-off between the designer and the simulator
  benchmark.py        the protocols a benchmark implements
  checkpoint.py, registry.py, cli.py, paths.py, primitives.py
models/               networks: relation heads, slice encoders, message-passing blocks, model presets
benchmarks/
  toy/                a 2-D deflector world in NumPy: the whole pipeline on a CPU in minutes
  ptv/                Protect the Village: 3-D MLS-MPM flood simulator, data generation, training, design, evaluation
docs/                 method.md, adding_a_benchmark.md, adding_a_model.md
envs/                 conda environments
tests/                unit and end-to-end tests
```

The layering is strict: `gem/` imports neither `models/` nor `benchmarks/`; `models/` knows no benchmark; each
benchmark implements the protocols of `gem/benchmark.py` and never imports another benchmark.

## Installation

```bash
git clone https://github.com/AI4SciDisc/Graph_Energy_Minimization.git
cd Graph_Energy_Minimization
conda env create -f envs/gem.yml        # training and design: PyTorch
conda activate gem
pip install -e .
```

The *Protect the Village* simulator runs in its own environment (Taichi, no PyTorch):

```bash
conda env create -f envs/ptv_sim.yml    # data generation and true-simulator evaluation
```

Every entry script checks that it runs in the environment it was written for (`gem` needs PyTorch 2, `ptv_sim` needs
Taichi 1.7); set `GEM_SKIP_ENV_CHECK=1` to use a different setup.

Data and results go to `./data` and `./results` unless `GEM_DATA_ROOT` / `GEM_RUNS_ROOT` are set (or `--out` is
given); see [`gem/paths.py`](gem/paths.py).

## Quick start: the toy benchmark (CPU, minutes)

```bash
OUT=results/toy
python benchmarks/toy/generate.py --out $OUT/data                                   # 96 records with K <= 2 deflectors
python benchmarks/toy/train.py    --data $OUT/data --out $OUT/train --no-resume     # learn the relation energies
python benchmarks/toy/design.py   --tier k6 --ckpt $OUT/train/model_ema.pt --out $OUT/designs   # compose them for K = 6
python benchmarks/toy/evaluate.py --designs $OUT/designs --out $OUT/eval            # rerun the designs in the true world
```

The model is trained on scenes with at most two deflectors and designs scenes with six. Details:
[`benchmarks/toy/README.md`](benchmarks/toy/README.md).

## Protect the Village

Barriers are placed on a 3-D terrain to protect a village from a flood simulated with MLS-MPM. The benchmark has three
generalization axes: `parts` (more barriers than in training, 4 to 8), `scale` (2x to 6x the flood volume) and
`material` (unseen combinations of water, rock and snow).

Pre-trained weights and the training data are on the Hugging Face Hub (`pip install huggingface_hub`):

| | Repository | Content |
|---|---|---|
| Weights | [`yuyao-mit/Graph-Energy-Minimization`](https://huggingface.co/yuyao-mit/Graph-Energy-Minimization) | `gem-ptv-parts`, `gem-ptv-scale`, `gem-ptv-material` (GEM-DS/192, 347k parameters each) |
| Data | [`yuyao-mit/Graph-Energy-Minimization`](https://huggingface.co/datasets/yuyao-mit/Graph-Energy-Minimization) (dataset) | 8,100 simulated training scenes: `parts` 26 GB, `scale` 54 GB, `material` 32 GB |

```bash
# design with the pre-trained weights (downloaded on first use to results/pretrained/), then verify in the simulator
python benchmarks/ptv/design.py --axis parts --tier k8 --ckpt gem-ptv-parts

# the training records of one axis, in the layout that generate.py writes
hf download yuyao-mit/Graph-Energy-Minimization --repo-type dataset --include "parts/*" --local-dir data/ptv_v1
```

The full pipeline, from simulation to verification:

```bash
# 1. training data (ptv_sim environment, GPU); skip this step when the records were downloaded
python benchmarks/ptv/generate.py records --axis parts --regime all

# 2. train the energy in two stages (gem environment, GPU)
python benchmarks/ptv/train.py --axis parts --stage 1        # relations, on scenes with K <= 2 barriers
python benchmarks/ptv/train.py --axis parts --stage 2        # composition, on scenes with K = 3 barriers

# 3. design: compose the learned relations on test instances with K = 8 barriers
python benchmarks/ptv/design.py --axis parts --tier k8 \
    --ckpt results/train/ptv-parts-GEM-DS-192-stage2-seed0/model_ema.pt

# 4. verify the submitted designs in the true simulator (ptv_sim environment)
python benchmarks/ptv/evaluate.py --designs results/designs/ptv-parts-k8-GEM-DS-192-S120-R1-P32-Kv8-seed0
```

The defaults are the paper's settings ([`benchmarks/ptv/configs/`](benchmarks/ptv/configs)); every entry accepts
`--dry-run` to print the resolved configuration without running, and `--help`. The 260 test instances of the paper are
shipped in [`benchmarks/ptv/splits/`](benchmarks/ptv/splits). Details:
[`benchmarks/ptv/README.md`](benchmarks/ptv/README.md).

### Inference-time computation

One design costs `NFE = P x S x R` energy-gradient evaluations, and harder problems can be given more of them without
retraining:

| Dial | Flag | Meaning |
|---|---|---|
| depth `S` | `--steps` | number of noise levels of the annealed descent |
| recurrence `R` | `--recur` | re-noise and descend again at the same level |
| population `P` | `-P` | candidates optimized in parallel, resampled by their composed energy |
| verification `K_v` | `--top` | lowest-energy designs that are checked in the true simulator |

## Using GEM on your own problem

A benchmark tells GEM how an instance becomes a factor graph (`graph_spec`, `build_static`), what its design space and
objective are, and how to noise and corrupt its training windows. The method code is shared:

```python
import gem
from gem.train import Trainer, TrainConfig
from models.registry import build_fg_modules

bench = MyBenchmark(...)                                    # implements the protocols of gem/benchmark.py
modules = build_fg_modules("GEM-Toy/32", bench.graph_spec())  # one network per relation type
energy = gem.create_energy(bench, None, modules=modules)    # the composed, calibrated energy of a factor graph

Trainer(bench, energy, TrainConfig(), out_dir, hooks=bench.train_hooks()).fit()          # denoising score matching + InfoNCE
sampler = gem.create_sampler(energy, bench, sampler_cfg, hooks=bench.sampler_hooks(),
                             obj=bench.objective(), space=bench.design_space())
result = sampler.run(instance, generator)                   # annealed, guided, projected descent on the composed energy
```

[`benchmarks/toy/`](benchmarks/toy) is a complete, small example of these protocols;
[`docs/adding_a_benchmark.md`](docs/adding_a_benchmark.md) and [`docs/adding_a_model.md`](docs/adding_a_model.md) walk
through them.

## Tests

```bash
python -m pytest tests            # or, without pytest:  python tests/run_all.py
```

The tests run on a CPU in about a minute and need neither data nor the simulator.

## Citation

```bibtex
@article{yao2026gem,
  title   = {Scaling Inverse Design with Graph Energy Minimization},
  author  = {Yao, Yu and Du, Yilun},
  journal = {arXiv preprint arXiv:2612.21795},
  year    = {2026}
}
```

## License

MIT, see [`LICENSE`](LICENSE).

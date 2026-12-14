"""Benchmark-side protocols: what a benchmark package hands the method.

Protocol classes and the four data records only; no behaviour lives here. Torch is referenced in annotations
only (``TYPE_CHECKING``), so this module imports in every environment; the concrete implementations
(Protect the Village, toy) live under ``benchmarks/<b>/`` and are found through ``gem.registry``.

All protocols are ``runtime_checkable`` so tests can assert structural conformance.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Dict, Iterator, List, Literal, Mapping, Optional, Protocol, Sequence,
                    Tuple, runtime_checkable)

from gem.graph import FactorGraphSpec, Relation
from gem.verify import Submission, VerifyResult

if TYPE_CHECKING:                                # never imported at runtime: this module must load without torch
    import numpy as np
    from torch import Tensor, nn
    from gem.energy import EnergyModel

__all__ = [
    "DesignSpace", "Objective", "Window", "Candidate", "Instance", "LossTerm", "LossKind",
    "TrainHooks", "SamplerHooks", "Featurizer", "UnitFrames", "Benchmark", "Verifier", "Visualizer",
    "VerifyResult", "Submission",
]

LossKind = Literal["dsm_x", "dsm_z", "info_nce"]
UnitFrames = Any                                 # per-unit frame record of Featurizer.unit_frames (opaque here)


@runtime_checkable
class DesignSpace(Protocol):          # the design rows z [k_max, row_dim] and their constraint set
    k_max: int
    row_dim: int
    noised_cols: Optional[Sequence[int]]                    # None = every column is noised

    def encode(self, design) -> Tuple["np.ndarray", "np.ndarray"]: ...
    def decode(self, z: "np.ndarray", zmask: "np.ndarray"): ...
    def project(self, z: "Tensor", zmask: "Tensor", cand: "Candidate") -> "Tensor": ...   # projection onto Omega
    def renorm_noised(self, z: "Tensor", zmask: "Tensor") -> "Tensor": ...                # e.g. PtV (cos, sin) renorm
    def sample(self, rng, k: int): ...
    def check(self, design) -> bool: ...


@runtime_checkable
class Objective(Protocol):            # J is ALWAYS minimised by the method; a reward-type benchmark returns -J
    def cost(self, x0_hat: "Tensor", z0_hat: "Tensor", zmask: "Tensor", cand: "Candidate") -> "Tensor": ...
        # differentiable surrogate of the task objective on the denoised estimate (x0_hat, z0_hat)

    def penalty(self, z0_hat: "Tensor", zmask: "Tensor", cand: "Candidate") -> "Tensor": ...
        # soft design-constraint penalty on z0_hat


@dataclass
class Window:                         # one training sample: a temporal window of one record
    static: Any
    X: "Tensor"
    t0: int
    z: "Tensor"
    zmask: "Tensor"
    x_noised: "Tensor"                # [H,N] bool: the rows that are noised (PtV: the spawned particles)
    z_noised_cols: "Tensor"           # [row_dim] bool
    record_id: str


@dataclass
class Candidate:                      # one population member (each member carries its own static)
    static: Any
    x0: "Tensor"
    X: "Tensor"
    z: "Tensor"
    zmask: "Tensor"
    n: int
    ctx: Dict[str, Any]


@dataclass
class Instance:                       # one test problem
    instance_id: str
    tier: str
    scene: Mapping[str, Any]
    ref: Dict[str, Any]
    meta: Dict[str, Any]
    # instance_id identifies the problem, never the design: PtV uses sha1(SceneSpec.to_json())[:16]


@dataclass
class LossTerm:                       # one weighted term of the training objective
    kind: Literal["dsm_x", "dsm_z", "info_nce"]
    relations: Optional[Sequence[Relation]] = None   # None = all; a design InfoNCE uses ("unit", "pair", "global")
    weight: float = 1.0
    temp: float = 1.0
    level_range: Optional[Tuple[int, int]] = None    # the term draws its own level in [lo, hi] with fresh noise
    readout: Literal["intensive", "per_unit"] = "intensive"   # per_unit: E / K (active design rows)
    negatives: Optional[str] = None                  # name of a TrainHooks negatives family, e.g. "wrong_design", "all"

    def __post_init__(self) -> None:
        if self.kind not in ("dsm_x", "dsm_z", "info_nce"):
            raise ValueError("LossTerm.kind must be dsm_x | dsm_z | info_nce, got %r" % (self.kind,))
        if self.readout not in ("intensive", "per_unit"):
            raise ValueError("LossTerm.readout must be intensive | per_unit, got %r" % (self.readout,))


@runtime_checkable
class TrainHooks(Protocol):           # the benchmark-specific parts of training
    def noise_x(self, w: Window, sqrt_a, sigma, eps) -> "Tensor": ...     # forward-noise the trajectory window
    def noise_z(self, w: Window, sqrt_a, sigma, eps) -> "Tensor": ...     # forward-noise the design rows
    def negatives(self, family: str, w: Window, rng) -> Sequence[Tuple["Tensor", "Tensor", "Tensor"]]: ...
        # InfoNCE negatives (X_c, z_c, zmask_c) of the named family (LossTerm.negatives)
    def loss_terms(self) -> Sequence[LossTerm]: ...
        # PtV: [dsm_x, dsm_z, info_nce]. The toy benchmark restricts dsm_x / dsm_z to relation subsets and adds a second
        # info_nce on the design relations with its own level_range, the per_unit readout and "wrong_design" negatives.


@runtime_checkable
class SamplerHooks(Protocol):         # the benchmark-specific parts of the design loop
    def outer_plans(self, inst: Instance) -> Sequence[Mapping]: ...    # default [{}]; one sub-population per plan
    def population_split(self, inst: Instance, plans: Sequence[Mapping], P: int) -> List[int]: ...
        # default [P // len(plans)] * len(plans)
    def init_candidates(self, inst, plan, P: int, gen) -> List[Candidate]: ...   # the initial population of one plan
    def rebuild(self, cand, X, z, lvl: int, gen) -> Optional[Tuple[Candidate, "Tensor", "Tensor"]]: ...
        # default None; for benchmarks whose particle count N changes with the design mid-run
    def project_x(self, cand: Candidate, X: "Tensor") -> "Tensor": ...     # e.g. PtV clamps to the unit box
    def select(self, finals: Sequence[Dict], K_v: int) -> List[Dict]: ...
        # default: sort ALL plans' finals by intensive E, take K_v. Any further selection options are benchmark
        # sampler args (Benchmark.add_args), NOT SamplerConfig fields.


@runtime_checkable
class Featurizer(Protocol):           # only for benchmarks on FactorGraphEnergy (toy); contract in gem/energy.py
    spec: FactorGraphSpec

    def lattice(self, static) -> Tuple["Tensor", float, Tuple[int, ...]]: ...
    def element_features(self, static, X_win: "Tensor", t0: int) -> "Tensor": ...
    def flow_cond(self, static, cell_ids: "Tensor", t0: int) -> "Tensor": ...
    def unit_frames(self, static, z, zmask) -> "UnitFrames": ...
    def unit_membership(self, static, X_win, frames, k: int) -> "Tensor": ...
    def unit_cond(self, static, frames, k: int, t0: int) -> "Tensor": ...
    def pair_features(self, static, frames, a, b) -> "Tensor": ...                      # the method symmetrises
    def global_features(self, static, z, zmask) -> "Tensor": ...                        # must accept K = 0


@runtime_checkable
class Benchmark(Protocol):
    name: str
    envs: Mapping[str, str]                                   # {"learn": "gem", "sim": "ptv_sim"}
    verifier: str                                             # "module:attr" of the Verifier (resolved in the sim env; see gem.registry)
    visualizer: str

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None: ...   # benchmark-only options, e.g. PtV --axis
    def graph_spec(self) -> FactorGraphSpec: ...
    def build_static(self, scene: Mapping) -> Any: ...        # per-scene constants of the energy
    def legacy_energy(self, preset: Any) -> Optional["EnergyModel"]: ...   # its own energy; None -> FactorGraphEnergy
    def load_legacy(self, ckpt: Dict[str, Any]) -> Optional[Tuple["nn.Module", Dict]]: ...
        # checkpoint formats of THIS benchmark other than the gem.checkpoint envelope; None = not mine
    def featurizer(self) -> Optional[Featurizer]: ...
    def design_space(self) -> DesignSpace: ...
    def objective(self) -> Objective: ...
    def windows(self, split: str, stage: int, seed: int) -> Iterator[Window]: ...  # training samples
    def train_hooks(self) -> TrainHooks: ...
    def sampler_hooks(self) -> SamplerHooks: ...
    def instances(self, tier: str, limit: Optional[int] = None) -> Sequence[Instance]: ...   # PtV reads splits/paper_instances.json


@runtime_checkable
class Verifier(Protocol):             # sim env only; never imports torch
    metric: str
    lower_is_better: bool

    def verify(self, sub_path: Path, out_dir: Path, *, arch: str = "cuda", horizon_override: Optional[int] = None) -> VerifyResult: ...
        # re-simulates the designs of a gem.verify.Submission and scores them


@runtime_checkable
class Visualizer(Protocol):
    def visualize(self, sub_path: Path, out_dir: Path, **kwargs) -> Path: ...

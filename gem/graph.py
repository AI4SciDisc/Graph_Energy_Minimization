"""Relation vocabulary and factor-graph declaration.

stdlib only, torch-free, parses on python 3.9 (this module is imported by the simulator-side
environments).

Persisted names are never renamed: the paper vocabulary (``flow / unit / pair / global``) is an alias layer
over the code keys of ``energy_terms`` (``flow / mod / pair / glob``) and over the
state_dict prefixes (``flow_enc / mod_enc / pair_head / glob_head``). ``RELATIONS`` is
also the summation order of the total energy (bitwise: E = sum over relations in this order).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Iterable, Literal, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Relation", "RELATIONS", "CODE_KEY", "MODULE_ATTR", "RELATION_OF_CODE",
    "RelationKind", "RelationForm", "Calibration",
    "RelationSpec", "FactorGraphSpec", "GraphConfig",
    "code_keys", "relations_of", "spec_hash",
]

Relation = Literal["flow", "unit", "pair", "global"]
RELATIONS: Tuple[Relation, ...] = ("flow", "unit", "pair", "global")   # also the summation order (bitwise)
# Persisted names are never renamed; the paper vocabulary is an alias layer only.
CODE_KEY: Dict[str, str] = {"flow": "flow", "unit": "mod", "pair": "pair", "global": "glob"}                    # energy_terms keys
MODULE_ATTR: Dict[str, str] = {"flow": "flow_enc", "unit": "mod_enc", "pair": "pair_head", "global": "glob_head"}  # state_dict prefixes
RELATION_OF_CODE: Dict[str, str] = {v: k for k, v in CODE_KEY.items()}

RelationKind = Literal["set", "vector", "graph"]
RelationForm = Literal["norm", "residual"]
Calibration = Literal["coverage", "pairs", "edges", "once"]

_KINDS = ("set", "vector", "graph")
_FORMS = ("norm", "residual")
_CALIBRATIONS = ("coverage", "pairs", "edges", "once")


def code_keys(relations: Optional[Iterable[str]] = None) -> Tuple[str, ...]:
    """Paper relation names -> ``energy_terms`` code keys, in the given order (``None`` = all, RELATIONS order).

    Code keys are accepted too (``"mod"`` -> ``"mod"``), so callers may mix the two vocabularies.
    """
    if relations is None:
        return tuple(CODE_KEY[r] for r in RELATIONS)
    out = []
    for r in relations:
        if r in CODE_KEY:
            out.append(CODE_KEY[r])
        elif r in RELATION_OF_CODE:
            out.append(r)
        else:
            raise ValueError("unknown relation %r (expected one of %s or a code key %s)"
                             % (r, RELATIONS, tuple(RELATION_OF_CODE)))
    return tuple(out)


def relations_of(codes: Iterable[str]) -> Tuple[str, ...]:
    """``energy_terms`` code keys -> paper relation names (unknown codes pass through)."""
    return tuple(RELATION_OF_CODE.get(c, c) for c in codes)


@dataclass(frozen=True)
class RelationSpec:
    name: Relation
    kind: Literal["set", "vector", "graph"]   # set: pooled over smooth-membership elements (flow, unit)
                                              # vector: fixed features (pair, global)
                                              # graph: benchmark-supplied edge_index + typed edges
    elem_dim: Optional[int] = None            # "set": per-element width (PtV ELEM_DIM = 14)
    cond_dim: int = 0                         # per-factor conditioning (+ tau embedding + scene_dim)
    pos_cols: Optional[Tuple[int, int]] = None  # element columns holding positions (graph encoders read feats[..., :3])
    form: Literal["norm", "residual"] = "norm"  # only "norm" (E_f = ||v_f||^2) is implemented by FactorGraphEnergy
    edge_types: Tuple[str, ...] = ()          # "graph" only, e.g. ("attach", "mirror", "spine")
    calibration: Literal["coverage", "pairs", "edges", "once"] = "coverage"
                                              # coverage: /c_p, /c_m; pairs: /(K-1); edges: node /K, edge /(K-1); once
    folds_into: Optional[Relation] = None     # add this relation's energy into another relation's term
                                              # (not implemented by FactorGraphEnergy)
    weight: float = 1.0                       # w_f in E = sum_f w_f E^{r_f}

    def __post_init__(self) -> None:
        if self.name not in RELATIONS:
            raise ValueError("RelationSpec.name must be one of %s, got %r" % (RELATIONS, self.name))
        if self.kind not in _KINDS:
            raise ValueError("RelationSpec.kind must be one of %s, got %r" % (_KINDS, self.kind))
        if self.form not in _FORMS:
            raise ValueError("RelationSpec.form must be one of %s, got %r" % (_FORMS, self.form))
        if self.calibration not in _CALIBRATIONS:
            raise ValueError("RelationSpec.calibration must be one of %s, got %r" % (_CALIBRATIONS, self.calibration))
        if self.folds_into is not None and self.folds_into not in RELATIONS:
            raise ValueError("RelationSpec.folds_into must be a relation or None, got %r" % (self.folds_into,))
        # JSON round trips turn tuples into lists; normalise so to_json() / hash() are stable
        if self.pos_cols is not None and not isinstance(self.pos_cols, tuple):
            object.__setattr__(self, "pos_cols", tuple(int(c) for c in self.pos_cols))
        if not isinstance(self.edge_types, tuple):
            object.__setattr__(self, "edge_types", tuple(str(e) for e in self.edge_types))

    @property
    def code(self) -> str:
        """The ``energy_terms`` key of this relation (``flow / mod / pair / glob``)."""
        return CODE_KEY[self.name]

    @property
    def module_attr(self) -> str:
        """The state_dict prefix of this relation's model (``flow_enc / mod_enc / pair_head / glob_head``)."""
        return MODULE_ATTR[self.name]


@dataclass(frozen=True)
class FactorGraphSpec:                        # declared by a Benchmark; hash stamped into every checkpoint
    name: str                                 # "ptv/parts@gem_v2", "toy/deflector@1"
    dim: int                                  # D (PtV 3; toy 2)
    row_dim: int                              # design row width (PtV 5)
    k_max: int
    relations: Tuple[RelationSpec, ...]
    window_h: int = 32
    window_stride: int = 16

    def __post_init__(self) -> None:
        rels = tuple(r if isinstance(r, RelationSpec) else RelationSpec(**r) for r in self.relations)
        object.__setattr__(self, "relations", rels)
        names = [r.name for r in rels]
        if len(set(names)) != len(names):
            raise ValueError("FactorGraphSpec %r declares a relation twice: %s" % (self.name, names))
        for r in rels:
            if r.folds_into is not None and r.folds_into not in names:
                raise ValueError("relation %r folds into %r which is not declared" % (r.name, r.folds_into))

    def to_json(self) -> str:
        """Canonical JSON (sorted keys, no whitespace). Every field takes part, so ``hash()`` changes whenever a
        field value changes -- which is the point: the hash is stamped into checkpoints."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def hash(self) -> str:                    # sha1(to_json())[:16]
        return spec_hash(self.to_json())

    @classmethod
    def from_json(cls, s: str) -> "FactorGraphSpec":
        d = json.loads(s)
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FactorGraphSpec":
        d = dict(d)
        d["relations"] = tuple(RelationSpec(**r) if not isinstance(r, RelationSpec) else r for r in d["relations"])
        return cls(**d)

    def relation(self, name: str) -> RelationSpec:
        """Look a relation up by paper name or code key."""
        for r in self.relations:
            if r.name == name or r.code == name:
                return r
        raise KeyError("%r declares no relation %r (has %s)" % (self.name, name, [r.name for r in self.relations]))

    @property
    def relation_names(self) -> Tuple[str, ...]:
        return tuple(r.name for r in self.relations)

    @property
    def codes(self) -> Tuple[str, ...]:
        """``energy_terms`` keys of the declared relations, in declaration order."""
        return tuple(r.code for r in self.relations)


def spec_hash(canonical_json: str) -> str:
    """sha1 of the canonical JSON, first 16 hex characters (the same rule as the PtV scene id)."""
    return hashlib.sha1(canonical_json.encode("utf-8")).hexdigest()[:16]


@dataclass
class GraphConfig:                            # the benchmark-agnostic half of GEMv2Config, same names and defaults
    patch_size: float
    win_h: int = 32
    win_stride: int = 16
    unit_plateau: float = 0.5
    gate_mass: float = 2.0
    eps_mass: float = 1e-6
    pad_slots: int = 2
    chunk_frames: int = 8
    checkpoint: bool = True
    unit_readout: str = "pool"      # "pool" (per-element embed -> PoU mean over frames x members, the method) | "moments"
    unit_slots: int = 0              # "moments": members per unit slot (max over the units); the readout's input width is unit_slots * 4 * D

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def field_names(cls) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

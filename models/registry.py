"""models.registry -- named model presets for GEM, the analogue of DiT's ``DiT_models``.

``models/`` never imports a benchmark. The preset TABLES are plain data here; the classes a preset is realised by
belong to the benchmark that owns them, which REGISTERS a family builder when it is imported
(``register_family_builder``):

    family "gem_v2"     GEMv2Config / GEMv2           benchmarks/ptv/gem_v2.py              registered by benchmarks.ptv.benchmark
    family "gns"        GNSConfig / GNSSurrogate      benchmarks/ptv/backbones/gns.py       registered by benchmarks.ptv.benchmark
                                                      (surrogate_config: presets -> GNSConfig)

``build_config`` / ``build_model`` / ``build_energy_modules`` (precedence overrides > preset.extra > preset fields >
the config class's defaults; ``expected_params`` assertion; RelationModules key contract) dispatch to the registered
builder; a family whose benchmark has not been imported raises ModelBuildError naming it. The GENERIC builders use
models.* only: ``build_fg_modules`` (models.heads, for ``gem.energy.FactorGraphEnergy``), ``build_slice_encoder``
(models.encoders) and ``build_mp_stack`` (models.blocks).

Everything torch-related is imported inside functions, so ``import models.registry`` is cheap and torch-free: an entry
script takes its ``--model`` choices from ``MODELS`` / ``SURROGATES`` before torch is needed, and the module parses on
py3.9. Layering: stdlib + models.* (+ torch lazily); never ``gem.train``, ``gem.sample`` or ``benchmarks``; ``gem``
never imports ``models``.

Vocabulary
    preset   ModelPreset -- the ARCHITECTURE: encoder, widths, pinned config fields, measured parameter count, status.
             Runtime knobs are deliberately NOT part of a preset and are passed as overrides instead: ``axis`` /
             ``k_max`` belong to the benchmark; ``checkpoint`` (activation checkpointing) is a memory knob and
             numerically neutral; ``chunk_frames`` changes dE/dX in the last bits and stays at the config default
             unless a checkpoint says otherwise.
    config   the concrete config object: GEMv2Config / GNSConfig                               -> build_config()
    model    the nn.Module: GEMv2 / GNSSurrogate                                               -> build_model()
    modules  RelationModules (an nn.ModuleDict): DiT-style parameter container whose keys are the model's direct
             children -- for GEMv2 exactly the gem.graph.MODULE_ATTR values flow_enc / mod_enc / pair_head /
             glob_head -- sharing its parameters with ``.legacy``, the fully assembled energy model
                                                                                               -> build_energy_modules()

How ``gem.create_energy`` consumes the result
    modules = build_energy_modules(MODELS[args.model], bench.graph_spec())
    E = create_energy(bench, ck, modules=modules)
      * benchmark-class path (PtV): LegacyEnergyAdapter(modules.legacy, spec) forwards energy / energy_subsampled /
        energy_terms to the GEMv2 object; optimiser and EMA operate on ``modules``, whose state_dict keys are
        IDENTICAL to the ``state`` keys of a PtV checkpoint, so a shipped export loads strictly;
      * generic path (toy): FactorGraphEnergy(spec, featurizer, modules, cfg) registers the modules of
        ``build_fg_modules`` directly.

Parameter counts (recorded in ``expected_params`` and asserted by build_model):
    GEM-DS/192 347,360 (32 tensors; the paper's PtV model)
    GEM-DS/128 166,048   GEM-DS/32 16,960   GEM-{GNS,IN,DPI}/84 351,908   GEM-NRI/66 346,210
    GNS/IN/DPI-128x7 1,144,835 and NRI-128x7 1,955,729 for mode "1step";
    mode "multi" adds 3,483 (decoder 3*h_multi outputs) -> the count is only asserted for parameter-neutral overrides.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import (TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Mapping, Optional, Sequence,
                    Tuple, Union)

if TYPE_CHECKING:  # annotations only: the module stays torch-free at import time
    import torch.nn as nn
    from gem.graph import FactorGraphSpec

__all__ = [
    "ModelPreset", "EncoderTraits", "ENCODER_TRAITS", "VECTOR_KINDS", "FAMILY_KINDS", "FAMILY_DIMS", "SURROGATE_BACKBONES",
    "MODELS", "SURROGATES", "FAMILIES", "FAMILY_GEM_V2", "FAMILY_SURROGATE",
    "GEM_V2_RELATION_KEYS", "PARAM_NEUTRAL_FIELDS", "ModelCompatError", "ModelBuildError",
    "register_model", "get_preset", "family_of", "encoder_traits", "check_compatible",
    "build_config", "build_model", "build_energy_modules", "build_relation_models", "count_params", "preset_table",
    "RelationModules", "FamilyBuilder", "FAMILY_BUILDERS", "FAMILY_PROVIDERS", "register_family_builder", "family_builder",
    "preset_fields", "validate_fields", "build_slice_encoder", "build_mp_stack",
]

Status = Literal["paper", "default", "experimental", "smoke"]


# ----------------------------------------------------------------------- #
# preset
# ----------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelPreset:
    name: str                                   # "GEM-DS/192"
    encoder: str                                # key into models.encoders.ENCODERS (surrogates: the backbone)
    hidden: int
    vec_dim: int = 8
    elem_layers: int = 2
    extra: Mapping[str, Any] = field(default_factory=dict)   # pinned config fields: slice_knn, tau_emb, scene_dim, ...
    expected_params: Optional[int] = None       # asserted at build (347,360 for GEM-DS/192)
    status: Literal["paper", "default", "experimental", "smoke"] = "paper"


class ModelCompatError(ValueError):
    """A preset cannot realise a FactorGraphSpec (kind / positions / dimension mismatch)."""


class ModelBuildError(RuntimeError):
    """A built module does not have the parameter count the preset records."""


# ----------------------------------------------------------------------- #
# families: which benchmark-owned class a preset instantiates
# ----------------------------------------------------------------------- #
FAMILY_GEM_V2 = "gem_v2"        # GEMv2(GEMv2Config)               PtV slice factor graph (benchmarks/ptv/gem_v2.py)
FAMILY_SURROGATE = "gns"        # GNSSurrogate(GNSConfig)           the GNS-family forward surrogate, also usable as a
                                #                                   frozen scene encoder (ptv/backbones/gns.py)
FAMILIES: Tuple[str, ...] = (FAMILY_GEM_V2, FAMILY_SURROGATE)
_FAMILY_OF: Dict[str, str] = {}   # preset name -> family, filled by register_model

# GEMv2's direct children == the gem.graph.MODULE_ATTR values; RelationModules asserts this.
GEM_V2_RELATION_KEYS: Tuple[str, ...] = ("flow_enc", "mod_enc", "pair_head", "glob_head")

# models.blocks._BACKBONES keys; also the graph slice encoders' names in models.encoders.ENCODERS
SURROGATE_BACKBONES: Tuple[str, ...] = ("gns", "in", "nri", "dpi")


# ----------------------------------------------------------------------- #
# encoder traits (the class variables of a slice encoder, as a table)
# ----------------------------------------------------------------------- #
@dataclass(frozen=True)
class EncoderTraits:
    """What a slice encoder can consume; the plug-in interface is embed() / head() (models/encoders.py)."""

    SUPPORTS: FrozenSet[str]        # relation kinds embed() accepts -- {"set"} for every implemented encoder
    NEEDS_POSITIONS: int            # 0 deepsets; 3 graph encoders (GraphSliceEncoder.embed reads feats[..., :3])
    TWICE_DIFFERENTIABLE: bool      # DSM backprops through grad E with create_graph=True


_SET: FrozenSet[str] = frozenset({"set"})
ENCODER_TRAITS: Dict[str, EncoderTraits] = {
    "deepsets": EncoderTraits(_SET, 0, True),      # DeepSetsSliceEncoder
    "gns": EncoderTraits(_SET, 3, True),           # GraphSliceEncoder(backbone="gns"), likewise in / nri / dpi
    "in": EncoderTraits(_SET, 3, True),
    "nri": EncoderTraits(_SET, 3, True),
    "dpi": EncoderTraits(_SET, 3, True),
    # "settransformer" / "invariant" are registered hooks WITHOUT an implementation (models/encoders.py ENCODERS): no
    # row on purpose, so register_model / check_compatible refuse them until models.encoders.register_encoder() supplies
    # a class.
}
VECTOR_KINDS: FrozenSet[str] = frozenset({"vector"})   # pair / global heads are plain MLPs, encoder-independent
FAMILY_KINDS: Dict[str, FrozenSet[str]] = {}          # kinds a FAMILY adds beyond its encoder
# spatial dimensions the benchmark-owned class of a family can serve: GEMv2 asserts D == 3. This is a property of
# that class, not of the preset: the generic FactorGraphEnergy path (``check_compatible(..., legacy=False)``) serves
# the 2-D toy benchmark with the same GEM-DS/32 preset.
FAMILY_DIMS: Dict[str, FrozenSet[int]] = {
    FAMILY_GEM_V2: frozenset({3}),
}

# Overrides that cannot change the parameter count (so build_model still asserts expected_params). Everything else
# (encoder, hidden, vec_dim, elem_layers, tau_emb, scene_dim, mode, layers, c_hist, h_multi, mod_form, mod_obs*,
# v2_feats, v3_feats, ...) changes shapes and switches the assertion off unless check_params=True is forced.
PARAM_NEUTRAL_FIELDS: FrozenSet[str] = frozenset({
    # GEMv2Config
    "axis", "k_max", "patch_size", "patch_stride", "win_h", "win_stride", "mod_radius", "mod_plateau", "mod_z_offset",
    "mod_z_half", "pad_slots", "slice_knn", "scene_encoder", "scene_stats", "gate_mass", "vel_scale", "eps_mass",
    "chunk_frames", "checkpoint", "terrain_hf_res", "terrain_hf_lo", "terrain_hf_hi",
    # GNSConfig
    "r_c", "noise_std", "vel_std", "acc_mean", "acc_std", "disp_mean", "disp_std",
})


# ----------------------------------------------------------------------- #
# registry
# ----------------------------------------------------------------------- #
MODELS: Dict[str, ModelPreset] = {}        # energies (family gem_v2)
SURROGATES: Dict[str, ModelPreset] = {}    # forward surrogates (family gns); not energies


def register_model(name: str, preset: ModelPreset, *, family: str = FAMILY_GEM_V2,
                   overwrite: bool = False) -> None:
    """Add ``preset`` under ``name`` (== preset.name). Energies go to MODELS, family "gns" to SURROGATES.

    Refuses unknown families, encoders without an implementation (not in ENCODER_TRAITS / SURROGATE_BACKBONES),
    invalid statuses and duplicate names (unless ``overwrite``)."""
    if not isinstance(preset, ModelPreset):
        raise TypeError(f"preset must be a ModelPreset, got {type(preset).__name__}")
    if name != preset.name:
        raise ValueError(f"registry key {name!r} != preset.name {preset.name!r}")
    if family not in FAMILIES:
        raise ValueError(f"{name}: unknown family {family!r}; choose one of {FAMILIES}")
    if preset.status not in ("paper", "default", "experimental", "smoke"):
        raise ValueError(f"{name}: invalid status {preset.status!r}")
    if family == FAMILY_SURROGATE:
        if preset.encoder not in SURROGATE_BACKBONES:
            raise ValueError(f"{name}: surrogate backbone {preset.encoder!r} not in {SURROGATE_BACKBONES}")
        table = SURROGATES
    else:
        if preset.encoder not in ENCODER_TRAITS:
            raise ValueError(f"{name}: encoder {preset.encoder!r} has no ENCODER_TRAITS row (implemented encoders: "
                             f"{sorted(ENCODER_TRAITS)}); register the class via models.encoders.register_encoder() and "
                             f"add a row")
        table = MODELS
    if not overwrite and (name in MODELS or name in SURROGATES):
        raise ValueError(f"{name!r} is already registered (pass overwrite=True to replace it)")
    table[name] = preset
    _FAMILY_OF[name] = family


def get_preset(preset: Union[str, ModelPreset]) -> ModelPreset:
    """Resolve a name (MODELS first, then SURROGATES) or pass a ModelPreset through."""
    if isinstance(preset, ModelPreset):
        return preset
    if preset in MODELS:
        return MODELS[preset]
    if preset in SURROGATES:
        return SURROGATES[preset]
    raise KeyError(f"unknown model preset {preset!r}; models: {sorted(MODELS)}; surrogates: {sorted(SURROGATES)}")


def family_of(preset: Union[str, ModelPreset]) -> str:
    """Family of a registered preset; an unregistered ModelPreset is classified by name prefix
    ("GEM-" -> gem_v2), anything else must be registered with an explicit family."""
    p = get_preset(preset)
    fam = _FAMILY_OF.get(p.name)
    if fam is not None and (MODELS.get(p.name) is p or SURROGATES.get(p.name) is p):
        return fam
    if p.name.startswith("GEM-"):
        return FAMILY_GEM_V2
    raise ValueError(f"{p.name}: not registered and the name does not identify a family; "
                     f"call register_model(name, preset, family=...)")


def encoder_traits(preset: Union[str, ModelPreset]) -> EncoderTraits:
    p = get_preset(preset)
    try:
        return ENCODER_TRAITS[p.encoder]
    except KeyError:
        raise ModelCompatError(f"{p.name}: encoder {p.encoder!r} has no implementation / traits row "
                               f"(implemented: {sorted(ENCODER_TRAITS)})") from None


def count_params(module: "nn.Module") -> int:
    return sum(int(p.numel()) for p in module.parameters())


# ----------------------------------------------------------------------- #
# the presets
# ----------------------------------------------------------------------- #
def _p(name: str, encoder: str, hidden: int, *, vec_dim: int = 8, elem_layers: int = 2,
       extra: Optional[Mapping[str, Any]] = None, expected_params: Optional[int] = None,
       status: str = "paper") -> ModelPreset:
    return ModelPreset(name, encoder, hidden, vec_dim, elem_layers, dict(extra or {}), expected_params, status)


# --- Protect the Village: GEMv2 (family gem_v2) ---------------------------------------------------------------
# GEM-DS/192 is the paper's PtV model: GEMv2Config defaults + hidden 192. tau_emb / scene_dim are the two
# shape-defining fields not on the preset itself, so they are PINNED here: a later GEMv2Config default change cannot
# silently alter the published architecture.
register_model("GEM-DS/192", _p("GEM-DS/192", "deepsets", 192, extra={"tau_emb": 32, "scene_dim": 0},
                                expected_params=347_360, status="paper"))
# The GEMv2Config default width (hidden=128); extra empty ON PURPOSE (it tracks the dataclass defaults). NOT the
# paper's model.
register_model("GEM-DS/128", _p("GEM-DS/128", "deepsets", 128, expected_params=166_048, status="default"))
# toy / CPU smoke
register_model("GEM-DS/32", _p("GEM-DS/32", "deepsets", 32, expected_params=16_960, status="smoke"))
# GEM with each surrogate architecture as the slice encoder (GraphSliceEncoder), parameter-matched to GEM-DS/192
# (gns/in/dpi hidden 84 -> 351,908 (+1.3%), nri hidden 66 -> 346,210 (-0.3%)). Experimental: the paper's PtV
# models are DeepSets, one per axis.
for _bb, _h, _n in (("gns", 84, 351_908), ("in", 84, 351_908), ("dpi", 84, 351_908), ("nri", 66, 346_210)):
    register_model(f"GEM-{_bb.upper()}/{_h}", _p(f"GEM-{_bb.upper()}/{_h}", _bb, _h,
                                                 extra={"tau_emb": 32, "scene_dim": 0, "slice_knn": 4},
                                                 expected_params=_n, status="experimental"))
del _bb, _h, _n

# --- PtV forward surrogates (family gns): GNS-family forward models, also usable as frozen scene encoders; NOT
# energies. Hidden 128, 7 layers; r_c is the GNSConfig default 0.016. ``encoder`` holds the backbone; vec_dim /
# elem_layers do not apply (0). expected_params is for GNSConfig.mode "1step"; "multi" adds 3,483.
for _bb, _n in (("gns", 1_144_835), ("in", 1_144_835), ("nri", 1_955_729), ("dpi", 1_144_835)):
    register_model(f"{_bb.upper()}-128x7", _p(f"{_bb.upper()}-128x7", _bb, 128, vec_dim=0, elem_layers=0,
                                              extra={"layers": 7, "r_c": 0.016}, expected_params=_n, status="paper"),
                   family=FAMILY_SURROGATE)
del _bb, _n


# ----------------------------------------------------------------------- #
# compatibility with a benchmark's FactorGraphSpec
# ----------------------------------------------------------------------- #
def check_compatible(preset: Union[str, ModelPreset], spec: "FactorGraphSpec", *, legacy: bool = True) -> None:
    """Raise ModelCompatError unless ``preset`` can realise ``spec`` (duck-typed: ``spec.relations`` of objects with
    ``name`` / ``kind`` / ``pos_cols`` [/ ``elem_dim``], optional ``spec.dim``).

    Rules: every relation's kind must be in the encoder's SUPPORTS, in VECTOR_KINDS (MLP heads) or in the
    family's extra kinds; a "set" relation must expose the encoder's NEEDS_POSITIONS leading position columns
    (``pos_cols == (0, n)`` with n >= 3 for the graph encoders, which read feats[..., :3]). With ``legacy=True`` (the
    default, and what ``build_energy_modules`` uses: the preset is realised by the benchmark-owned GEMv2 class)
    ``spec.dim`` must be in FAMILY_DIMS (3: GEMv2 asserts D == 3); ``legacy=False`` is the generic
    FactorGraphEnergy path, which has no such constraint (the 2-D toy benchmark). Surrogates are forward
    models, never energies."""
    p = get_preset(preset)
    fam = family_of(p)
    if fam == FAMILY_SURROGATE:
        raise ModelCompatError(f"{p.name} is a forward surrogate (family {fam!r}), not an energy model")
    traits = encoder_traits(p)
    rels = getattr(spec, "relations", None)
    if rels is None:
        raise TypeError(f"spec {type(spec).__name__} has no 'relations' (expected a gem.graph.FactorGraphSpec)")
    dim = getattr(spec, "dim", None)
    dims_ok = FAMILY_DIMS.get(fam)
    if legacy and dim is not None and dims_ok is not None and int(dim) not in dims_ok:
        raise ModelCompatError(f"{p.name}: spec {getattr(spec, 'name', '?')!r} has dim {dim}; the {fam} energy "
                               f"class serves {sorted(dims_ok)}-D positions only; the generic "
                               f"FactorGraphEnergy path (legacy=False) has no such constraint")
    allowed = traits.SUPPORTS | VECTOR_KINDS | FAMILY_KINDS.get(fam, frozenset())
    for rel in rels:
        rname = getattr(rel, "name", "?")
        kind = getattr(rel, "kind", None)
        if kind not in allowed:
            raise ModelCompatError(f"{p.name}: relation {rname!r} has kind {kind!r}; encoder {p.encoder!r} supports "
                                   f"{sorted(traits.SUPPORTS)}, heads {sorted(VECTOR_KINDS)}, family {fam!r} adds "
                                   f"{sorted(FAMILY_KINDS.get(fam, ()))}")
        if kind in traits.SUPPORTS and traits.NEEDS_POSITIONS > 0:
            pc = getattr(rel, "pos_cols", None)
            if pc is None:
                raise ModelCompatError(f"{p.name}: relation {rname!r} declares no pos_cols but encoder {p.encoder!r} "
                                       f"needs {traits.NEEDS_POSITIONS} leading position columns")
            lo, hi = int(pc[0]), int(pc[1])
            if lo != 0 or hi - lo < traits.NEEDS_POSITIONS:
                raise ModelCompatError(f"{p.name}: relation {rname!r} pos_cols {tuple(pc)} do not cover columns "
                                       f"[0, {traits.NEEDS_POSITIONS}) that encoder {p.encoder!r} reads")


# ----------------------------------------------------------------------- #
# family builders: the benchmark owning a family registers how a preset becomes its config / module
# ----------------------------------------------------------------------- #
@dataclass(frozen=True)
class FamilyBuilder:
    """How the presets of one family are realised. ``config(preset, **overrides)`` returns the family's config object
    (precedence overrides > preset.extra > preset fields > the config's defaults, unknown fields refused -- see
    ``preset_fields`` / ``validate_fields``); ``model(cfg, preset, bench_opts)`` returns the CPU nn.Module."""

    family: str
    config: Callable[..., Any]
    model: Callable[..., Any]
    provider: str                     # the module that registered it (text; models/ never imports it)


FAMILY_BUILDERS: Dict[str, FamilyBuilder] = {}
# who provides each family (TEXT ONLY, for error messages: models/ never imports a benchmark)
FAMILY_PROVIDERS: Dict[str, str] = {
    FAMILY_GEM_V2: "the Protect-the-Village benchmark (import benchmarks.ptv.benchmark; classes in benchmarks/ptv/gem_v2.py)",
    FAMILY_SURROGATE: "the Protect-the-Village benchmark (import benchmarks.ptv.benchmark; classes in "
                      "benchmarks/ptv/backbones/gns.py)",
}


def register_family_builder(family: str, *, config: Callable[..., Any], model: Callable[..., Any], provider: str,
                            overwrite: bool = True) -> None:
    """Register the builder of a family (called by the owning benchmark at import). Re-registration replaces the
    entry (harmless on module reloads); ``overwrite=False`` refuses a second, different provider."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose one of {FAMILIES}")
    old = FAMILY_BUILDERS.get(family)
    if old is not None and not overwrite and old.provider != provider:
        raise ValueError(f"family {family!r} is already provided by {old.provider}")
    FAMILY_BUILDERS[family] = FamilyBuilder(family, config, model, provider)


def family_builder(family: str) -> FamilyBuilder:
    fb = FAMILY_BUILDERS.get(family)
    if fb is None:
        raise ModelBuildError(f"model family {family!r} has no builder registered: its classes belong to "
                              f"{FAMILY_PROVIDERS.get(family, 'a benchmark')}, which registers the builder when it is "
                              f"imported (models/ never imports a benchmark)")
    return fb


def preset_fields(preset: Union[str, ModelPreset], family: Optional[str] = None) -> Dict[str, Any]:
    """The preset's architecture fields under the family config's names, then ``preset.extra`` on top: surrogates
    (family "gns") name the backbone ``backbone`` and take ``hidden``; the energy families take encoder / hidden /
    vec_dim / elem_layers. Callers apply their overrides on top."""
    p = get_preset(preset)
    fam = family or family_of(p)
    if fam == FAMILY_SURROGATE:
        kw: Dict[str, Any] = dict(backbone=p.encoder, hidden=p.hidden)
    else:
        kw = dict(encoder=p.encoder, hidden=p.hidden, vec_dim=p.vec_dim, elem_layers=p.elem_layers)
    kw.update(p.extra)
    return kw


def validate_fields(cls: type, kw: Dict[str, Any], preset: ModelPreset) -> Dict[str, Any]:
    """``kw`` unchanged when every key is a field of the dataclass ``cls``; else ValueError naming the valid fields."""
    names = {f.name for f in dataclasses.fields(cls)}
    bad = sorted(set(kw) - names)
    if bad:
        raise ValueError(f"{preset.name}: unknown {cls.__name__} field(s) {bad}; fields: {sorted(names)}")
    return kw


_validate_fields = validate_fields     # alias


# ----------------------------------------------------------------------- #
# builders (dispatch to the registered family builder; see module doc)
# ----------------------------------------------------------------------- #
def build_config(preset: Union[str, ModelPreset], **overrides: Any) -> Any:
    """The concrete config object: GEMv2Config (gem_v2) or GNSConfig (gns). Precedence: overrides > preset.extra >
    preset fields > the config class's defaults. Unknown field names raise ValueError naming the valid fields."""
    p = get_preset(preset)
    return family_builder(family_of(p)).config(p, **overrides)


def build_model(preset: Union[str, ModelPreset], *, check_params: Optional[bool] = None,
                **overrides: Any) -> "nn.Module":
    """Instantiate the module on CPU through the family builder: GEMv2(cfg) / GNSSurrogate(cfg).

    ``expected_params`` is asserted (ModelBuildError) when ``check_params`` is True, or when it is None and every
    override is in PARAM_NEUTRAL_FIELDS (and no bench_opts were given). ``bench_opts`` is popped from the overrides
    and handed to the family builder's ``model(cfg, preset, bench_opts)``."""
    p = get_preset(preset)
    fam = family_of(p)
    bench_opts = overrides.pop("bench_opts", None)
    fb = family_builder(fam)
    cfg = fb.config(p, **overrides)
    model = fb.model(cfg, p, bench_opts)
    if check_params is None:
        check_params = set(overrides) <= PARAM_NEUTRAL_FIELDS and not bench_opts
    if check_params and p.expected_params is not None:
        n = count_params(model)
        if n != p.expected_params:
            raise ModelBuildError(f"{p.name}: built {n:,} parameters, preset records {p.expected_params:,} "
                                  f"(overrides={sorted(overrides)})")
    return model


_RELATION_MODULES_CLS: Optional[type] = None


def _relation_modules_cls() -> type:
    """Define RelationModules on first use (it subclasses nn.ModuleDict, and this module must import without torch)."""
    global _RELATION_MODULES_CLS
    if _RELATION_MODULES_CLS is not None:
        return _RELATION_MODULES_CLS
    import torch.nn as nn

    class RelationModules(nn.ModuleDict):
        """DiT-style parameter container of one energy model (built by ``build_energy_modules``).

        Keys = the wrapped model's direct children (GEMv2: exactly GEM_V2_RELATION_KEYS = the MODULE_ATTR values).
        The children are the SAME module objects as in ``.legacy``, so ``state_dict()`` keys equal the ``state`` keys
        of that model's checkpoints, ``load_state_dict`` / ``.to()`` / optimisers act on the shared parameters, and
        ``legacy`` (the fully assembled GEMv2 with build_static / energy / energy_terms) sees every update.
        ``legacy`` is a plain attribute, NOT a registered submodule: no "legacy." prefix can leak into a
        state_dict."""

        def __init__(self, legacy: nn.Module, preset: ModelPreset, family: str):
            children = dict(legacy.named_children())
            if family == FAMILY_GEM_V2 and tuple(children) != GEM_V2_RELATION_KEYS:
                raise ModelBuildError(f"{preset.name}: GEMv2 children {tuple(children)} != {GEM_V2_RELATION_KEYS}")
            super().__init__(children)
            # object.__setattr__ bypasses nn.Module.__setattr__'s submodule registration on purpose (see class doc)
            object.__setattr__(self, "legacy", legacy)
            object.__setattr__(self, "preset", preset)
            object.__setattr__(self, "family", family)
            mine, theirs = set(self.state_dict()), set(legacy.state_dict())
            if mine != theirs:   # a wrapped class with direct parameters / buffers would break the key contract
                raise ModelBuildError(f"{preset.name}: container keys != legacy keys; only in legacy: "
                                      f"{sorted(theirs - mine)[:5]}, only in container: {sorted(mine - theirs)[:5]}")

        @property
        def config(self) -> Any:
            return self.legacy.cfg

        def train(self, mode: bool = True) -> "RelationModules":
            super().train(mode)
            self.legacy.training = bool(mode)     # the children are shared; keep the wrapper's own flag in step
            return self

        def extra_repr(self) -> str:
            return f"preset={self.preset.name!r}, family={self.family!r}, params={count_params(self):,}"

    RelationModules.__module__ = __name__
    RelationModules.__qualname__ = "RelationModules"
    _RELATION_MODULES_CLS = RelationModules
    return RelationModules


def __getattr__(name: str) -> Any:   # PEP 562: `from models.registry import RelationModules` without eager torch
    if name == "RelationModules":
        return _relation_modules_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_energy_modules(preset: Union[str, ModelPreset], spec: Optional["FactorGraphSpec"] = None, *,
                         check_params: Optional[bool] = None, **overrides: Any) -> "RelationModules":
    """Build the energy's relation modules for ``preset`` (energies only; surrogates raise ModelCompatError).

    With a ``spec`` (gem.graph.FactorGraphSpec): check_compatible() first, then ``spec.k_max`` / ``window_h`` /
    ``window_stride`` become the config's k_max / win_h / win_stride unless overridden. Returns RelationModules whose
    ``.legacy`` is the assembled model that ``gem.create_energy`` wraps (module doc)."""
    p = get_preset(preset)
    fam = family_of(p)
    if fam == FAMILY_SURROGATE:
        raise ModelCompatError(f"{p.name} is a forward surrogate, not an energy; use build_model()")
    if spec is not None:
        check_compatible(p, spec, legacy=True)        # the modules ARE the family class's children (module doc)
        for spec_attr, cfg_key in (("k_max", "k_max"), ("window_h", "win_h"), ("window_stride", "win_stride")):
            v = getattr(spec, spec_attr, None)
            if v is not None:
                overrides.setdefault(cfg_key, int(v))
    model = build_model(p, check_params=check_params, **overrides)
    return _relation_modules_cls()(model, p, fam)


build_relation_models = build_energy_modules   # alias


def preset_table(which: Iterable[Mapping[str, ModelPreset]] = (MODELS, SURROGATES)) -> str:
    """Plain-text table (name, family, encoder, hidden, vec, layers, params, status) for --help / README."""
    rows: List[Tuple[str, ...]] = [("name", "family", "encoder", "hidden", "vec_dim", "elem_layers", "params", "status")]
    for table in which:
        for name in sorted(table):
            p = table[name]
            rows.append((name, _FAMILY_OF.get(name, "?"), p.encoder, str(p.hidden), str(p.vec_dim), str(p.elem_layers),
                         f"{p.expected_params:,}" if p.expected_params is not None else "-", p.status))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


# ----------------------------------------------------------------------- #
# generic builders from models.* (no benchmark class involved)
# ----------------------------------------------------------------------- #
def build_slice_encoder(preset: Union[str, ModelPreset], elem_in: int, cond_in: int) -> "nn.Module":
    """The slice encoder of an energy preset from ``models.encoders.ENCODERS`` (DeepSetsSliceEncoder or a
    GraphSliceEncoder backbone): ``ENCODERS[preset.encoder](elem_in, cond_in, hidden, vec_dim, elem_layers)``, then
    ``knn = preset.extra["slice_knn"]`` for the graph encoders when the preset pins it -- what
    ``models.encoders._build_encoder`` does from a GEMv2Config, here from the preset alone. Encoder names registered
    without an implementation raise ModelCompatError."""
    p = get_preset(preset)
    if family_of(p) == FAMILY_SURROGATE:
        raise ModelCompatError(f"{p.name} is a forward surrogate, not an energy (no slice encoder)")
    from models.encoders import ENCODERS
    cls = ENCODERS.get(p.encoder)
    if cls is None:
        raise ModelCompatError(f"{p.name}: slice encoder {p.encoder!r} has no implementation in models.encoders.ENCODERS "
                               f"(register one with models.encoders.register_encoder)")
    enc = cls(int(elem_in), int(cond_in), p.hidden, p.vec_dim, p.elem_layers)
    if hasattr(enc, "knn") and "slice_knn" in p.extra:
        enc.knn = int(p.extra["slice_knn"])
    return enc


def build_mp_stack(preset: Union[str, ModelPreset], *, d: Optional[int] = None,
                   layers: Optional[int] = None) -> "nn.Module":
    """``models.blocks.MPStack`` of a surrogate preset: backbone = preset.encoder, width ``d`` (default preset.hidden),
    ``layers`` (default preset.extra["layers"]) -- the message-passing core of GNSSurrogate with the same parameter
    layout (``blocks.<i>.*``)."""
    p = get_preset(preset)
    if family_of(p) != FAMILY_SURROGATE:
        raise ModelCompatError(f"{p.name}: build_mp_stack takes a surrogate preset (family {FAMILY_SURROGATE!r})")
    n = layers if layers is not None else p.extra.get("layers")
    if n is None:
        raise ValueError(f"{p.name}: no 'layers' in preset.extra; pass layers=")
    from models.blocks import MPStack
    return MPStack(p.encoder, int(d if d is not None else p.hidden), int(n))


# ----------------------------------------------------------------------- #
# presets realised by the GENERIC energy: gem.energy.FactorGraphEnergy + models.heads
# ----------------------------------------------------------------------- #
# Kept in their OWN table: MODELS is the table of the energies realised by a benchmark-owned class (its presets
# build a GEMv2 through build_model / build_energy_modules, which a generic preset cannot). ``expected_params`` is
# None for generic presets: the widths of the relation modules depend on the benchmark's FactorGraphSpec
# (elem_dim / cond_dim), not on the preset alone.
FAMILY_FACTOR_GRAPH = "factor_graph"                 # not in FAMILIES on purpose (register_model targets MODELS)
FG_MODELS: Dict[str, ModelPreset] = {}
FG_ENCODERS: Tuple[str, ...] = ("deepsets",)         # models.heads.SET_ENCODERS keys (the graph slice encoders of
                                                     # models/encoders.py are not wired into FactorGraphEnergy yet)


def register_fg_model(name: str, preset: ModelPreset, *, overwrite: bool = False) -> None:
    """Add a generic-energy preset under ``name`` (== preset.name) to FG_MODELS. Refuses encoders that models.heads
    does not implement, invalid statuses, and names already used by MODELS / SURROGATES / FG_MODELS (unless
    ``overwrite``)."""
    if not isinstance(preset, ModelPreset):
        raise TypeError(f"preset must be a ModelPreset, got {type(preset).__name__}")
    if name != preset.name:
        raise ValueError(f"registry key {name!r} != preset.name {preset.name!r}")
    if preset.status not in ("paper", "default", "experimental", "smoke"):
        raise ValueError(f"{name}: invalid status {preset.status!r}")
    if preset.encoder not in FG_ENCODERS:
        raise ValueError(f"{name}: set encoder {preset.encoder!r} is not implemented in models.heads "
                         f"(have {FG_ENCODERS}; the graph slice encoders of models/encoders.py are not wired into the "
                         f"generic energy yet)")
    if name in MODELS or name in SURROGATES:
        raise ValueError(f"{name!r} is already a preset of MODELS / SURROGATES")
    if not overwrite and name in FG_MODELS:
        raise ValueError(f"{name!r} is already registered in FG_MODELS (pass overwrite=True to replace it)")
    FG_MODELS[name] = preset
    _FAMILY_OF[name] = FAMILY_FACTOR_GRAPH


def get_fg_preset(preset: Union[str, ModelPreset]) -> ModelPreset:
    """Resolve a generic-energy preset: FG_MODELS first, then any energy preset of MODELS (a deepsets preset such as
    GEM-DS/32 can be realised generically too, see the FAMILY_DIMS note); surrogates are refused."""
    if isinstance(preset, ModelPreset):
        return preset
    if preset in FG_MODELS:
        return FG_MODELS[preset]
    p = get_preset(preset)
    if p.name in SURROGATES:
        raise ModelCompatError(f"{p.name} is a forward surrogate, not an energy")
    return p


def build_fg_modules(preset: Union[str, ModelPreset], spec: "FactorGraphSpec", *,
                     tau_emb: Optional[int] = None, **overrides: Any) -> "nn.ModuleDict":
    """Relation modules for ``gem.energy.FactorGraphEnergy`` (the generic counterpart of ``build_energy_modules``):
    ``check_compatible(preset, spec, legacy=False)`` (kinds vs the encoder, no D == 3 constraint), then
    ``models.heads.build_relation_modules(spec, hidden, vec_dim, tau_emb, elem_layers, encoder)``. Widths come from the
    preset (``overrides`` hidden / vec_dim / elem_layers replace them); ``tau_emb`` from the argument, else
    ``preset.extra["tau_emb"]``, else 32 (GEMv2Config's default). The returned nn.ModuleDict has the keys
    flow_enc / mod_enc / pair_head / glob_head that ``spec`` declares and carries ``.tau_emb``::

        modules = build_fg_modules("GEM-Toy/32", bench.graph_spec())
        E = gem.create_energy(bench, None, modules=modules, cfg=GraphConfig(patch_size=0.25))
    """
    p = get_fg_preset(preset)
    if p.encoder not in FG_ENCODERS:
        raise ModelCompatError(f"{p.name}: encoder {p.encoder!r} has no models.heads implementation (have {FG_ENCODERS})")
    check_compatible(p, spec, legacy=False)
    unknown = sorted(set(overrides) - {"hidden", "vec_dim", "elem_layers", "unit_moments_in"})
    if unknown:
        raise ValueError(f"{p.name}: build_fg_modules accepts hidden / vec_dim / elem_layers / unit_moments_in overrides, not {unknown}")
    te = tau_emb if tau_emb is not None else p.extra.get("tau_emb", 32)
    from models.heads import build_relation_modules       # torch: imported lazily (module doc)
    return build_relation_modules(spec, hidden=int(overrides.get("hidden", p.hidden)),
                                  vec_dim=int(overrides.get("vec_dim", p.vec_dim)), tau_emb=int(te),
                                  elem_layers=int(overrides.get("elem_layers", p.elem_layers)), encoder=p.encoder,
                                  unit_moments_in=int(overrides.get("unit_moments_in", 0)))


# GEM-Toy/32: the D=2 toy benchmark's smoke preset (benchmarks/toy): deepsets, hidden 32, vec_dim 4, tau_emb 16;
# the parameter count depends on the toy spec.
register_fg_model("GEM-Toy/32", _p("GEM-Toy/32", "deepsets", 32, vec_dim=4, extra={"tau_emb": 16}, status="smoke"))

__all__ += ["FAMILY_FACTOR_GRAPH", "FG_MODELS", "FG_ENCODERS", "register_fg_model", "get_fg_preset", "build_fg_modules"]

"""Training losses of the method, parameterised by ``gem.benchmark.LossTerm``:

* ``dsm_loss``      DSM through the energy gradient, sigma-free (raw ``grad E`` regresses ``eps`` directly),
                    ``create_graph=True``. ``x_relations`` / ``z_relations`` = None is the PtV
                    recipe (one ``energy_subsampled`` call, one ``autograd.grad`` over both inputs);
                    relation subsets (the toy benchmark) evaluate
                    ``energy_terms`` once and differentiate the selected sums separately.
* ``info_nce_two_pass``  joint InfoNCE on the INTENSIVE scalar ``E / n_active`` (or ``E / K``, the per-unit readout)
                    with the negatives noised at the SAME tau with the SAME eps: (1) candidate energies under
                    no_grad give the softmax; (2) dCE/de_bar_c is analytic, so each candidate is re-run with grad and
                    backward'd immediately with its coefficient; the positive's coefficient rides along with the DSM
                    backward (its graph is already built). Memory discipline: never more than one candidate graph alive.

The energy is any ``gem.energy.EnergyModel`` (a ``LegacyEnergyAdapter`` or, duck-typed, the bare GEMv2: only
``energy_subsampled`` / ``energy_terms`` are called). Nothing here knows a benchmark: the noise goes through
``hooks.noise_x`` / ``hooks.noise_z`` (gem.benchmark.TrainHooks) on ``dataclasses.replace``'d Windows.
"""
from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gem.benchmark import LossTerm, Window
from gem.diffusion import level_coeffs, tau_of
from gem.energy import intensive
from gem.graph import code_keys

__all__ = ["DSMResult", "energy_sum", "dsm_loss", "info_nce_two_pass", "readout_denominator"]


@dataclass
class DSMResult:
    """What ``dsm_loss`` returns. ``E`` keeps its autograd graph (the InfoNCE positive is backward'd with it); the four
    graph-holding references are dropped by ``release()`` before the negative passes."""
    loss_x: Any                 # 0-d tensor (graph)
    loss_z: Any                 # 0-d tensor (graph)
    E: Any                      # 0-d tensor, the (subsampled) energy of the positive, with graph
    n_active: float             # float(n_act)
    x_in: Any = None
    z_in: Any = None
    grad_x: Any = None
    grad_z: Any = None
    lvl: int = 0
    sqrt_a: Any = None
    sigma: Any = None
    tau: Any = None

    def release(self) -> None:
        """Detach the losses and the energy, drop the higher-order graph references."""
        self.loss_x, self.loss_z, self.E = self.loss_x.detach(), self.loss_z.detach(), self.E.detach()
        self.grad_x = self.grad_z = self.x_in = self.z_in = None


# ----------------------------------------------------------------------------------------------------------- #
def _terms_call(E, static, x, t0, z, zmask, tau, idx, relations: Optional[Sequence[str]]) -> Dict[str, Tuple[Any, int]]:
    """``energy_terms`` restricted to ``relations`` whatever the energy's signature: ``relations=`` (LegacyEnergyAdapter,
    FactorGraphEnergy), ``slices=`` (code keys), or all terms then select (GEMv2)."""
    fn = E.energy_terms
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if relations is None:
        return fn(static, x, t0, z, zmask, tau, idx)
    codes = code_keys(relations)
    if "relations" in params:
        return fn(static, x, t0, z, zmask, tau, idx, relations=relations)
    if "slices" in params:
        return fn(static, x, t0, z, zmask, tau, idx, slices=codes)
    terms = fn(static, x, t0, z, zmask, tau, idx)
    return {c: terms[c] for c in codes}


def energy_sum(terms: Dict[str, Tuple[Any, int]], codes: Optional[Sequence[str]] = None) -> Tuple[Any, int]:
    """``(sum of the selected term energies, sum of their active counts)`` exactly as GEMv2.energy_subsampled sums
    ``energy_terms``: ``sum(e for e, _ in ...)``, ``int(sum(n for _, n in ...))``."""
    sel = terms.values() if codes is None else [terms[c] for c in codes]
    E = sum(e for e, _ in sel)
    n = int(sum(n for _, n in sel))
    return E, n


def readout_denominator(kind: str, n_active: float, zmask) -> float:
    """Denominator of the NCE readout: ``intensive`` -> ``max(n_active, 1.0)``;
    ``per_unit`` -> ``max(K, 1.0)`` with K the number of active design rows."""
    if kind == "intensive":
        return max(float(n_active), 1.0)
    if kind == "per_unit":
        return max(float(int(zmask.sum())), 1.0)
    raise ValueError("unknown LossTerm.readout %r (intensive | per_unit)" % (kind,))


def _grad_or_none(E_sel, inp):
    """``torch.autograd.grad`` with ``allow_unused`` semantics extended to a CONSTANT selection: a relation subset whose
    every term returned its empty-window constant (FactorGraphEnergy ``_flow_energy`` -> ``zero, 0`` when no cell is
    occupied, e.g. a record that ended before the window) has no grad_fn, and ``autograd.grad`` would raise
    "element 0 of tensors does not require grad" instead of returning ``None``."""
    if not (torch.is_tensor(E_sel) and E_sel.requires_grad):
        return None
    g, = torch.autograd.grad(E_sel, (inp,), create_graph=True, allow_unused=True)   # create_graph => retain_graph
    return g


# ----------------------------------------------------------------------------------------------------------- #
def dsm_loss(E, w: Window, hooks, abar, lvl: int, eps_x, eps_z, idx, *,
             x_relations: Optional[Sequence[str]] = None, z_relations: Optional[Sequence[str]] = None,
             device=None) -> DSMResult:
    """The DSM loss of one Window at level ``lvl``. ``idx`` is the [n_sub] LongTensor of subsampled particles (the
    factor locality of ``energy_subsampled`` makes the gradient at those coordinates exact). Returns the two
    un-weighted means ``loss_x`` (over the noised, subsampled rows) and ``loss_z`` (over the active design rows and,
    when ``w.z_noised_cols`` is not all-True, the noised columns only) plus the positive's energy with graph."""
    device = device if device is not None else w.X.device
    n_levels = int(abar.shape[0]) - 1
    sqrt_a, sigma = level_coeffs(abar, lvl)
    tau = tau_of(lvl, n_levels, device)
    x_in = hooks.noise_x(w, sqrt_a, sigma, eps_x).detach().requires_grad_(True)
    z_in = hooks.noise_z(w, sqrt_a, sigma, eps_z).detach().requires_grad_(True)
    zmask = w.zmask
    if x_relations is None and z_relations is None:
        # -- the PtV recipe: one energy call, one grad over both inputs --
        E_sub, n_act = E.energy_subsampled(w.static, x_in, w.t0, z_in, zmask, tau, idx)
        gx, gg = torch.autograd.grad(E_sub, (x_in, z_in), create_graph=True, allow_unused=True)
    else:
        terms = _terms_call(E, w.static, x_in, w.t0, z_in, zmask, tau, idx, None)
        E_sub, n_act = energy_sum(terms)
        E_x = E_sub if x_relations is None else energy_sum(terms, code_keys(x_relations))[0]
        E_z = E_sub if z_relations is None else energy_sum(terms, code_keys(z_relations))[0]
        gx = _grad_or_none(E_x, x_in)
        gg = _grad_or_none(E_z, z_in)
    act_idx = w.x_noised[:, idx]                                   # [H, n_sub]
    if gx is None:
        gx = torch.zeros_like(eps_x)
    diff2 = (gx[:, idx, :] - eps_x[:, idx, :]) ** 2
    if bool(act_idx.any()):
        loss_x = diff2[act_idx].mean()
    else:  # pathological window: keep the graph alive, zero contribution
        loss_x = diff2.mean() * 0.0
    if gg is not None and bool(zmask.any()):
        d = (gg - eps_z)[zmask]
        cols = getattr(w, "z_noised_cols", None)
        if cols is not None and not bool(cols.all()):
            d = d[:, cols]
        loss_g = (d ** 2).mean()
    else:
        loss_g = (z_in.sum() * 0.0) if gg is None else (gg.sum() * 0.0)
    n_act_f = float(n_act if not torch.is_tensor(n_act) else n_act.item())
    return DSMResult(loss_x=loss_x, loss_z=loss_g, E=E_sub, n_active=n_act_f, x_in=x_in, z_in=z_in,
                     grad_x=gx, grad_z=gg, lvl=int(lvl), sqrt_a=sqrt_a, sigma=sigma, tau=tau)


# ----------------------------------------------------------------------------------------------------------- #
def info_nce_two_pass(E, w: Window, hooks, negs: Sequence[Tuple[Any, Any, Any]], dsm: DSMResult, loss_dsm, eps_x, eps_z,
                      idx, *, weight: float, temp: float, accum: int, readout: str = "intensive",
                      relations: Optional[Sequence[str]] = None) -> float:
    """The two-pass InfoNCE of one Window over ``negs`` = ``[(X_c, z_c, zmask_c), ...]``
    (tensors on the device; ``X_c`` may be ``w.X`` itself). Performs the FIRST backward ``(loss_dsm / accum +
    weight * coef_0 / (accum * denom_0) * E_pos)`` -- so the caller must NOT backward ``loss_dsm`` itself -- then
    releases the DSM graph and backwards every negative with its coefficient. Returns the NCE value (a float).

    ``relations`` restricts the energies of the readout (e.g. a design InfoNCE on unit / pair / global); None = the
    positive's ``dsm.E`` and ``energy_subsampled`` for the negatives (the PtV path)."""
    T = max(temp, 1e-6)
    sqrt_a, sigma, tau = dsm.sqrt_a, dsm.sigma, dsm.tau

    def _noised(Xc, zc, mc):
        wc = dataclasses.replace(w, X=Xc, z=zc, zmask=mc)
        return hooks.noise_x(wc, sqrt_a, sigma, eps_x), hooks.noise_z(wc, sqrt_a, sigma, eps_z), mc

    def _energy(x_c, g_c, mc):
        if relations is None:
            return E.energy_subsampled(w.static, x_c, w.t0, g_c, mc, tau, idx)
        return energy_sum(_terms_call(E, w.static, x_c, w.t0, g_c, mc, tau, idx, relations))

    if relations is None:
        E_pos, n_pos = dsm.E, dsm.n_active
    else:                       # the positive's restricted energy is not what dsm_loss computed: re-evaluate with graph
        E_pos, n_pos = _energy(dsm.x_in, dsm.z_in, w.zmask)
        n_pos = float(n_pos)
    den_pos = readout_denominator(readout, n_pos, w.zmask)
    ebars = [float(E_pos.detach()) / den_pos]
    dens: List[float] = []
    with torch.no_grad():
        for cand in negs:
            x_c, g_c, mc = _noised(*cand)
            e_c, n_c = _energy(x_c, g_c, mc)
            den = readout_denominator(readout, float(n_c), mc)
            dens.append(den)
            ebars.append(float(e_c) / den)
    logits = torch.tensor([-e / T for e in ebars])
    logp = torch.log_softmax(logits, dim=0)
    nce_val = float(-logp[0])
    p = logp.exp()
    coefs = [-(p[c].item() - (1.0 if c == 0 else 0.0)) / T
             for c in range(len(ebars))]                # dCE/de_bar_c

    first = (loss_dsm / accum
             + (weight * coefs[0] / (accum * den_pos))
             * E_pos)
    first.backward()
    # drop the DSM higher-order graph references before the negative passes (memory headroom)
    dsm.release()
    del first, E_pos
    for c, cand in enumerate(negs, start=1):
        x_c, g_c, mc = _noised(*cand)
        e_c, n_c = _energy(x_c, g_c, mc)
        ((weight * coefs[c] / (accum * dens[c - 1]))
         * e_c).backward()
    return nce_val

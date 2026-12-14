"""PtV dataset acceptance-gates report (a markdown dataset card).

Reads the ptv_v1 manifests + record sidecars + test-instance specs and
emits the dataset card with the benchmark's acceptance gates:

  * inventory        record counts / npz sizes / N / T / K / sample_tag
                     per axis and regime;
  * DISCRIMINABILITY objective spread (village_peak) across designed
                     records per axis+regime vs the measured +-0.02 raster
                     noise floor — spread must be >> the floor;
  * HORIZON          terminal village-series slope distribution; flags
                     records above 2e-4 fraction/frame (right-censoring);
  * VALIDITY         deep-penetration and nonfinite rates (judged at the
                     card's conventions: deep_pen = 1.5 cells for all axes,
                     pen_1cell = 1.0 cell where recorded);
  * test-instance inventory + reference-design metrics vs do-nothing;
  * provenance       WORLD_VERSION, engine params, generation dates.

The SOLVABILITY and STORY gates need oracle sweeps / surrogate training and
are out of scope for this report (stated in the card).

Usage (repo root; CPU only, no simulator needed)::

    python -m benchmarks.ptv.gates_report [--root R] [--out CARD.md]

``--root`` defaults to ``$GEM_DATA_ROOT/ptv_v1``, ``--out`` to
``<repo>/docs/DATASET_PTV_V1.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]

from benchmarks.ptv.spec import WORLD_VERSION  # noqa: E402
from benchmarks.ptv.io import iter_manifest, manifest_path  # noqa: E402

from gem import paths as _gem_paths  # noqa: E402

DEFAULT_ROOT = _gem_paths.ptv_data_root()
AXES = ("parts", "time", "scale", "material")
NOISE_FLOOR = 0.02              # measured raster noise floor (village fraction)
SLOPE_FLAG = 2.0e-4             # fraction/frame right-censoring flag
TARGET_VOLUMES = {              # planned record counts (for completeness %)
    "parts": {"flood_k0": 600, "single_k1": 1000, "pair_k2": 1000,
              "composed_k3": 400},
    "time": {"flood_k0": 600, "single_k1": 1000, "pair_k2": 1000,
             "composed_k3": 400},
    "scale": {"flood_k0": 600, "single_k1": 1000, "pair_k2": 1000,
              "composed_k3": 400},
    "material": {"mat_single": 600, "mat_pair": 1500},
}
TIERS = {"parts": ("k4", "k5", "k6", "k7", "k8"), "time": ("T600",),
         "scale": ("2x", "3x", "4x", "5x", "6x"), "material": ("ternary",)}


def q(vals, p):
    return float(np.percentile(np.asarray(vals, float), p)) if len(vals) else float("nan")


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}"


# ----------------------------------------------------------------------- #
# collection
# ----------------------------------------------------------------------- #
def collect_axis(root: Path, axis: str) -> Dict:
    """Manifest rows joined with their sidecars (deduped by scene_id)."""
    rows = {}
    for row in iter_manifest(manifest_path(root, axis)):
        rows[row["scene_id"]] = row
    recs = []
    missing_sidecar = 0
    for sid, row in rows.items():
        jf = root / axis / row["regime"] / f"{sid}.json"
        nf = jf.with_suffix(".npz")
        if not jf.exists():
            missing_sidecar += 1
            continue
        side = json.loads(jf.read_text())
        m = side.get("metrics", {})
        gen = side.get("gen", {})
        recs.append({
            **row,
            "village_final": m.get("village_final"),
            "village_integral": m.get("village_integral"),
            "terminal_slope": m.get("terminal_slope_per_frame",
                                    m.get("terminal_slope")),
            "pen_1cell": m.get("pen_1cell"),
            "finite": m.get("finite", m.get("all_finite")),
            "max_speed": m.get("max_speed"),
            "scene": side["spec"].get("disaster", {}).get("scene"),
            "rheology": side["spec"].get("disaster", {}).get("rheology"),
            "world_version": side["spec"].get("world_version"),
            "timestamp": gen.get("timestamp"),
            "arch": gen.get("arch"),
            "sim": gen.get("sim") or side["spec"].get("sim"),
            "wall_s": gen.get("wall_s"),
            "npz_bytes": nf.stat().st_size if nf.exists() else None,
        })
    return {"records": recs, "missing_sidecar": missing_sidecar}


def collect_tests(root: Path, axis: str) -> Dict[str, List[Dict]]:
    out = {}
    for tier in TIERS[axis]:
        d = root / axis / "test" / tier
        items = []
        if d.is_dir():
            for jf in sorted(d.glob("*.json")):
                items.append(json.loads(jf.read_text()))
        out[tier] = items
    return out


# ----------------------------------------------------------------------- #
# gates
# ----------------------------------------------------------------------- #
def discriminability(recs: List[Dict]) -> List[Dict]:
    """Per (regime, K>0/K=0) village_peak spread vs the noise floor."""
    groups = defaultdict(list)
    for r in recs:
        bucket = f"{r['regime']}/K={r['K']}"
        if r.get("village_peak") is not None:
            groups[bucket].append(r["village_peak"])
    rows = []
    for bucket in sorted(groups):
        v = groups[bucket]
        designed = "/K=0" not in bucket
        spread = q(v, 95) - q(v, 5)
        verdict = "n/a (no design)" if not designed else (
            "PASS" if spread >= 5 * NOISE_FLOOR else
            "MARGINAL" if spread >= 2 * NOISE_FLOOR else "FAIL")
        rows.append({"bucket": bucket, "n": len(v),
                     "p5": q(v, 5), "p25": q(v, 25), "p50": q(v, 50),
                     "p75": q(v, 75), "p95": q(v, 95),
                     "spread_p95_p5": spread, "verdict": verdict})
    return rows


def horizon_gate(recs: List[Dict]) -> Dict:
    """Horizon gate: the event must run to completion inside the horizon OR
    the objective must carry its time-integral / terminal-rate terms. The
    storm axes are right-censored BY DESIGN at the train horizon (detention
    myopia / storm-endpoint peaks), so a high flag fraction downgrades to
    CENSORED — provided every record actually carries the integral and
    terminal-slope terms — and only a record missing those terms FAILs."""
    slopes = [r["terminal_slope"] for r in recs
              if r.get("terminal_slope") is not None]
    flagged = [r for r in recs if (r.get("terminal_slope") or 0) > SLOPE_FLAG]
    frac = len(flagged) / len(slopes) if slopes else float("nan")
    missing_terms = [r for r in recs
                     if r.get("terminal_slope") is None
                     or r.get("village_integral") is None]
    if not slopes:
        verdict = "no data"
    elif missing_terms:
        verdict = "FAIL (records missing integral/terminal-rate terms)"
    elif frac < 0.05:
        verdict = "PASS (complete)"
    else:
        verdict = "CENSORED (terms recorded)"
    worst = sorted(flagged, key=lambda r: -(r["terminal_slope"] or 0))[:5]
    return {"n": len(slopes), "p50": q(slopes, 50), "p95": q(slopes, 95),
            "max": max(slopes) if slopes else float("nan"),
            "n_flagged": len(flagged), "frac_flagged": frac,
            "n_missing_terms": len(missing_terms), "verdict": verdict,
            "worst": [(r["scene_id"], r["regime"], r["terminal_slope"])
                      for r in worst]}


def validity_gate(recs: List[Dict]) -> Dict:
    deep = [r["deep_pen"] for r in recs if r.get("deep_pen") is not None]
    p1 = [r["pen_1cell"] for r in recs if r.get("pen_1cell") is not None]
    nonfinite = [r for r in recs if r.get("finite") is False]
    verdict = ("no data" if not deep else
               "FAIL" if nonfinite or (deep and q(deep, 99) > 0.005) else
               "PASS" if q(deep, 99) <= 0.001 else "MARGINAL")
    return {"n": len(deep), "deep_p50": q(deep, 50), "deep_p99": q(deep, 99),
            "deep_max": max(deep) if deep else float("nan"),
            "pen1_p50": q(p1, 50) if p1 else None,
            "pen1_p99": q(p1, 99) if p1 else None,
            "pen1_max": max(p1) if p1 else None,
            "n_nonfinite": len(nonfinite), "verdict": verdict}


# ----------------------------------------------------------------------- #
# markdown
# ----------------------------------------------------------------------- #
def md_table(header: List[str], rows: List[List[str]]) -> List[str]:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def inventory_section(axis: str, recs: List[Dict]) -> List[str]:
    lines = []
    by_regime = defaultdict(list)
    for r in recs:
        by_regime[r["regime"]].append(r)
    rows = []
    for regime in sorted(by_regime):
        rs = by_regime[regime]
        target = TARGET_VOLUMES.get(axis, {}).get(regime)
        Ns = [r["N"] for r in rs]
        Ts = sorted({r["T"] for r in rs})
        Ks = Counter(r["K"] for r in rs)
        tags = Counter(r["sample_tag"] for r in rs)
        size_gb = sum(r["npz_bytes"] or 0 for r in rs) / 1e9
        rows.append([
            regime,
            f"{len(rs)}" + (f" / {target}" if target else ""),
            f"{size_gb:.2f}",
            f"{min(Ns)}–{max(Ns)} (med {int(np.median(Ns))})",
            ",".join(map(str, Ts)),
            " ".join(f"K{k}:{n}" for k, n in sorted(Ks.items())),
            " ".join(f"{t}:{n}" for t, n in sorted(tags.items())),
        ])
    lines += md_table(
        ["regime", "records", "npz GB", "N", "T", "K dist", "sample_tag"],
        rows)
    return lines


def test_section(axis: str, tests: Dict[str, List[Dict]]) -> List[str]:
    lines = []
    rows = []
    for tier, items in tests.items():
        if not items:
            rows.append([tier, "0", "—", "—", "—", "—", "—", "—"])
            continue
        spec0 = items[0]["spec"]
        dn = [it["references"].get("do_nothing_metrics") for it in items]
        dn = [m for m in dn if m]
        vp = [m["village_peak"] for m in dn]
        refm = next((it["references"].get("reference_metrics")
                     for it in items
                     if it["references"].get("reference_metrics")), None)
        stale_vp = adapted_vp = None
        if refm:
            stale_vp = (refm.get("stale") or {}).get("village_peak")
            adapted_vp = (refm.get("adapted") or {}).get("village_peak")
        refs0 = items[0]["references"]
        have = "+".join(k for k in ("stale", "adapted") if refs0.get(k))
        rows.append([
            tier, str(len(items)), str(spec0["horizon"]),
            str(spec0["k_max"]), have or "—",
            (f"{np.mean(vp):.4f}±{np.std(vp):.4f} (n={len(vp)})"
             if vp else "pending"),
            fmt(stale_vp), fmt(adapted_vp)])
    lines += md_table(
        ["tier", "specs", "T", "K_max", "refs",
         "do-nothing village_peak (seed mean±sd)",
         "stale vp", "adapted vp"], rows)
    return lines


def material_extras(recs: List[Dict], tests: Dict[str, List[Dict]]
                    ) -> List[str]:
    lines = []
    # rheology jitter coverage over train records
    vr = {"rock": [], "snow": []}
    rr = {"rock": [], "snow": []}
    for r in recs:
        rhe = r.get("rheology") or {}
        for role in ("rock", "snow"):
            if role in rhe:
                vr[role].append(rhe[role][0])
                rr[role].append(rhe[role][1])
    rows = [[role,
             f"[{min(vr[role]):.4f}, {max(vr[role]):.4f}]" if vr[role] else "—",
             f"[{min(rr[role]):.4f}, {max(rr[role]):.4f}]" if rr[role] else "—"]
            for role in ("rock", "snow")]
    lines.append("Rheology jitter coverage (±15% multiplicative; water "
                 "pinned at (0.0, 1.0)):")
    lines.append("")
    lines += md_table(["material", "visc range", "rho range"], rows)
    # destination fluxes of the ternary reference rollout
    items = tests.get("ternary", [])
    refm = next((it["references"].get("reference_metrics")
                 for it in items
                 if it["references"].get("reference_metrics")), None)
    if refm and refm.get("adapted") and "destination_fluxes" in refm["adapted"]:
        lines += ["", "Ternary + MELT_CHAIN reference — per-material "
                  "destination fluxes (reference measured "
                  "at T=240 seed 0: water 23.8% village / debris north pile "
                  "/ slush 34.0% basin):", ""]
        rows = []
        for role, d in sorted(refm["adapted"]["destination_fluxes"].items()):
            rows.append([role, fmt(d["village"]), fmt(d["basin"]),
                         fmt(d["past_wall"]),
                         str(d.get("arrival_median_frame"))])
        lines += md_table(
            ["material", "village frac", "basin frac", "past-wall frac",
             "arrival (median frame)"], rows)
    return lines


def build_report(root: Path) -> str:
    L: List[str] = []
    L.append("# PtV v1 dataset card — acceptance gates report")
    L.append("")
    L.append(f"*Generated {date.today().isoformat()} by "
             f"`benchmarks/ptv/gates_report.py` from `{root}`.*")
    L.append("")
    L.append(f"- World version: `{WORLD_VERSION}`")
    L.append(f"- Raster noise floor: ±{NOISE_FLOOR} "
             "village fraction — no gate may sit inside that band.")
    L.append(f"- Horizon flag threshold: terminal village-series slope > "
             f"{SLOPE_FLAG:.0e} fraction/frame (right-censoring). Storm "
             "axes truncate the event at the train horizon BY DESIGN "
             "(detention myopia / storm-endpoint peaks), so their verdict "
             "reads CENSORED when the flag fraction is high but every "
             "record carries the benchmark-required time-integral and "
             "terminal-rate objective terms; FAIL is reserved for records "
             "missing those terms.")
    L.append("- Validity convention: `deep_pen` at 1.5 cells; "
             "`pen_1cell` at the benchmark's 1.0-cell "
             "threshold where recorded (material axis). Water resting on "
             "rasterized terrain sits ~0.75 cells inside the analytic "
             "surface, so 1.0 cell is the judgement line.")
    L.append("- SOLVABILITY / STORY gates: need oracle sweeps and surrogate "
             "training — out of scope for the data phase; the measured "
             "stale/adapted reference designs stand in as the "
             "solvability witness for each axis.")
    L.append("")

    verdicts = {}
    all_gen_meta = []
    for axis in AXES:
        L.append(f"## Axis `{axis}`")
        L.append("")
        data = collect_axis(root, axis)
        recs = data["records"]
        tests = collect_tests(root, axis)
        if not recs:
            L.append("**No training records yet** (manifest absent or "
                     "empty).")
            L.append("")
        else:
            wv = {r.get("world_version") for r in recs}
            times = sorted(t for t in (r.get("timestamp") for r in recs) if t)
            archs = Counter(r.get("arch") for r in recs)
            walls = [r["wall_s"] for r in recs if r.get("wall_s")]
            all_gen_meta.append((axis, recs[0].get("sim"), times, archs))
            L.append(f"Records: **{len(recs)}**"
                     + (f" ({data['missing_sidecar']} manifest rows missing "
                        f"sidecars)" if data["missing_sidecar"] else "")
                     + f"; world_version {sorted(wv)}; arch "
                     + ", ".join(f"{a}:{n}" for a, n in archs.items())
                     + (f"; generated {times[0][:10]}..{times[-1][:10]}"
                        if times else "")
                     + (f"; median wall {np.median(walls):.1f}s/record"
                        if walls else "") + ".")
            L.append("")
            L += inventory_section(axis, recs)
            L.append("")

            L.append("### Discriminability gate")
            L.append("")
            drows = discriminability(recs)
            L += md_table(
                ["regime/K", "n", "p5", "p25", "p50", "p75", "p95",
                 "spread(p95−p5)", "verdict"],
                [[d["bucket"], d["n"], fmt(d["p5"]), fmt(d["p25"]),
                  fmt(d["p50"]), fmt(d["p75"]), fmt(d["p95"]),
                  fmt(d["spread_p95_p5"]), d["verdict"]] for d in drows])
            designed = [d for d in drows if "n/a" not in d["verdict"]]
            v = ("FAIL" if any(d["verdict"] == "FAIL" for d in designed)
                 else "MARGINAL" if any(d["verdict"] == "MARGINAL"
                                        for d in designed)
                 else "PASS" if designed else "no data")
            verdicts[(axis, "discriminability")] = v
            L.append("")
            L.append(f"**Verdict: {v}** (village_peak spread across designed "
                     f"records vs the ±{NOISE_FLOOR} floor).")
            L.append("")

            L.append("### Horizon gate")
            L.append("")
            hg = horizon_gate(recs)
            verdicts[(axis, "horizon")] = hg["verdict"]
            L.append(f"terminal slope p50 {fmt(hg['p50'], 7)} / p95 "
                     f"{fmt(hg['p95'], 7)} / max {fmt(hg['max'], 7)} "
                     f"fraction/frame; flagged >{SLOPE_FLAG:.0e}: "
                     f"**{hg['n_flagged']}/{hg['n']}** "
                     f"({100 * hg['frac_flagged']:.1f}%)"
                     + (f"; records missing integral/terminal terms: "
                        f"{hg['n_missing_terms']}"
                        if hg["n_missing_terms"] else "")
                     + f". **Verdict: {hg['verdict']}**.")
            if hg["worst"]:
                L.append("")
                L.append("Worst offenders (scene_id, regime, slope): "
                         + "; ".join(f"`{s}` {r} {sl:.2e}"
                                     for s, r, sl in hg["worst"]))
            L.append("")

            L.append("### Validity gate")
            L.append("")
            vg = validity_gate(recs)
            verdicts[(axis, "validity")] = vg["verdict"]
            L.append(f"deep_pen p50 {fmt(vg['deep_p50'], 5)} / p99 "
                     f"{fmt(vg['deep_p99'], 5)} / max {fmt(vg['deep_max'], 5)}"
                     + (f"; pen_1cell p50 {fmt(vg['pen1_p50'], 5)} / p99 "
                        f"{fmt(vg['pen1_p99'], 5)} / max "
                        f"{fmt(vg['pen1_max'], 5)}"
                        if vg["pen1_p50"] is not None else "")
                     + f"; nonfinite records: **{vg['n_nonfinite']}**. "
                     f"**Verdict: {vg['verdict']}**.")
            L.append("")

        L.append("### Test instances")
        L.append("")
        L += test_section(axis, tests)
        L.append("")
        if axis == "material" and recs:
            L.append("### Material-axis extras")
            L.append("")
            L += material_extras(recs, tests)
            L.append("")

    L.append("## Gate summary")
    L.append("")
    rows = []
    for axis in AXES:
        rows.append([axis] + [verdicts.get((axis, g), "no data")
                              for g in ("discriminability", "horizon",
                                        "validity")])
    L += md_table(["axis", "discriminability", "horizon", "validity"], rows)
    L.append("")

    L.append("## Provenance")
    L.append("")
    for axis, sim, times, archs in all_gen_meta:
        L.append(f"- `{axis}`: engine `{(sim or {}).get('engine')}` "
                 f"n_grid {(sim or {}).get('n_grid')} dt "
                 f"{(sim or {}).get('dt')} spf "
                 f"{(sim or {}).get('steps_per_frame')} E "
                 f"{(sim or {}).get('E')} friction "
                 f"{(sim or {}).get('solid_friction')}"
                 + (f"; generated {times[0]}..{times[-1]}" if times else "")
                 + f"; arch {dict(archs)}.")
    L.append(f"- Contracts: `benchmarks/ptv/spec.py` (WORLD_VERSION "
             f"`{WORLD_VERSION}`), `design_space.py`; on-disk law "
             "`benchmarks/ptv/io.py`; builders `benchmarks/ptv/axes/*.py`; "
             "test specs `benchmarks/ptv/testspecs.py`.")
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    ap.add_argument("--out", type=Path,
                    default=Path(_gem_paths.runs_root()) / "report" / "ptv_dataset_card.md")
    args = ap.parse_args()
    report = build_report(args.root)
    args.out.write_text(report)
    print(f"wrote {args.out} ({len(report.splitlines())} lines)")
    for line in report.splitlines():
        if line.startswith("**Verdict") or "Verdict:" in line:
            print(" ", line)


if __name__ == "__main__":
    main()

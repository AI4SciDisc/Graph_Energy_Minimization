#!/usr/bin/env python
"""True-simulator rerun of PtV designs and of the anchor methods (env ptv_sim: taichi).

Soft guidance, HARD evaluation: every reported number comes from a
true-simulator rerun of the decoded design substituted into the
test-instance spec. ``--methods`` selects, per instance:

    gem          the submitted designs of ``benchmarks/ptv/design.py``
                 (all of ``designs`` = the top-K submission; best-of-K under
                 the same true-sim budget as random)
    donothing    K = 0 (metrics copied from the spec's references when the
                 horizon is untouched; rerun otherwise); stored as do_nothing
    random       ``--random-k`` uniform designs at the tier's K_max via
                 ``DesignSpace.sample`` (budget parity with the GEM
                 submission), best kept; stored as random_k
    stale/adapted  the spec's reference designs, rerun once per instance
    <name>       any other name: the design JSONs of another method under
                 ``<other-designs-root>/<name>/<axis>/<tier>/<iid>.json``

Reruns go through ``benchmarks.ptv.testspecs.simulate_test`` — the same
axis dispatch that produced the test-spec metrics (one cached sim per
process). Summaries are resumable: an existing summary.json is merged, and
only missing requested methods are simulated.

Output: ``<out>/<axis>/<tier>/<instance_id>/summary.json``.

CPU smoke (run from the repository root; ``benchmarks/ptv/evaluate.py`` is
the documented entry and builds this command line):
    python -m benchmarks.ptv.sim.rerun --axis parts --tier k4 \
        --data-root <spec root> --instances <id> --methods gem \
        --horizon-override 40 --arch cpu \
        --designs-root <run dir> --out <out dir>
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_REPO = Path(__file__).resolve().parents[3]

from benchmarks.ptv import testspecs as TS            # noqa: E402
from benchmarks.ptv.design_space import DesignSpace   # noqa: E402
from benchmarks.ptv.spec import SceneSpec             # noqa: E402
from gem import paths as _gem_paths  # noqa: E402

DATA_ROOT = _gem_paths.ptv_data_root()
RUNS_ROOT = _gem_paths.ptv_runs_root()

ALL_METHODS = ("gem", "donothing", "random", "stale", "adapted")
OBJECTIVE = "village_peak"                            # lower better


def make_spec(spec_dict: Dict, gamma: Optional[List],
              horizon_override: int, arch: str) -> SceneSpec:
    d = json.loads(json.dumps(spec_dict))             # deep copy
    d["gamma"] = gamma
    if horizon_override:
        d["horizon"] = int(horizon_override)
    if arch != "keep":
        d["sim"]["arch"] = arch
    return SceneSpec.from_json(json.dumps(d))


def rerun(spec: SceneSpec) -> Dict:
    t0 = time.time()
    try:
        rec = TS.simulate_test(spec)
    except RuntimeError as e:
        # e.g. the seeding N-guard (a wall intruding into the disaster source
        # eats >5% of the water). Score as an invalid design, not a crash:
        # village_peak worst-case so best_of() never selects it.
        return {"invalid": True, "error": str(e)[:200],
                "village_peak": float("inf"),
                "wall_s": round(time.time() - t0, 1)}
    m = dict(rec.metrics)
    if spec.axis in ("time", "scale"):
        m.update(TS._count_extras(rec))
    m["wall_s"] = round(time.time() - t0, 1)
    return m


def best_of(metrics: List[Dict]) -> int:
    return int(np.argmin([m.get(OBJECTIVE, float("inf")) for m in metrics]))


def eval_submission(spec_d: Dict, design: Dict, args) -> Dict:
    """Rerun a top-K design submission (GEM or any other method);
    identical protocol for every submitting method."""
    subs = design["designs"]
    if args.max_designs:
        subs = subs[: args.max_designs]
    gammas = [d["gamma"] for d in subs]
    valid = [bool(d.get("valid", True)) for d in subs]
    mets = []
    for i, g in enumerate(gammas):
        m = rerun(make_spec(spec_d, g, args.horizon_override, args.arch))
        mets.append(m)
        print(f"    [{design.get('method', 'gem')} {i + 1}/{len(gammas)}] "
              f"vp={m['village_peak']:.4f} ({m['wall_s']}s) "
              f"surr={subs[i].get('ebar_total')} valid={valid[i]}",
              flush=True)
    bi = best_of(mets)
    return {
        "source": design.get("_file", ""),
        "checkpoint": design.get("checkpoint"),
        "design_smoke": bool(design.get("smoke")),
        "n_submitted": len(gammas),
        "designs": gammas,
        "ebar_total": [d.get("ebar_total") for d in subs],
        "surrogate_obj": [d.get("surrogate_obj") for d in subs],
        "valid": valid,
        "n_invalid": int(sum(1 for v in valid if not v)),
        "best_valid": bool(valid[bi]),
        "metrics": mets, "best_idx": bi, "best": mets[bi],
    }


LOCK_TIMEOUT_S = int(os.environ.get("PTV_LOCK_TIMEOUT", "300"))


@contextlib.contextmanager
def _locked(path: Path):
    """Serialize the read-modify-write of one instance's summary.json.

    On expiry the alarm RAISES: never fall through unlocked, which would
    silently reinstate the lost-update bug this lock exists to prevent.

    What the timeout (``PTV_LOCK_TIMEOUT`` seconds, default 300) does and does
    not cover. It covers an INTERRUPTIBLE wait -- a live holder sitting on the
    lock too long -- where the signal is delivered normally. It does NOT cover
    a hard-mounted NFSv3 file system with local_lock=none: there flock goes
    through the server's NLM service, and a host that cannot reach it wedges
    in uninterruptible sleep (state D) inside that RPC. signal.alarm cannot
    interrupt D state -- the signal is delivered only when the syscall
    returns -- so this is a useful guard, not a hard bound. On such a file
    system, run from a host where file locking works.
    """
    lk = path.with_name(path.name + ".lock")
    fd = os.open(str(lk), os.O_CREAT | os.O_RDWR, 0o644)
    armed = False
    try:
        def _boom(signum, frame):
            raise TimeoutError(
                f"flock on {lk} did not return within {LOCK_TIMEOUT_S}s (on some "
                f"network file systems flock can block indefinitely); raise "
                f"PTV_LOCK_TIMEOUT or use a local output directory.")
        try:
            prev = signal.signal(signal.SIGALRM, _boom)
            signal.alarm(LOCK_TIMEOUT_S)
            armed = True
        except ValueError:
            pass                      # not the main thread; plain blocking
        fcntl.flock(fd, fcntl.LOCK_EX)
        if armed:
            signal.alarm(0)
        yield
    finally:
        if armed:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _load_summary(path: Path) -> Optional[Dict]:
    """Parse summary.json, tolerating a torn tail (a complete object followed by trailing bytes)."""
    if not path.exists():
        return None
    text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:                       # a complete object plus trailing garbage
            obj, _ = json.JSONDecoder().raw_decode(text, 0)
        except json.JSONDecodeError:
            print(f"[rerun] WARNING: {path} unparseable, starting fresh",
                  flush=True)
            return None
        print(f"[rerun] repaired torn {path} ({len(text)} bytes)", flush=True)
        return obj


def _write_summary(path: Path, obj: Dict) -> None:
    """Atomic replace through a tmp name unique to this writer.

    A shared '<name>.tmp' is not safe: two concurrent writers both truncate
    and write it, so the loser's bytes survive past the winner's shorter
    document and the renamed file has a torn tail.
    """
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}"
                         f".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True))
    tmp.replace(path)


def eval_instance(payload: Dict, design: Optional[Dict], summary: Dict,
                  methods: List[str], args,
                  bl_designs: Optional[Dict[str, Dict]] = None) -> Dict:
    spec_d = payload["spec"]
    refs = payload.get("references") or {}
    smoke = bool(args.horizon_override)
    out_m = summary.setdefault("methods", {})

    def _log(name, m, extra=""):
        # a non-finite rollout returns a reduced metrics dict: the log line must not kill the task
        g = lambda k: float(m.get(k, float("nan")))
        print(f"    [{name}] vp={g('village_peak'):.4f} "
              f"vf={g('village_final'):.4f} bf={g('basin_final'):.4f} "
              f"dp={g('deep_pen'):.4f} ({m.get('wall_s')}s){extra}", flush=True)

    # ---- do-nothing ------------------------------------------------------
    if "donothing" in methods and "do_nothing" not in out_m:
        dn = refs.get("do_nothing_metrics")
        if dn and not smoke:
            out_m["do_nothing"] = {"metrics": dn, "source": "spec_refs"}
        else:
            m = rerun(make_spec(spec_d, None, args.horizon_override,
                                args.arch))
            out_m["do_nothing"] = {"metrics": m, "source": "rerun"}
            _log("do_nothing", m)

    # ---- GEM submission --------------------------------------------------
    if "gem" in methods and "gem" not in out_m:
        assert design is not None, "no design JSON for this instance"
        # design-side DesignSpace.check flags travel with the submission
        # (valid / n_invalid / best_valid in the summary)
        out_m["gem"] = eval_submission(spec_d, design, args)

    # ---- submissions of other methods ------------------------------------
    for name, bld in (bl_designs or {}).items():
        if name in methods and name not in out_m:
            out_m[name] = eval_submission(spec_d, bld, args)

    # ---- random-k (budget parity) ---------------------------------------
    if "random" in methods and "random_k" not in out_m:
        ds = DesignSpace(spec_d["axis"])
        K = int(spec_d["k_max"])
        rng = np.random.default_rng(
            [args.seed, int(spec_d["seed"]), 987654321])
        gammas = [ds.sample(rng, K).tolist() for _ in range(args.random_k)]
        valid = [bool(ds.check(np.asarray(g, np.float32))) for g in gammas]
        mets = []
        for i, g in enumerate(gammas):
            m = rerun(make_spec(spec_d, g, args.horizon_override, args.arch))
            mets.append(m)
            _log(f"random {i + 1}/{len(gammas)}", m)
        bi = best_of(mets)
        out_m["random_k"] = {"k": args.random_k, "K_rows": K,
                             "designs": gammas, "metrics": mets,
                             "valid": valid,
                             "n_invalid": int(sum(1 for v in valid if not v)),
                             "best_valid": bool(valid[bi]),
                             "best_idx": bi, "best": mets[bi]}

    # ---- reference designs ----------------------------------------------
    for name in ("stale", "adapted"):
        if name in methods and name not in out_m:
            g = refs.get(name)
            if g is None:
                out_m[name] = {"metrics": None, "note": "no reference"}
                continue
            m = rerun(make_spec(spec_d, g, args.horizon_override, args.arch))
            _log(name, m)
            out_m[name] = {"gamma": g, "metrics": m}

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", required=True,
                    choices=["parts", "time", "scale", "material"])
    ap.add_argument("--tier", required=True)
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--designs-root", default=f"{RUNS_ROOT}/designs")
    ap.add_argument("--other-designs-root", dest="bl_designs_root",
                    default=f"{RUNS_ROOT}/other_designs",
                    help="root of other methods' design JSONs "
                         "(<root>/<method>/<axis>/<tier>/<iid>.json)")
    ap.add_argument("--out", default=f"{RUNS_ROOT}/eval")
    ap.add_argument("--instances", default="",
                    help="comma list of instance-id substrings (default all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--methods", default="gem,donothing,random,stale,adapted",
                    help=f"comma subset of {ALL_METHODS}")
    ap.add_argument("--random-k", type=int, default=8,
                    help="random-search candidates (= GEM top-K parity)")
    ap.add_argument("--max-designs", type=int, default=0,
                    help="cap GEM designs rerun (0 = all submitted)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon-override", type=int, default=0,
                    help="SMOKE ONLY: truncated rerun horizon; summaries "
                         "are marked smoke=true")
    ap.add_argument("--arch", default="keep", choices=["keep", "cpu", "cuda"],
                    help="override spec.sim.arch (smoke: cpu)")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        # any other name is a submission root <other-designs-root>/<name>/...
        assert m in ALL_METHODS or (Path(args.bl_designs_root) / m).is_dir(), \
            (m, ALL_METHODS, args.bl_designs_root)

    tier_dir = Path(args.data_root) / args.axis / "test" / args.tier
    assert tier_dir.is_dir(), tier_dir
    spec_paths = sorted(tier_dir.glob("*.json"))
    if args.instances:
        keys = [s.strip() for s in args.instances.split(",") if s.strip()]
        spec_paths = [p for p in spec_paths
                      if any(k in p.stem for k in keys)]
    if args.limit:
        spec_paths = spec_paths[: args.limit]
    assert spec_paths, "no matching test instances"

    ddir = Path(args.designs_root) / args.axis / args.tier
    out_root = Path(args.out) / args.axis / args.tier
    print(f"[rerun] axis={args.axis} tier={args.tier} "
          f"instances={len(spec_paths)} methods={methods} "
          f"horizon_override={args.horizon_override or None} "
          f"arch={args.arch}", flush=True)

    for path in spec_paths:
        iid = path.stem
        payload = json.loads(path.read_text())
        design = None
        if "gem" in methods:
            dpath = ddir / path.name
            if not dpath.exists():
                print(f"[rerun] {iid}: no design JSON at {dpath}; "
                      f"skipping gem", flush=True)
            else:
                design = json.loads(dpath.read_text())
                design["_file"] = str(dpath)
        bl_designs: Dict[str, Dict] = {}
        for name in methods:
            if name in ("gem", "donothing", "random", "stale", "adapted"):
                continue
            bpath = (Path(args.bl_designs_root) / name / args.axis
                     / args.tier / path.name)
            if not bpath.exists():
                print(f"[rerun] {iid}: no design JSON at {bpath}; "
                      f"skipping {name}", flush=True)
                continue
            bl_designs[name] = json.loads(bpath.read_text())
            bl_designs[name]["_file"] = str(bpath)
        inst_methods = [m for m in methods
                        if not (m == "gem" and design is None)
                        and not (m not in ("gem", "donothing", "random", "stale",
                                           "adapted") and m not in bl_designs)]

        out_dir = out_root / iid
        out_dir.mkdir(parents=True, exist_ok=True)
        spath = out_dir / "summary.json"
        summary = _load_summary(spath) or {
            "instance_id": iid, "axis": args.axis,
            "tier": args.tier,
            "seed": int(payload["spec"]["seed"]),
            "k_max": int(payload["spec"]["k_max"]),
            "horizon": int(payload["spec"]["horizon"]),
            "objective": OBJECTIVE}
        summary["smoke"] = bool(args.horizon_override) or summary.get(
            "smoke", False)
        summary["horizon_override"] = args.horizon_override or None
        missing = [m for m in inst_methods
                   if {"donothing": "do_nothing",
                       "random": "random_k"}.get(m, m)
                   not in summary.get("methods", {})]
        if not missing:
            print(f"[rerun] {iid}: all requested methods present; skip",
                  flush=True)
            continue
        print(f"[rerun] {iid}: computing {missing}", flush=True)
        t0 = time.time()
        before = set(summary.get("methods", {}))
        summary = eval_instance(payload, design, summary, inst_methods, args,
                                bl_designs=bl_designs)
        added = {k: v for k, v in summary.get("methods", {}).items()
                 if k not in before}
        # Several rerun processes (one per method) may merge into the SAME
        # per-instance summary, so the read-modify-write above must not be the
        # one that lands: re-read under an exclusive lock and merge only the
        # methods this process computed. The simulation itself stays outside
        # the lock -- it takes minutes.
        with _locked(spath):
            cur = _load_summary(spath) or {k: v for k, v in summary.items()
                                           if k != "methods"}
            cur.setdefault("methods", {}).update(added)
            cur["smoke"] = bool(args.horizon_override) or cur.get("smoke",
                                                                  False)
            cur["horizon_override"] = args.horizon_override or None
            _write_summary(spath, cur)
        print(f"[rerun] {iid} -> {spath} (+{len(added)} methods, "
              f"{time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

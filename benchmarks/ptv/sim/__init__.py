"""PtV true-simulator side (env ptv_sim: taichi, no torch).

    mpm.py       the Taichi MLS-MPM engine (taichi imported lazily)
    runner.py    analytic-SDF scene helpers + a stand-alone scene runner
    simulate.py  simulate_test: one test spec -> PtVRecord
    rerun.py     true-simulator rerun of design submissions (``python -m benchmarks.ptv.sim.rerun``)
    verifier.py  PtVVerifier: rerun.eval_submission + best_of for ONE submission (gem.registry VERIFIERS["ptv"])
"""

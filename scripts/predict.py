#!/usr/bin/env python3
"""Predict coPapersDBLP from k49_norm_10NN and com-Amazon, then compare.

  python3 scripts/predict.py     1st time: writes timings/prediction.csv (commit it!)
                                 after coPapersDBLP is measured: writes
                                 timings/prediction_vs_measurement.csv

Model: time = rate x work. The rate (seconds per unit of work) is measured on
the two small graphs; the work of each phase is nnz, n, or n log2 n.
P_beta: only com-Amazon, because coPapersDBLP is unweighted like it
(k49 has weights and pays for the bisection)."""
import os
import sys
import numpy as np
import pandas as pd

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
T = "timings/threads.csv"
PRED = "timings/prediction.csv"
BIG = "coPapersDBLP"
BIG_N, BIG_NNZ = 540486, 30491458            # from the table of the assignment
WORK = {"P_beta": "nnz", "P_sym": "nnz", "attr": "nnz", "tree": "n", "com": "n",
        "walk": "nlogn", "grad": "n"}


def work(kind, n, nnz):
    return {"nnz": nnz, "n": n, "nlogn": n * np.log2(n)}[kind]


d = pd.read_csv(T)
d = d.groupby(["impl", "graph", "p", "metric"], as_index=False).last()   # last run counts
pmax = int(d[d.impl == "omp"].p.max())
measured = BIG in set(d.graph)

if not os.path.exists(PRED) or "--redo" in sys.argv:
    if measured and "--redo" not in sys.argv:
        sys.exit(f"{BIG} is already measured: a prediction now would not be a prediction.")
    rows = []
    for impl, p in (("seq", 1), ("omp", pmax)):
        for ph, kind in WORK.items():
            rates = []
            for gname in ("k49_norm_10NN", "com-Amazon"):
                if ph == "P_beta" and gname == "k49_norm_10NN":
                    continue
                r = d[(d.impl == impl) & (d.p == p) & (d.graph == gname) & (d.metric == ph)].iloc[0]
                rates.append(r["median"] / work(kind, r.n, r.nnz))
            w = work(kind, BIG_N, BIG_NNZ)
            rows.append(dict(impl=impl, p=p, phase=ph, predicted_s=np.mean(rates) * w,
                             low_s=min(rates) * w, high_s=max(rates) * w))
    pr = pd.DataFrame(rows)
    pr.to_csv(PRED, index=False, float_format="%.6f")
    print(pr.to_string(index=False, float_format="%.4f"))
    print(f"\nSaved {PRED}. Commit and push it NOW, before you run {BIG}:")
    print(f"  git add timings && git commit -m 'Prediction for {BIG}' && git push")
elif not measured:
    print(f"{PRED} exists. Now run: GRAPHS={BIG} bash scripts/bench.sh threads")
else:
    pr = pd.read_csv(PRED)
    m = d[d.graph == BIG].set_index(["impl", "p", "metric"])["median"]
    pr["measured_s"] = [m[(r.impl, r.p, r.phase)] for r in pr.itertuples()]
    pr["ratio"] = pr.measured_s / pr.predicted_s
    pr.to_csv("timings/prediction_vs_measurement.csv", index=False, float_format="%.6f")
    print(pr.to_string(index=False, float_format="%.4f"))
    print("\nratio = measured / predicted. Saved timings/prediction_vs_measurement.csv")

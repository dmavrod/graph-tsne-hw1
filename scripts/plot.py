#!/usr/bin/env python3
"""All the plots of the report, from timings/*.csv, into plots/.
   python3 scripts/plot.py"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.makedirs("plots", exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b61c4"]
IMPL = {"pth": C[0], "omp": C[1], "cilk": C[2]}
GRAPHS = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
PHASES = ["P_beta", "P_sym", "attr", "tree", "com", "walk"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "lines.linewidth": 2,
                     "lines.markersize": 6})


def load(name):
    f = f"timings/{name}.csv"
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    keys = [c for c in d.columns if c not in ("median", "min")]
    return d.groupby(keys, as_index=False).last()          # the last run of each setting


def val(d, **kw):
    s = d
    for k, v in kw.items():
        s = s[s[k] == v]
    return float(s["median"].iloc[0]) if len(s) else np.nan


th = load("threads")
if th is not None:
    graphs = [x for x in GRAPHS if x in set(th.graph)]
    # 1. speedup of the total time, per graph
    fig, ax = plt.subplots(1, len(graphs), figsize=(3.3 * len(graphs), 3), squeeze=False)
    for a, gname in zip(ax[0], graphs):
        t1 = val(th, impl="seq", graph=gname, metric="total")
        for impl, col in IMPL.items():
            s = th[(th.impl == impl) & (th.graph == gname) & (th.metric == "total")].sort_values("p")
            a.plot(s.p, t1 / s["median"], "o-", color=col, label=impl)
        ps = sorted(set(th.p))
        a.plot(ps, ps, "--", color="#999999", lw=1, label="ideal")
        a.set_title(gname); a.set_xlabel("threads p"); a.set_xticks(ps)
    ax[0][0].set_ylabel("speedup vs seq (total)"); ax[0][0].legend()
    fig.tight_layout(); fig.savefig("plots/speedup_total.png", dpi=150); plt.close(fig)

    # 2. speedup of every phase (OpenMP), per graph
    fig, ax = plt.subplots(1, len(graphs), figsize=(3.3 * len(graphs), 3), squeeze=False)
    for a, gname in zip(ax[0], graphs):
        for ph, col in zip(PHASES, C):
            t1 = val(th, impl="seq", graph=gname, metric=ph)
            s = th[(th.impl == "omp") & (th.graph == gname) & (th.metric == ph)].sort_values("p")
            a.plot(s.p, t1 / s["median"], "o-", color=col, label=ph)
        ps = sorted(set(th.p))
        a.plot(ps, ps, "--", color="#999999", lw=1)
        a.set_title(f"{gname} (omp)"); a.set_xlabel("threads p"); a.set_xticks(ps)
    ax[0][0].set_ylabel("speedup vs seq"); ax[0][0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("plots/speedup_phases.png", dpi=150); plt.close(fig)

    # 3. sequential time of every phase, per graph
    fig, a = plt.subplots(figsize=(6.5, 3))
    w = 0.8 / len(graphs)
    for k, (gname, col) in enumerate(zip(graphs, C)):
        y = [val(th, impl="seq", graph=gname, metric=ph) for ph in PHASES]
        a.bar(np.arange(len(PHASES)) + (k - (len(graphs) - 1) / 2) * w, y, w * 0.9, color=col, label=gname)
    a.set_xticks(range(len(PHASES))); a.set_xticklabels(PHASES); a.set_yscale("log")
    a.set_ylabel("seconds (seq, log scale)"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("plots/phases_graphs.png", dpi=150); plt.close(fig)

    # table: every phase, every version and p
    with open("plots/phases_table.txt", "w") as f:
        for gname in graphs:
            s = th[th.graph == gname].pivot_table(index=["impl", "p"], columns="metric", values="median")
            f.write(f"{gname} (seconds, median)\n{s[PHASES + ['total']].to_string(float_format='%.4f')}\n\n")

dp = load("depth")
if dp is not None:
    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    for gname, col in zip(GRAPHS, C):
        s = dp[(dp.impl == "seq") & (dp.graph == gname)]
        if s.empty:
            continue
        t = s[s.metric.isin(["tree", "com", "walk"])].groupby("L")["median"].sum()
        ax[0].plot(t.index, t.values, "o-", color=col, label=gname)
        v = s[s.metric == "visits_per_point"].set_index("L")["median"]
        ax[1].plot(v.index, v.values, "o-", color=col, label=gname)
    ax[0].set_yscale("log"); ax[0].set_xlabel("depth L (2^L x 2^L leaves)")
    ax[0].set_ylabel("tree + com + walk, seq (s)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("depth L"); ax[1].set_ylabel("cells visited per point")
    fig.tight_layout(); fig.savefig("plots/depth.png", dpi=150); plt.close(fig)

di = load("direct")
if di is not None:
    fig, a = plt.subplots(figsize=(4, 3))
    for impl, col in IMPL.items():
        s = di[di.impl == impl]
        ps = sorted(set(s.p))
        bh = [sum(val(s, p=p, metric=m) for m in ("tree", "com", "walk")) for p in ps]
        dr = [val(s, p=p, metric="direct") for p in ps]
        a.plot(ps, dr, "o--", color=col, label=f"{impl} direct")
        a.plot(ps, bh, "o-", color=col, label=f"{impl} Barnes-Hut")
    a.set_yscale("log"); a.set_xlabel("threads p"); a.set_ylabel("repulsion, k49 (s)"); a.set_xticks(sorted(set(di.p)))
    a.legend(fontsize=7); fig.tight_layout(); fig.savefig("plots/direct.png", dpi=150); plt.close(fig)

cr = load("crossover")
if cr is not None:
    fig, a = plt.subplots(figsize=(4, 3))
    for (impl, p), col in zip(sorted(set(zip(cr.impl, cr.p)), key=lambda x: x[1]), C):
        s = cr[(cr.impl == impl) & (cr.p == p)]
        for m, ls, name in (("direct", "--", "direct"), ("bh", "-", "Barnes-Hut")):
            t = s[s.metric == m].sort_values("n")
            a.plot(t.n, t["median"], "o" + ls, color=col, label=f"{impl} p={p} {name}")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("points N"); a.set_ylabel("repulsion (s)")
    a.legend(fontsize=7); fig.tight_layout(); fig.savefig("plots/crossover.png", dpi=150); plt.close(fig)

print("plots:", " ".join(sorted(os.listdir("plots"))))

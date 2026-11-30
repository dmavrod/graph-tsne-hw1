#!/usr/bin/env python3
"""Compare the saved results of the four versions of one graph.
   python3 scripts/compare.py k49_norm_10NN"""
import sys
import h5py
import numpy as np

g = sys.argv[1]
res = {v: h5py.File(f"results/{g}-{v}.mat", "r") for v in ("seq", "pth", "omp", "cilk")}
names = ("beta", "Fattr", "Frep", "Z")
print(f"{g}: largest difference from seq")
print("        " + "".join(f"{x:>11}" for x in names))
for v in ("pth", "omp", "cilk"):
    d = [np.max(np.abs(np.array(res[v][x]) - np.array(res["seq"][x]))) for x in names]
    print(f"{v:8}" + "".join(f"{x:11.2e}" for x in d))

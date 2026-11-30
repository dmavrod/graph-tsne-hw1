#!/usr/bin/env python3
"""The 9 points of "Theory II in detail", as a graph the program reads:
data/toy9.mat (A: a ring 0-1-...-8-0, weights 1), data/toy9-Y0.mat (Y0, u = 2, theta = 0.5),
data/toy9-ref.mat (exact answers: beta, Fattr, Frep, Z, with no tree).
python3 scripts/make_toy9.py"""
import numpy as np
import scipy.io as sio
import scipy.sparse as sp

n, u = 9, 2.0
Y = np.array([[0.6, 0.8], [1.2, 0.4], [2.8, 1.2], [6.4, 1.0], [7.2, 3.4],
              [0.8, 7.0], [6.6, 6.4], [7.4, 7.0], [7.0, 7.6]]) # point i = row i
I, J = [], []
for i in range(n): # the ring: i -- i+1
    j = (i + 1) % n
    I += [i, j]; J += [j, i]
A = sp.csc_matrix((np.ones(len(I)), (I, J)), shape=(n, n)); A.sort_indices()

# every row has d = 2 <= u neighbours: beta = 0 and p_{j|i} = 1/2, so p_ij = 1/(2n)
beta = np.zeros(n)
P = 1.0 / (2 * n)
Fa = np.zeros((n, 2)); Fr = np.zeros((n, 2)); Z = 0.0
for i in range(n):
    for k in range(A.indptr[i], A.indptr[i + 1]):
        j = A.indices[k]; d = Y[i] - Y[j]; Fa[i] += P / (1 + d @ d) * d
    for j in range(n):
        if j != i:
            d = Y[i] - Y[j]; q = 1 / (1 + d @ d); Z += q; Fr[i] += q * q * d
Fr /= Z
sio.savemat("data/toy9.mat", {"A": A, "label": np.zeros((n, 1))})
sio.savemat("data/toy9-Y0.mat", {"Y0": Y.T, "u": u, "theta": 0.5})
sio.savemat("data/toy9-ref.mat", {"beta": beta.reshape(-1, 1), "Fattr": Fa.T, "Frep": Fr.T, "Z": Z})
print(f"wrote data/toy9.mat, toy9-Y0.mat, toy9-ref.mat (n = {n}, nnz = {A.nnz}, exact Z = {Z:.4f})")

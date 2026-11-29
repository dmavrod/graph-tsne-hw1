/* main.c, version of day 1: P and the attraction only.
* ./bin/tsne_seq data/k49_norm_10NN
* On day 2 it is replaced by the full main.c (Section 6.7). */
#include "tsne.h"
#include "par.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { /* seconds, from a clock that never goes back */
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static double max_abs_err(const double *x, const double *r, int64_t len) {
    double e = 0;
    for (int64_t k = 0; k < len; k++) if (fabs(x[k] - r[k]) > e) e = fabs(x[k] - r[k]);
    return e;
}

static double rel_err(const double *x, const double *r, int64_t len) { /* max|x-r| / max|r| */
    double m = 0;
    for (int64_t k = 0; k < len; k++) if (fabs(r[k]) > m) m = fabs(r[k]);
    return max_abs_err(x, r, len) / (m > 0 ? m : 1);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s data/<graph>\n", argv[0]); return 1; }
    const char *base = argv[1];
    par_init(1);

/* read: the graph, the positions Y0 and the parameters u, theta */

state_t S;
if (read_graph(base, &g.W) || read_state(base, &S)) return 1;
g.n = S.n; g.Y = S.Y0; g.u = S.u; g.theta = S.theta;
const int64_t n = g.n, nnz = g.W.nnz;
printf("%s: n = %lld, nnz = %lld, u = %g\n", base, (long long)n, (long long)nnz, g.u);

/* allocate */
g.beta = malloc(n * sizeof(double));
g.Pc = malloc(nnz * sizeof(double));
g.P = malloc(nnz * sizeof(double));
g.Fattr = malloc(2 * n * sizeof(double));

/* the phases, timed */
double t0 = now();
par_for(n, 64, beta_row);
double t1 = now();
par_for(n, 64, sym_row);
double t2 = now();
par_for(n, 64, attr_row);
double t3 = now();
printf(" P_beta %.6f s, P_sym %.6f s, attr %.6f s\n", t1 - t0, t2 - t1, t3 - t2);

/* check against the reference */
ref_t ref;
if (read_ref(base, &ref) == 0)
    printf(" check vs reference: beta %.2e, Fattr %.2e\n",
        max_abs_err(g.beta, ref.beta, n), rel_err(g.Fattr, ref.Fattr, 2 * n));
return 0;
}
/* main.c -- read the data, run the phases, time them, check, save.
 *
 *   ./bin/tsne_seq data/k49_norm_10NN [options]
 *     -t p       threads (pth, omp; for cilk use CILK_NWORKERS=p)
 *     -r R       repetitions, the median is reported (default 5)
 *     -L L       depth of the tree (default: about 8 points per leaf)
 *     -T theta   opening angle (default: from the -Y0 file, 0.5)
 *     -u u       perplexity (default: from the -Y0 file, 10)
 *     -s chunk   chunk of the dynamic loops; 0 = static (default 64)
 *     -o file    save beta, Fattr, Frep, Z, grad (MAT v7.3)
 *     -c file    append the times to a CSV file
 *     -S         statistics of the tree and the walk
 *     -d         also the direct O(n^2) repulsion, and compare
 *     -n N       crossover: only the repulsion, on N random points, BH and direct
 */
#include "tsne.h"
#include "par.h"
#include <matio.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

enum { P_BETA, P_SYM, ATTR, TREE, COM, WALK, GRAD, TOTAL, NPH };
static const char *phase[NPH] = {"P_beta", "P_sym", "attr", "tree", "com", "walk", "grad", "total"};

static int64_t CHUNK = 64;        /* -s */

static void walk_sorted(int64_t s) { walk_point(g.perm[s]); }   /* the points in leaf order */

/* the quadtree, the centers of mass and the walk: times in T[TREE], T[COM], T[WALK] */
static void repulsion(double *T) {
  if (g.theta == 0) {                                           // θ = 0: ακριβές, δεν χρειαζόμαστε το δέντρο
    double t0 = now();                                          //Checkpoint για τον χρόνο
    par_for(g.n, CHUNK, exact_point);                           //Βρίσκουμε το z_i και Frep_i για κάθε σημείο
    g.Z = sum_in_order(g.zi, g.n);                              //Αθροίζει τα z_i και υπολογίζει το Z
    T[TREE] = 0; T[COM] = 0; T[WALK] = now() - t0;              //Παίρνουμε τον τελικό χρόνο = Χρόνος walk
    return;
  }                                                             //Αν δεν έχουμε θ = 0 φτιάχνουμε το δέντρο
  const int64_t nleaf = (int64_t)1 << (2 * g.L);                //Βρίσκουμε τον αριθμό των φύλλων
  double t0 = now();                                            //Αρχίζουμε να φτιάχνουμε το δέντρο
  par_for(NCHUNK, 0, bbox_chunk);                               // min/max των σημείων ανά κομμάτι
  tree_box();
  par_for(g.n, 0, leaf_point);                                  //Βρίσκουμε το φύλλο κάθε σημείου                        
  tree_scan();                                                  
  par_for(g.n, 0, place_point);                                 //Τοποθετεί τα σημεία στο perm
  par_for(nleaf, CHUNK, sort_leaf);                             //Ταξινόμηση των σημείων σε κάθε φύλλο    
  double t1 = now();                                            //Φτιάξαμε το δέντρο, υπολογίζουμε τα κέντρα μάζας
  par_for(nleaf, CHUNK, com_leaf);                              /*Κέντρα μάζας ανα φύλλο*/
  for (int l = g.L - 1; l >= 0; l--) {                          /* Ανα επίπεδο-επίπεδο, προς τα πάνω */
    g.lvl = l;
    par_for((int64_t)1 << (2 * l), 0, com_cell);
  }
  double t2 = now();                                            //Αρχίζει η διάσχιση
  par_for(g.n, CHUNK, walk_sorted);                             //Βρίσκουμε το z_i και Frep_i για κάθε σημείο
  g.Z = sum_in_order(g.zi, g.n);                                //Αθροίζει τα z_i και υπολογίζει το Z
  double t3 = now();                                            //Τελευταίο checkpoint για τον χρόνο
  T[TREE] = t1 - t0; T[COM] = t2 - t1; T[WALK] = t3 - t2;       /*Παίρνουμε τους τελικούς χρόνους για:T[TREE] = χρόνος κατασκευής δέντρου*/
}                                                               /*T[COM] =χρόνος υπολογισμού κέντρων μάζας, T[WALK] = Χρόνος διάσχισης*/

/* one gradient, all phases */
static void one_run(double *T) {
  double t0 = now();
  par_for(g.n, CHUNK, beta_row);                                //Υπολογισμός β
  double t1 = now();
  par_for(g.n, CHUNK, sym_row);                                 //Συμμετρικοποίηση
  double t2 = now();
  par_for(g.n, CHUNK, attr_row);                                //Υπολογισμός της Fattr
  double t3 = now();
  repulsion(T);                                                 //Χτίσιμο δέντρου, διάσχυσή του και υπολογισμός της Frep
  double t4 = now();
  par_for(g.n, 0, grad_point);                                  //Υπολογισμός της κλίσης (grad)
  double t5 = now();
  T[P_BETA] = t1 - t0; T[P_SYM] = t2 - t1; T[ATTR] = t3 - t2; T[GRAD] = t5 - t4;
  T[TOTAL] = t5 - t0;
}

static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *x, int r) {
  qsort(x, r, sizeof *x, cmp_d);
  return r % 2 ? x[r / 2] : 0.5 * (x[r / 2 - 1] + x[r / 2]);
}

static double max_abs_err(const double *x, const double *r, int64_t len) {
  double e = 0;
  for (int64_t k = 0; k < len; k++) if (fabs(x[k] - r[k]) > e) e = fabs(x[k] - r[k]);
  return e;
}
static double rel_err(const double *x, const double *r, int64_t len) {   /* max|x-r| / max|r| */
  double m = 0;
  for (int64_t k = 0; k < len; k++) if (fabs(r[k]) > m) m = fabs(r[k]);
  return max_abs_err(x, r, len) / (m > 0 ? m : 1);
}

static int put(mat_t *f, const char *name, size_t rows, size_t cols, double *x) {
  size_t dims[2] = {rows, cols};
  matvar_t *v = Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, x, MAT_F_DONT_COPY_DATA);
  if (!v) return -1;
  int e = Mat_VarWrite(f, v, MAT_COMPRESSION_ZLIB);
  Mat_VarFree(v);
  return e;
}
static void save(const char *path) {
  remove(path);
  mat_t *f = Mat_CreateVer(path, NULL, MAT_FT_MAT73);
  if (!f) { fprintf(stderr, "cannot create %s\n", path); exit(1); }
  put(f, "beta", g.n, 1, g.beta);
  put(f, "Fattr", 2, g.n, g.Fattr);
  put(f, "Frep", 2, g.n, g.Frep);
  put(f, "Z", 1, 1, &g.Z);
  put(f, "grad", 2, g.n, g.grad);
  Mat_Close(f);
  printf("  saved %s\n", path);
}

/* Εύρεση L για το οποίο έχουμε ~8 σημεία ανά φύλλο κατά μέσο όρο: 4^L >= n / 8 */
static int auto_depth(int64_t n) {
  int L = 1;
  while (((int64_t)1 << (2 * L)) * 8 < n && L < MAXL) L++;
  return L;
}

static FILE *csv;
static const char *gname;
static void csv_row(const char *metric, double med, double mn) {
  if (!csv) return;
  fprintf(csv, "%s,%s,%lld,%lld,%d,%d,%g,%lld,%s,%.9f,%.9f\n", par_name(), gname,
          (long long)g.n, (long long)g.W.nnz, par_threads(), g.L, g.theta,
          (long long)CHUNK, metric, med, mn);
}

/* for a tiny graph (n <= 10): everything the tree and the walk computed */
static void print_small(void) {
  const int64_t n = g.n;
  printf("  --- n <= 10: the tree and the walk ---\n");
  if (g.theta > 0) {
    printf("  box: x0 %.4f, y0 %.4f, side %.4f;  lim2 =", g.x0, g.y0, g.side);
    for (int l = 0; l <= g.L; l++) printf(" %.4f", g.lim2[l]);
    printf("\n  leaf of each point:");
    for (int64_t i = 0; i < n; i++) printf(" %lld", (long long)g.leaf[i]);
    printf("\n  perm:");
    for (int64_t i = 0; i < n; i++) printf(" %lld", (long long)g.perm[i]);
    printf("\n  cells with points (level, cell): N  center of mass\n");
    for (int l = 0; l <= g.L; l++)
      for (int64_t c = 0; c < ((int64_t)1 << (2 * l)); c++) {
        int64_t k = g.off[l] + c;
        if (g.cnt[k] > 0)
          printf("    (%d, %2lld): %lld  (%.4f; %.4f)%s\n", l, (long long)c, (long long)g.cnt[k],
                 g.cx[k], g.cy[k], l == g.L ? "  (leaf)" : "");
      }
  }
  for (int64_t i = 0; i < n; i++)
    printf("  point %lld: z %.4f, Frep (%.4f; %.4f)\n", (long long)i, g.zi[i], g.Frep[2 * i], g.Frep[2 * i + 1]);
  printf("  Z = %.4f\n", g.Z);
}

int main(int argc, char **argv) {
  int p = 1, R = 5, L = 0, stats = 0, direct = 0;
  double theta = -1, u = -1;
  int64_t N = 0;
  const char *out = NULL, *csvname = NULL;
  int o;
  while ((o = getopt(argc, argv, "t:r:L:T:u:s:o:c:Sdn:")) != -1) {
    switch (o) {
      case 't': p = atoi(optarg); break;
      case 'r': R = atoi(optarg); break;
      case 'L': L = atoi(optarg); break;
      case 'T': theta = atof(optarg); break;
      case 'u': u = atof(optarg); break;
      case 's': CHUNK = atoll(optarg); break;
      case 'o': out = optarg; break;
      case 'c': csvname = optarg; break;
      case 'S': stats = 1; break;
      case 'd': direct = 1; break;
      case 'n': N = atoll(optarg); break;
      default: fprintf(stderr, "usage: %s data/<graph> [-t p] [-r R] [-L L] [-T theta] [-u u] "
                               "[-s chunk] [-o out.mat] [-c times.csv] [-S] [-d] [-n N]\n", argv[0]);
               return 1;
    }
  }
  if (optind >= argc) { fprintf(stderr, "which graph? e.g. data/k49_norm_10NN\n"); return 1; }
  const char *base = argv[optind];
  gname = strrchr(base, '/') ? strrchr(base, '/') + 1 : base;
  if (R < 1) R = 1;
  par_init(p);

  /* ---- read (not timed) ---- */
  state_t S;
  if (read_state(base, &S)) return 1;
  g.u = u > 0 ? u : S.u;
  g.theta = theta >= 0 ? theta : S.theta;
  if (N == 0 && read_graph(base, &g.W)) return 1;
  g.n = S.n;
  g.Y = S.Y0;
  if (csvname) {
    int fresh = access(csvname, F_OK) != 0;
    csv = fopen(csvname, "a");
    if (fresh) fprintf(csv, "impl,graph,n,nnz,p,L,theta,chunk,metric,median,min\n");
  }

  /* ---- crossover mode: N random points, repulsion only ---- */
  if (N > 0) {
    if (N > S.n) N = S.n;
    int64_t *idx = malloc(S.n * sizeof *idx);
    for (int64_t i = 0; i < S.n; i++) idx[i] = i;
    srand(12345);                                  /* always the same sample */
    for (int64_t i = 0; i < N; i++) {
      int64_t j = i + (int64_t)(((double)rand() / ((double)RAND_MAX + 1)) * (S.n - i));
      int64_t t = idx[i]; idx[i] = idx[j]; idx[j] = t;
    }
    double *Ys = malloc(2 * N * sizeof *Ys);
    for (int64_t i = 0; i < N; i++) { Ys[2 * i] = S.Y0[2 * idx[i]]; Ys[2 * i + 1] = S.Y0[2 * idx[i] + 1]; }
    g.n = N; g.Y = Ys; g.W.nnz = 0;
    g.Frep = calloc(2 * N, sizeof(double)); g.zi = calloc(N, sizeof(double));
    g.Fdir = calloc(2 * N, sizeof(double)); g.zdir = calloc(N, sizeof(double));
    tree_setup(L > 0 ? L : auto_depth(N));
    double tb[R], td[R], T[NPH];
    repulsion(T);                                   /* warm-up */
    for (int r = 0; r < R; r++) {
      repulsion(T); tb[r] = T[TREE] + T[COM] + T[WALK];
      double t0 = now(); par_for(N, CHUNK, direct_point); td[r] = now() - t0;
    }
    double mb = median(tb, R), md = median(td, R);
    printf("%s %s, N = %lld random points, p = %d, L = %d: Barnes-Hut %.6f s, direct %.6f s\n",
           par_name(), gname, (long long)N, par_threads(), g.L, mb, md);
    csv_row("bh", mb, tb[0]); csv_row("direct", md, td[0]);
    return 0;
  }

  /* ---- allocate ---- */
  const int64_t n = g.n, nnz = g.W.nnz;
  g.beta = calloc(n, sizeof(double));
  g.Pc = calloc(nnz, sizeof(double));
  g.P = calloc(nnz, sizeof(double));
  g.Fattr = calloc(2 * n, sizeof(double));
  g.Frep = calloc(2 * n, sizeof(double));
  g.grad = calloc(2 * n, sizeof(double));
  g.zi = calloc(n, sizeof(double));
  g.stats = stats;
  if (stats) g.visits = calloc(n, sizeof(int64_t));
  tree_setup(L > 0 ? L : auto_depth(n));

  /* ---- run: one warm-up, then R timed repetitions ---- */
  double T[NPH], times[NPH][R];
  one_run(T);
  for (int r = 0; r < R; r++) {
    one_run(T);
    for (int ph = 0; ph < NPH; ph++) times[ph][r] = T[ph];
  }
  printf("%s %s: n = %lld, nnz = %lld, p = %d, L = %d, theta = %g, u = %g, chunk %lld, %d reps\n",
         par_name(), gname, (long long)n, (long long)nnz, par_threads(), g.L, g.theta, g.u,
         (long long)CHUNK, R);
  for (int ph = 0; ph < NPH; ph++) {
    double mn = times[ph][0];
    for (int r = 1; r < R; r++) if (times[ph][r] < mn) mn = times[ph][r];
    double md = median(times[ph], R);
    printf("  %-8s %10.6f s  (min %.6f)\n", phase[ph], md, mn);
    csv_row(phase[ph], md, mn);
  }

  if (n <= 10) print_small();

  /* ---- check against the reference ---- */
  ref_t ref;
  if (read_ref(base, &ref) == 0) {
    double eb = max_abs_err(g.beta, ref.beta, n), ea = rel_err(g.Fattr, ref.Fattr, 2 * n);
    double er = rel_err(g.Frep, ref.Frep, 2 * n), ez = fabs(g.Z - ref.Z) / ref.Z;
    printf("  check vs reference: beta %.2e, Fattr %.2e, Frep %.2e, Z %.2e  (Z = %.10g)\n",
           eb, ea, er, ez, g.Z);
    csv_row("err_beta", eb, eb); csv_row("err_Fattr", ea, ea);
    csv_row("err_Frep", er, er); csv_row("err_Z", ez, ez);
  }

  /* ---- statistics of the tree ---- */
  if (stats && g.theta > 0) {
    const int64_t nleaf = (int64_t)1 << (2 * g.L), *cl = g.cnt + g.off[g.L];
    int64_t used = 0, mx = 0, tot = 0;
    for (int64_t c = 0; c < nleaf; c++) { if (cl[c]) used++; if (cl[c] > mx) mx = cl[c]; }
    for (int64_t i = 0; i < n; i++) tot += g.visits[i];
    printf("  tree: %d levels below the root, %lld leaves, %lld not empty, "
           "%.1f points per non-empty leaf, at most %lld\n",
           g.L, (long long)nleaf, (long long)used, (double)n / used, (long long)mx);
    printf("  walk: %.1f cells visited per point\n", (double)tot / n);
    csv_row("visits_per_point", (double)tot / n, (double)tot / n);
  }

  /* ---- the direct O(n^2) repulsion ---- */
  if (direct) {
    g.Fdir = calloc(2 * n, sizeof(double)); g.zdir = calloc(n, sizeof(double));
    double td[R];
    for (int r = 0; r < R; r++) {
      double t0 = now(); par_for(n, CHUNK, direct_point); td[r] = now() - t0;
    }
    double Zd = sum_in_order(g.zdir, n);
    for (int64_t k = 0; k < 2 * n; k++) g.Fdir[k] /= Zd;
    double md = median(td, R), bh = median(times[TREE], R) + median(times[COM], R) + median(times[WALK], R);
    printf("  direct: %.6f s, Barnes-Hut (tree + com + walk) %.6f s, direct / BH = %.1f\n", md, bh, md / bh);
    printf("  Barnes-Hut vs direct: Frep %.2e, Z %.2e\n", rel_err(g.Frep, g.Fdir, 2 * n), fabs(g.Z - Zd) / Zd);
    csv_row("direct", md, td[0]);
  }

  if (out) save(out);
  return 0;
}

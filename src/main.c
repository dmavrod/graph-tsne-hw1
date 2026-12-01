/* main.c: διαβάζει τα δεδομένα, τρέχει τα βήματα, τα χρονομετρά, ελέγχει, αποθηκεύει.
 *
 *   ./bin/tsne_seq data/k49_norm_10NN [επιλογές]
 *     -t p       threads (pth, omp· για το cilk: CILK_NWORKERS=p)
 *     -r R       επαναλήψεις, τυπώνεται ο διάμεσος (προεπιλογή 5)
 *     -L L       βάθος του δέντρου (προεπιλογή: ~8 σημεία ανά φύλλο)
 *     -T theta   γωνία ανοίγματος (προεπιλογή: από το αρχείο -Y0, 0.5)
 *     -u u       perplexity (προεπιλογή: από το αρχείο -Y0, 10)
 *     -s chunk   chunk των δυναμικών βρόχων, 0 = static (προεπιλογή 64)
 *     -o file    αποθήκευση των beta, Fattr, Frep, Z, grad (MAT v7.3)
 *     -c file    προσθήκη των χρόνων σε αρχείο CSV
 *     -S         στατιστικά του δέντρου και της διάσχισης
 *     -d         και η άμεση O(n^2) άπωση, με σύγκριση
 *     -n N       crossover: μόνο η άπωση, σε N τυχαία σημεία, BH και άμεση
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

static double now(void) {                       //Ο τρέχων χρόνος σε δευτερόλεπτα
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);           //Ρολόι που δεν πάει ποτέ πίσω
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

//Οι αριθμοί των βημάτων(NPH = πόσα είναι)
enum { P_BETA, P_SYM, ATTR, TREE, COM, WALK, GRAD, TOTAL, NPH };

//Τα ονόματα των βημάτων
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

static int compare_double(const void *a, const void *b) {       //Σύγκριση δύο double για την qsort
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);                                     //1 αν x>y, 0 αν x=y, -1 αν x<y
}

static double median(double *x, int r) {                        //Ο διάμεσος των r χρόνων
  qsort(x, r, sizeof *x, compare_double);                                //Ταξινομούμε τους χρόνους
  return r % 2 ? x[r / 2] : 0.5 * (x[r / 2 - 1] + x[r / 2]);    //Περιττό r: ο μεσαίος, άρτιο r: ο μέσος όρος των δύο μεσαίων
}

//Η μέγιστη απόλυτη διαφορά
static double max_abs_err(const double *x, const double *r, int64_t len) {
  double e = 0;
  for (int64_t k = 0; k < len; k++) if (fabs(x[k] - r[k]) > e) e = fabs(x[k] - r[k]);
  return e;                                                     //Επιστρέφουμε το σφάλμα
}

static double rel_err(const double *x, const double *r, int64_t len) {  //max|x-r| / max|r|
  double m = 0;                                                 
  for (int64_t k = 0; k < len; k++) if (fabs(r[k]) > m) m = fabs(r[k]);  //Βρίσκουμε το max|r|
  return max_abs_err(x, r, len) / (m > 0 ? m : 1);             
}

static int put(mat_t *f, const char *name, size_t rows, size_t cols, double *x) {  //Γράφει έναν πίνακα στο αρχείο .mat
  size_t dims[2] = {rows, cols};                                //Διαστάσεις του πίνακα
  matvar_t *v = Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, x, MAT_F_DONT_COPY_DATA); 
  if (!v) return -1;                                            //Αν απέτυχε, -1
  int e = Mat_VarWrite(f, v, MAT_COMPRESSION_ZLIB);             
  Mat_VarFree(v);                                               
  return e;                                                     //0 αν όλα πήγαν καλά
}
static void save(const char *path) {                            //Αποθηκεύει τα αποτελέσματα(-o)
  remove(path);                                                 //Σβήνουμε το παλιό αρχείο
  mat_t *f = Mat_CreateVer(path, NULL, MAT_FT_MAT73);           //Νέο αρχείο MAT v7.3
  if (!f) { fprintf(stderr, "cannot create %s\n", path); exit(1); }  //Αν δεν φτιάχτηκε, έξοδος
  put(f, "beta", g.n, 1, g.beta);                               //Το β
  put(f, "Fattr", 2, g.n, g.Fattr);                             //Η Fattr(2 x n)
  put(f, "Frep", 2, g.n, g.Frep);                               //Η Frep(2 x n)
  put(f, "Z", 1, 1, &g.Z);                                      //Το Z
  put(f, "grad", 2, g.n, g.grad);                               //Η κλίση(2 x n)
  Mat_Close(f);                                                 //Κλείνουμε το αρχείο
  printf("  saved %s\n", path);                                 //Τυπώνουμε που αποθηκεύτηκε
}

/* Εύρεση L για το οποίο έχουμε ~8 σημεία ανά φύλλο κατά μέσο όρο: 4^L >= n / 8 */
static int auto_depth(int64_t n) {
  int L = 1;
  while (((int64_t)1 << (2 * L)) * 8 < n && L < MAXL) L++;
  return L;
}

static FILE *csv;                                               //Το αρχείο CSV(-c)
static const char *gname;                                       //Το όνομα του γράφου
static void csv_row(const char *metric, double med, double mn) {  //Γράφει μια γραμμή στο CSV
  if (!csv) return;                                             //Αν δεν έχουμε CSV, τίποτα
  fprintf(csv, "%s,%s,%lld,%lld,%d,%d,%g,%lld,%s,%.9f,%.9f\n", par_name(), gname,  //εκδοχή, γράφος, n, nnz, p, L, θ, chunk, μέτρηση, διάμεσος, min
          (long long)g.n, (long long)g.W.nnz, par_threads(), g.L, g.theta,
          (long long)CHUNK, metric, med, mn);
}

int main(int argc, char **argv) {
  int p = 1, R = 5, L = 0, stats = 0, direct = 0;               //Οι προεπιλογές
  double theta = -1, u = -1;                                    //-1: πάρε τα θ και u από το αρχείο
  int64_t N = 0;                                                //N > 0: crossover
  const char *out = NULL, *csvname = NULL;                      //Τα αρχεία εξόδου
  int o;                                                        //Η επιλογή που διαβάστηκε
  while ((o = getopt(argc, argv, "t:r:L:T:u:s:o:c:Sdn:")) != -1) {  //Διαβάζουμε τις επιλογές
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
      default: fprintf(stderr, "usage: %s data/<graph> [-t p] [-r R] [-L L] [-T theta] [-u u] "  //Λάθος επιλογή: τυπώνουμε τη χρήση
                               "[-s chunk] [-o out.mat] [-c times.csv] [-S] [-d] [-n N]\n", argv[0]);
               return 1;
    }
  }
  if (optind >= argc) { fprintf(stderr, "which graph? e.g. data/k49_norm_10NN\n"); return 1; }  //Δεν δόθηκε γράφος
  const char *base = argv[optind];                              
  gname = strrchr(base, '/') ? strrchr(base, '/') + 1 : base;   
  if (R < 1) R = 1;                                             
  par_init(p);                                                  //Ξεκινάμε τα threads

  /* ---- Διάβασμα (δεν χρονομετρείται) ---- */
  state_t S;                                                    //n, Y0, θ, u
  if (read_state(base, &S)) return 1;                           //Διαβάζουμε το αρχείο -Y0
  g.u = u > 0 ? u : S.u;                                        //Το u από την επιλογή ή από το αρχείο
  g.theta = theta >= 0 ? theta : S.theta;                       //Το θ από την επιλογή ή από το αρχείο
  if (N == 0 && read_graph(base, &g.W)) return 1;               //Ο γράφος W
  g.n = S.n;                                                    //Πλήθος σημείων
  g.Y = S.Y0;                                                   //Οι θέσεις των σημείων
  if (csvname) {                                                //Αν ζητήθηκε CSV
    int fresh = access(csvname, F_OK) != 0;                     //Νέο αρχείο;
    csv = fopen(csvname, "a");                                  //Ανοίγουμε για προσθήκη
    if (fresh) fprintf(csv, "impl,graph,n,nnz,p,L,theta,chunk,metric,median,min\n");  //Η επικεφαλίδα, μόνο σε νέο αρχείο
  }

  /* ---- crossover: N τυχαία σημεία, μόνο η άπωση ---- */
  if (N > 0) {
    if (N > S.n) N = S.n;                                       //Το πολύ όλα τα σημεία
    int64_t *idx = malloc(S.n * sizeof *idx);                   //Οι δείκτες των σημείων
    for (int64_t i = 0; i < S.n; i++) idx[i] = i;               //0, 1, ..., n-1
    srand(12345);                                               //Πάντα το ίδιο δείγμα
    for (int64_t i = 0; i < N; i++) {                           //Ανακατεύουμε τα πρώτα N(Fisher-Yates)
      int64_t j = i + (int64_t)(((double)rand() / ((double)RAND_MAX + 1)) * (S.n - i));  //Τυχαία θέση από i ως n-1
      int64_t t = idx[i]; idx[i] = idx[j]; idx[j] = t;          //Ανταλλαγή
    }
    double *Ys = malloc(2 * N * sizeof *Ys);                    //Οι θέσεις των N σημείων
    for (int64_t i = 0; i < N; i++) { Ys[2 * i] = S.Y0[2 * idx[i]]; Ys[2 * i + 1] = S.Y0[2 * idx[i] + 1]; }  //Αντιγράφουμε τα x και y
    g.n = N; g.Y = Ys; g.W.nnz = 0;                             //Τα N σημεία γίνονται το πρόβλημα
    g.Frep = calloc(2 * N, sizeof(double)); g.zi = calloc(N, sizeof(double));  //Άπωση και z_i για Barnes-Hut
    g.Fdir = calloc(2 * N, sizeof(double)); g.zdir = calloc(N, sizeof(double));  //Άπωση και z_i για την άμεση
    tree_setup(L > 0 ? L : auto_depth(N));                      //Το δέντρο για N σημεία
    double tb[R], td[R], T[NPH];                                //Οι χρόνοι κάθε επανάληψης
    repulsion(T);                                               //Warm-up
    for (int r = 0; r < R; r++) {                               //R επαναλήψεις
      repulsion(T); tb[r] = T[TREE] + T[COM] + T[WALK];         //Χρόνος του Barnes-Hut
      double t0 = now(); par_for(N, CHUNK, direct_point); td[r] = now() - t0;  //Χρόνος της άμεσης
    }
    double mb = median(tb, R), md = median(td, R);              //Οι διάμεσοι
    printf("%s %s, N = %lld random points, p = %d, L = %d: Barnes-Hut %.6f s, direct %.6f s\n",  //Τυπώνουμε τα αποτελέσματα
           par_name(), gname, (long long)N, par_threads(), g.L, mb, md);
    csv_row("bh", mb, tb[0]); csv_row("direct", md, td[0]);     
    return 0;                                                   
  }

  /* ---- Δέσμευση μνήμης ---- */
  const int64_t n = g.n, nnz = g.W.nnz;                         //Πλήθος σημείων και ακμών
  g.beta = calloc(n, sizeof(double));                           //Ένα β για κάθε κόμβο
  g.Pc = calloc(nnz, sizeof(double));                           
  g.P = calloc(nnz, sizeof(double));                            
  g.Fattr = calloc(2 * n, sizeof(double));                      //Η Fattr(x και y)
  g.Frep = calloc(2 * n, sizeof(double));                       //Η Frep(x και y)
  g.grad = calloc(2 * n, sizeof(double));                       //Η κλίση(x και y)
  g.zi = calloc(n, sizeof(double));                             //z_i για κάθε σημείο
  g.stats = stats;                                              //Αν ζητήθηκαν στατιστικά(-S)
  if (stats) g.visits = calloc(n, sizeof(int64_t));             //Οι επισκέψεις κάθε σημείου
  tree_setup(L > 0 ? L : auto_depth(n));                        //Το δέντρο, με το L που δόθηκε ή αυτόματα

  /* ---- Τρέξιμο: ένα warm-up, μετά R επαναλήψεις με χρονομέτρηση ---- */
  double T[NPH], times[NPH][R];                                 //Οι χρόνοι κάθε βήματος σε κάθε επανάληψη
  one_run(T);                                                   //Warm-up, δεν μετράει
  for (int r = 0; r < R; r++) {                                 //R επαναλήψεις
    one_run(T);                                                 //Μία κλίση
    for (int ph = 0; ph < NPH; ph++) times[ph][r] = T[ph];      //Κρατάμε τους χρόνους
  }
  printf("%s %s: n = %lld, nnz = %lld, p = %d, L = %d, theta = %g, u = %g, chunk %lld, %d reps\n",  //Τυπώνουμε τις παραμέτρους
         par_name(), gname, (long long)n, (long long)nnz, par_threads(), g.L, g.theta, g.u,
         (long long)CHUNK, R);
  for (int ph = 0; ph < NPH; ph++) {                            //Για κάθε βήμα
    double mn = times[ph][0];                                   //Ο μικρότερος χρόνος
    for (int r = 1; r < R; r++) if (times[ph][r] < mn) mn = times[ph][r];  //Βρίσκουμε το min
    double md = median(times[ph], R);                           //Ο διάμεσος
    printf("  %-8s %10.6f s  (min %.6f)\n", phase[ph], md, mn); //Τυπώνουμε
    csv_row(phase[ph], md, mn);                                 
  }

  /* ---- Έλεγχος με το reference ---- */
  ref_t ref;                                                    //Τα πρότυπα αποτελέσματα
  if (read_ref(base, &ref) == 0) {                              //Αν υπάρχει το αρχείο -ref
    double eb = max_abs_err(g.beta, ref.beta, n), ea = rel_err(g.Fattr, ref.Fattr, 2 * n);  //Σφάλμα του β και της Fattr
    double er = rel_err(g.Frep, ref.Frep, 2 * n), ez = fabs(g.Z - ref.Z) / ref.Z;  //Σφάλμα της Frep και του Z
    printf("  check vs reference: beta %.2e, Fattr %.2e, Frep %.2e, Z %.2e  (Z = %.10g)\n",  //Τυπώνουμε τα σφάλματα
           eb, ea, er, ez, g.Z);
    csv_row("err_beta", eb, eb); csv_row("err_Fattr", ea, ea);  
    csv_row("err_Frep", er, er); csv_row("err_Z", ez, ez);
  }

  /* ---- Στατιστικά του δέντρου ---- */
  if (stats && g.theta > 0) {                                   //Μόνο με -S και αν υπάρχει δέντρο
    const int64_t nleaf = (int64_t)1 << (2 * g.L), *cl = g.cnt + g.off[g.L];  //Τα φύλλα και ο μετρητής τους
    int64_t used = 0, mx = 0, tot = 0;                          //Μη άδεια φύλλα, max σημεία, σύνολο επισκέψεων
    for (int64_t c = 0; c < nleaf; c++) { if (cl[c]) used++; if (cl[c] > mx) mx = cl[c]; }  
    for (int64_t i = 0; i < n; i++) tot += g.visits[i];         //Όλες οι επισκέψεις
    printf("  tree: %d levels below the root, %lld leaves, %lld not empty, "  //Τυπώνουμε τα στοιχεία του δέντρου
           "%.1f points per non-empty leaf, at most %lld\n",
           g.L, (long long)nleaf, (long long)used, (double)n / used, (long long)mx);
    printf("  walk: %.1f cells visited per point\n", (double)tot / n);  //Κελιά ανά σημείο
    csv_row("visits_per_point", (double)tot / n, (double)tot / n);  
  }

  /* ---- Η άμεση O(n^2) άπωση ---- */
  if (direct) {                                                 
    g.Fdir = calloc(2 * n, sizeof(double)); g.zdir = calloc(n, sizeof(double));  //Άπωση και z_i της άμεσης
    double td[R];                                               //Οι χρόνοι της άμεσης
    for (int r = 0; r < R; r++) {                               //R επαναλήψεις
      double t0 = now(); par_for(n, CHUNK, direct_point); td[r] = now() - t0;  //Χρονομετρούμε την άμεση
    }
    double Zd = sum_in_order(g.zdir, n);                        //Το Z της άμεσης
    for (int64_t k = 0; k < 2 * n; k++) g.Fdir[k] /= Zd;        //Διαιρούμε με το Z
    double md = median(td, R), bh = median(times[TREE], R) + median(times[COM], R) + median(times[WALK], R);  //Διάμεσος άμεσης και Barnes-Hut
    printf("  direct: %.6f s, Barnes-Hut (tree + com + walk) %.6f s, direct / BH = %.1f\n", md, bh, md / bh);  //Πόσες φορές πιο αργή η άμεση
    printf("  Barnes-Hut vs direct: Frep %.2e, Z %.2e\n", rel_err(g.Frep, g.Fdir, 2 * n), fabs(g.Z - Zd) / Zd);  //Πόσο απέχουν Barnes-Hut και άμεση
    csv_row("direct", md, td[0]);                              
  }

  if (out) save(out);                                           //Αποθήκευση αν ζητήθηκε(-o)
  return 0;                                                     
}

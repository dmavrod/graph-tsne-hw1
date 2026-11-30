/* tsne.h -- the data of the computation and the kernels.
*
* Every kernel does the work of ONE index: one row of P, one point, one cell.
* A version (seq.c, omp.c, pth.c, cilk.c) only decides which thread runs
* which indices, through par_for() of par.h. The data live in one global
* struct, g, so that a kernel needs nothing but its index.
*/
#ifndef TSNE_H
#define TSNE_H
#include <stdint.h>
#include "../starter/data.h"

#define MAXL 15 /* deepest tree: 4^15 leaves (never needed) */
#define NCHUNK 1024 /* fixed chunks for the bounding box (>= SMALL: in parallel) */

typedef struct {
    /* input */
    graph_t W; /* the graph, CSC (= CSR, it is symmetric) */
    double *Y; /* 2 x n: point i is (Y[2i], Y[2i+1]) */
    int64_t n;
    double u, theta;
    /* P */
    double *beta; /* n: exponent of each row */
    double *Pc; /* nnz: conditional p_{j|i}, same layout as W */
    double *P; /* nnz: symmetric p_ij */
    /* forces */
    double *Fattr, *Frep; /* 2 x n */
    double *zi; /* n: contribution of each point to Z */
    double Z;
    double *grad; /* 2 x n */
    /* fixed-depth quadtree: level l has 4^l cells, Morton order */
    int L; /* depth: the leaves are a 2^L x 2^L grid */
    double x0, y0, side; /* the bounding square */
    double bb[NCHUNK][4]; /* bounding box of each chunk of points */
    int64_t off[MAXL + 2]; /* cell c of level l is cell off[l] + c */
    int64_t ncell; /* off[L + 1] */
    int64_t *cnt; /* ncell: points in each cell */
    double *cx, *cy; /* ncell: center of mass of each cell */
    int64_t *leaf; /* n: the leaf of each point */
    int64_t *start; /* 4^L: first position of each leaf in perm */
    int64_t *fill; /* 4^L: next free position while placing */
    int64_t *perm; /* n: points, sorted by leaf */
    int lvl; /* the level com_cell works on */
    double lim2[MAXL + 1]; // r^2/theta^2 of each level: a cell is accepted if lim2 < d^2 
    /* statistics, only with -S */
    int stats;
    int64_t *visits; /* n: cells visited by each point */
    /* direct O(n^2) repulsion, only with -d */
    double *Fdir, *zdir;
} tsne_t;

extern tsne_t g;

/* P */
void beta_row(int64_t i); /* beta_i by bisection, writes Pc of row i */
void sym_row(int64_t i); /* P of row i from Pc */
/* attraction */
void attr_row(int64_t i); /* Fattr_i */
/* quadtree */
void tree_setup(int L); /* allocate the cells of a depth-L tree */
void bbox_chunk(int64_t c); /* bounding box of chunk c of the points */
void tree_box(void); /* combine the chunks: the bounding square */
void leaf_point(int64_t i); /* leaf of point i, count it (atomic) */
void tree_scan(void); /* start of each leaf: prefix sum of the counts */
void place_point(int64_t i); /* put point i in its leaf (atomic) */
void sort_leaf(int64_t c); /* sort the points of leaf c by index */
/* centers of mass */
void com_leaf(int64_t c); /* leaf c: average of its points */
void com_cell(int64_t c); /* cell c of level g.lvl: from its 4 children */
/* repulsion */
void walk_point(int64_t i); /* Barnes-Hut for point i: Frep_i (not yet / Z), zi */
void exact_point(int64_t i); // theta = 0: the exact repulsion, O(n): Frep_i, zi 
void direct_point(int64_t i); // the same, into Fdir_i, zdir_i (option -d) 
double sum_in_order(const double *x, int64_t n);
void grad_point(int64_t i); /* Frep_i /= Z, grad_i = 4 (Fattr_i - Frep_i) */

#endif
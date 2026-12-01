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
    /*Είσοδος*/
    graph_t W;                                                  //Ο γράφος, σε CSC (= CSR, αφού είναι συμμετρικός)
    double *Y;                                                  //2 x n: το σημείο i είναι το (Y[2i], Y[2i+1])
    int64_t n;                                                  //Πλήθος σημείων/κόμβων
    double u, theta;                                            //Perplexity και γωνία ανοίγματος θ
    /*P*/
    double *beta;                                               //n: το β κάθε γραμμής
    double *Pc;                                                 //nnz: οι p_{j|i}, με την ίδια διάταξη με το W
    double *P;                                                  //nnz: οι συμμετρικές p_ij
    /*Δυνάμεις*/
    double *Fattr, *Frep;                                       //2 x n: έλξη και άπωση
    double *zi;                                                 //n: η συνεισφορά κάθε σημείου στο Z
    double Z;                                                   //Το Z = Σ z_i
    double *grad;                                               //2 x n: η κλίση
    /*Quadtree σταθερού βάθους: το επίπεδο l έχει 4^l κελιά, σε σειρά Morton*/
    int L;                                                      //Βάθος: τα φύλλα είναι ένα πλέγμα 2^L x 2^L
    double x0, y0, side;                                        //Το τετράγωνο της ρίζας(γωνία και πλευρά)
    double bb[NCHUNK][4];                                       //Τα όρια κάθε κομματιού σημείων
    int64_t off[MAXL + 2];                                      //Το κελί c του επιπέδου l είναι στη θέση off[l] + c
    int64_t ncell;                                              //Όλα τα κελιά: off[L + 1]
    int64_t *cnt;                                               //ncell: πόσα σημεία έχει κάθε κελί
    double *cx, *cy;                                            //ncell: το κέντρο μάζας κάθε κελιού
    int64_t *leaf;                                              //n: το φύλλο κάθε σημείου
    int64_t *start;                                             //4^L: η πρώτη θέση κάθε φύλλου στο perm
    int64_t *fill;                                              //4^L: η επόμενη ελεύθερη θέση κάθε φύλλου, στην τοποθέτηση
    int64_t *perm;                                              //n: τα σημεία, ταξινομημένα κατά φύλλο
    int lvl;                                                    //Το επίπεδο στο οποίο δουλεύει η com_cell
    double lim2[MAXL + 1];                                      //r^2/θ^2 κάθε επιπέδου: ένα κελί είναι δεκτό αν lim2 < d^2
    /*Στατιστικά, μόνο με -S*/
    int stats;                                                  //1 αν ζητήθηκαν στατιστικά
    int64_t *visits;                                            //n: πόσα κελιά επισκέφτηκε κάθε σημείο
    /*Άμεση O(n^2) άπωση, μόνο με -d*/
    double *Fdir, *zdir;                                        //Η άπωση και τα z_i της άμεσης, για σύγκριση
} tsne_t;

extern tsne_t g;                                                //Το g ορίζεται μία φορά, στο tsne.c

/*P*/
void beta_row(int64_t i);                                       //β_i με διχοτόμηση, γράφει τα Pc της γραμμής i
void sym_row(int64_t i);                                        //Τα P της γραμμής i από τα Pc
/*Έλξη*/
void attr_row(int64_t i);                                       //Η Fattr_i
/*Quadtree*/
void tree_setup(int L);                                         //Δεσμεύει τα κελιά ενός δέντρου βάθους L
void bbox_chunk(int64_t c);                                     //Τα όρια του κομματιού c των σημείων
void tree_box(void);                                            //Ενώνει τα κομμάτια: το τετράγωνο της ρίζας
void leaf_point(int64_t i);                                     //Το φύλλο του σημείου i, και το μετράει (atomic)
void tree_scan(void);                                           //Που αρχίζει κάθε φύλλο: prefix sum των μετρητών
void place_point(int64_t i);                                    //Βάζει το σημείο i στο φύλλο του (atomic)
void sort_leaf(int64_t c);                                      //Ταξινομεί τα σημεία του φύλλου c κατά δείκτη
/*Κέντρα μάζας*/
void com_leaf(int64_t c);                                       //Φύλλο c: ο μέσος όρος των σημείων του
void com_cell(int64_t c);                                       //Κελί c του επιπέδου g.lvl: από τα 4 παιδιά του
/*Άπωση*/
void walk_point(int64_t i);                                     //Barnes-Hut για το σημείο i: Frep_i (χωρίς το /Z ακόμα) και z_i
void exact_point(int64_t i);                                    //θ = 0: η ακριβής άπωση, O(n) για κάθε σημείο: Frep_i, z_i
void direct_point(int64_t i);                                   //Το ίδιο, στα Fdir_i, zdir_i (επιλογή -d)
double sum_in_order(const double *x, int64_t n);                //Άθροισμα με σταθερή σειρά(για το Z)
void grad_point(int64_t i);                                     //Frep_i /= Z, grad_i = 4 (Fattr_i - Frep_i)

#endif
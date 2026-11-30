#include "tsne.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

tsne_t g;                                           /* ΕΔΩ δημιουργείται η g (μία φορά) */

/*1. Computation of P(local βi by bisection, then symmetrization)*/

static double row_entropy(const double *lr, int64_t d, double b) {  /*Υπολογίζουμε την εντροπία*/
    double S = 0, T = 0;
    for (int64_t k = 0; k < d; k++) {
        double q = exp(b * lr[k]);
        S += q; T += q * lr[k];
    }
    return log(S) - b * T / S;
}

#define BISECT_STEPS 200                                        /* το πολύ τόσα βήματα διχοτόμησης */
#define BISECT_TOL 1e-5                                         /* σταμάτα όταν |H - target| < 1e-5 */

void beta_row(int64_t i) {
    const int64_t k0 = g.W.colptr[i];  
    const int64_t d = g.W.colptr[i + 1] - k0;
    const double *w = g.W.val + k0;
    double *p = g.Pc + k0;

    g.beta[i] = 0;                                              /*Αρχικοποιούμε την τιμή του β στο 0*/
    
    if (d == 0) return;                                        /*Αν δεν έχει γείτονες, βγες */

    double wmax = w[0];                                         /*Ορίζουμε το μεγέθη του μέγιστου και του ελάχιστου βάρους*/
    double wmin = w[0];

    for (int64_t k = 1; k < d; k++) {                           /*Βρίσκουμε τα μέγιστα και τα ελάχιστα βάρη*/
        if (w[k] > wmax) wmax = w[k];
        if (w[k] < wmin) wmin = w[k];
    }

    if ((double)d <= g.u || wmax == wmin) {                     /*Αν d<u ή αν έχουμε ιδια βάρη σε όλη τη σειρά */
        for (int64_t k = 0; k < d; k++) p[k] = 1.0 / (double)d; /*Τότε το β είναι 0*/
        return;
    }
    for (int64_t k = 0; k < d; k++) p[k] = log(w[k] / wmax);    /* log ratios, <= 0 */
    const double target = log(g.u);                             /* Θέλουμε 𝐻𝑖 = log(u), αφού u < d */

    double lo = 0, hi = 1;                                         /*Αρχικοποιούμε τα άκρα του διαστήματος για να βρούμε την τιμή του β */
    while (row_entropy(p, d, hi) > target && hi < 1e12) { lo = hi; hi *= 2; } /*Σιγουρεύουμε πως το H(hi) > target >H(lo) */
    double b = hi;
    for (int step = 0; step < BISECT_STEPS; step++) {           /* Μέθοδος διχοτόμησης για να βρούμε το β που ικανοποιεί τον στόχο */
        b = 0.5 * (lo + hi);
        double H = row_entropy(p, d, b);
        if (fabs(H - target) < BISECT_TOL) break;               /*Βρήκαμε μια ικανοποιητική τιμή για το β*/
        if (H > target) lo = b; else hi = b;                    /*Όσο αυξάνεται το β, η εντροπία πέφτει*/
    }

    double S = 0;                                               /*Άθροισμα των πιθανοτήτων*/
    for (int64_t k = 0; k < d; k++) { p[k] = exp(b * p[k]); S += p[k]; }
    for (int64_t k = 0; k < d; k++) p[k] /= S;

    g.beta[i] = b;                                              /*Το β παίρνει την τελική του τιμή*/
}

static int64_t find_entry(int64_t j, int64_t i) {               /*Βρίσκει σε ποια θέση της στήλης j βρίσκεται ο κόμβος i*/
    int64_t lo = g.W.colptr[j], hi = g.W.colptr[j + 1] - 1;     /*Το κάνουμε με δυαδική αναζήτηση και αρχικοποιούμε τα όρια του διαστήματος*/
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;                       /*Δεν βάζω mid = (hi + lo) / 2, λόπω υπερχείλισης*/
        if (g.W.row[mid] == i) return mid;                      
        if (g.W.row[mid] < i) lo = mid + 1; else hi = mid - 1;
    }
    return -1;                                                  /*Αν δεν υπάρχει επιστρέφει -1*/
}

void sym_row(int64_t i) {                                       /*Συμμετρικοποίηση του P*/
    const double s = 1.0 / (2.0 * (double)g.n);                 /*Υπολογίζουμε το 1/2n (στις επαναλήψεις, ο πολλαπλασιασμός κοστίζει λιγότερο από την διαίρεση)*/
    for (int64_t k = g.W.colptr[i]; k < g.W.colptr[i + 1]; k++) {
        int64_t j = g.W.row[k];
        int64_t kt = find_entry(j, i);                          /* θέση (j, i): δίνει p_{i|j} */
        g.P[k] = (g.Pc[k] + g.Pc[kt]) * s;
    }
}

/* 2. Computation of F_attr with my own sparse × dense kernel*/

void attr_row(int64_t i) {                                          /*Βρίσκω τα Fattr_x και Fattr_y για τον κόμβο i*/
    const double *Y = g.Y;
    const double xi = Y[2 * i];                                     /*Διαβάζω τις συντεταγμένες x και y για τον κόμβο i*/     
    const double yi = Y[2 * i + 1];
    double fx = 0;                                                  /*Αρχικοποιώ τα Fattr_x και Fattr_y*/
    double fy = 0;
    for (int64_t k = g.W.colptr[i]; k < g.W.colptr[i + 1]; k++) {   /*Υπολογίζω τα Fattr_x και Fattr_y για κάθε γείτονα j του i*/
        int64_t j = g.W.row[k];                                     /*Βρίσκω τον γείτονα*/
        double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];          /*Βρίσκω τις διαφορές στους άξονες x και y (dx και dy)*/
        double a = g.P[k] / (1.0 + dx * dx + dy * dy);              /*Υπολογίζω τον A_ij (dx^2 + dy^2 = Τετράγωνο της απόστασης από γείτονα)*/
        fx += a * dx; 
        fy += a * dy;                                               /*Προσθέτω τα Fattr_x και Fattr_y για τον γείτονα j στο ολικό Fattr*/
    }
    g.Fattr[2 * i] = fx; g.Fattr[2 * i + 1] = fy;                   /*Αναθέτω τις τιμές που βρήκαμε για τον κόμβο i στον πίνακα*/

}


/* 3. the quadtree: fixed depth L and computation of F_rep and Ζ by my own Barnes–Hut walk*/

void tree_setup(int L) {
g.L = L;                                                            //Το βάθος του δέντρου
g.off[0] = 0;                                                       //Αρχικοποιούμε το επίπεδο 0
for (int l = 0; l <= L; l++){                                       //Υπολογίζουμε τον αριθμό των κελιών για κάθε επίπεδο
    g.off[l + 1] = g.off[l] + ((int64_t)1 << (2 * l));              // Το ((int64_t)1 << (2 * l)) εκφράζει το 4^l    
}
g.ncell = g.off[L + 1];                                             //Το σύνολο των κελιών όλων των επιπέδων
int64_t nleaf = (int64_t)1 << (2 * L);                              //Το σύνολο όλων των φύλλων

//Δεσμεύουμε μνήμη

g.cnt = calloc(g.ncell, sizeof *g.cnt);                             //Πλήθος σημείων
g.cx = calloc(g.ncell, sizeof *g.cx);                               //Κέντρο μάζας
g.cy = calloc(g.ncell, sizeof *g.cy);                               //Κέντρο μάζας
g.start = calloc(nleaf, sizeof *g.start);                           //Πρώτο σημείο κάθε φύλλου
g.fill = calloc(nleaf, sizeof *g.fill);                             //Επόμενο ελεύθερο σημείο κάθε φύλλου
g.leaf = calloc(g.n, sizeof *g.leaf);                               //Το φύλλο κάθε σημείου
g.perm = calloc(g.n, sizeof *g.perm);                               //Τα σημεία του κάθε φύλλου
}

//Οριοθετούμε ένα κομμάτι
void bbox_chunk(int64_t c) {                                        //NCHUNK = πλήθος κομματιών, c = το κομμάτι που οριοθετείται
    int64_t lo = g.n * c / NCHUNK, hi = g.n * (c + 1) / NCHUNK;     //Βρίσκουμε ποιά σημεία ανήκουν στο κομμάτι
    double b[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY}; /* Αρχίζουμε από άπειρα όρια */
    for (int64_t i = lo; i < hi; i++) {
        double x = g.Y[2 * i], y = g.Y[2 * i + 1];                  /*Συγκρίνουμε τα x και y του κάθε σημείου με τα όρια*/
        if (x < b[0]) b[0] = x;                                     /*του κομματιού, και αν είναι μεγαλύτερη ή μικρότερη*/    
        if (y < b[1]) b[1] = y;                                     /*κάποια από τις συντεταγμένες του, τότε γίνεται το νέο όριο*/
        if (x > b[2]) b[2] = x;
        if (y > b[3]) b[3] = y;
    }
    memcpy(g.bb[c], b, sizeof b);                                   //Τα όρια του κομματιού, μπαίνουν στον συλλογικό πίνακα
}

//Το τετράγωνο(κομμάτι) της ρίζας του δέντρου
void tree_box(void) { 
    double b[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int c = 0; c < NCHUNK; c++) {
        if (g.bb[c][0] < b[0]) b[0] = g.bb[c][0];
        if (g.bb[c][1] < b[1]) b[1] = g.bb[c][1];
        if (g.bb[c][2] > b[2]) b[2] = g.bb[c][2];
        if (g.bb[c][3] > b[3]) b[3] = g.bb[c][3];
    }
    g.x0 = b[0]; g.y0 = b[1];                                      //Τα ελάχιστα(κάτω όρια)
    g.side = fmax(b[2] - b[0], b[3] - b[1]);                       /*Βρίσκουμε την μέγιστη πλευρά, για να έχουμε τετράγωνο*/
    if (g.side <= 0) g.side = 1;                                   //Αν όλα τα σημεία συμπίπτουν (πλευρά 0): πλευρά 1, για να μη διαιρέσουμε με 0
    for (int l = 0; l <= g.L; l++) {                               //Φτιάχνουμε το κριτήριο r/d <θ
        double h = g.side / (double)((int64_t)1 << l);             //Παίρνουμε την πλευρά του κάθε επιπέδου για να βρόυμε το r
        g.lim2[l] = 2 * h * h / (g.theta * g.theta);               //Εκφράζουμε το r/d <θ ως r^2 /θ^2 < d^2 για ευκολία, οπότε βρίσκουμε το  r^2 /θ^2(σταθερό σε κάθε επίπεδο)
    }
    memset(g.cnt, 0, g.ncell * sizeof *g.cnt);                     //Καθαρισμός του πίνακα cnt
}

/* spread the 16 low bits of x to the even bits: abcd -> 0a0b0c0d */
static inline uint32_t spread(uint32_t x) {                        /* Η spread παίρνει τα ΄16 bit ενός αριθμου(εδω x &= 0xFFFF)*/
    x &= 0xFFFF;                                                   /* και τον φέρνει σε αυτή την μορφή: abcd -> 0a0b0c0d */
    x = (x | (x << 8)) & 0x00FF00FF;                               /*Τα 16 πρώτα (χαμηλά) bit του αριθμού είναι στις ζυγές θέσεις */
    x = (x | (x << 4)) & 0x0F0F0F0F;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;
    return x;
}

void leaf_point(int64_t i) {    
    const int64_t G = (int64_t)1 << g.L;                            //G = 2^L (ο αριθμός των κομματιών που έχει η κάθε πλευρά
    int64_t ix = (int64_t)((g.Y[2 * i] - g.x0) / g.side * G);       //Θέση του x ως ακέραιος(μας δείχνει σε ποιό κομμάτι ανήκει στον άξονα των x)
    int64_t iy = (int64_t)((g.Y[2 * i + 1] - g.y0) / g.side * G);   //Θέση του y ως ακέραιος(μας δείχνει σε ποιό κομμάτι ανήκει στον άξονα των y)
    if (ix > G - 1) ix = G - 1;                                     //Αν το x βρίσκεται πέρα από την "άκρη"(στο κομμάτι G), βάλτο στην άκρη
    if (iy > G - 1) iy = G - 1;                                     //Αν το y βρίσκεται πέρα από την "άκρη"(στο κομμάτι G), βάλτο στην άκρη
    int64_t c = spread((uint32_t)ix) | (spread((uint32_t)iy) << 1); //Βρίσκουμε σε πιο φύλλο αντιστοιχεί η θέση
    g.leaf[i] = c;                                                  //Ορίζουμε το φύλλο
    __atomic_fetch_add(&g.cnt[g.off[g.L] + c], 1, __ATOMIC_RELAXED);    //Αύξησε τον μετρητή του φύλλου(πόσα σημεία είναι στο φύλλο), κατά 1
} 

void tree_scan(void) {                                              //Σε ποιά θε΄ση του πίνακα perm ανήκει το φύλλο
    const int64_t nleaf = (int64_t)1 << (2 * g.L);                  //Βρίσκω το πλήθος των φύλλων
    const int64_t*cl = g.cnt + g.off[g.L];                          //Πάω στο πρώτο φύλλο
    int64_t s = 0;                                                  //Τα σημεία που υπάρχουν συνολικά στα φύλλα που έχουμε ελέξγει
    for (int64_t c = 0; c < nleaf; c++) { 
        g.start[c] = s;             //Που αρχίζει το φύλλο
        g.fill[c] = s;              //Ποιά είναι η επόμενη ελεύθερη θέση του φύλλου
        s += cl[c];                //Μετά από κάθε φύλλο προσθέτουμε τα σημεία του στο s
    }
}

void place_point(int64_t i) {                                      
    int64_t pos = __atomic_fetch_add(&g.fill[g.leaf[i]], 1, __ATOMIC_RELAXED);      //Βρίσκουμε τη θέση 
    g.perm[pos] = i;                                                //Αναθέτουμε το σημείο στη θέσηξ που βρήκαμε, στη perm
}

static int compare_64(const void *a, const void *b) {                  //a>b: επιστρέφει 1, a=b: επιστρέφει 0, a<b:επιστρέφει -1
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

void sort_leaf(int64_t c) {                                         //Ταξινόμηση των σημείων του φύλλου
    int64_t m = g.cnt[g.off[g.L] + c];                              //Πόσα σημεία έχει το φύλλο
    if (m > 1) qsort(g.perm + g.start[c], m, sizeof(int64_t), compare_64); //Αν έχει σημεία, ταξινόμησέ τα
}

void com_leaf(int64_t c) {
    const int64_t k = g.off[g.L] + c;                               //H θέση του φύλλου c στους πίνακες των κελιών
    const int64_t m = g.cnt[k];                                     //Τα σημεία του φύλλου c
    double sx = 0, sy = 0;                                          //Ορίζω τα αθροίσματα των θέσεων x και y των σημείων
    for (int64_t s = g.start[c]; s < g.start[c] + m; s++) {         //Αθροίζω τις θέσεις των σημείων για x και y
        int64_t j = g.perm[s];
        sx += g.Y[2 * j]; sy += g.Y[2 * j + 1];
    }
    if (m > 0){                                                     //Διαιρώ με το πλήθος των σημείων για να βρω τον μέσο όρο
        g.cx[k] =sx / m;
        g.cy[k] =sy / m;
    } else{                                                           // Αν δεν έχουμε σημεία, προφανώς 0    
        g.cx[k] = 0;
        g.cy[k] = 0;     
    }    
}

void com_cell(int64_t c) {
    const int l = g.lvl;                                            //Βρίσκουμε το l του κελιού c
    const int64_t k = g.off[l] + c;                                 //Η θέση του κελιού στους πίνακες
    const int64_t ch = g.off[l + 1] + 4 * c;                        //Τα παιδιά του κελιού(ένα επίπεδο μετά, 4 στο πλήθος και συνεχόμενα)/
    int64_t m = 0;                                                  //Πόσα σημεία έχει το κελί
    double sx = 0, sy = 0;                                          //Ορίζω τα αθροίσματα των θέσεων x και y των σημείων
    for (int q = 0; q < 4; q++) {                                   //Για κάθε παιδί
        m += g.cnt[ch + q];                                         //Αυξάνονται τα σημεία του κελιού-γονέα, κατά αυτά του παιδιού
        sx += g.cnt[ch + q] * g.cx[ch + q];                         //Αθροίζω τις θέσεις των σημείων για x και y
        sy += g.cnt[ch + q] * g.cy[ch + q];                         
    }                                                               
    g.cnt[k] = m;                                                   //Πλήθος σημείων κελιού = άθροισμα των σημείων των παιδιών του
    if (m > 0){                                                     
        g.cx[k] =sx / m;                                            //Διαιρώ με το πλήθος των σημείων για να βρω τον μέσο όρο
        g.cy[k] =sy / m;
    } else{                                                           // Αν δεν έχουμε σημεία, προφανώς 0    
        g.cx[k] = 0;
        g.cy[k] = 0;     
    }                                       
}

void walk_point(int64_t i) {                                    // Η διάσχιση
    const double xi = g.Y[2 * i], yi = g.Y[2 * i + 1];          //Ορίζουμε τα x και y (την θέση) του κόμβου/σημείου i
    const int L = g.L;                                          //Ορίζουμε το επίπεδο στο οποίο είναι
    double fx = 0, fy = 0, z = 0;                               //Αρχικοποιούμε την άπωση για x και y και τα z
    int64_t visits = 0;                                         //Αρχικοποιούμε τις επισκέψεις σε κελιά
    int sl[3 * MAXL + 4];                                       //στοίβα με το επίπεδο κάθε κελιού
  int64_t sc[3 * MAXL + 4];                                     //στοίβα με τον αριθμό κάθε κελιού
  int top = 0;                                                  //Αρχικοποιούμε τα κελιά που έχει η στοίβα
  sl[top] = 0; sc[top] = 0; top++;                              //ξεκινάμε από τη ρίζα (επίπεδο 0, κελί 0)
  while (top > 0) {                                             //όσο έχουμε κελιά στη στοίβα
    top--;                                                      //βγάζουμε το κελί της κορυφής
    const int l = sl[top];                                      //το επίπεδό του κελιού που βγήκε(το επίπεδο που βρισκόμαστε)
    const int64_t c = sc[top], k = g.off[l] + c, m = g.cnt[k];  //αριθμός, θέση στους πίνακες, σημεία
    if (m == 0) continue;                                       //Αν είναι άδειο, skip
    visits++;                                                   //μετράμε μια επίσκεψη σε μη άδειο κελί
    double dx = xi - g.cx[k];                                   //Βρίσκουμε τη διαφορά των θέσεων στον άξονα των x
    double dy = yi - g.cy[k];                                   //Βρίσκουμε τη διαφορά των θέσεων στον άξονα των y
    double d2 = dx * dx + dy * dy;                              //Βρίσκουμε το τετράγωνο της απόστασης (d^2) από τον κόμβο i
    if (g.lim2[l] < d2) {                                       //Αν r^2/θ^2 < d^2 (δηλαδή r/d < θ): δεκτό
      double q = 1.0 / (1.0 + d2);                              //q = 1/(1 + d^2) 
      double mq = m * q;                                        // m·q = Ncell/(1 + d^2)
      z += mq; fx += mq * q * dx; fy += mq * q * dy;            //Προσθίτονται τα z, fx και fy στο σύνολο
    } else if (l == L) {                                        //Δεν είναι δεκτό, είναι φύλλο: τα σημεία του ένα-ένα
      for (int64_t s = g.start[c]; s < g.start[c] + m; s++) {   //οι θέσεις του φύλλου στο perm
        int64_t j = g.perm[s];                                  //ποιο σημείο είναι στη θέση s
        if (j == i) continue;                                   //όχι με τον εαυτό του (θα έδινε q = 1)
        double ex = xi - g.Y[2 * j];
        double ey = yi - g.Y[2 * j + 1];
        double ed2 = ex * ex + ey * ey;                         //Βρίσκουμε το τετράγωνο της απόστασης (d^2) από τον κόμβο i για κάθε σημείο     
        double q = 1.0 / (1.0 + ed2);      
        z += q; fx += q * q * ex; fy += q * q * ey;             //Προσθίτονται τα z, fx και fy στο σύνολο
      }
    } else {                                              //όχι δεκτό, όχι φύλλο: το ανοίγουμε
      for (int q = 3; q >= 0; q--) { sl[top] = l + 1; sc[top] = 4 * c + q; top++; }   //τα 4 παιδιά , ανάποδα: βγαίνει πρώτο το 0
    }
  }
  g.Frep[2 * i] = fx; g.Frep[2 * i + 1] = fy;             //η άπωση του i (το /Z γίνεται στη grad_point)
  g.zi[i] = z;                                            //το z_i (το Z = Σ z_i αθροίζεται στο main.c)
  if (g.stats) g.visits[i] = visits;                      //μόνο με -S
}

/*Η ακριβής άπωση του σημείου i: με όλατα άλλα n - 1 σημεία*/
static void direct_sum(int64_t i, double *F, double *z) {
    const double xi = g.Y[2 * i], yi = g.Y[2 * i + 1];      //Ορίζουμε τα x και y (την θέση) του κόμβου/σημείου i
    double fx = 0, fy = 0, s = 0;                           //Αρχικοποιούμε την άπωση για x και y και τα z
    for (int64_t j = 0; j < g.n; j++) {                     //για κάθε σημείο
        double dx = xi - g.Y[2 * j], dy = yi - g.Y[2 * j + 1];  //Βρίσκουμε τη διαφορά των θέσεων
        double q;
        if (j == i) {                                           /*το ίδιο το σημείο: δεν μετράει*/
            q = 0.0;                                            /*(αλλιώς q = 1, και το Z θα μεγάλωνε κατά n)*/
        } else {
            q = 1.0 / (1.0 + dx * dx + dy * dy);                //q = 1/(1 + d^2)
        }
        s += q; fx += q * q * dx; fy += q * q * dy;         //Προσθίτονται τα z, fx και fy στο σύνολο                        
    }
    F[2 * i] = fx; F[2 * i + 1] = fy;                       //Η άπωση του i (πριν το /Z)
    z[i] = s;                                               //Το z_i
}

void exact_point(int64_t i) { direct_sum(i, g.Frep, g.zi); } // θ = 0: ακριβής υπολογισμός

void direct_point(int64_t i) { direct_sum(i, g.Fdir, g.zdir); } // -d: Για σύγκριση

double sum_in_order(const double *x, int64_t n) {       //Αθροίζω τα zi και παίρνω το Z
    double s = 0;
    for (int64_t i = 0; i < n; i++) s += x[i];
    return s;
}
/* 4.Construction of the gradient equation: Gradient =  4*(Fattr - Frep)*/

void grad_point(int64_t i) {                                //Βρίσκω την gradient για ένα σημείο
    for (int d = 0; d < 2; d++) {
        g.Frep[2 * i + d] /= g.Z;                           // Υπολογίζω την Frep_x και Frep_y για το σημείο
        g.grad[2 * i + d] = 4 * (g.Fattr[2 * i + d] - g.Frep[2 * i + d]);       // Η συνάρτηση Gradient =  4*(Fattr - Frep)
    }
}


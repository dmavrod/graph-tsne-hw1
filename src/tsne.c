#include "tsne.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

tsne_t g;                                           /* ΕΔΩ δημιουργείται η g (μία φορά) */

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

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


void sym_row(int64_t i) { (void)i; }                /* TODO: */
void attr_row(int64_t i) { (void)i; }               /* TODO: */

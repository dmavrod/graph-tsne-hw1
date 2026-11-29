/* seq.c -- the sequential version: a plain loop. */
#include "par.h"

void par_init(int p) { (void)p; }
int par_threads(void) { return 1; }
const char *par_name(void) { return "seq"; }

void par_for(int64_t n, int64_t chunk, void (*f)(int64_t)) {
    (void)chunk;
    for (int64_t i = 0; i < n; i++) f(i);
}

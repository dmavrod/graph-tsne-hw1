/*OpenMP: the loop with a pragma. */
#include "par.h"
#include <omp.h>

void par_init(int p) {              /*Πόσα threads θα χρησιμοποιηθούν σε κάθε*/
     omp_set_num_threads(p);        /*παράλληλο βρόχο, εδώ πέρα p*/
}

int par_threads(void) {             //Πόσα threads χρησιμοποιούνται
    return omp_get_max_threads(); 
}

const char *par_name(void) {        //Το όνομα της εκδοχής(omp = OpenMP)
    return "omp"; 
}

void par_for(int64_t n, int64_t chunk, void (*f)(int64_t)) {
    if (chunk > 0) {
        #pragma omp parallel for schedule(dynamic, chunk) if (n >= SMALL)
        for (int64_t i = 0; i < n; i++) f(i);
    } else {
        #pragma omp parallel for schedule(static) if (n >= SMALL)
        for (int64_t i = 0; i < n; i++) f(i);
    }
}
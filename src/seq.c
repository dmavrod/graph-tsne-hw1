/* Σειριακή εκδοχή */
#include "par.h"

void par_init(int p) {                      /*Πόσα threads θα χρησιμοποιηθούν σε κάθε*/
    (void)p;                                /*παράλληλο βρόχο*/
}

int par_threads(void) {                     //Πόσα threads χρησιμοποιούνται(εδώ 1)
    return 1; 
}

const char *par_name(void) {                //Το όνομα της εκδοχής(seq = Sequential)
    return "seq"; 
}

void par_for(int64_t n, int64_t chunk, void (*f)(int64_t)) {
    (void)chunk;
    for (int64_t i = 0; i < n; i++) f(i);
}

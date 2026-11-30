/*OpenCilk: work stealing*/
#include "par.h"
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>

void par_init(int p) {                      /*Δεν κάνει τίποτα*/
    (void)p;                                
}

int par_threads(void)                       //Πόσα threads χρησιμοποιούνται
{ return __cilkrts_get_nworkers(); 
}

const char *par_name(void) {                //Το όνομα της εκδοχής(cilk = OpenCilk)
    return "cilk";
}

void par_for(int64_t n, int64_t chunk, void (*f)(int64_t)) {
    (void)chunk;                                //Το chunk αγνοείται
    cilk_for (int64_t i = 0; i < n; i++) f(i);
}

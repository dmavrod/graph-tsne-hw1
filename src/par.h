/* par.h -- the only thing a version must provide: a parallel loop.
*
* par_for(n, chunk, f) runs f(0), f(1), ..., f(n-1), in parallel.
* chunk > 0: dynamic, threads take `chunk` indices at a time
* chunk = 0: static, each thread gets one contiguous block
* Loops shorter than SMALL run on one thread (not worth starting threads).
*/
#ifndef PAR_H
#define PAR_H
#include <stdint.h>

#define SMALL 1024

void par_init(int p);           /* use p threads (OpenCilk: from CILK_NWORKERS) */
int par_threads(void);          /* how many threads are used */
const char *par_name(void);        /* "seq", "pth", "omp", "cilk" */
void par_for(int64_t n, int64_t chunk, void (*f)(int64_t));

#endif
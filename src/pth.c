/* Pthreads */
#include "par.h"
#include <pthread.h>

static int P = 1;                                   //Αρχικοποίηση των threads που χρησιμοποιούνται               

void par_init(int p) {                              /*Πόσα threads θα χρησιμοποιηθούν σε κάθε*/
    if(p > 0) P = p;                                /*παράλληλο βρόχο, εδώ πέρα P*/
    else P = 1;                              
}

int par_threads(void) {                             //Πόσα threads χρησιμοποιούνται
    return P; 
}

const char *par_name(void) {                        //Το όνομα της εκδοχής(pth = Pthreads)
    return "pth"; 
}

static struct {
    int64_t n, chunk, next;         /* next: πρώτος δείκτης, χωρίς κάποιο νήμα*/
    void (*f)(int64_t);
} job;

static void *worker(void *arg) {                                
    const int64_t t = (int64_t)(intptr_t)arg;                   //t: ο αριθμός του thread(0,...,P-1)
    if (job.chunk == 0) {                                       //Στατικό μόιρασμα
        int64_t lo = job.n * t / P, hi = job.n * (t + 1) / P;   /*Κάθε thread, παίρνει δείκτες από lo έως hi (χωρίς το hi)*/
        for (int64_t i = lo; i < hi; i++) job.f(i);
    } else {                                                    //Δυναμικό μοίρασμα
        for (;;) {
            int64_t lo = __atomic_fetch_add(&job.next, job.chunk, __ATOMIC_RELAXED);  //κάθε thread  παίρνει διαφορετικό κομμάτι
            if (lo >= job.n) break;                          //Αν δεν υπάρχει άλλη δουλεία, break
            int64_t hi;
            if(lo + job.chunk < job.n) hi = lo + job.chunk;   //ολόκληρο κομμάτι
            else hi = job.n;
            for (int64_t i = lo; i < hi; i++) job.f(i);
        }
    }
    return NULL;
}


void par_for(int64_t n, int64_t chunk, void (*f)(int64_t)) {
    if( P == 1 || n < SMALL){                               //Αν έχουμε 1 νήμα ή λίγους βρόχους, τότε σειριακό
        for (int64_t i = 0; i < n; i++) f(i);
        return;
    }
    job.n = n; job.chunk = chunk; job.next = 0; job.f = f;      //Ορίζει την δουλεία πριν δημιουργηθούν τα νήματα
    pthread_t th[P];                                            // Πίνακας με λίστα όλων των νημάτων
    for (int t = 1; t < P; t++) pthread_create(&th[t], NULL, worker, (void *)(intptr_t)t);  //Δημιουργία νέου νήματος και του αναθέτει δουλιά
    worker((void *)(intptr_t)0);                                //Το κύριο thread είναι το thread 0
    for (int t = 1; t < P; t++) pthread_join(th[t], NULL);      //Οι εργασίες τελείωσαν
}

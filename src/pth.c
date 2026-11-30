/* Pthreads */
#include "par.h"
#include <pthread.h>

static int P = 1;                                   //Αρχικοποίηση των threads που χρησιμοποιούνται               
static pthread_barrier_t bar;                             //το σημείο συνάντησης των P νημάτων

static struct {                     // Η τρέχουσα εργασία   
    int64_t n, chunk, next;         // next: πρώτος δείκτης, χωρίς κάποιο thread ακόμα
    void (*f)(int64_t);
} job;

static void run_part(int64_t t) {
    if (job.chunk == 0) {                                       //Στατικό μοίρασμα
        int64_t lo = job.n * t / P, hi = job.n * (t + 1) / P;   /*Κάθε thread, παίρνει δείκτες από lo έως hi (χωρίς το hi)*/
        for (int64_t i = lo; i < hi; i++) job.f(i);
    } else {                                                    //Δυναμικό μοίρασμα
        for (;;) {
            int64_t lo = __atomic_fetch_add(&job.next, job.chunk, __ATOMIC_RELAXED);  //κάθε thread  παίρνει διαφορετικό κομμάτι
            if (lo >= job.n) break;                          //Αν δεν υπάρχει άλλη δουλειά, break
            int64_t hi;
            if(lo + job.chunk < job.n) hi = lo + job.chunk;   //ολόκληρο κομμάτι
            else hi = job.n;
            for (int64_t i = lo; i < hi; i++) job.f(i);
        }
    }
}

static void *worker(void *arg) {                                
    const int64_t t = (int64_t)(intptr_t)arg;                   //t: ο αριθμός του thread(0,...,P-1)
    for (;;) {
        pthread_barrier_wait(&bar);                           //Κάθε thread περιμένει το «ξεκινήστε» της par_for
        run_part(t);                                          //κάνει το κομμάτι του
        pthread_barrier_wait(&bar);                           //λέει «τελείωσα» και περίμενει τα υπόλοιπα threads
    }
    return NULL;
}

/*Τα threads φτιάχνονται μια φορά στην αρχή(thread pool)*/
void par_init(int p) {                              /*Πόσα threads θα χρησιμοποιηθούν σε κάθε*/
    if(p > 0) P = p;                                /*παράλληλο βρόχο, εδώ πέρα P*/
    else P = 1;
    if (P == 1) return;                                     //ένα νήμα: δεν χρειάζεται pool
    pthread_barrier_init(&bar, NULL, P);                    //barrier για P threads (τα P-1 + το κύριο)
    for (int t = 1; t < P; t++) {                           //το κύριο thread είναι το 0
        pthread_t th;
        pthread_create(&th, NULL, worker, (void *)(intptr_t)t);   //ξεκινά και περιμένει αμέσως στο barrier
        pthread_detach(th);                                   //δεν γίνεται join: το σύστημα το καθαρίζει μόνο του
    }                              
}

int par_threads(void) {                             //Πόσα threads χρησιμοποιούνται
    return P; 
}

const char *par_name(void) {                        //Το όνομα της εκδοχής(pth = Pthreads)
    return "pth"; 
}


void par_for(int64_t n, int64_t chunk, void (*f)(int64_t)) {
    if( P == 1 || n < SMALL){                               //Αν έχουμε 1 νήμα ή λίγες επαναλήψεις, τότε σειριακό
        for (int64_t i = 0; i < n; i++) f(i);
        return;
    }
    job.n = n; job.chunk = chunk; job.next = 0; job.f = f;      //Ορίζει την δουλειά πριν ανατεθεί στα threads
    pthread_barrier_wait(&bar);                             //«ξεκινήστε»: όλα τα νήματα διαβάζουν πλέον τη νέα εργασία
    run_part(0);                                            //το κύριο νήμα κάνει το κομμάτι του νήματος 0
    pthread_barrier_wait(&bar);                             //περίμενε να τελειώσουν όλοι
}

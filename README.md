# Graph t-SNE με Barnes–Hut

**Παράλληλα και Διανεμημένα Συστήματα 2026 · Εργασία 1**

Μία κλίση (gradient) του t-SNE για μεγάλους αραιούς γράφους, σε τέσσερις εκδοχές: **σειριακή, Pthreads, OpenMP, OpenCilk**. Και οι τέσσερις δίνουν **ίδια αποτελέσματα bit προς bit**. Η έλξη υπολογίζεται ως γινόμενο αραιού επί πυκνού πίνακα, και η άπωση με **Barnes–Hut** πάνω σε ένα quadtree σταθερού βάθους σε σειρά Morton.

Αυτό το README εξηγεί **πού είναι τι** στο repository, και **πώς τρέχει**. Η ανάλυση των αποτελεσμάτων είναι στην αναφορά.

| θέλω να δω… | πού |
| --- | --- |
| την εκφώνηση | [`Ergasia/README.md`](Ergasia/README.md) (πρωτότυπο: [AUTh-CSAL/graph-t-sne](https://github.com/AUTh-CSAL/graph-t-sne)) |
| την αναφορά (4 σελίδες) | [`report/report.pdf`](report/report.pdf) |
| την παρουσίαση (5 slides) | [`slides/presentation.pdf`](slides/presentation.pdf) |
| τον κώδικα | [`src/`](src/) |
| τους χρόνους (raw) | [`timings/`](timings/) |
| τα διαγράμματα | [`plots/`](plots/) |
| το ημερολόγιο της εργασίας | [`NOTES.md`](NOTES.md) |

## Περιεχόμενα

1. [Γρήγορο ξεκίνημα](#1-γρήγορο-ξεκίνημα)
2. [Η δομή του repository](#2-η-δομή-του-repository)
3. [Τα δεδομένα](#3-τα-δεδομένα)
4. [Τα ζητούμενα και πού βρίσκονται](#4-τα-ζητούμενα-και-πού-βρίσκονται)
5. [Ο κώδικας](#5-ο-κώδικας)
6. [Τα scripts](#6-τα-scripts)
7. [Πώς να το τρέξεις](#7-πώς-να-το-τρέξεις)
8. [Τα αποτελέσματα: αρχεία και διαγράμματα](#8-τα-αποτελέσματα-αρχεία-και-διαγράμματα)

---

## 1. Γρήγορο ξεκίνημα

```bash
git clone https://github.com/dmavrod/graph-tsne-hw1 && cd graph-tsne-hw1
bash env/setup.sh                 # μία φορά: gcc, matio, OpenCilk (Ubuntu 24.04)
make                              # bin/tsne_seq, bin/tsne_omp, bin/tsne_pth, bin/tsne_cilk
./bin/tsne_omp data/k49_norm_10NN -t 8
```

Το τελευταίο τυπώνει τον χρόνο κάθε βήματος και το σφάλμα έναντι του reference:

```
omp k49_norm_10NN: n = 38547, nnz = 618158, p = 8, L = 7, theta = 0.5, u = 10, chunk 64, 5 reps
  P_beta     …
  ...
  check vs reference: beta 0.00e+00, Fattr 1.52e-15, Frep 9.21e-03, Z 5.00e-03
```

---

## 2. Η δομή του repository

```
graph-tsne-hw1/
├── README.md            αυτό το αρχείο: πού είναι τι, πώς τρέχει
├── NOTES.md             το ημερολόγιο της εργασίας, μέρα προς μέρα
├── Makefile             χτίζει τα 4 εκτελέσιμα στο bin/
│
├── Ergasia/             η εκφώνηση του μαθήματος (README του καθηγητή)
├── figures/             οι εικόνες της εκφώνησης (MNIST)
├── data/                οι τρεις γράφοι, οι αρχικές θέσεις και τα reference αποτελέσματα
├── env/setup.sh         εγκατάσταση των εργαλείων (από το μάθημα)
├── starter/             ο αναγνώστης των .mat (από το μάθημα)
│
├── src/                 ο κώδικάς μου
│   ├── main.c           ανάγνωση, χρονομέτρηση, η σειρά των βημάτων, επιλογές
│   ├── tsne.c           όλα τα μαθηματικά: μία συνάρτηση για κάθε στοιχείο
│   ├── tsne.h           τα δεδομένα του προγράμματος (struct g) και οι δηλώσεις
│   ├── par.h            η διεπαφή του παράλληλου βρόχου par_for
│   ├── seq.c            par_for σειριακά
│   ├── omp.c            par_for με OpenMP
│   ├── pth.c            par_for με Pthreads (thread pool)
│   └── cilk.c           par_for με OpenCilk
│
├── scripts/             έλεγχος, μετρήσεις, πρόβλεψη, διαγράμματα
│   ├── check.sh         τρέχει τις 4 εκδοχές και συγκρίνει τα αποτελέσματα
│   ├── compare.py       η σύγκριση (καλείται από το check.sh)
│   ├── bench.sh         οι μετρήσεις, ανά είδος
│   ├── predict.py       η πρόβλεψη για τον coPapersDBLP
│   ├── plot.py          τα διαγράμματα από τα CSV
│   └── run_all.sh       όλες οι μετρήσεις με τη σωστή σειρά
│
├── timings/             οι τελικοί χρόνοι (CSV), το μηχάνημα, η πρόβλεψη
├── timings_v1/          η πρώτη μέτρηση (Pthreads πριν από το thread pool)
├── plots/               τα διαγράμματα της αναφοράς
├── results/             τα αποτελέσματα του check.sh και οι συγκρίσεις
├── report/              η αναφορά (Markdown και PDF)
└── slides/              η παρουσίαση (PDF)
```

Ο φάκελος `bin/` (τα εκτελέσιμα) δεν είναι στο repository: φτιάχνεται με `make`.

**Τι είναι δικό μου και τι από το μάθημα:**
- **Από το μάθημα:** `Ergasia/`, `figures/`, `data/`, `env/`, `starter/`.
- **Δικά μου:** `src/`, `scripts/`, `timings/`, `timings_v1/`, `plots/`, `results/`, `report/`, `slides/`, `Makefile` και τα `.md` της ρίζας.

---

## 3. Τα δεδομένα

Ο φάκελος [`data/`](data/) έχει τρεις γράφους, με τρία αρχεία MATLAB (v7.3) ο καθένας:

| αρχείο | περιέχει |
| --- | --- |
| `<γράφος>.mat` | ο αραιός, συμμετρικός πίνακας γειτνίασης W, σε μορφή CSC |
| `<γράφος>-Y0.mat` | οι αρχικές θέσεις $Y_0$ ($2 \times n$), και τα u = 10, θ = 0,5 |
| `<γράφος>-ref.mat` | τα αποτελέσματα αναφοράς του μαθήματος: β, $F^{\mathrm{attr}}$, $F^{\mathrm{rep}}$, Z |

| γράφος | κόμβοι n | μη μηδενικά nnz | γείτονες ανά κόμβο | βάρη |
| --- | --- | --- | --- | --- |
| `k49_norm_10NN` | 38.547 | 618.158 | ~16 | ναι |
| `com-Amazon` | 334.863 | 1.851.744 | ~5,5 | όχι (όλα 1) |
| `coPapersDBLP` | 540.486 | 30.491.458 | ~56 | όχι (όλα 1) |

Το πρόγραμμα παίρνει το όνομα **χωρίς κατάληξη** (`data/k49_norm_10NN`) και διαβάζει μόνο του και τα τρία αρχεία, με τις συναρτήσεις του [`starter/data.c`](starter/data.c): `read_graph`, `read_state`, `read_ref`.

---

## 4. Τα ζητούμενα και πού βρίσκονται

Η πλήρης εκφώνηση είναι στο [`Ergasia/README.md`](Ergasia/README.md). Συνοπτικά, και πού απαντά το repository σε καθένα:

| ζητούμενο | πού |
| --- | --- |
| **β** με διχοτόμηση, **συμμετρικοποίηση** του P, **έλξη** με δικό μου αραιό × πυκνό | [`src/tsne.c`](src/tsne.c): `beta_row`, `sym_row`, `attr_row` |
| δικό μου **quadtree** και **Barnes–Hut** για την άπωση και το Z | [`src/tsne.c`](src/tsne.c): `leaf_point` … `walk_point` |
| **σειριακή** εκδοχή, και **Pthreads, OpenMP, OpenCilk** | [`src/seq.c`](src/seq.c), [`src/pth.c`](src/pth.c), [`src/omp.c`](src/omp.c), [`src/cilk.c`](src/cilk.c) |
| **έλεγχος** έναντι του reference | κάθε τρέξιμο τυπώνει `check vs reference` · [`scripts/check.sh`](scripts/check.sh) · [`results/`](results/) |
| χρόνος **κάθε βήματος χωριστά**, ως προς τα threads και τους γράφους | [`timings/threads.csv`](timings/threads.csv) · [`plots/speedup_total.png`](plots/speedup_total.png), [`plots/speedup_phases.png`](plots/speedup_phases.png), [`plots/phases_graphs.png`](plots/phases_graphs.png) |
| **τι περιορίζει** το speedup κάθε βήματος | [αναφορά](report/report.pdf), ενότητα 3 |
| **βάθος L** του δέντρου, με μετρήσεις | [`timings/depth.csv`](timings/depth.csv) · [`plots/depth.png`](plots/depth.png) |
| **Barnes–Hut έναντι άμεσου** $O(n^2)$, και **crossover** | [`timings/direct.csv`](timings/direct.csv), [`timings/crossover.csv`](timings/crossover.csv) · [`plots/direct.png`](plots/direct.png), [`plots/crossover.png`](plots/crossover.png) |
| **πρόβλεψη** για τον coPapersDBLP **πριν** μετρηθεί | [`timings/prediction.csv`](timings/prediction.csv) (commit `111d253`) · [`timings/prediction_vs_measurement.csv`](timings/prediction_vs_measurement.csv) |
| ένα **bug**: πώς φάνηκε, πώς βρέθηκε, πώς διορθώθηκε | [αναφορά](report/report.pdf), ενότητα 5 · [`timings_v1/`](timings_v1/) (πριν τη διόρθωση) |
| **αναφορά** 4 σελίδων | [`report/report.pdf`](report/report.pdf) |
| **τα δεδομένα πίσω από κάθε διάγραμμα και πίνακα**, και τα scripts | [`timings/`](timings/), [`scripts/`](scripts/) |
| **παρουσίαση** 5 slides, ως 4 λεπτά | [`slides/presentation.pdf`](slides/presentation.pdf) |
| **πηγές και χρήση AI** | [αναφορά](report/report.pdf), ενότητα 5 · [`NOTES.md`](NOTES.md) |

Παράμετροι της εργασίας: **u = 10** (perplexity), **θ = 0,5** (γωνία ανοίγματος).

---

## 5. Ο κώδικας

### Η ιδέα της οργάνωσης

Τα μαθηματικά γράφτηκαν **μία φορά**, στο [`src/tsne.c`](src/tsne.c). Κάθε συνάρτηση κάνει τη δουλειά **ενός** στοιχείου (μιας γραμμής, ενός σημείου, ενός κελιού), και γράφει μόνο τις δικές του θέσεις. Κάθε μοντέλο παραλληλισμού υλοποιεί **μόνο** τη συνάρτηση

```c
void par_for(int64_t n, int64_t chunk, void (*f)(int64_t));   // καλεί f(0) ... f(n-1)
```

Τα τέσσερα εκτελέσιμα χτίζονται από τα ίδια `main.c`, `tsne.c` και `starter/data.c`, και διαφέρουν μόνο στο αρχείο της `par_for`:

| εκτελέσιμο | αρχείο της `par_for` | πώς μοιράζει τη δουλειά |
| --- | --- | --- |
| `bin/tsne_seq` | [`seq.c`](src/seq.c) | απλός βρόχος |
| `bin/tsne_omp` | [`omp.c`](src/omp.c) | `#pragma omp parallel for`, `schedule(dynamic, 64)` ή `static` |
| `bin/tsne_pth` | [`pth.c`](src/pth.c) | thread pool: τα threads φτιάχνονται μία φορά και συγχρονίζονται με `pthread_barrier` |
| `bin/tsne_cilk` | [`cilk.c`](src/cilk.c) | `cilk_for` με work stealing (χτίζεται με τον clang του OpenCilk) |

Βρόχοι με λιγότερες από 1024 επαναλήψεις τρέχουν σειριακά.

### Τα βήματα μιας κλίσης

Η [`one_run`](src/main.c#L70) στο `main.c` τρέχει τα βήματα με τη σειρά, και χρονομετρά καθένα χωριστά:

| βήμα | τι υπολογίζει | συναρτήσεις στο [`tsne.c`](src/tsne.c) |
| --- | --- | --- |
| `P_beta` | τα $\beta_i$ και $p_{j\mid i}$ | [`beta_row`](src/tsne.c#L23), [`row_entropy`](src/tsne.c#L11) |
| `P_sym` | τα $p_{ij}$ | [`sym_row`](src/tsne.c#L75), [`find_entry`](src/tsne.c#L65) |
| `attr` | την έλξη $F^{\mathrm{attr}}$ | [`attr_row`](src/tsne.c#L86) |
| `tree` | το quadtree | [`bbox_chunk`](src/tsne.c#L127), [`tree_box`](src/tsne.c#L141), [`leaf_point`](src/tsne.c#L169), [`tree_scan`](src/tsne.c#L180), [`place_point`](src/tsne.c#L191), [`sort_leaf`](src/tsne.c#L201) |
| `com` | τα κέντρα μάζας των κελιών | [`com_leaf`](src/tsne.c#L206), [`com_cell`](src/tsne.c#L223) |
| `walk` | την άπωση $F^{\mathrm{rep}}$ και το Z | [`walk_point`](src/tsne.c#L244), [`sum_in_order`](src/tsne.c#L307) |
| `grad` | την κλίση $4(F^{\mathrm{attr}} - F^{\mathrm{rep}})$ | [`grad_point`](src/tsne.c#L314) |

Τα `tree`, `com`, `walk` καλούνται από τη [`repulsion`](src/main.c#L40). Με θ = 0 το δέντρο παραλείπεται και η άπωση υπολογίζεται ακριβώς ([`exact_point`](src/tsne.c#L303)). Η [`direct_point`](src/tsne.c#L305) κάνει την άμεση $O(n^2)$ άπωση για σύγκριση (επιλογή `-d`).

---

## 6. Τα scripts

Όλα τα scripts είναι στο [`scripts/`](scripts/). Τρέχουν από οποιονδήποτε φάκελο: πάνε μόνα τους στη ρίζα του repository. Όσα τρέχουν τα προγράμματα κάνουν πρώτα `make`.

| script | τι κάνει | διαβάζει | γράφει |
| --- | --- | --- | --- |
| [`check.sh`](scripts/check.sh) | τρέχει τις 4 εκδοχές σε κάθε γράφο και ελέγχει ότι δίνουν τα ίδια αποτελέσματα | `data/` | `results/<γράφος>-<εκδοχή>.mat`, `results/<γράφος>-compare.txt` |
| [`compare.py`](scripts/compare.py) | συγκρίνει τα αποτελέσματα των 4 εκδοχών ενός γράφου με το σειριακό (καλείται από το `check.sh`) | `results/<γράφος>-*.mat` | οθόνη |
| [`bench.sh`](scripts/bench.sh) | κάνει τις μετρήσεις, ένα είδος τη φορά | `data/` | `timings/<είδος>.csv`, `timings/machine.txt` |
| [`predict.py`](scripts/predict.py) | προβλέπει τους χρόνους του coPapersDBLP από τους δύο μικρούς γράφους, και μετά τους συγκρίνει με τη μέτρηση | `timings/threads.csv` | `timings/prediction.csv`, `timings/prediction_vs_measurement.csv` |
| [`plot.py`](scripts/plot.py) | φτιάχνει όλα τα διαγράμματα | `timings/*.csv` | `plots/*.png`, `plots/phases_table.txt` |
| [`run_all.sh`](scripts/run_all.sh) | κάνει όλες τις μετρήσεις, την πρόβλεψη και τα διαγράμματα, με τη σωστή σειρά και με commits | όλα τα παραπάνω | `timings/`, `plots/`, commits |

### `check.sh`: ορθότητα

```bash
bash scripts/check.sh                              # και οι 3 γράφοι, 4 threads
GRAPHS=k49_norm_10NN P=3 bash scripts/check.sh     # ένας γράφος, 3 threads
```

1. Για κάθε γράφο τρέχει τα `tsne_seq`, `tsne_pth`, `tsne_omp`, `tsne_cilk` με 1 επανάληψη και `-o`, και αποθηκεύει τα β, Fattr, Frep, Z.
2. Τυπώνει για κάθε εκδοχή το σφάλμα έναντι του reference (`check vs reference`).
3. Καλεί το `compare.py`, που τυπώνει τη μεγαλύτερη διαφορά κάθε εκδοχής από τη σειριακή. Πρέπει να είναι **`0.00e+00` παντού**.

Μεταβλητές: `GRAPHS` (ποιοι γράφοι), `P` (πόσα threads, προεπιλογή 4).

### `bench.sh`: μετρήσεις

```bash
bash scripts/bench.sh machine|threads|depth|direct|crossover
```

Κάθε τρέξιμο **προσθέτει** γραμμές στο CSV του, δεν σβήνει τις παλιές:

| είδος | τι τρέχει | αρχείο |
| --- | --- | --- |
| `machine` | `lscpu`, `free`, εκδόσεις των gcc και clang, τα `CFLAGS` | `timings/machine.txt` |
| `threads` | για κάθε γράφο: το σειριακό, και τις 3 παράλληλες εκδοχές για κάθε p | `timings/threads.csv` |
| `depth` | για κάθε γράφο και κάθε L: σειριακά και OpenMP με όλα τα threads, με `-S` (κελιά ανά σημείο) | `timings/depth.csv` |
| `direct` | k49, οι 3 παράλληλες εκδοχές για κάθε p, με `-d` (και η άμεση άπωση) | `timings/direct.csv` |
| `crossover` | k49 με N = 100 … 38.547 τυχαία σημεία, σειριακά και OpenMP με όλα τα threads | `timings/crossover.csv` |

| μεταβλητή | προεπιλογή | παράδειγμα |
| --- | --- | --- |
| `GRAPHS` | και οι 3 γράφοι | `GRAPHS=coPapersDBLP` |
| `PLIST` | 1 2 4 … και όλα τα threads του μηχανήματος | `PLIST="1 8 16"` |
| `REPS` | 5 | `REPS=10` |
| `LLIST` | 5 6 7 8 9 10 11 | `LLIST="7 8 9"` |

### `predict.py`: πρόβλεψη

```bash
python3 scripts/predict.py
```

- **Πρώτη φορά**, πριν μετρηθεί ο coPapersDBLP: για κάθε βήμα βρίσκει το κόστος ανά μονάδα δουλειάς στους k49 και Amazon, και το πολλαπλασιάζει με τη δουλειά του DBLP (nnz για τα P και `attr`, n για τα `tree`, `com`, `grad`, $n \log_2 n$ για το `walk`). Γράφει το `timings/prediction.csv`, με διάστημα από τους δύο γράφους (`low_s`, `high_s`). **Αρνείται** να ξαναπροβλέψει αν ο DBLP έχει ήδη μετρηθεί, γιατί τότε δεν θα ήταν πρόβλεψη.
- **Μετά τη μέτρηση** του DBLP: γράφει το `timings/prediction_vs_measurement.csv`, με πρόβλεψη, μέτρηση και λόγο τους.

### `plot.py`: διαγράμματα

```bash
python3 scripts/plot.py
```

Διαβάζει όλα τα CSV του `timings/` και ξαναφτιάχνει όλα τα διαγράμματα του `plots/` (λίστα στην [ενότητα 8](#8-τα-αποτελέσματα-αρχεία-και-διαγράμματα)). Αν ένα CSV λείπει, παραλείπει τα διαγράμματά του. Αν μια ρύθμιση μετρήθηκε δύο φορές, κρατά την πιο πρόσφατη.

### `run_all.sh`: όλα μαζί

```bash
bash scripts/run_all.sh 2>&1 | tee ~/run_all.log      # ~10 λεπτά σε 8 πυρήνες
```

1. **Έλεγχοι:** σταματά αν υπάρχουν αλλαγές χωρίς commit ή υπάρχει ήδη φάκελος `timings/`, ώστε να μην ανακατευτούν παλιές μετρήσεις. Γι' αυτό το log γράφεται **έξω** από το repository.
2. **Μηχάνημα**, και **βάθος** και **threads** στους δύο μικρούς γράφους.
3. **Πρόβλεψη** για τον coPapersDBLP, με **commit και push πριν** μετρηθεί. Το commit είναι η απόδειξη ότι η πρόβλεψη έγινε πριν.
4. **coPapersDBLP**: threads και βάθος, και μετά η σύγκριση με την πρόβλεψη.
5. **Άμεση άπωση** και **crossover**.
6. **Διαγράμματα**, και τελικό commit και push.

---

## 7. Πώς να το τρέξεις

### Απαιτήσεις

- Ubuntu 24.04 (ή WSL 2), με gcc και OpenMP, `make`, `pkg-config`
- [matio](https://github.com/tbeu/matio) με HDF5, για τα αρχεία `.mat`
- [OpenCilk 3.0](https://www.opencilk.org) στο `/opt/opencilk-3.0.0`, μόνο για το `tsne_cilk` (αλλιώς άλλαξε το `CILKCC` στο [`Makefile`](Makefile))
- Python 3 με `numpy`, `pandas`, `matplotlib`, `h5py`, για τα scripts

Τα τρία πρώτα τα εγκαθιστά το `bash env/setup.sh`. Τα πακέτα της Python: `pip install numpy pandas matplotlib h5py`.

### Χτίσιμο

```bash
make            # και τα 4: bin/tsne_seq bin/tsne_omp bin/tsne_pth bin/tsne_cilk
make clean      # σβήνει το bin/
```

### Τρέξιμο

```bash
./bin/tsne_seq  data/k49_norm_10NN                 # σειριακά
./bin/tsne_omp  data/com-Amazon -t 16              # OpenMP, 16 threads
./bin/tsne_pth  data/coPapersDBLP -t 8             # Pthreads, 8 threads
CILK_NWORKERS=16 ./bin/tsne_cilk data/com-Amazon   # OpenCilk: τα threads από τη μεταβλητή
```

Κάθε τρέξιμο κάνει πρώτα μία εκτέλεση χωρίς χρονομέτρηση (warm-up), μετά R = 5 με χρονομέτρηση, και τυπώνει τον **διάμεσο** για κάθε βήμα.

| επιλογή | τι κάνει | παράδειγμα |
| --- | --- | --- |
| `-t p` | threads (στο OpenCilk: `CILK_NWORKERS=p`) | `-t 16` |
| `-r R` | επαναλήψεις με χρονομέτρηση (5) | `-r 10` |
| `-L L` | βάθος του δέντρου (αυτόματα: το μικρότερο με $4^L \ge n/8$) | `-L 8` |
| `-T θ` | γωνία ανοίγματος (0,5)· `-T 0`: ακριβές, χωρίς δέντρο | `-T 0.3` |
| `-u u` | perplexity (10) | `-u 30` |
| `-s chunk` | chunk των δυναμικών βρόχων (64)· `0` = static | `-s 0` |
| `-o file` | αποθήκευση των β, Fattr, Frep, Z, grad σε `.mat` | `-o out.mat` |
| `-c file` | προσθήκη των χρόνων σε CSV | `-c my.csv` |
| `-S` | στατιστικά του δέντρου (φύλλα, κελιά ανά σημείο) | |
| `-d` | και η άμεση $O(n^2)$ άπωση, με σύγκριση | |
| `-n N` | crossover: μόνο η άπωση, σε N τυχαία σημεία, Barnes–Hut και άμεση | `-n 1000` |

### Έλεγχος, μετρήσεις, διαγράμματα

```bash
bash scripts/check.sh                                # ορθότητα: 0.00e+00 παντού
bash scripts/run_all.sh 2>&1 | tee ~/run_all.log     # όλες οι μετρήσεις, ~10 λεπτά
python3 scripts/plot.py                              # μόνο τα διαγράμματα, από τα CSV
```

Τι κάνει το καθένα, και πώς τρέχεις μία μέτρηση μόνη της: [ενότητα 6](#6-τα-scripts).

---

## 8. Τα αποτελέσματα: αρχεία και διαγράμματα

### Τα CSV

Όλα τα CSV χρόνων έχουν τις ίδιες στήλες:

```
impl,graph,n,nnz,p,L,theta,chunk,metric,median,min
```

- `impl`: `seq`, `omp`, `pth` ή `cilk`
- `metric`: το βήμα (`P_beta`, `P_sym`, `attr`, `tree`, `com`, `walk`, `grad`, `total`), ή σφάλμα (`err_beta`, `err_Fattr`, `err_Frep`, `err_Z`), ή `visits_per_point`, `direct`, `bh`
- `median`, `min`: ο διάμεσος και ο ελάχιστος χρόνος των R επαναλήψεων, σε δευτερόλεπτα

| αρχείο | τι έχει |
| --- | --- |
| [`timings/machine.txt`](timings/machine.txt) | CPU, πυρήνες, μνήμη, μεταγλωττιστές, flags |
| [`timings/threads.csv`](timings/threads.csv) | χρόνος κάθε βήματος, για κάθε εκδοχή, p και γράφο |
| [`timings/depth.csv`](timings/depth.csv) | χρόνος της άπωσης για κάθε L |
| [`timings/direct.csv`](timings/direct.csv) | άμεση έναντι Barnes–Hut στον k49 |
| [`timings/crossover.csv`](timings/crossover.csv) | άμεση έναντι Barnes–Hut για N σημεία |
| [`timings/prediction.csv`](timings/prediction.csv) | η πρόβλεψη για τον DBLP, με διάστημα (`low_s`, `high_s`) |
| [`timings/prediction_vs_measurement.csv`](timings/prediction_vs_measurement.csv) | πρόβλεψη, μέτρηση και λόγος τους |
| [`timings_v1/`](timings_v1/) | τα ίδια αρχεία από την πρώτη μέτρηση (Pthreads με create/join σε κάθε βρόχο) |

### Τα διαγράμματα

| διάγραμμα | τι δείχνει |
| --- | --- |
| [`plots/phases_graphs.png`](plots/phases_graphs.png) | σειριακός χρόνος κάθε βήματος, για τους 3 γράφους |
| [`plots/phases_table.txt`](plots/phases_table.txt) | ο ίδιος πίνακας χρόνων, σε κείμενο |
| [`plots/speedup_total.png`](plots/speedup_total.png) | speedup του συνόλου ως προς τα threads, για κάθε εκδοχή και γράφο |
| [`plots/speedup_phases.png`](plots/speedup_phases.png) | speedup κάθε βήματος (OpenMP) ως προς τα threads |
| [`plots/depth.png`](plots/depth.png) | χρόνος άπωσης και κελιά ανά σημείο ως προς το L |
| [`plots/direct.png`](plots/direct.png) | άμεση έναντι Barnes–Hut ως προς τα threads (k49) |
| [`plots/crossover.png`](plots/crossover.png) | άμεση έναντι Barnes–Hut ως προς τον αριθμό σημείων |

### Τα αποτελέσματα με μια ματιά

Μηχάνημα: AMD Ryzen 7 4800H (8 πυρήνες, 16 hardware threads), 32 GB, Ubuntu 24.04 σε WSL 2.

| γράφος | σειριακά | OpenMP, 16 threads | speedup |
| --- | --- | --- | --- |
| `k49_norm_10NN` | 0,176 s | 0,027 s | 6,5× |
| `com-Amazon` | 0,935 s | 0,138 s | 6,8× |
| `coPapersDBLP` | 2,424 s | 0,367 s | 6,6× |

- Το Barnes–Hut είναι **~30×** ταχύτερο από τον άμεσο υπολογισμό στον k49. Σειριακά, ο άμεσος κερδίζει μόνο κάτω από ~200–500 σημεία.
- Ο κανόνας $4^L \ge n/8$ δίνει **L = 7, 8, 9**, το βέλτιστο με 16 threads.
- Η πρόβλεψη για τη διάσχιση στον DBLP βγήκε **0,99** του πραγματικού.
- Η ανάλυση (τι περιορίζει κάθε βήμα, γιατί απέκλινε η πρόβλεψη, το bug των Pthreads) είναι στην [αναφορά](report/report.pdf).


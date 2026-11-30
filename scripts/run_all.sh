#!/bin/bash
# Όλες οι μετρήσεις της εργασίας, με τη σωστή σειρά, χωρίς να χρειάζεται να είσαι μπροστά.
#   nohup bash scripts/run_all.sh > run_all.log 2>&1 &
# Η πρόβλεψη για τον coPapersDBLP μπαίνει σε commit ΠΡΙΝ μετρηθεί (το ζητά η εκφώνηση).
set -e                                                    #σταμάτα στο πρώτο λάθος
cd "$(dirname "$0")/.."                                   #στον φάκελο του repository
export GIT_TERMINAL_PROMPT=0                              #αν το push θέλει κωδικό: να αποτύχει, όχι να περιμένει
start=$(date +%s)
step() { echo; echo "=== $(date +%H:%M:%S)  $*"; }        #τυπώνει ώρα και βήμα, για το log

step "0. έλεγχοι πριν ξεκινήσουμε"
if [ -n "$(git status --porcelain)" ]; then               #υπάρχουν αλλαγές χωρίς commit;
  echo "Υπάρχουν αλλαγές χωρίς commit. Κάνε πρώτα commit και ξανατρέξε:"
  git status --short
  exit 1
fi
if [ -d timings ]; then                                   #τα CSV ΠΡΟΣΘΕΤΟΥΝ γραμμές: παλιές μετρήσεις θα ανακατεύονταν
  echo "Υπάρχει ήδη φάκελος timings/. Αν είναι παλιές δοκιμές: rm -r timings, και ξανατρέξε."
  exit 1
fi
make -s                                                   #χτίσε ό,τι λείπει
echo "πυρήνες: $(nproc), επαναλήψεις: ${REPS:-5}"

step "1. το μηχάνημα"
bash scripts/bench.sh machine

step "2. βάθος L, μικροί γράφοι"
GRAPHS="k49_norm_10NN com-Amazon" bash scripts/bench.sh depth

step "3. νήματα, μικροί γράφοι"
GRAPHS="k49_norm_10NN com-Amazon" bash scripts/bench.sh threads

step "4. πρόβλεψη για τον coPapersDBLP, και commit ΠΡΙΝ τον μετρήσουμε"
python3 scripts/predict.py
git add timings
git commit -q -m "Prediction for coPapersDBLP, before measuring it"
git push -q || echo "(το push απέτυχε· το commit έγινε, θα κάνεις git push στο τέλος)"

step "5. νήματα, coPapersDBLP"
GRAPHS=coPapersDBLP bash scripts/bench.sh threads

step "6. πρόβλεψη έναντι μέτρησης"
python3 scripts/predict.py

step "7. βάθος L, coPapersDBLP"
GRAPHS=coPapersDBLP LLIST="7 8 9 10 11" bash scripts/bench.sh depth

step "8. Barnes-Hut έναντι άμεσου, k49"
bash scripts/bench.sh direct

step "9. crossover"
bash scripts/bench.sh crossover

step "10. διαγράμματα"
python3 scripts/plot.py

step "11. commit όλων των μετρήσεων"
git add timings plots
git commit -q -m "All measurements and plots"
git push -q || echo "(το push απέτυχε· τρέξε: git push)"

echo
echo "=== ΤΕΛΟΣ, σε $(( ($(date +%s) - start) / 60 )) λεπτά"

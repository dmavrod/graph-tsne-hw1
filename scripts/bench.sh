#!/bin/bash
# Measurements. Every run APPENDS rows to timings/<what>.csv.
#   bash scripts/bench.sh machine      the machine, in timings/machine.txt
#   bash scripts/bench.sh depth        tree depth L (LLIST, default 5 .. 11), seq and p = max
#   bash scripts/bench.sh threads      every version, every p in PLIST
#   bash scripts/bench.sh direct       Barnes-Hut and direct on k49, every p
#   bash scripts/bench.sh crossover    Barnes-Hut and direct on N random points
# Environment: GRAPHS (default all three), PLIST (default 1 2 4 ... nproc), REPS (default 5),
#              LLIST (default 5 6 7 8 9 10 11)
set -e
cd "$(dirname "$0")/.."
make -s
mkdir -p timings
GRAPHS=${GRAPHS:-"k49_norm_10NN com-Amazon coPapersDBLP"}
MAXP=$(nproc)
if [ -z "$PLIST" ]; then
  PLIST=1; q=2
  while [ $q -lt $MAXP ]; do PLIST="$PLIST $q"; q=$((q * 2)); done
  PLIST="$PLIST $MAXP"
fi
REPS=${REPS:-5}
LLIST=${LLIST:-"5 6 7 8 9 10 11"}

run() {   # run <version> <p> <csv> <graph> [options]
  local v=$1 p=$2 csv=$3; shift 3
  echo "+ $v p=$p $*"
  CILK_NWORKERS=$p ./bin/tsne_$v "$@" -t $p -r $REPS -c timings/$csv.csv > /dev/null
}

case "$1" in
  machine)
    { echo "date: $(date)"
      lscpu | grep -E "^Model name|^CPU\(s\)|^Thread|^Core|^Socket|^L[123]"
      free -h | head -2; gcc --version | head -1
      /opt/opencilk-3.0.0/bin/clang --version | head -1; grep "^CFLAGS" Makefile; } > timings/machine.txt
    cat timings/machine.txt ;;
  depth)
    for g in $GRAPHS; do for L in $LLIST; do
      run seq 1 depth data/$g -L $L -S
      run omp $MAXP depth data/$g -L $L -S
    done; done ;;
  threads)
    for g in $GRAPHS; do
      run seq 1 threads data/$g
      for p in $PLIST; do for v in pth omp cilk; do run $v $p threads data/$g; done; done
    done ;;
  direct)
    for p in $PLIST; do for v in pth omp cilk; do run $v $p direct data/k49_norm_10NN -d; done; done ;;
  crossover)
    for N in 100 200 500 1000 2000 5000 10000 20000 38547; do
      run seq 1 crossover data/k49_norm_10NN -n $N
      run omp $MAXP crossover data/k49_norm_10NN -n $N
    done ;;
  *) echo "usage: bash scripts/bench.sh machine|depth|threads|direct|crossover"; exit 1 ;;
esac

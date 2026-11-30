#!/bin/bash
# Run the four versions on every graph, save the results, compare them.
#   bash scripts/check.sh                       all three graphs, 4 threads
#   GRAPHS=k49_norm_10NN P=3 bash scripts/check.sh
set -e
cd "$(dirname "$0")/.."
GRAPHS=${GRAPHS:-"k49_norm_10NN com-Amazon coPapersDBLP"}
P=${P:-4}
make -s
mkdir -p results
for g in $GRAPHS; do
  for v in seq pth omp cilk; do
    echo "== $v $g"
    CILK_NWORKERS=$P ./bin/tsne_$v data/$g -t $P -r 1 -o results/$g-$v.mat | grep -E "check|saved"
  done
  python3 scripts/compare.py $g | tee results/$g-compare.txt
done

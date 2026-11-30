# make -> bin/tsne_seq bin/tsne_omp bin/tsne_pth bin/tsne_cilk

CC = gcc
CILKCC = /opt/opencilk-3.0.0/bin/clang
CFLAGS = -O3 -march=native -ffp-contract=off -Wall
INC = $(shell pkg-config --cflags matio)
LIBS = $(shell pkg-config --libs matio) -lm
SRC = src/main.c src/tsne.c starter/data.c
DEPS = $(SRC) src/tsne.h src/par.h starter/data.h

all: bin/tsne_seq bin/tsne_omp bin/tsne_pth bin/tsne_cilk

bin/tsne_seq: src/seq.c $(DEPS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $(INC) -o $@ src/seq.c $(SRC) $(LIBS)

bin/tsne_omp: src/omp.c $(DEPS)
	@mkdir -p bin
	$(CC) $(CFLAGS) -fopenmp $(INC) -o $@ src/omp.c $(SRC) $(LIBS)

#bin/tsne_pth: src/pth.c $(DEPS)
#	@mkdir -p bin
#	$(CC) $(CFLAGS) -pthread $(INC) -o $@ src/pth.c $(SRC) $(LIBS)

#bin/tsne_cilk: src/cilk.c $(DEPS)
#	@mkdir -p bin
#	$(CILKCC) $(CFLAGS) -fopencilk $(INC) -o $@ src/cilk.c $(SRC) $(LIBS)

clean:
	rm -rf bin

.PHONY: all clean
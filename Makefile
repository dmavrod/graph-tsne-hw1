# day 1: only the sequential version

CC      = gcc
CFLAGS  = -O3 -march=native -ffp-contract=off -Wall
INC     = $(shell pkg-config --cflags matio)
LIBS    = $(shell pkg-config --libs matio) -lm
SRC     = src/main.c src/tsne.c starter/data.c
DEPS    = $(SRC) src/tsne.h src/par.h starter/data.h

bin/tsne_seq: src/seq.c $(DEPS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $(INC) -o $@ src/seq.c $(SRC) $(LIBS)

clean:
	rm -rf bin



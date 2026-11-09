# unilowp solver on PETSc / DMPlex
#
# All sources live flat in src/.  PETSc is located by pkg-config name "petsc":
#   make                          incremental build
#   make -j$(nproc)               parallel build
#   make PETSC_PC=petsc_3.19      alternate PETSc pkg-config name
#
# Output binary: ./unilowp (root of the repository).

CXX        := mpicxx
PETSC_PC   ?= petsc
# Ubuntu package layout: /usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real/lib
PETSC_RPATH ?= /usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real/lib

# -Wunused-parameter is enabled on purpose: the unused-parameter sweep is the
# cheapest guard against dead code creeping back into the flux/BC interfaces.
CXXFLAGS := -O3 -g -std=c++17 -Wall -Wextra \
            -Isrc $(shell pkg-config --cflags $(PETSC_PC))
LDLIBS   := $(shell pkg-config --libs $(PETSC_PC)) \
            -Wl,-rpath,$(PETSC_RPATH)

# Every .C under src/ (the list is expanded at parse time; adding a new
# translation unit needs no Makefile edit).
SRC := $(wildcard src/*.C)
OBJ := $(SRC:src/%.C=build/%.o)
HEADERS := $(wildcard src/*.H)

.PHONY: all clean

all: unilowp

unilowp: $(OBJ)
	$(CXX) $(OBJ) -o $@ $(LDLIBS)

build/%.o: src/%.C $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build unilowp

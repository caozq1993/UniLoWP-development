#ifndef WPD_CONSERVED_BOOK_H
#define WPD_CONSERVED_BOOK_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "infra/mesh.H"

namespace wpd
{

//- Globally reduced mass/momentum/energy of one book (owned cells only,
//- each weighted by its cell volume).
struct Totals
{
    Real mass   = 0;
    Vec3 mom{0, 0, 0};
    Real energy = 0;
};

//- Volume-weighted, MPI-reduced totals of any conserved book.
//- (Was ConservedState::reduce / bookTotals; the book is now a plain vector.)
PetscErrorCode bookTotals
(
    const Mesh&              mesh,
    const std::vector<Cons>& book,
    Totals&                  t
);

}

#endif

#ifndef UNILOWP_CONSERVED_TOTALS_H
#define UNILOWP_CONSERVED_TOTALS_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "core/mesh.H"

namespace unilowp
{

//- Globally reduced mass/momentum/energy of one conserved state field
//- (owned cells only, each weighted by its cell volume).
struct ConservedTotals
{
    Real mass   = 0;
    Vec3 mom{0, 0, 0};
    Real energy = 0;
};

//- Volume-weighted, MPI-reduced totals of any conserved state field.

PetscErrorCode sumConservedTotals
(
    const Mesh&                        mesh,
    const std::vector<ConservedState>& conservedField,
    ConservedTotals&                   t
);

}

#endif

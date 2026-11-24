#ifndef WPD_CONSERVED_STATE_H
#define WPD_CONSERVED_STATE_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "mesh/mesh.H"

namespace wpd
{

struct Totals
{
    Real mass   = 0;
    Vec3 mom{0, 0, 0};
    Real energy = 0;
};

class ConservedState
{
public:

    //- Size every ledger to the local cell count and zero it.
    void resize(const PetscInt nCells);

    //- Zero the Eq.(51) accumulator (start of every flux pass).
    void zeroIncrement();

    //- Eq.(80): U_W = U - U_P on owned cells, zero on ghosts.
    void updateWave(const Mesh& mesh);

    //- Globally reduced mass/momentum/energy of one book (owned cells only,
    //- each weighted by its cell volume).
    PetscErrorCode bookTotals(const Mesh& mesh, Totals& t) const;
    PetscErrorCode waveTotals(const Mesh& mesh, Totals& t) const;
    PetscErrorCode particleTotals(const Mesh& mesh, Totals& t) const;

    //- U: conserved Moments (mass, momentum, total energy); the only state.
    std::vector<Cons> total;
    //- U_W = U - U_P (Eq.80): diagnostic remainder, may be non-realizable.
    std::vector<Cons> wave;
    //- U_P: the same conserved Moments estimated from the particle ensemble.
    std::vector<Cons> particle;
    //- Eq.(51) per-step accumulator.
    std::vector<Cons> increment;

private:

    static PetscErrorCode reduce
    (
        const Mesh&               mesh,
        const std::vector<Cons>&  book,
        Totals&                   t
    );
};

}

#endif

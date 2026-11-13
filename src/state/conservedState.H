#ifndef WPD_CONSERVED_STATE_H
#define WPD_CONSERVED_STATE_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "mesh/mesh.H"

//=====================================================================
//  Conservative books of the WPD+MC split, state/conservedState.H
//  Reference: Liu & Xu, arXiv:2606.26915, Eq.(51),(72),(79),(80).
//
//    total      U                                   Eq.(51) evolution
//    particle   U_P = sum_p (m, m xi, m E)           Eq.(72)
//    wave       U_W = U - U_P                       Eq.(80), diagnostic/IO
//    increment  dU = -(dt/V) sum_f A_f (F_W + F_P)  Eq.(51) accumulator
//
//  The class OWNS the four ledgers and nothing else: it holds no mesh,
//  no configuration and no derived quantity.  Any pass that changes
//  `total` outside the regular wave/particle update must call
//  StepDerived::invalidate() itself -- the state book never calls back
//  into the solver.
//=====================================================================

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

    std::vector<Cons> total;
    std::vector<Cons> wave;
    std::vector<Cons> particle;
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

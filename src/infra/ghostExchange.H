#ifndef WPD_GHOST_EXCHANGE_H
#define WPD_GHOST_EXCHANGE_H

#include <petsc.h>

#include <vector>

#include "infra/mesh.H"
#include "core/meshTools.H"

namespace wpd
{

//- Global Vec publication + ghost synchronization: owns the global/local
//- PETSc sections and the global (owned) / local (owned + ghost) vectors;
//- commit() publishes the owned state to the global Vec, refresh() scatters
//- it to the local Vec and unpacks it into Cons form.
class GhostExchange
{
public:

    Mesh* mesh;
    PetscSection gsec, lsec;
    PetscInt     ncomp;

    Vec W;          // global (owned)
    Vec Wloc;       // local (owned + ghost)

    std::vector<PetscInt> goffset;   // per cell-local index, -1 for ghosts
    std::vector<PetscInt> loffset;   // per cell-local index

    GhostExchange();
    ~GhostExchange();

    GhostExchange(const GhostExchange&) = delete;
    GhostExchange& operator=(const GhostExchange&) = delete;

    PetscErrorCode create(Mesh& meshIn, const PetscInt ncompIn);
    PetscErrorCode destroy();

    PetscErrorCode refresh(std::vector<Cons>& tot);

    //- Write owned-cell states to the global vector (publishes U for the
    //- next refresh).
    PetscErrorCode commit(const std::vector<Cons>& tot);

    PetscErrorCode toConsLocal(Vec localVec, std::vector<Cons>& out) const;
    PetscErrorCode fromConsGlobal
    (
        Vec globalVec,
        const std::vector<Cons>& in
    ) const;
};

}
#endif

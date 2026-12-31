#ifndef UNILOWP_GHOST_EXCHANGE_H
#define UNILOWP_GHOST_EXCHANGE_H

#include <petsc.h>

#include <vector>

#include "core/mesh.H"
#include "core/meshTools.H"

namespace unilowp
{

//- Global Vec publication + ghost synchronization: owns the global/local
//- PETSc sections and the global (owned) / local (owned + ghost) vectors;
//- commit() publishes the owned state to the global Vec, refresh() scatters
//- it to the local Vec and unpacks it into ConservedState form.
class GhostExchange
{
public:

    Mesh* mesh;
    PetscSection globalSection, localSection;
    PetscInt     nComponents;

    Vec globalField;          // global (owned)
    Vec localField;       // local (owned + ghost)

    std::vector<PetscInt> goffset;   // per cell-local index, -1 for ghosts
    std::vector<PetscInt> loffset;   // per cell-local index

    GhostExchange();
    ~GhostExchange();

    GhostExchange(const GhostExchange&) = delete;
    GhostExchange& operator=(const GhostExchange&) = delete;

    PetscErrorCode create(Mesh& meshIn, const PetscInt ncompIn);
    PetscErrorCode destroy();

    PetscErrorCode refresh(std::vector<ConservedState>& tot);

    //- Write owned-cell states to the global vector (publishes U for the
    //- next refresh).
    PetscErrorCode commit(const std::vector<ConservedState>& tot);

    PetscErrorCode localVectorToConserved(Vec localVec, std::vector<ConservedState>& out) const;
    PetscErrorCode conservedToGlobalVector
    (
        Vec globalVec,
        const std::vector<ConservedState>& in
    ) const;
};

}
#endif

#ifndef WPD_FIELDS_H
#define WPD_FIELDS_H

#include <petsc.h>

#include <vector>

#include "mesh/mesh.H"
#include "core/meshTools.H"

namespace wpd
{

class Fields
{
public:

    Mesh* mesh;
    PetscSection gsec, lsec;
    PetscInt     ncomp;

    Vec W;          // global (owned)
    Vec Wloc;       // local (owned + ghost)

    std::vector<PetscInt> goffset;   // per cell-local index, -1 for ghosts
    std::vector<PetscInt> loffset;   // per cell-local index

    Fields();
    ~Fields();

    Fields(const Fields&) = delete;
    Fields& operator=(const Fields&) = delete;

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

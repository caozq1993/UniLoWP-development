#ifndef WPD_FIELDS_H
#define WPD_FIELDS_H

#include <petsc.h>

#include <vector>

#include "mesh/mesh.H"
#include "core/meshTools.H"

namespace wpd
{

//- The total book U on a distributed DMPlex.  Only U needs a halo: the wave
//- and particle books are diagnostics that no pass reads outside the owned
//- cells (they are written from the solver arrays directly).
//-   global Vec carries owned-cell dofs only (PetscSection, ghost dof 0)
//-   local  Vec carries owned + ghost cells (DMGlobalToLocal)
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

    //- Refresh the local ghosted vector from the global one and read the
    //- cell states back into the solver array (all local cells).  This is the
    //- per-step halo fill of U.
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

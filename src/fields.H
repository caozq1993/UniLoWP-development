#ifndef WPD_FIELDS_H
#define WPD_FIELDS_H

#include <petsc.h>

#include <vector>

#include "mesh.H"
#include "meshTools.H"

namespace wpd
{

//- Macroscopic books on a distributed DMPlex:
//-   global Vecs carry owned-cell dofs only (PetscSection, ghost dof 0)
//-   local  Vecs carry owned + ghost cells (DMGlobalToLocal)
class Fields
{
public:

    Mesh* mesh;
    PetscSection gsec, lsec;
    PetscInt     ncomp;

    Vec W, Wc, Wp;          // global (owned)
    Vec Wloc, Wcloc, Wploc; // local (owned + ghost)

    std::vector<PetscInt> goffset;   // per cell-local index, -1 for ghosts
    std::vector<PetscInt> loffset;   // per cell-local index

    Fields();
    ~Fields();

    Fields(const Fields&) = delete;
    Fields& operator=(const Fields&) = delete;

    PetscErrorCode create(Mesh& meshIn, const PetscInt ncompIn);
    PetscErrorCode destroy();

    //- Refresh the local ghosted vectors from the global ones and read the
    //- cell states into the solver arrays (all local cells).
    PetscErrorCode refresh
    (
        std::vector<Cons>& tot,
        std::vector<Cons>& wave,
        std::vector<Cons>& wp
    );

    //- Write owned-cell states to the global vectors.
    PetscErrorCode commit
    (
        const std::vector<Cons>& tot,
        const std::vector<Cons>& wave,
        const std::vector<Cons>& wp
    );

    PetscErrorCode toConsLocal(Vec localVec, std::vector<Cons>& out) const;
    PetscErrorCode fromConsGlobal
    (
        Vec globalVec,
        const std::vector<Cons>& in
    ) const;
};

}
#endif

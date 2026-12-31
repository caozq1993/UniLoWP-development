#include "state/conservedTotals.H"

namespace unilowp
{

PetscErrorCode sumConservedTotals
(
    const Mesh&                        mesh,
    const std::vector<ConservedState>& conservedField,
    ConservedTotals&                   t
)
{
    t = ConservedTotals();
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        const Real V = mesh.cellVolume[c];
        t.mass   += conservedField[c].rho*V;
        t.mom    += conservedField[c].rhoU*V;
        t.energy += conservedField[c].rhoE*V;
    }

    Real v[5] = {t.mass, t.mom.x, t.mom.y, t.mom.z, t.energy};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, v, 5, MPIU_REAL, MPIU_SUM, mesh.comm
    ));
    t.mass   = v[0];
    t.mom    = Vec3(v[1], v[2], v[3]);
    t.energy = v[4];
    return PETSC_SUCCESS;
}

}

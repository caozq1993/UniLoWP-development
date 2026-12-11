#include "state/conservedBook.H"

namespace wpd
{

PetscErrorCode bookTotals
(
    const Mesh&              mesh,
    const std::vector<Cons>& book,
    Totals&                  t
)
{
    t = Totals();
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Real V = mesh.cellVolume[c];
        t.mass   += book[c].rho*V;
        t.mom    += book[c].rhoU*V;
        t.energy += book[c].rhoE*V;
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

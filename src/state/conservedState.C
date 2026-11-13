#include "state/conservedState.H"

namespace wpd
{

void ConservedState::resize(const PetscInt nCells)
{
    total.assign(static_cast<std::size_t>(nCells), Cons());
    wave.assign(static_cast<std::size_t>(nCells), Cons());
    particle.assign(static_cast<std::size_t>(nCells), Cons());
    increment.assign(static_cast<std::size_t>(nCells), Cons());
}

void ConservedState::zeroIncrement()
{
    for (Cons& w : increment) w = Cons();
}

void ConservedState::updateWave(const Mesh& mesh)
{
    //- The wave book is the residual of the particle moments, not an
    //- independently evolved state, so U = U_W + U_P holds cell by cell
    //- by construction.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c))
        {
            wave[c] = Cons();
            continue;
        }
        wave[c].rho  = total[c].rho  - particle[c].rho;
        wave[c].rhoU = total[c].rhoU - particle[c].rhoU;
        wave[c].rhoE = total[c].rhoE - particle[c].rhoE;
    }
}

PetscErrorCode ConservedState::reduce
(
    const Mesh&               mesh,
    const std::vector<Cons>&  book,
    Totals&                   t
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

PetscErrorCode ConservedState::bookTotals(const Mesh& mesh, Totals& t) const
{
    return reduce(mesh, total, t);
}

PetscErrorCode ConservedState::waveTotals(const Mesh& mesh, Totals& t) const
{
    return reduce(mesh, wave, t);
}

PetscErrorCode ConservedState::particleTotals(const Mesh& mesh, Totals& t) const
{
    return reduce(mesh, particle, t);
}

}

#include "state/particlePopulation.H"

#include "core/logging.H"

#include <algorithm>
#include <cmath>

namespace wpd
{

PetscErrorCode ParticlePopulation::addParticle
(
    MPI_Comm       comm,
    const PetscInt nCells,
    const PetscInt celli,
    const Vec3&    pos,
    const Vec3&    v,
    const Real     eint,
    const Real     massIn,
    const std::uint64_t key
)
{
    PetscCheck
    (
        celli >= 0 && celli < nCells, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "addParticle: invalid cell %d", static_cast<int>(celli)
    );
    PetscCheck
    (
        massIn > 0 && std::isfinite(massIn), comm, PETSC_ERR_ARG_OUTOFRANGE,
        "addParticle: invalid parcel mass %.6e",
        static_cast<double>(massIn)
    );

    x.push_back(pos.x);
    y.push_back(pos.y);
    z.push_back(pos.z);
    vx.push_back(v.x);
    vy.push_back(v.y);
    vz.push_back(v.z);
    internalEnergy.push_back(eint);
    mass.push_back(massIn);
    cell.push_back(celli);
    rngKey.push_back(key);
    alive.push_back(1);

    ++aliveCount;
    return PETSC_SUCCESS;
}

PetscErrorCode ParticlePopulation::compact()
{
    const std::size_t n = alive.size();
    std::size_t write = 0;

    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;

        if (write != i)
        {
            x[write] = x[i];
            y[write] = y[i];
            z[write] = z[i];
            vx[write] = vx[i];
            vy[write] = vy[i];
            vz[write] = vz[i];
            internalEnergy[write] = internalEnergy[i];
            mass[write] = mass[i];
            cell[write] = cell[i];
            rngKey[write] = rngKey[i];
        }
        ++write;
    }

    x.resize(write);
    y.resize(write);
    z.resize(write);
    vx.resize(write);
    vy.resize(write);
    vz.resize(write);
    internalEnergy.resize(write);
    mass.resize(write);
    cell.resize(write);
    rngKey.resize(write);
    alive.assign(write, 1);
    aliveCount = static_cast<PetscInt>(write);

    LOG
    (
        2, "[particles] compact: %d parcels retained", static_cast<int>(aliveCount)
    );

    return PETSC_SUCCESS;
}

}

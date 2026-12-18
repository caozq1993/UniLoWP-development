#ifndef WPD_PARTICLE_POPULATION_H
#define WPD_PARTICLE_POPULATION_H

#include <petsc.h>

#include <cstdint>
#include <vector>

#include "core/types.H"

namespace wpd
{

//- Structure-of-arrays parcel pool: the PERSISTENT particle data only.
//- No algorithm lives here (sampling, transport, collision, moments are
//- operators/particle/ParticleOperator); addParticle/compact are the only
//- data-management primitives.
class ParticlePopulation
{
public:

    std::vector<Real> x, y, z;                    // position
    std::vector<Real> vx, vy, vz;                 // velocity
    std::vector<Real> internalEnergy;                         // internal energy
    std::vector<Real> mass;                       // parcel mass m_p
    std::vector<PetscInt> cell;                   // host cell
    std::vector<std::uint64_t> rngKey;            // RNG stream key
    std::vector<unsigned char> alive;             // alive flag

    PetscInt aliveCount = 0;                          // live parcel count

    PetscInt count() const { return aliveCount; }

    //- Append a live parcel.  nCells bounds the host-cell validation.
    PetscErrorCode addParticle
    (
        MPI_Comm       comm,
        const PetscInt nCells,
        const PetscInt celli,
        const Vec3&    pos,
        const Vec3&    v,
        const Real     eint,
        const Real     massIn,
        const std::uint64_t key
    );

    //- Compact only once enough dead slots have accumulated; this keeps the
    //- O(N) array move off the per-step hot path.
    PetscBool needsCompact(const Real frac = 0.2) const
    {
        const std::size_t n = alive.size();
        if (n == 0) return PETSC_FALSE;
        return static_cast<PetscBool>
        (
            (n - static_cast<std::size_t>(aliveCount))
            > static_cast<std::size_t>(frac*static_cast<Real>(n))
        );
    }

    PetscErrorCode compact();
};

}

#endif

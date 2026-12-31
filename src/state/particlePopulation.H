#ifndef UNILOWP_PARTICLE_POPULATION_H
#define UNILOWP_PARTICLE_POPULATION_H

#include <petsc.h>

#include <cstdint>
#include <vector>

#include "core/types.H"

namespace unilowp
{

//- Structure-of-arrays parcel mirror: the PERSISTENT particle data only.
//- The particle algorithm lives in the Rust backend (src/particles); this
//- C++ mirror is used only for restart and snapshot serialization.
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
};

}

#endif

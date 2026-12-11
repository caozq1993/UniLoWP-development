#ifndef WPD_PARTICLE_WORKSPACE_H
#define WPD_PARTICLE_WORKSPACE_H

#include <petsc.h>

#include <cstdint>
#include <algorithm>
#include <unordered_map>
#include <vector>

#include "core/types.H"

namespace wpd
{

//- Symmetric internal-energy tensor of the particle fluctuations.
struct SymTensor
{
    Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
};

//- Parcel crossing a rank boundary.
struct Migrant
{
    Real x, y, z, vx, vy, vz, ei, mass, rem;  // state + remaining flight time
    PetscInt RNGKey;                          // RNG key
    std::uint64_t faceId;                     // crossed face identity
    PetscInt destRank;                        // destination rank
};

//- Step-local working memory of the particle channel.  Allocated once and
//- reused; nothing here survives a step semantically.
class ParticleWorkspace
{
public:

    void allocate(const PetscInt nCells, const PetscInt nFaces)
    {
        const std::size_t nf = static_cast<std::size_t>(nFaces);
        crossedMass.assign(nf, Real(0));
        crossedEnergy.assign(nf, Real(0));
        crossedMomentum.assign(nf, Vec3(0, 0, 0));

        const std::size_t nc = static_cast<std::size_t>(nCells);
        cellMass.assign(nc, Real(0));
        massScale.assign(nc, Real(1));
        moments.assign(nc, Cons());
        reweightHead.assign(nc, -1);
        reweightNext.assign(nc, -1);
    }

    //- Zero the per-face crossing flux of the current step (Eq.73 bookkeeping).
    void resetLedger()
    {
        std::fill(crossedMass.begin(), crossedMass.end(), Real(0));
        std::fill(crossedEnergy.begin(), crossedEnergy.end(), Real(0));
        std::fill(crossedMomentum.begin(), crossedMomentum.end(), Vec3(0, 0, 0));
    }

    //- Per-face crossed mass/energy/momentum of the current step; the wave
    //- pass adds them to the boundary ledger and the flux assembly.
    std::vector<Real> crossedMass;
    std::vector<Real> crossedEnergy;
    std::vector<Vec3> crossedMomentum;

    //- Per-cell live parcel mass, refreshed by moments()/reweight every step;
    //- the reconcile only reads it.  massScale/nScale carry the deferred
    //- surplus scaling of reconcileParticleMass into the next evolve().
    std::vector<Real> cellMass;
    std::vector<Real> massScale;
    PetscInt nScale = 0;

    //- Per-cell moments of the population (U_P).  Filled by reweight() while
    //- it builds its linked list; the fallback sweep covers init/restart.
    std::vector<Cons> moments;
    bool momentsFresh = false;

    //- Persisted linked-list buffers for reweight() (no per-step alloc).
    std::vector<PetscInt> reweightHead;
    std::vector<PetscInt> reweightNext;

    //- Rank-boundary migration.
    std::vector<Migrant> outbox;
    std::vector<PetscInt> procRank;            // rank per cell
    std::unordered_map<std::uint64_t, PetscInt> procFaceById;
    bool procFaceMapReady = false;

    //- Per-step counters (reset by the pass that owns them).
    PetscInt nAbsorbed = 0;                   // relaxation sink count
    PetscInt nSymHits = 0, nDiffuseHits = 0, nVacuumEscape = 0;
    Real pSymImpulse = 0;                     // symmetry-wall impulse
    PetscInt nMigratedOut = 0, nMigratedIn = 0;
};

}

#endif

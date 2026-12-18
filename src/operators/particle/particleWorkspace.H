#ifndef WPD_PARTICLE_WORKSPACE_H
#define WPD_PARTICLE_WORKSPACE_H

#include <petsc.h>

#include <cstdint>
#include <cstring>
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
    Real x, y, z, vx, vy, vz, internalEnergy, mass, remainingTime;  // state + remaining flight time
    std::uint64_t rngKey;                     // RNG key
    std::uint64_t faceIdentifier;                     // crossed face identity
    std::int64_t destinationRank;                    // destination rank
};

//- Explicit wire layout for migration: fixed field order and fixed-width
//- types, no compiler padding or raw struct copy.
constexpr std::size_t kMigrantBytes =
    9*sizeof(Real) + 2*sizeof(std::uint64_t) + sizeof(std::int64_t);

inline void packMigrant(const Migrant& m, char* dst)
{
    const Real vals[9] =
    {
        m.x, m.y, m.z, m.vx, m.vy, m.vz, m.internalEnergy, m.mass, m.remainingTime
    };
    std::memcpy(dst, vals, sizeof(vals));
    dst += sizeof(vals);
    std::memcpy(dst, &m.rngKey, sizeof(m.rngKey));
    dst += sizeof(m.rngKey);
    std::memcpy(dst, &m.faceIdentifier, sizeof(m.faceIdentifier));
    dst += sizeof(m.faceIdentifier);
    std::memcpy(dst, &m.destinationRank, sizeof(m.destinationRank));
}

inline Migrant unpackMigrant(const char* src)
{
    Migrant m{};
    Real vals[9];
    std::memcpy(vals, src, sizeof(vals));
    src += sizeof(vals);
    m.x = vals[0]; m.y = vals[1]; m.z = vals[2];
    m.vx = vals[3]; m.vy = vals[4]; m.vz = vals[5];
    m.internalEnergy = vals[6]; m.mass = vals[7]; m.remainingTime = vals[8];
    std::memcpy(&m.rngKey, src, sizeof(m.rngKey));
    src += sizeof(m.rngKey);
    std::memcpy(&m.faceIdentifier, src, sizeof(m.faceIdentifier));
    src += sizeof(m.faceIdentifier);
    std::memcpy(&m.destinationRank, src, sizeof(m.destinationRank));
    return m;
}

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
        moments.assign(nc, ConservedState());
        reweightCellHead.assign(nc, -1);
        reweightCellNext.assign(nc, -1);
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
    std::vector<ConservedState> moments;
    bool momentsFresh = false;

    //- Persisted linked-list buffers for reweight() (no per-step alloc).
    std::vector<PetscInt> reweightCellHead;
    std::vector<PetscInt> reweightCellNext;

    //- Rank-boundary migration.  Per-rank bins and MPI buffers persist
    //- across rounds and steps so large migrations do not reallocate them.
    std::vector<Migrant> outbox;
    std::vector<std::vector<Migrant>> migrationBins;
    std::vector<std::int64_t> migrationSendBytes, migrationReceiveBytes;
    std::vector<std::size_t> migrationSendDisplacements, migrationReceiveDisplacements;
    std::vector<char> migrationSend, migrationRecv;
    std::vector<int> migrationNeighbors;
    std::vector<MPI_Request> migrationRequests;
    bool migrationNeighborsReady = false;
    std::vector<PetscInt> processorRank;            // rank per cell
    std::unordered_map<std::uint64_t, PetscInt> processorFaceById;
    bool processorFaceMapReady = false;

    //- Per-step counters (reset by the pass that owns them).
    PetscInt nRelaxationSink = 0;                   // relaxation sink count
    PetscInt nSymmetryHits = 0, nDiffuseWallHits = 0, nVacuumEscapes = 0;
    Real pSymmetryImpulse = 0;                     // symmetry-wall impulse
    PetscInt nMigratedOut = 0, nMigratedIn = 0;
};

}

#endif

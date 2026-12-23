#ifndef WPD_PARTICLE_WORKSPACE_H
#define WPD_PARTICLE_WORKSPACE_H

#include <petsc.h>

#include <algorithm>
#include <vector>

#include "core/types.H"

namespace wpd
{

//- Symmetric internal-energy tensor of the particle fluctuations.
struct SymTensor
{
    Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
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
        moments.assign(nc, ConservedState());
        sampleEff.assign(nc, Real(0));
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
    //- Per-cell effective sample count N_eff = (sum m)^2 / sum m^2, written
    //- by the Rust end_step pass for the next step's source-target confidence.
    std::vector<Real> sampleEff;
    bool momentsFresh = false;

    //- Per-step counters (reset by the pass that owns them).
    PetscInt nRelaxationSink = 0;                   // relaxation sink count
    PetscInt nSymmetryHits = 0, nDiffuseWallHits = 0, nVacuumEscapes = 0;
    Real pSymmetryImpulse = 0;                     // symmetry-wall impulse
    PetscInt nMigratedOut = 0, nMigratedIn = 0;
};

}

#endif

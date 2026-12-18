#ifndef WPD_BOUNDARY_LEDGER_H
#define WPD_BOUNDARY_LEDGER_H

#include <petsc.h>

#include "core/types.H"

namespace wpd
{

class BoundaryLedger
{
public:

    //- One slot per PatchKind, including the parse sentinel.
    static constexpr PetscInt nKinds = 11;

    void reset();

    //- Out-of-range kinds are ignored: a patch that carries no faces this
    //- rank owns must not corrupt the ledger of another kind.
    void addWave(const PatchKind kind, const Real mass);
    void addParticle(const PatchKind kind, const Real mass);
    void addWaveEnergy(const PatchKind kind, const Real energy);
    void addParticleEnergy(const PatchKind kind, const Real energy);

    //- Rank-local net outflow (positive = out of the fluid domain), used by
    //- the B4 conservation audit.
    Real waveTotal() const;
    Real particleTotal() const;
    Real waveEnergyTotal() const;
    Real particleEnergyTotal() const;

    //- Global per-kind budget of the final step, at debug level 2 only.
    PetscErrorCode report(const MPI_Comm comm) const;

private:

    Real waveOut[nKinds] = {};
    Real particleOut[nKinds] = {};
    Real waveEnergyOut[nKinds] = {};
    Real particleEnergyOut[nKinds] = {};
};

}

#endif

#ifndef WPD_BOUNDARY_LEDGER_H
#define WPD_BOUNDARY_LEDGER_H

#include <petsc.h>

#include "core/types.H"

//=====================================================================
//  Cumulative boundary mass ledger, channels/boundaryLedger.H
//
//  One slot per PatchKind, split into the wave and the particle channel:
//  positive means "out of the fluid domain", so the sum is directly
//  comparable with the global mass drift and an imbalance can be attributed
//  to one channel.  Every rank books only the boundary faces it owns; the
//  report sums the ranks once, at the end of the run.
//=====================================================================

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

    //- Global per-kind budget of the final step, at debug level 2 only.
    PetscErrorCode report(const MPI_Comm comm) const;

private:

    Real waveOut[nKinds] = {};
    Real partOut[nKinds] = {};
};

}

#endif

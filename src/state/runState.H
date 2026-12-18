#ifndef WPD_RUN_STATE_H
#define WPD_RUN_STATE_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "state/particlePopulation.H"

namespace wpd
{

//- Everything that survives across time steps and cannot be recomputed from
//- the current state.  Nothing step-local lives here:
//-   * total       : U, the only persistent conserved book (owned + ghost);
//-   * waveMoments : U_W = U - U_P (Eq.80), refreshed at the end of every
//-                   step; carried by snapshots/restarts, hence persistent;
//-   * particles   : the parcel population (Eq.73-75 parcels).
//- The per-step products (U_P, dU, prim/nu/horizon, face fluxes) belong to
//- StepWorkspace; the wave/particle split of dU is NOT state here.
struct RunState
{
    PetscInt step = 0;
    Real     time = 0;

    std::vector<ConservedState> total;
    std::vector<ConservedState> waveMoments;

    ParticlePopulation particles;

    void resize(const PetscInt nCells)
    {
        total.assign(static_cast<std::size_t>(nCells), ConservedState());
        waveMoments.assign(static_cast<std::size_t>(nCells), ConservedState());
    }
};

}

#endif

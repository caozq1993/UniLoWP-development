#ifndef WPD_PARTICLE_CHANNEL_H
#define WPD_PARTICLE_CHANNEL_H

#include <petsc.h>

#include <vector>

#include "channels/particleCloud.H"
#include "state/conservedState.H"
#include "state/stepDerived.H"

//=====================================================================
//  Particle channel: Eq.(51),(67),(73)-(75),(80), channels/particleChannel.H
//
//  The particle half of one Fig.3 pass, in the order the parcel book
//  requires:
//
//    P^0 = e^{-eta} G                                   (first step only)
//    clear the face ledger, meter the inlet             (P1-7, O5)
//    Eq.(73) full-dt transport + rank exchange
//    Eq.(74) survival with the frozen nu of the terminal cell
//    compact the dead slots
//    Eq.(67),(75) sample the new source (does not fly this step)
//    count control back to e^{-eta} N_r
//
//  The channel owns no state of the split: it reads `derived` (a function
//  of U^n) and `state.total`, and writes only the parcel pool and its
//  per-face crossing ledger, which the wave channel consumes as F_P.
//=====================================================================

namespace wpd
{

class ParticleChannel
{
public:

    ParticleChannel
    (
        const StepDerived&    derivedIn,
        const ConservedState& stateIn,
        ParticleCloud&        cloudIn
    );

    //- P^0 = e^{-eta} G is sampled on the first advance() of a fresh run.  A
    //- restart replaces the parcel population with the written snapshot, so
    //- it suppresses that first sample.
    void skipInitialSample() { initialPending = PETSC_FALSE; }

    //- One full particle pass of the step.  `procRank` is the cell -> rank
    //- map the parcels need to exchange across processor faces.
    PetscErrorCode advance
    (
        const Real                   dt,
        const PetscInt               step,
        const std::vector<PetscInt>& procRank
    );

private:

    PetscErrorCode sampleSource
    (
        const Real     dt,
        const PetscInt step,
        const bool     initial
    );

    const StepDerived&    derived;
    const ConservedState& state;
    ParticleCloud&        cloud;
    PetscBool             initialPending = PETSC_TRUE;
};

}

#endif

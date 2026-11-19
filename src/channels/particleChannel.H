#ifndef WPD_PARTICLE_CHANNEL_H
#define WPD_PARTICLE_CHANNEL_H

#include <petsc.h>

#include <vector>

#include "channels/particleCloud.H"
#include "state/conservedState.H"
#include "state/stepDerived.H"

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

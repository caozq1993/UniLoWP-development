#include "channels/particleChannel.H"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace wpd
{

ParticleChannel::ParticleChannel
(
    const StepDerived&    derivedIn,
    const ConservedState& stateIn,
    ParticleCloud&        cloudIn
)
:
    derived(derivedIn),
    state(stateIn),
    cloud(cloudIn)
{}

PetscErrorCode ParticleChannel::sampleSource
(
    const Real     dt,
    const PetscInt step,
    const bool     initial
)
{
    //- Eq.(67),(75): the source is sampled from the START-of-step state, so
    //- it neither flies nor undergoes survival until the next step.
    PetscCall(cloud.sampleWPD
    (
        dt, step,
        derived.horizon.betaCellField(), derived.horizon.horizonTimeField(),
        derived.nu, derived.alphaSrc,
        derived.horizonTimeRate, derived.horizonTimeGrad, state.total,
        derived.target, derived.cgrad, derived.parcelMassCell,
        state.wave, initial
    ));

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleChannel::advance
(
    const Real                   dt,
    const PetscInt               step,
    const std::vector<PetscInt>& procRank
)
{
    //- Every operation below may change the population or the parcel
    //- state, so the moments cached by the previous reweight are stale.
    cloud.invalidateMoments();

    if (initialPending)
    {
        //- P^0 = e^{-eta} G from the initial Maxwellian (alpha = 1).
        PetscCall(sampleSource(dt, step, true));
        initialPending = PETSC_FALSE;
        //- moments() has only seen the empty cloud so far; refresh the
        //- per-cell mass before the reconcile below reads it.
        PetscCall(cloud.refreshLiveMass());
    }

    //- Keep the particle mass inside its only admissible bound, P <= U.  No
    //- e^{-eta} share is re-imposed: P follows the particle equation, and a
    //- per-step anchor would erase the horizon-shifted source of Eq.(67).
    PetscCall(cloud.reconcileParticleMass(derived.parcelMassTarget));

    cloud.resetLedger();
    PetscCall(cloud.injectInflow
    (
        dt, step, state.total, derived.horizon.betaCellField(),
        derived.parcelMassCell
    ));

    //- Eq.(73): every persistent parcel flies for the full dt; all face
    //- crossings along that trajectory contribute to the MC flux F_P.
    cloud.setProcRank(procRank);
    PetscCall(cloud.evolve(dt, step));

    PetscCall(cloud.exchangeParticles(step));

    //- Eq.(74): survival uses the frozen collision rate nu_i of the terminal
    //- owned cell of the trajectory flown above.
    PetscCall(cloud.applySurvival(dt, step, derived.nu));

    if (cloud.needsCompact()) PetscCall(cloud.compact());

    //- Eq.(67),(75): sample the new source from the start-of-step state.
    PetscCall(sampleSource(dt, step, false));

    PetscCall(cloud.reweight(derived.parcelCountTarget, step));

    return PETSC_SUCCESS;
}

}

#include "channels/particleChannel.H"

#include "core/trace.H"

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
        dt, step, derived.eta, derived.nu, derived.alphaSrc,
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
    WPD_TRACE(step, "particles:enter");
    if (initialPending)
    {
        //- P^0 = e^{-eta} G from the initial Maxwellian (alpha = 1).
        PetscCall(sampleSource(dt, step, true));
        WPD_TRACE(step, "particles:initialSample");
        initialPending = PETSC_FALSE;
    }

    PetscCall(cloud.reconcileParticleMass
    (
        derived.parcelMassTarget, derived.parcelCountTarget,
        derived.parcelMassCell, state.total, derived.target, step
    ));
    WPD_TRACE(step, "particles:reconcileParticleMass");

    cloud.resetLedger();
    PetscCall(cloud.injectInflow
    (
        dt, step, state.total, derived.eta, derived.parcelMassCell
    ));
    WPD_TRACE(step, "particles:injectInflow");

    //- Eq.(73): every persistent parcel flies for the full dt; all face
    //- crossings along that trajectory contribute to the MC flux F_P.
    cloud.setProcRank(procRank);
    PetscCall(cloud.evolve(dt, step));
    WPD_TRACE(step, "particles:evolve");

    PetscCall(cloud.exchangeParticles(step));
    WPD_TRACE(step, "particles:exchange");

    //- Eq.(74): survival uses the frozen collision rate nu_i of the terminal
    //- owned cell of the trajectory flown above.
    PetscCall(cloud.applySurvival(dt, step, derived.nu));
    WPD_TRACE(step, "particles:applySurvival");

    if (cloud.needsCompact()) PetscCall(cloud.compact());
    WPD_TRACE(step, "particles:compact");

    //- Eq.(67),(75): sample the new source from the start-of-step state.
    PetscCall(sampleSource(dt, step, false));
    WPD_TRACE(step, "particles:sampleSource");

    PetscCall(cloud.reweight(derived.parcelCountTarget, step));
    WPD_TRACE(step, "particles:reweight");

    return PETSC_SUCCESS;
}

}

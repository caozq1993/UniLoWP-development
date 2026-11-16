#include "channels/particleChannel.H"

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
        derived.dHdtCell, derived.horizonGrad, state.total,
        derived.target, derived.cgrad, derived.parcelMassCell,
        state.wave, derived.vacRho, initial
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
    if (initialPending)
    {
        //- P^0 = e^{-eta} G from the initial Maxwellian (alpha = 1).
        PetscCall(sampleSource(dt, step, true));
        initialPending = PETSC_FALSE;
    }

    //- P1-7 (O5): the boundary influx is taken at t^n and the parcels fly with
    //- THIS step, so they contribute to the same step's F_P and the face sees
    //- the one-way split A0 + e^{-eta} = 1 exactly.  The per-step face ledger
    //- must start empty and be cleared BEFORE the inlet is metered:
    //- injectInflow books the injected parcels into crossedMass/Energy/
    //- Momentum, and the flight below books the crossings of the same step.
    //- The wave channel sums wave + particle on each face, so clearing the
    //- ledger after the injection would silently discard the whole inflow and
    //- drain an open domain.
    cloud.resetLedger();
    PetscCall(cloud.injectInflow
    (
        dt, step, state.total, derived.eta, derived.parcelMassCell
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

    //- Repair the live count of cells that migration has drifted away from
    //- e^{-eta} N_r.  Splits and merges are exactly conservative, so this
    //- changes only the statistical resolution, never the state.
    PetscCall(cloud.reweight(derived.parcelCountTarget, step));

    return PETSC_SUCCESS;
}

}

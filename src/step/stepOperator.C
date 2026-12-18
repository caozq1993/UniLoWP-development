#include "step/stepOperator.H"

#include "core/logging.H"

namespace wpd
{

PetscErrorCode StepOperator::advance
(
    RunState&        state,
    const StepFrame& stepFrame,
    StepResult&      result
)
{
    //- Stage 2: the particle half of Eq.(51).  Fills stepWorkspace.particleMoments (U_P)
    //- and the per-face parcel fluxes consumed by the wave pass and the
    //- boundary ledger.
    const ParticlePassResult pp =
        particles.advance(stepFrame.dt, stepFrame.step, reconstruction.processorRank, stepFrame);

    //- Stage 3: Eq.(57)-(59) wave flux; Eq.(51) conservative increment with
    //- F_W + F_P.
    PetscCall(wave.computeFlux(stepFrame.dt, stepFrame.step));
    result.diag.wave = wave.diagnostics();

    //- Stage 4: Eq.(51) update of U, then Eq.(80): U_W = U - U_P.
    //- Refresh U_P from the transported parcel book first (dev
    //- Solver::applyIncrement opened with updateParticleMoments): the
    //- empty-state projection and the wave books must see P^{n+1}, while the
    //- wave pass above consumed the start-of-step book P^{n}.
    PetscCall(particles.particleMoments(stepWorkspace.particleMoments));
    CommitResult cr;
    PetscCall
    (
        committer.apply(state, stepWorkspace.increment, stepWorkspace.particleMoments, stepFrame.step, cr)
    );
    committer.updateWaveMoments(state, stepWorkspace.particleMoments);

    //- Plan 2: the wave pass of the next step reconstructs its b0 inputs
    //- from the wave book, so the ghost layer of U_W must be exchanged
    //- here (the book was just recomputed on owned cells).  commit writes
    //- the shared global vec W and refresh scatters it into the local
    //!- ghosts; the pair must complete BEFORE the commit(state.total) below
    //- overwrites W with the total state.
    PetscCall(ghost.commit(state.waveMoments));
    PetscCall(ghost.refresh(state.waveMoments));

    result.diag.update = cr.update;
    result.vacuumLedgerMass   = cr.vacuumLedgerMass;
    result.vacuumLedgerEnergy = cr.vacuumLedgerEnergy;

    //- Diagnostics of the particle pass.
    result.diag.particle.relaxationSink     = pp.relaxationSink;
    result.diag.particle.symmetryHits      = pp.symmetryHits;
    result.diag.particle.diffuseWallHits  = pp.diffuseWallHits;
    result.diag.particle.vacuumEscapes = pp.vacuumEscapes;
    result.diag.particle.migratedOut  = pp.migratedOut;
    result.diag.particle.migratedIn   = pp.migratedIn;
    result.diag.particle.symmetryImpulse   = pp.symmetryImpulse;
    result.diag.particle.parcelCount     = pp.parcelCount;

    //- Views of the step's books for the output scheduler and the audit.
    result.particleMoments = &stepWorkspace.particleMoments;
    result.waveMoments     = &state.waveMoments;

    //- Publish U for the next step's ghost sync.
    PetscCall(ghost.commit(state.total));

    LOG
    (
        2, "[solver] evolution done: step=%d t=%.6e particles=%d",
        static_cast<int>(stepFrame.step), static_cast<double>(stepFrame.time),
        static_cast<int>(pp.parcelCount)
    );

    return PETSC_SUCCESS;
}

}

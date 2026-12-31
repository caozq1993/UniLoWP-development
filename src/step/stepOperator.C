#include "step/stepOperator.H"

#include "core/logging.H"

namespace unilowp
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
    const ParticlePassResult particlePass =
        particles.advance(stepFrame.dt, stepFrame.step, stepFrame);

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
    CommitResult commitResult;
    PetscCall
    (
        committer.apply(state, stepWorkspace.increment, stepWorkspace.particleMoments, stepFrame.step, commitResult)
    );
    committer.updateWaveMoments(state, stepWorkspace.particleMoments);

    //- U_W is the bookkeeping complement U - U_P, refreshed above by
    //- committer.updateWaveMoments() after the total state is committed and
    //- consumed by owned-cell conservation audits and serial restart (or
    //- recomputed before any later use); it needs no ghost exchange here.

    result.diag.update = commitResult.update;

    //- Diagnostics of the particle pass.
    result.diag.particle.relaxationSink     = particlePass.relaxationSink;
    result.diag.particle.symmetryHits      = particlePass.symmetryHits;

    //- Publish U for the next step's ghost sync.
    PetscCall(ghost.commit(state.total));

    LOG
    (
        2, "[solver] evolution done: step=%d t=%.6e particles=%d",
        static_cast<int>(stepFrame.step), static_cast<double>(stepFrame.time),
        static_cast<int>(particlePass.parcelCount)
    );

    return PETSC_SUCCESS;
}

}

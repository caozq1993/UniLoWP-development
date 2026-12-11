#include "step/stepOperator.H"

#include "core/logging.H"

namespace wpd
{

PetscErrorCode StepOperator::advance
(
    RunState&        st,
    const StepFrame& fr,
    StepResult&      res
)
{
    //- Stage 2: the particle half of Eq.(51).  Fills ws.particleMoments (U_P)
    //- and the per-face parcel fluxes consumed by the wave pass and the
    //- boundary ledger.
    const ParticlePassResult pp =
        particles.advance(fr.dt, fr.step, recon.procRank, fr);

    //- Stage 3: Eq.(57)-(59) wave flux; Eq.(51) conservative increment with
    //- F_W + F_P.
    PetscCall(wave.computeFlux(fr.dt, fr.step, fr.time));
    res.diag.wave = wave.diagnostics();

    //- Stage 4: Eq.(51) update of U, then Eq.(80): U_W = U - U_P.
    //- Refresh U_P from the transported parcel book first (dev
    //- Solver::applyIncrement opened with updateParticleMoments): the
    //- empty-state projection and the wave books must see P^{n+1}, while the
    //- wave pass above consumed the start-of-step book P^{n}.
    PetscCall(particles.particleMoments(ws.particleMoments));
    CommitResult cr;
    PetscCall
    (
        committer.apply(st, ws.increment, ws.particleMoments, fr.step, cr)
    );
    committer.updateWaveBooks(st, ws.particleMoments);

    //- Plan 2: the wave pass of the next step reconstructs its b0 inputs
    //- from the wave book, so the ghost layer of U_W must be exchanged
    //- here (the book was just recomputed on owned cells).  commit writes
    //- the shared global vec W and refresh scatters it into the local
    //!- ghosts; the pair must complete BEFORE the commit(st.total) below
    //- overwrites W with the total state.
    PetscCall(ghost.commit(st.waveMoments));
    PetscCall(ghost.refresh(st.waveMoments));

    res.diag.update = cr.update;
    res.vacLedgerMass   = cr.vacLedgerMass;
    res.vacLedgerEnergy = cr.vacLedgerEnergy;

    //- Diagnostics of the particle pass.
    res.diag.particle.absorbed     = pp.absorbed;
    res.diag.particle.symHits      = pp.symHits;
    res.diag.particle.diffuseHits  = pp.diffuseHits;
    res.diag.particle.vacuumEscape = pp.vacuumEscape;
    res.diag.particle.migratedOut  = pp.migratedOut;
    res.diag.particle.migratedIn   = pp.migratedIn;
    res.diag.particle.symImpulse   = pp.symImpulse;
    res.diag.particle.nParcels     = pp.nParcels;

    //- Views of the step's books for the output scheduler and the audit.
    res.particleMoments = &ws.particleMoments;
    res.waveMoments     = &st.waveMoments;

    //- Publish U for the next step's ghost sync (was Solver::writeFields).
    PetscCall(ghost.commit(st.total));

    LOG
    (
        2, "[solver] evolution done: step=%d t=%.6e particles=%d",
        static_cast<int>(fr.step), static_cast<double>(fr.time),
        static_cast<int>(pp.nParcels)
    );

    return PETSC_SUCCESS;
}

}

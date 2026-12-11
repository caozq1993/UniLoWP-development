#ifndef WPD_REPORTING_H
#define WPD_REPORTING_H

#include <petsc.h>

#include "step/stepResult.H"

namespace wpd
{

//- Cumulative run-wide diagnostics, accumulated from the typed per-step
//- results.  Plain structs with fixed meaning; no string registry.
struct RunDiagnostics
{
    //- Vacuum/positivity projection ledger of the Eq.(51) update.
    PetscInt vacuumProjections  = 0;
    PetscInt positivityFallbacks = 0;
    Real     vacLedgerMass      = 0;
    Real     vacLedgerEnergy    = 0;

    //- Extrema of the last step (progress row).
    Real lastDrho   = 0;
    Real lastDrhoU  = 0;
    Real lastDrhoE  = 0;
    Real lastMinRho = 0;

    //- Cumulative wave-limiter activity (B3/B4).
    PetscInt thetaCells  = 0;
    PetscInt thetaFaces  = 0;
    PetscInt backtracks  = 0;
    PetscInt posCells    = 0;
    PetscInt posFaces    = 0;
    PetscInt ifFallbacks = 0;
    PetscInt baseBad     = 0;

    //- Particle counters of the last step (progress row).
    ParticleStepDiagnostics lastParticle;

    void accumulate(const StepResult& res)
    {
        const UpdateStepDiagnostics& u = res.diag.update;
        lastDrho  = u.maxDrho;
        lastDrhoU = u.maxDrhoU;
        lastDrhoE = u.maxDrhoE;
        lastMinRho = u.minRho;
        vacuumProjections   += u.vacStep;
        positivityFallbacks += u.posFallback;
        vacLedgerMass   += res.vacLedgerMass;
        vacLedgerEnergy += res.vacLedgerEnergy;

        const WaveStepDiagnostics& w = res.diag.wave;
        thetaCells  += w.thetaCells;
        thetaFaces  += w.thetaFaces;
        backtracks  += w.backtrack;
        posCells    += w.posCells;
        posFaces    += w.posFaces;
        ifFallbacks += w.ifFallback;
        baseBad     += w.baseBad;

        lastParticle = res.diag.particle;
    }
};

}

#endif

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
    Real     vacuumLedgerMass      = 0;
    Real     vacuumLedgerEnergy    = 0;

    //- Extrema of the last step (progress row).
    Real lastDrho   = 0;
    Real lastDrhoU  = 0;
    Real lastDrhoE  = 0;
    Real lastMinRho = 0;

    //- Cumulative wave-limiter activity (B3/B4).
    PetscInt thetaLimitedCells  = 0;
    PetscInt thetaLimitedFaces  = 0;
    PetscInt backtrackedCells  = 0;
    PetscInt positivityLimitedCells    = 0;
    PetscInt positivityLimitedFaces    = 0;
    PetscInt interfaceFallbacks = 0;
    PetscInt invalidBaseCells     = 0;

    //- Particle counters of the last step (progress row).
    ParticleStepDiagnostics lastParticle;

    void accumulate(const StepResult& result)
    {
        const UpdateStepDiagnostics& u = result.diag.update;
        lastDrho  = u.maxDrho;
        lastDrhoU = u.maxDrhoU;
        lastDrhoE = u.maxDrhoE;
        lastMinRho = u.minRho;
        vacuumProjections   += u.vacuumProjectedCells;
        positivityFallbacks += u.positivityFallback;
        vacuumLedgerMass   += result.vacuumLedgerMass;
        vacuumLedgerEnergy += result.vacuumLedgerEnergy;

        const WaveStepDiagnostics& w = result.diag.wave;
        thetaLimitedCells  += w.thetaLimitedCells;
        thetaLimitedFaces  += w.thetaLimitedFaces;
        backtrackedCells  += w.backtrackedCells;
        positivityLimitedCells    += w.positivityLimitedCells;
        positivityLimitedFaces    += w.positivityLimitedFaces;
        interfaceFallbacks += w.interfaceFallbacks;
        invalidBaseCells     += w.invalidBaseCells;

        lastParticle = result.diag.particle;
    }
};

}

#endif

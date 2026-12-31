#ifndef UNILOWP_STEP_DIAGNOSTICS_H
#define UNILOWP_STEP_DIAGNOSTICS_H

#include <petsc.h>

#include "core/types.H"

namespace unilowp
{

//- Typed per-step diagnostics.  Not a string-keyed registry: every group is a
//- plain struct, so the meaning and the unit of each counter stay visible.

//- Wave-channel mass and positivity limiter activity of one step.
struct WaveStepDiagnostics
{
    PetscInt thetaLimitedCells   = 0;   //- cells whose theta < 1 (mass or energy)
    PetscInt thetaLimitedFaces   = 0;   //- faces whose flux was scaled
    PetscInt energyLimitedCells  = 0;   //- cells whose theta fell below mass budget for eInt
    PetscInt positivityLimitedCells     = 0;   //- cells whose positivity factor < 1
    PetscInt positivityLimitedFaces     = 0;   //- faces scaled by the positivity factor
    PetscInt interfaceFallbacks   = 0;   //- interfaceState fallbacks (must stay 0)
    PetscInt invalidBaseCells      = 0;   //- positivity base states the factor cannot repair
};

//- Particle-channel counters of one step.
struct ParticleStepDiagnostics
{
    PetscInt relaxationSink     = 0;   //- relaxation sink count
    PetscInt symmetryHits      = 0;
};

//- Eq.(51) update of one step: extrema and strictly emptied cells.
struct ConservedUpdateDiagnostics
{
    Real     maxDrho      = 0;
    Real     maxDrhoU     = 0;
    Real     maxDrhoE     = 0;
    Real     minRho       = 0;
    PetscInt emptiedCells      = 0;  //- strictly empty cells after the update
};

struct StepDiagnostics
{
    WaveStepDiagnostics     wave;
    ParticleStepDiagnostics particle;
    ConservedUpdateDiagnostics   update;
};

}

#endif

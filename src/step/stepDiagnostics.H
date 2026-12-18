#ifndef WPD_STEP_DIAGNOSTICS_H
#define WPD_STEP_DIAGNOSTICS_H

#include <petsc.h>

#include "core/types.H"

namespace wpd
{

//- Typed per-step diagnostics.  Not a string-keyed registry: every group is a
//- plain struct, so the meaning and the unit of each counter stay visible.

//- Wave-channel limiter activity of one step (B3/B4).
struct WaveStepDiagnostics
{
    PetscInt thetaLimitedCells   = 0;   //- cells whose theta < 1 (mass or energy)
    PetscInt thetaLimitedFaces   = 0;   //- faces whose flux was scaled
    PetscInt backtrackedCells    = 0;   //- cells whose theta was halved for eInt
    PetscInt positivityLimitedCells     = 0;   //- cells whose positivity factor < 1
    PetscInt positivityLimitedFaces     = 0;   //- faces scaled by the positivity factor
    PetscInt interfaceFallbacks   = 0;   //- interfaceState fallbacks (must stay 0)
    PetscInt invalidBaseCells      = 0;   //- B4 base states the factor cannot repair
    PetscInt wallMassResidual  = 0;   //- wall faces with nonzero wave mass flux
};

//- Particle-channel counters of one step.
struct ParticleStepDiagnostics
{
    PetscInt relaxationSink     = 0;   //- relaxation sink count
    PetscInt symmetryHits      = 0;
    PetscInt diffuseWallHits  = 0;
    PetscInt vacuumEscapes = 0;
    PetscInt migratedOut  = 0;
    PetscInt migratedIn   = 0;
    Real     symmetryImpulse   = 0;
    PetscInt parcelCount     = 0;
};

//- Eq.(51) update of one step: extrema and the vacuum/positivity projection.
struct UpdateStepDiagnostics
{
    Real     maxDrho      = 0;
    Real     maxDrhoU     = 0;
    Real     maxDrhoE     = 0;
    Real     minRho       = 0;
    PetscInt emptiedCells      = 0;  //- strictly empty cells after the update
    PetscInt vacuumProjectedCells      = 0;  //- cells projected onto their particle moments
    PetscInt positivityFallback  = 0;  //- non-realizable despite the B4 limiter
};

struct StepDiagnostics
{
    WaveStepDiagnostics     wave;
    ParticleStepDiagnostics particle;
    UpdateStepDiagnostics   update;
};

}

#endif

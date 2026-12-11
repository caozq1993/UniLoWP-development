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
    PetscInt thetaCells   = 0;   //- cells whose theta < 1 (mass or energy)
    PetscInt thetaFaces   = 0;   //- faces whose flux was scaled
    PetscInt backtrack    = 0;   //- cells whose theta was halved for eInt
    PetscInt posCells     = 0;   //- cells whose positivity factor < 1
    PetscInt posFaces     = 0;   //- faces scaled by the positivity factor
    PetscInt ifFallback   = 0;   //- interfaceState fallbacks (must stay 0)
    PetscInt baseBad      = 0;   //- B4 base states the factor cannot repair
    PetscInt wallMassRes  = 0;   //- wall faces with nonzero wave mass flux
};

//- Particle-channel counters of one step.
struct ParticleStepDiagnostics
{
    PetscInt absorbed     = 0;   //- relaxation sink count
    PetscInt symHits      = 0;
    PetscInt diffuseHits  = 0;
    PetscInt vacuumEscape = 0;
    PetscInt migratedOut  = 0;
    PetscInt migratedIn   = 0;
    Real     symImpulse   = 0;
    PetscInt nParcels     = 0;
};

//- Eq.(51) update of one step: extrema and the vacuum/positivity projection.
struct UpdateStepDiagnostics
{
    Real     maxDrho      = 0;
    Real     maxDrhoU     = 0;
    Real     maxDrhoE     = 0;
    Real     minRho       = 0;
    PetscInt emptied      = 0;  //- strictly empty cells after the update
    PetscInt vacStep      = 0;  //- cells projected onto their particle moments
    PetscInt posFallback  = 0;  //- non-realizable despite the B4 limiter
};

struct StepDiagnostics
{
    WaveStepDiagnostics     wave;
    ParticleStepDiagnostics particle;
    UpdateStepDiagnostics   update;
};

}

#endif

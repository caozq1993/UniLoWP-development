#ifndef UNILOWP_STEP_FRAME_H
#define UNILOWP_STEP_FRAME_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "numerics/relaxTarget.H"
#include "step/kineticFrame.H"

namespace unilowp
{

//- Read-only view of everything one time step needs: the scalars of this
//- step, the start-of-step kinetic context and the per-step frozen arrays.
//- A StepFrame holds POINTERS into StepWorkspace and RunState; it owns no
//- memory and is rebuilt at the top of every step by StepWorkspace::frame().
//- Consumers (both channels, the committer) see the same frozen data; nobody
//- writes through a StepFrame.
struct StepFrame
{
    PetscInt step = 0;
    Real     time = 0;
    Real     dt   = 0;

    const KineticFrame* kinetic = nullptr;

    //- Start-of-step total state U^n (owned + ghost).
    const std::vector<ConservedState>* total = nullptr;

    //- Automatic quiet-background mode of each cell.
    const std::vector<CellMode>* cellMode = nullptr;

    //- Eq.(66) particle source factor and its finite-difference context.
    const std::vector<Real>* alphaSrc        = nullptr;
    const std::vector<Real>* horizonTimeRate = nullptr;
    const std::vector<Vec3>* horizonTimeGrad = nullptr;

    //- Eq.(4) relaxation target and the limited in-cell gradient it uses.
    const std::vector<RelaxTarget>* target = nullptr;
    const std::vector<CellGradient>*    cellGradients  = nullptr;

    //- Per-cell reference parcel mass, target parcel count and total-mass cap.
    const std::vector<Real>* parcelMassCell    = nullptr;
    const std::vector<Real>* parcelCountTarget = nullptr;
    const std::vector<Real>* parcelMassCap     = nullptr;
};

}

#endif

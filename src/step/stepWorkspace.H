#ifndef WPD_STEP_WORKSPACE_H
#define WPD_STEP_WORKSPACE_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "numerics/relaxTarget.H"
#include "step/kineticFrame.H"
#include "step/stepFrame.H"

namespace wpd
{

//- Per-step working memory of the update.  The buffers are ALLOCATED ONCE and
//- reused; logically each step produces a fresh frame into the same memory.
//- Everything here is step-local by construction: the increment dU (Eq.51),
//- the particle moments U_P and the frozen per-step arrays written by
//- Kinetics::prepare().  No validity flags: the workspace is filled by the
//- step flow itself.
class StepWorkspace
{
public:

    //- Start-of-step kinetic context (prim / cellRate / nu / horizon).
    KineticFrame kinetic;

    //- Frozen per-step arrays written by Kinetics::prepare().
    std::vector<Real>        alphaSrc;
    std::vector<Real>        horizonTimeRate;
    std::vector<Vec3>        horizonTimeGrad;
    std::vector<RelaxTarget> target;
    std::vector<CellGradient>    cellGradients;
    std::vector<Real>        parcelMassCell;
    std::vector<Real>        parcelCountTarget;
    std::vector<Real>        parcelMassTarget;

    //- Eq.(51) per-step increment accumulator (wave channel).
    std::vector<ConservedState> increment;

    //- U_P: conserved moments of the particle ensemble, refreshed inside the
    //- particle pass (reweight fills it; the fallback sweep covers init and
    //- restart).  Consumed by the committer, the wall closure and snapshots.
    std::vector<ConservedState> particleMoments;

    void resize(const PetscInt nCells)
    {
        kinetic.resize(nCells);
        alphaSrc.assign(static_cast<std::size_t>(nCells), Real(1));
        horizonTimeRate.assign(static_cast<std::size_t>(nCells), Real(0));
        horizonTimeGrad.assign(static_cast<std::size_t>(nCells), Vec3(0, 0, 0));
        target.assign(static_cast<std::size_t>(nCells), RelaxTarget());
        cellGradients.assign(static_cast<std::size_t>(nCells), CellGradient());
        parcelMassCell.assign(static_cast<std::size_t>(nCells), Real(0));
        parcelCountTarget.assign(static_cast<std::size_t>(nCells), Real(0));
        parcelMassTarget.assign(static_cast<std::size_t>(nCells), Real(0));
        increment.assign(static_cast<std::size_t>(nCells), ConservedState());
        particleMoments.assign(static_cast<std::size_t>(nCells), ConservedState());
    }

    //- Build this step's frozen view.  `total` is RunState::total.
    StepFrame frame
    (
        const PetscInt           stepIn,
        const Real               timeIn,
        const Real               dtIn,
        const std::vector<ConservedState>& total,
        const std::vector<CellMode>& cellMode
    ) const
    {
        StepFrame stepFrame;
        stepFrame.step = stepIn;
        stepFrame.time = timeIn;
        stepFrame.dt   = dtIn;
        stepFrame.kinetic            = &kinetic;
        stepFrame.total              = &total;
        stepFrame.cellMode           = &cellMode;
        stepFrame.alphaSrc           = &alphaSrc;
        stepFrame.horizonTimeRate    = &horizonTimeRate;
        stepFrame.horizonTimeGrad    = &horizonTimeGrad;
        stepFrame.target             = &target;
        stepFrame.cellGradients              = &cellGradients;
        stepFrame.parcelMassCell     = &parcelMassCell;
        stepFrame.parcelCountTarget  = &parcelCountTarget;
        stepFrame.parcelMassTarget   = &parcelMassTarget;
        return stepFrame;
    }
};

}

#endif

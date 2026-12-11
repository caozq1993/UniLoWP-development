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
    std::vector<CellGrad>    cgrad;
    std::vector<Real>        parcelMassCell;
    std::vector<Real>        parcelCountTarget;
    std::vector<Real>        parcelMassTarget;

    //- Eq.(51) per-step increment accumulator (wave channel).
    std::vector<Cons> increment;

    //- U_P: conserved moments of the particle ensemble, refreshed inside the
    //- particle pass (reweight fills it; the fallback sweep covers init and
    //- restart).  Consumed by the committer, the wall closure and snapshots.
    std::vector<Cons> particleMoments;

    void resize(const PetscInt nCells)
    {
        kinetic.resize(nCells);
        alphaSrc.assign(static_cast<std::size_t>(nCells), Real(1));
        horizonTimeRate.assign(static_cast<std::size_t>(nCells), Real(0));
        horizonTimeGrad.assign(static_cast<std::size_t>(nCells), Vec3(0, 0, 0));
        target.assign(static_cast<std::size_t>(nCells), RelaxTarget());
        cgrad.assign(static_cast<std::size_t>(nCells), CellGrad());
        parcelMassCell.assign(static_cast<std::size_t>(nCells), Real(0));
        parcelCountTarget.assign(static_cast<std::size_t>(nCells), Real(0));
        parcelMassTarget.assign(static_cast<std::size_t>(nCells), Real(0));
        increment.assign(static_cast<std::size_t>(nCells), Cons());
        particleMoments.assign(static_cast<std::size_t>(nCells), Cons());
    }

    //- Build this step's frozen view.  `total` is RunState::total.
    StepFrame frame
    (
        const PetscInt           stepIn,
        const Real               timeIn,
        const Real               dtIn,
        const std::vector<Cons>& total
    ) const
    {
        StepFrame fr;
        fr.step = stepIn;
        fr.time = timeIn;
        fr.dt   = dtIn;
        fr.kinetic            = &kinetic;
        fr.total              = &total;
        fr.alphaSrc           = &alphaSrc;
        fr.horizonTimeRate    = &horizonTimeRate;
        fr.horizonTimeGrad    = &horizonTimeGrad;
        fr.target             = &target;
        fr.cgrad              = &cgrad;
        fr.parcelMassCell     = &parcelMassCell;
        fr.parcelCountTarget  = &parcelCountTarget;
        fr.parcelMassTarget   = &parcelMassTarget;
        return fr;
    }
};

}

#endif

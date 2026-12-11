#ifndef WPD_KINETIC_FRAME_H
#define WPD_KINETIC_FRAME_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "numerics/horizon.H"

namespace wpd
{

//- Primitive context of one cell (was StepDerived::CellPrim).
struct CellPrim
{
    Real rho = 0;
    Vec3 U{0, 0, 0};
    Real T = 0;
    Real a = 0;
};

//- Every quantity that is a pure function of the START-of-step total state,
//- consumed by the time-step choice AND by both channels within one step:
//- primitives, cell face rate, collision frequency and the horizon weights.
//- A KineticFrame is built fresh by Kinetics::build() at the top of every
//- step; there is no validity flag and no cross-step cache.
struct KineticFrame
{
    std::vector<CellPrim> prim;
    std::vector<Real>     cellRate;
    std::vector<Real>     nu;

    //- Cell horizon bookkeeping of Eq.(50),(60),(81): T_c, eta_c (the paper's
    //- chi_i), beta_c = exp(-eta_c) and the cell weights A0/A1.  Produced
    //- exclusively by Kinetics::build().
    KineticHorizon horizon;

    void resize(const PetscInt nCells)
    {
        const std::size_t n = static_cast<std::size_t>(nCells);
        prim.assign(n, CellPrim());
        cellRate.assign(n, Real(0));
        nu.assign(n, Real(0));
        horizon.resize(static_cast<int>(nCells));
    }
};

}

#endif

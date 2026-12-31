#ifndef UNILOWP_KINETIC_FRAME_H
#define UNILOWP_KINETIC_FRAME_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "numerics/horizon.H"

namespace unilowp
{

//- Primitive context of one cell.
struct CellPrimitive
{
    Real rho = 0;
    Vec3 U{0, 0, 0};
    Real T = 0;
    Real soundSpeed = 0;
};

//- Every quantity that is a pure function of the START-of-step total state,
//- consumed by the time-step choice AND by both channels within one step:
//- primitives, cell face rate, collision frequency and the horizon weights.
//- A KineticFrame is built fresh by Kinetics::build() at the top of every
//- step; there is no validity flag and no cross-step cache.
struct KineticFrame
{
    //- Physical primitive (unclamped T and |U|) feeding nu, relaxation target
    //- G and source sampling.
    std::vector<CellPrimitive> prim;
    //- Envelope-bounded CFL/horizon signal rate, used only for dt selection and
    //- the horizon.update signal speed; never feeds prim/nu/G.
    //- Do NOT split into separate cfl/horizon rates: T_h = V/cellRate and
    //- dt share this rate so T_h/dt stays self-consistent (eta = T_h*nu and
    //- wave-particle weights chi depend on that ratio); verified P2 invariant.
    std::vector<Real>     cellRate;
    std::vector<Real>     nu;

    //- Cell horizon bookkeeping of Eq.(50),(60),(81): T_c, eta_c (the paper's
    //- chi_i), beta_c = exp(-eta_c) and the cell weights A0/A1.  Produced
    //- exclusively by Kinetics::build().
    KineticHorizon horizon;

    void resize(const PetscInt nCells)
    {
        const std::size_t n = static_cast<std::size_t>(nCells);
        prim.assign(n, CellPrimitive());
        cellRate.assign(n, Real(0));
        nu.assign(n, Real(0));
        horizon.resize(static_cast<int>(nCells));
    }
};

}

#endif

#ifndef WPD_STEP_DERIVED_H
#define WPD_STEP_DERIVED_H

#include <petsc.h>

#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "mesh/mesh.H"
#include "config/properties.H"
#include "physics/relaxTarget.H"

//=====================================================================
//  Per-step derived quantities, state/stepDerived.H
//
//  Everything in this class is a FUNCTION of the start-of-step total
//  state U^n and the mesh:
//
//    prim[c]         rho, U, T, a                      (recovered once)
//    cellRate[c]     sum_f (|u.n_f| + a) A_f           Eq.(50) rate sum
//    nu[c]           p/mu                              Eq.(62)
//    horizon[c]      T_c = CFL_l V_c / cellRate_c      Eq.(50)
//    eta[c]          T_c/tau_c
//    A0[c], A1[c]    1-e^{-eta}, 1-(1+eta)e^{-eta}     Eq.(60)
//    alphaSrc[c]     max(0, 1 - D_t T_c)               Eq.(66)
//    parcelMassCell  rho_c V_c / N_r
//    parcelCountTarget  e^{-eta_c} N_r
//
//  `prim` and `cellRate` are cached; `invalidate()` is the ONLY way to
//  mark them stale.  It is called explicitly by whoever changes the
//  total state outside the regular step (a repair, a restart); the state
//  book never calls back into the solver.
//=====================================================================

namespace wpd
{

class ConservedState;

struct CellPrim
{
    Real rho = 0;
    Vec3 U{0, 0, 0};
    Real T = 0;
    Real a = 0;
};

class StepDerived
{
public:

    StepDerived
    (
        const Mesh&     meshIn,
        const Props&    propsIn,
        const GasModel& gasIn
    );

    //- Size every buffer to the local cell count and restore the defaults
    //- (A0 = A1 = alpha = 1, everything else zero).
    void resize(const PetscInt nCells);

    //- A direction with exactly one cell layer is homogeneous: its
    //- symmetry/wedge faces are mesh artefacts and are excluded from the
    //- horizon and the CFL sum.
    void computeHomogeneousAxes();
    PetscBool homogeneousFace(const PetscInt face) const;

    //- Explicit dependency statement: `total` changed outside the regular
    //- step flow, so the primitive/rate cache no longer describes it.
    void invalidate() { primRateValid = PETSC_FALSE; }
    PetscBool valid() const { return primRateValid; }

    bool isVacuumRho(const Real rho) const { return !(rho > vacRho); }
    bool isVacuum(const ConservedState& state, const PetscInt c) const;

    //- Reference state of the flow (inlet state, or the densest initial
    //- cell).  It never enters the conservation laws; it scales the
    //- collision-rate floor of under-resolved cells.
    void setReference(const Real rhoIn, const Real TIn)
    {
        refRho = rhoIn;
        refT   = TIn;
    }

    PetscErrorCode updateStepContext
    (
        const ConservedState& state,
        const PetscInt        step,
        const Real            time
    );

    //- prim[c] and cellRate[c] from the total state, consumed by updateNu,
    //- computeHorizon and the CFL step.  Sets primRateValid.
    PetscErrorCode computeKineticContext(const ConservedState& state);

    PetscErrorCode updateNu(const ConservedState& state);
    PetscErrorCode computeHorizon(const ConservedState& state);

    //- Per-cell parcel mass and live-count target from rho, V and eta.
    PetscErrorCode computeParcelResolution(const ConservedState& state);

    //- Collision rate of the reference state, refRho R refT / muRef.
    Real nuReference() const;

    //- Eq.(62): nu = p/mu of an arbitrary conserved state.
    Real nuOfState(const Cons& w) const;

    std::vector<Real>        nu;
    std::vector<Real>        horizon;
    std::vector<Real>        eta;
    std::vector<Real>        A0;
    std::vector<Real>        A1;
    std::vector<CellPrim>    prim;

    //- Per-cell face rate sum of Eq.(50), rate[c] = sum_f (|u.n_f|+a) A_f.
    //- The CFL step and the horizon are the SAME sum on the same state.
    std::vector<Real>        cellRate;

    //- Eq.(66) particle source factor and its finite-difference context.
    std::vector<Real>        alphaSrc;
    std::vector<Real>        Tprev;
    std::vector<Vec3>        horizonGrad;
    std::vector<Real>        dHdtCell;
    Real                     prevDt = 0;

    //- Eq.(4) relaxation target and the limited in-cell gradient it uses.
    std::vector<RelaxTarget> target;
    std::vector<CellGrad>    cgrad;

    //- Particle resolution of every cell.
    std::vector<Real>        parcelMassCell;
    std::vector<Real>        parcelCountTarget;

    //- Vacuum detection threshold: vacRho = max(floor, ratio*rhoMax).  It is
    //- a detection threshold only; no state is clipped to it.
    Real                     vacRho = 0;

    PetscBool                homogeneous[3] =
                             {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE};

private:

    const Mesh&     mesh;
    const Props&    props;
    const GasModel& gas;

    PetscBool primRateValid = PETSC_FALSE;

    Real refRho = 0;
    Real refT   = 0;
};

}

#endif

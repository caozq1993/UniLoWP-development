#ifndef WPD_STEP_DERIVED_H
#define WPD_STEP_DERIVED_H

#include <petsc.h>

#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "mesh/mesh.H"
#include "state/conservedState.H"
#include "config/properties.H"
#include "physics/relaxTarget.H"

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

    void computeHomogeneousAxes();
    PetscBool homogeneousFace(const PetscInt face) const;

    //- Explicit dependency statement: `total` changed outside the regular
    //- step flow, so the primitive/rate cache no longer describes it.
    void invalidate() { primRateValid = PETSC_FALSE; }
    PetscBool valid() const { return primRateValid; }

    static bool isResolvable(const Cons& w);
    bool isResolvable(const ConservedState& state, const PetscInt c) const
    {
        return isResolvable(state.total[c]);
    }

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

    std::vector<Real>        parcelMassCell;
    std::vector<Real>        parcelCountTarget;
    std::vector<Real>        parcelMassTarget;

    PetscBool                homogeneous[3] =
                             {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE};

    //- Reference density of the case (inlet state, or the densest cell of the
    //- initial field).  Read-only: it is a reporting scale, not a threshold.
    Real refDensity() const { return refRho; }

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

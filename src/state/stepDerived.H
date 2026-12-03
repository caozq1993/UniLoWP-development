#ifndef WPD_STEP_DERIVED_H
#define WPD_STEP_DERIVED_H

#include <petsc.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "mesh/mesh.H"
#include "state/conservedState.H"
#include "config/properties.H"
#include "physics/relaxTarget.H"
#include "state/kineticHorizon.H"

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
        const Cons& w = state.total[c];
        return w.rho > vacRho && isResolvable(w);
    }

    //- Cumulative envelope-clamp events (cell visits).  Diagnostic only: the
    //- conserved state is never modified by the envelope.
    PetscInt clampedTemperature() const { return nClampT; }
    PetscInt clampedVelocity() const { return nClampU; }

    //- Admissible total-enthalpy bound of the case (see setEnvelope).  The
    //- wave channel limits its increment against this value, and the total
    //- state check in Solver::updateTotalState uses the same constant.
    Real enthalpyBound() const { return enthalpyTotalBoundEnv; }

    //- A cell below the vacuum density carries no resolvable continuum
    //- moments.  The threshold is relative to the case density, with the
    //- absolute rhoFloorFlux as a hard lower bound.
    bool isVacuum(const Cons& w) const { return !(w.rho > vacRho); }
    Real vacuumDensity() const { return vacRho; }

    //- Velocity envelope of the case (see setEnvelope): the largest speed an
    //- admissible state can reach, u_vac = 2 c0/(gamma-1) of the boundary
    //- stagnation data.  It bounds the primitives consumed by CFL, nu,
    //- horizon, the relaxation target and the source sampling.

    //- A cell is continuum-resolved when its *cell-level* wave share
    //- A0_c = 1 - e^{-eta_c} is large enough for a static enthalpy to be a
    //- meaningful invariant.  eta_c/A0_c are cell quantities (not the
    //- interface pair of Eq.(60)), i.e. the same split the channels use.
    //- The residual particle/wave mass ratio is NOT a criterion: it is a
    //- symptom that can be polluted by the split drift itself.
    bool continuumResolved(const PetscInt c) const
    {
        return horizon.A0Cell(static_cast<int>(c)) >= Real(1.0e-3);
    }

    void setReference(const Real rhoIn, const Real TIn)
    {
        refRho = rhoIn;
        refT   = TIn;
        vacRho = std::max(Real(1.0e-12), Real(1.0e-10)*std::max(rhoIn, Real(0)));
    }

    //- Physical envelope of the case (boundary/initial data).  Only the
    //- primitive quantities consumed by CFL, nu, horizon, the relaxation
    //- target and the source sampling are bounded; the conserved state is
    //- never clipped here.
    void setEnvelope(const Real enthalpyTotalMax, const Real uMax)
    {
        //- An unsteady rarefaction into vacuum converts internal energy into
        //- directed motion up to u_vac = 2 c0/(gamma-1), so the admissible
        //- total enthalpy is bounded by
        //- 2 enthalpyTotalMax/(gamma-1), not by 2 enthalpyTotalMax.
        //- The factor 2 margin is therefore applied to that physical bound.
        const Real gm1 = gas.gamma() - 1.0;
        const Real enthalpyTotalVacuum = (gm1 > 0)
            ? Real(2.0)*enthalpyTotalMax/gm1 : Real(2.0)*enthalpyTotalMax;
        const Real enthalpyTotalBound = std::max
        (
            Real(2.0)*enthalpyTotalMax, enthalpyTotalVacuum
        );
        enthalpyTotalBoundEnv = (enthalpyTotalBound > 0
                                 && std::isfinite(enthalpyTotalBound))
            ? enthalpyTotalBound : Real(1.0e300);
        temperatureMaxEnv =
            (enthalpyTotalBound > 0 && std::isfinite(enthalpyTotalBound))
            ? enthalpyTotalBound/gas.cp() : Real(1.0e300);
        uMaxEnv = (enthalpyTotalVacuum > 0
                   && std::isfinite(enthalpyTotalVacuum))
            ? std::max(Real(1.5)*uMax,
                       std::sqrt(2.0*enthalpyTotalVacuum)) : Real(1.0e300);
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
    std::vector<CellPrim>    prim;

    //- Cell horizon time T_c, eta_c = T_c nu_c (the paper's chi_i), the
    //- particle share beta_c = exp(-eta_c) and the cell weights A0/A1.
    //- Owned and produced exclusively by computeHorizon().
    KineticHorizon           horizon;

    //- Per-cell face rate sum of Eq.(50), rate[c] = sum_f (|u.n_f|+a) A_f.
    //- The CFL step and the horizon are the SAME sum on the same state.
    std::vector<Real>        cellRate;

    //- Eq.(66) particle source factor and its finite-difference context.
    std::vector<Real>        alphaSrc;
    std::vector<Real>        horizonTimePrev;
    std::vector<Vec3>        horizonTimeGrad;
    std::vector<Real>        horizonTimeRate;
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

    //- Vacuum threshold and physical primitive envelope (see setReference
    //- and setEnvelope).  Defaults keep the absolute floor and no envelope.
    Real vacRho = 1.0e-12;
    Real temperatureMaxEnv = 1.0e300;
    Real uMaxEnv = 1.0e300;
    Real enthalpyTotalBoundEnv = 1.0e300;

    //- Scratch of the horizon pass: nu[c] on owned cells, nuOfState() on the
    //- ghost layers (updateNu leaves those at zero).
    std::vector<Real> nuEta;

    PetscInt nClampT = 0;
    PetscInt nClampU = 0;
};

}

#endif

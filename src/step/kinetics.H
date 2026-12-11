#ifndef WPD_KINETICS_H
#define WPD_KINETICS_H

#include <petsc.h>

#include <vector>

#include "config/caseConfig.H"
#include "config/envelope.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "numerics/reconstruction.H"
#include "operators/particle/particleOperator.H"
#include "state/runState.H"
#include "step/kineticFrame.H"
#include "step/stepWorkspace.H"

namespace wpd
{

//- Single production point of the start-of-step kinetic context and of the
//- frozen per-step arrays.  It unifies the two former paths of the old code:
//-
//-   adaptive dt: Solver::computeDeltaT built prim/nu/horizon, and
//-                Solver::prepareStep reused them through the
//-                StepDerived::valid()/invalidate() cache branch;
//-   fixed dt:    prepareStep rebuilt them.
//-
//- There is no validity flag anymore: build() runs unconditionally at the top
//- of every step (and after initialize/restart), prepare() fills the frozen
//- step arrays into the StepWorkspace, and a StepFrame view is handed to the
//- channels.  The cross-step state that legitimately remains (the previous
//- horizon field of the Eq.(66) finite difference) lives here as an explicit
//- member, not as a cache of the current step.
class Kinetics
{
public:

    Kinetics(const Mesh& meshIn, const Props& propsIn, const GasModel& gasIn)
    :
        mesh(meshIn),
        props(propsIn),
        gas(gasIn)
    {}

    //- Port of StepDerived::setEnvelope: the admissible primitive bounds of
    //- the case, computed once from the boundary-data envelope.
    PetscErrorCode setEnvelope(const Envelope& env);

    //- One-time setup: homogeneous axes, cross-step buffers.
    PetscErrorCode initialize();

    PetscErrorCode setReference(const Real rhoIn) { refRho = rhoIn; return PETSC_SUCCESS; }

    //- Start-of-step kinetic context: prim, cellRate, nu, horizon, plus the
    //- realizability audit of the total state.  Runs on EVERY step.
    PetscErrorCode build
    (
        KineticFrame&            kf,
        const std::vector<Cons>& total,
        const PetscInt           step,
        const Real               time
    );

    //- Frozen per-step arrays: parcel resolution, reconstruction, Eq.(66)
    //- source factor and the Eq.(4) relaxation target.
    PetscErrorCode prepare
    (
        StepWorkspace&      ws,
        const KineticFrame& kf,
        RunState&           st,
        ParticlePopulation& pop,
        Reconstruction&     recon,
        const Real          dt
    );

    //- Eq.(62): nu = p/mu of an arbitrary conserved state.
    Real nuOfState(const Cons& w) const;

    //- Envelope-clamp activity of the primitive context (diagnostic).
    PetscInt clampedTemperature() const { return nClampT; }
    PetscInt clampedVelocity()   const { return nClampU; }

    //- Admissible total-enthalpy bound of the case (see setEnvelope).
    Real enthalpyBound() const { return enthalpyTotalBoundEnv; }

private:

    //- Ported from StepDerived.
    PetscErrorCode computeHomogeneousAxes();
    PetscBool homogeneousFace(const PetscInt face) const;
    PetscErrorCode updateStepContext
    (
        const std::vector<Cons>& total,
        const PetscInt           step,
        const Real               time
    );
    PetscErrorCode computeKineticContext
    (
        KineticFrame&            kf,
        const std::vector<Cons>& total
    );
    PetscErrorCode updateNu
    (
        KineticFrame&            kf,
        const std::vector<Cons>& total
    );
    PetscErrorCode computeHorizon
    (
        KineticFrame&            kf,
        const std::vector<Cons>& total
    );

    //- Ported from Solver.
    PetscErrorCode updateTotalState
    (
        const std::vector<Cons>& total,
        const PetscInt           step,
        const Real               time
    );
    PetscErrorCode computeParcelResolution
    (
        StepWorkspace&           ws,
        const KineticFrame&      kf,
        const std::vector<Cons>& total
    );
    PetscErrorCode updateSourceFactor
    (
        StepWorkspace&           ws,
        const KineticFrame&      kf,
        const std::vector<Cons>& total,
        Reconstruction&          recon,
        const Real               dt
    );
    PetscErrorCode computeRelaxationTarget
    (
        StepWorkspace&           ws,
        const KineticFrame&      kf,
        const std::vector<Cons>& total,
        ParticlePopulation&      pop,
        Reconstruction&          recon
    );

    const Mesh&     mesh;
    const Props&    props;
    const GasModel& gas;

    //- Physical primitive envelope (see setEnvelope).  Vacuum is classified
    //- only by realizability and the WPD weights, never by a density floor.
    Real temperatureMaxEnv = 1.0e300;
    Real uMaxEnv = 1.0e300;
    Real enthalpyTotalBoundEnv = 1.0e300;

    //- Homogeneous directions (one-time).
    PetscBool homogeneous[3] = {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE};

    //- Explicit cross-step history of the Eq.(66) finite difference: the
    //- horizon field of the PREVIOUS step and its dt.
    std::vector<Real> horizonTimePrev;
    Real prevDt = 0;

    //- Scratch of the horizon pass: nu[c] on owned cells, nuOfState() on the
    //- ghost layers.
    std::vector<Real> nuEta;

    PetscInt nClampT = 0;
    PetscInt nClampU = 0;

    //- Reference density of the case (a reporting scale, not a threshold).
    Real refRho = 0;
};

}

#endif

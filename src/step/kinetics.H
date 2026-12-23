#ifndef WPD_KINETICS_H
#define WPD_KINETICS_H

#include <petsc.h>

#include <vector>

#include "config/caseConfig.H"
#include "config/envelope.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "numerics/reconstruction.H"
#include "state/runState.H"
#include "step/kineticFrame.H"
#include "step/stepWorkspace.H"

namespace wpd
{

class ParticleBackend;

//- Builds the start-of-step kinetic context and fills the frozen arrays in
//- the StepWorkspace.  build() runs unconditionally each step; the previous
//- horizon field needed by the Eq.(66) finite difference is stored explicitly.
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
    PetscErrorCode setEnvelope(const Envelope& envelope);

    //- One-time setup: homogeneous axes, cross-step buffers.
    PetscErrorCode initialize();

    PetscErrorCode setReference(const Real rhoIn) { refRho = rhoIn; return PETSC_SUCCESS; }

    //- Optional particle backend owning the live parcel cloud: when set,
    //- the Eq.(6) heat flux q_P is evaluated through the backend instead of
    //- the C++ ParticlePopulation mirror.
    void setParticleBackend(ParticleBackend* backend) { particleBackend = backend; }

    //- Start-of-step kinetic context: prim, cellRate, nu, horizon, plus the
    //- realizability audit of the total state.  Runs on EVERY step.
    PetscErrorCode build
    (
        KineticFrame&            kineticFrame,
        const std::vector<ConservedState>& total,
        const PetscInt           step,
        const Real               time
    );

    //- Frozen per-step arrays: parcel resolution, reconstruction, Eq.(66)
    //- source factor and the Eq.(4) relaxation target.
    PetscErrorCode prepare
    (
        StepWorkspace&      stepWorkspace,
        const KineticFrame& kineticFrame,
        RunState&           state,
        Reconstruction&     reconstruction,
        const Real          dt
    );

    //- Eq.(62): nu = p/mu of an arbitrary conserved state.
    Real nuOfState(const ConservedState& w) const;

    //- Envelope-clamp activity of the primitive context (diagnostic).
    PetscInt clampedTemperature() const { return nClampT; }
    PetscInt clampedVelocity()   const { return nClampU; }

private:

    PetscErrorCode computeHomogeneousAxes();
    PetscBool homogeneousFace(const PetscInt face) const;
    PetscErrorCode updateStepContext
    (
        const std::vector<ConservedState>& total,
        const PetscInt           step,
        const Real               time
    );
    PetscErrorCode computeKineticContext
    (
        KineticFrame&            kineticFrame,
        const std::vector<ConservedState>& total
    );
    PetscErrorCode updateNu
    (
        KineticFrame&            kineticFrame,
        const std::vector<ConservedState>& total
    );
    PetscErrorCode computeHorizon
    (
        KineticFrame&            kineticFrame,
        const std::vector<ConservedState>& total
    );

    PetscErrorCode updateTotalState
    (
        const std::vector<ConservedState>& total,
        const PetscInt           step,
        const Real               time
    );
    PetscErrorCode computeParcelResolution
    (
        StepWorkspace&           stepWorkspace,
        const KineticFrame&      kineticFrame,
        const std::vector<ConservedState>& total,
        const std::vector<CellMode>& cellMode
    );
    PetscErrorCode updateSourceFactor
    (
        StepWorkspace&           stepWorkspace,
        const KineticFrame&      kineticFrame,
        const std::vector<ConservedState>& total,
        Reconstruction&          reconstruction,
        const Real               dt
    );
    PetscErrorCode computeRelaxationTarget
    (
        StepWorkspace&           stepWorkspace,
        const KineticFrame&      kineticFrame,
        const std::vector<ConservedState>& total,
        Reconstruction&          reconstruction,
        const std::vector<Real>* sampleEff
    );

    const Mesh&     mesh;
    const Props&    props;
    const GasModel& gas;

    ParticleBackend* particleBackend = nullptr;

    //- Physical primitive envelope (see setEnvelope).  Vacuum is classified
    //- only by realizability and the WPD weights, never by a density floor.
    Real temperatureMaxEnv = 1.0e300;
    Real uMaxEnv = 1.0e300;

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

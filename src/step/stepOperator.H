#ifndef WPD_STEP_OPERATOR_H
#define WPD_STEP_OPERATOR_H

#include <petsc.h>

#include "config/caseConfig.H"
#include "config/gasModel.H"
#include "infra/ghostExchange.H"
#include "infra/mesh.H"
#include "numerics/boundaryClosure.H"
#include "numerics/reconstruction.H"
#include "operators/particle/particleOperator.H"
#include "operators/wave/waveOperator.H"
#include "state/boundaryRuntime.H"
#include "state/runState.H"
#include "step/committer.H"
#include "step/stepFrame.H"
#include "step/stepResult.H"
#include "step/stepWorkspace.H"

namespace wpd
{

//- Fixed UniLoWP step sequence:
//-   1. particle transport/source/survival -> U_P and parcel face fluxes;
//-   2. wave flux on all faces;
//-   3. commit U += dU with vacuum projection, then U_W = U - U_P;
//-   4. publish for the next ghost sync.
class StepOperator
{
public:

    StepOperator
    (
        Mesh&              meshIn,
        const Props&       propsIn,
        const GasModel&    gasIn,
        const BoundaryConditionSet&       boundaryConditionsIn,
        BoundaryRuntime&   boundaryIn,
        Reconstruction&    reconstructionIn,
        GhostExchange&     ghostIn,
        ParticleOperator&  particlesIn,
        WaveOperator&      waveIn,
        Committer&         committerIn,
        StepWorkspace&     stepWorkspaceIn
    )
    :
        mesh(meshIn),
        props(propsIn),
        gas(gasIn),
        boundaryConditions(boundaryConditionsIn),
        boundary(boundaryIn),
        reconstruction(reconstructionIn),
        ghost(ghostIn),
        particles(particlesIn),
        wave(waveIn),
        committer(committerIn),
        stepWorkspace(stepWorkspaceIn)
    {}

    PetscErrorCode advance(RunState& state, const StepFrame& stepFrame, StepResult& result);

private:

    Mesh&              mesh;
    const Props&       props;
    const GasModel&    gas;
    const BoundaryConditionSet&       boundaryConditions;
    BoundaryRuntime&   boundary;
    Reconstruction&    reconstruction;
    GhostExchange&     ghost;
    ParticleOperator&  particles;
    WaveOperator&      wave;
    Committer&         committer;
    StepWorkspace&     stepWorkspace;
};

}

#endif

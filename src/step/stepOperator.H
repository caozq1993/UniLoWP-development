#ifndef UNILOWP_STEP_OPERATOR_H
#define UNILOWP_STEP_OPERATOR_H

#include <petsc.h>

#include "config/caseConfig.H"
#include "config/gasModel.H"
#include "core/ghostExchange.H"
#include "core/mesh.H"
#include "numerics/boundaryClosure.H"
#include "numerics/reconstruction.H"
#include "operators/particle/particleBackend.H"
#include "operators/wave/waveOperator.H"
#include "state/boundaryRuntime.H"
#include "state/runState.H"
#include "step/committer.H"
#include "step/stepFrame.H"
#include "step/stepResult.H"
#include "step/stepWorkspace.H"

namespace unilowp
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
        GhostExchange&     ghostIn,
        ParticleBackend&   particlesIn,
        WaveOperator&      waveIn,
        Committer&         committerIn,
        StepWorkspace&     stepWorkspaceIn
    )
    :
        ghost(ghostIn),
        particles(particlesIn),
        wave(waveIn),
        committer(committerIn),
        stepWorkspace(stepWorkspaceIn)
    {}

    PetscErrorCode advance(RunState& state, const StepFrame& stepFrame, StepResult& result);

private:

    GhostExchange&     ghost;
    ParticleBackend&   particles;
    WaveOperator&      wave;
    Committer&         committer;
    StepWorkspace&     stepWorkspace;
};

}

#endif

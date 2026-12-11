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

//- The ONLY place in the code base that describes the sequence of one
//- UniLoWP step.  The order is fixed by the data dependencies of the
//- wave-particle decomposition and is not a configurable pipeline:
//-
//-   1. particle pass   : Eq.(73)-(75) transport of the parcels, source
//-                        sampling, survival; produces U_P and the per-face
//-                        parcel fluxes;
//-   2. wave pass       : Eq.(57)-(59) wave flux on every face (consuming
//-                        the parcel face fluxes of step 1 and the frozen
//-                        frame);
//-   3. commit          : Eq.(51) U += dU with the no-threshold vacuum
//-                        projection, then U_W = U - U_P (Eq.80);
//-   4. publish         : global Vec write so the next step's ghost sync
//-                        sees the new state.
class StepOperator
{
public:

    StepOperator
    (
        Mesh&              meshIn,
        const Props&       propsIn,
        const GasModel&    gasIn,
        const BcSet&       bcsIn,
        BoundaryRuntime&   boundaryIn,
        Reconstruction&    reconIn,
        GhostExchange&     ghostIn,
        ParticleOperator&  particlesIn,
        WaveOperator&      waveIn,
        Committer&         committerIn,
        StepWorkspace&     wsIn
    )
    :
        mesh(meshIn),
        props(propsIn),
        gas(gasIn),
        bcs(bcsIn),
        boundary(boundaryIn),
        recon(reconIn),
        ghost(ghostIn),
        particles(particlesIn),
        wave(waveIn),
        committer(committerIn),
        ws(wsIn)
    {}

    PetscErrorCode advance(RunState& st, const StepFrame& fr, StepResult& res);

private:

    Mesh&              mesh;
    const Props&       props;
    const GasModel&    gas;
    const BcSet&       bcs;
    BoundaryRuntime&   boundary;
    Reconstruction&    recon;
    GhostExchange&     ghost;
    ParticleOperator&  particles;
    WaveOperator&      wave;
    Committer&         committer;
    StepWorkspace&     ws;
};

}

#endif

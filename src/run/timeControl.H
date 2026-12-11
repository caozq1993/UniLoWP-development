#ifndef WPD_TIME_CONTROL_H
#define WPD_TIME_CONTROL_H

#include <petsc.h>

#include "config/caseConfig.H"
#include "config/envelope.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "state/runState.H"
#include "step/kineticFrame.H"

namespace wpd
{

//- Time-step choice.  Only selects dt from the already-built KineticFrame;
//- the derived-quantity construction lives in Kinetics::build.  This splits
//- the two responsibilities the old Solver::computeDeltaT fused together
//- (selection + context building through the valid()/invalidate() cache).
class TimeControl
{
public:

    //- CFL step from the macroscopic state (Eq.50), or the fixed deltaT.
    PetscErrorCode select
    (
        const KineticFrame& kf,
        const RunState&     st,
        const Mesh&         mesh,
        const Props&        props,
        const GasModel&     gas,
        const Envelope&     env,
        Real&               dt
    );

private:

    //- dt at which the CFL limiter was last reported (level 1 log).
    Real lastCflLogDt = 0;
};

}

#endif

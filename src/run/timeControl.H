#ifndef UNILOWP_TIME_CONTROL_H
#define UNILOWP_TIME_CONTROL_H

#include <petsc.h>

#include "config/caseConfig.H"
#include "config/envelope.H"
#include "config/gasModel.H"
#include "core/mesh.H"
#include "state/runState.H"
#include "step/kineticFrame.H"

namespace unilowp
{

//- Selects dt from an already-built KineticFrame; context construction is
//- handled by Kinetics::build.
class TimeControl
{
public:

    //- CFL step from the macroscopic state (Eq.50), or the fixed deltaT.
    PetscErrorCode selectTimeStep
    (
        const KineticFrame& kineticFrame,
        const RunState&     state,
        const Mesh&         mesh,
        const CaseConfig&        props,
        const GasModel&     gas,
        const Envelope&     envelope,
        Real&               dt
    );

private:

    //- dt at which the CFL limiter was last reported (level 1 log).
    Real lastCflLogTimeStep = 0;
};

}

#endif

#ifndef WPD_STEP_RESULT_H
#define WPD_STEP_RESULT_H

#include <petsc.h>

#include "core/types.H"
#include "step/stepDiagnostics.H"

namespace wpd
{

//- Product of one StepOperator::advance(): typed per-step diagnostics and the
//- discarded mass/energy booked by the vacuum projection of this step.
struct StepResult
{
    StepDiagnostics diag;

    //- Discarded mass/energy booked by the vacuum projection of this step
    //- (cumulative totals are kept by RunDiagnostics).
    Real vacuumLedgerMass   = 0;
    Real vacuumLedgerEnergy = 0;
};

}

#endif

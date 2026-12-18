#ifndef WPD_STEP_RESULT_H
#define WPD_STEP_RESULT_H

#include <petsc.h>

#include "core/types.H"
#include "step/stepDiagnostics.H"

namespace wpd
{

//- Product of one StepOperator::advance().  The two books are VIEWS into
//- memory owned elsewhere (StepWorkspace::particleMoments and
//- RunState::waveMoments), valid until the next step overwrites them — long
//- enough for the output scheduler and the audit of the same step.
struct StepResult
{
    StepDiagnostics diag;

    //- Discarded mass/energy booked by the vacuum projection of this step
    //- (cumulative totals are kept by RunDiagnostics).
    Real vacuumLedgerMass   = 0;
    Real vacuumLedgerEnergy = 0;

    const std::vector<ConservedState>* particleMoments = nullptr;  // U_P
    const std::vector<ConservedState>* waveMoments     = nullptr;  // U_W = U - U_P
};

}

#endif

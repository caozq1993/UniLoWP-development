#ifndef UNILOWP_STEP_RESULT_H
#define UNILOWP_STEP_RESULT_H

#include <petsc.h>

#include "core/types.H"
#include "step/stepDiagnostics.H"

namespace unilowp
{

//- Product of one StepOperator::advance(): typed per-step diagnostics.
struct StepResult
{
    StepDiagnostics diag;
};

}

#endif

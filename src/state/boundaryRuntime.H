#ifndef UNILOWP_BOUNDARY_RUNTIME_H
#define UNILOWP_BOUNDARY_RUNTIME_H

#include <petsc.h>

#include "core/types.H"
#include "state/boundaryLedger.H"

namespace unilowp
{

//- Per-step mutable boundary state that is NOT configuration and NOT mesh
//- topology: the cumulative per-PatchKind mass/energy outflow book of BOTH
//- channels (positive = leaving the fluid domain).  It is a conservation-
//- domain object; diagnostics only read it.
class BoundaryRuntime
{
public:

    BoundaryLedger ledger;
};

}

#endif

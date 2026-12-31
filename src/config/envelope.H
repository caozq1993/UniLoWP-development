#ifndef UNILOWP_ENVELOPE_H
#define UNILOWP_ENVELOPE_H

#include <petsc.h>

#include <vector>

#include "config/gasModel.H"
#include "config/caseConfig.H"
#include "core/types.H"
#include "core/mesh.H"

namespace unilowp
{

//- Physical upper bound implied by the boundary data (no clipping): every
//- admissible state of this case satisfies
//- enthalpyTotal <= enthalpyTotalMax and |u| <= uMax.
struct Envelope
{
    Real enthalpyTotalMax = 0;
    Real uMax = 0;
};

PetscErrorCode makeEnvelope
(
    const Mesh&     mesh,
    const CaseConfig&    props,
    const GasModel& gas,
    Envelope&       envelope
);

}

#endif

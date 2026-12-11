#ifndef WPD_ENVELOPE_H
#define WPD_ENVELOPE_H

#include <petsc.h>

#include <vector>

#include "config/gasModel.H"
#include "config/caseConfig.H"
#include "core/types.H"
#include "infra/mesh.H"

namespace wpd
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
    const Props&    props,
    const GasModel& gas,
    Envelope&       envelope
);

}

#endif

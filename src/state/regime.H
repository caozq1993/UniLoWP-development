#ifndef WPD_REGIME_H
#define WPD_REGIME_H

#include <petsc.h>

#include <vector>

#include "config/gasModel.H"
#include "config/properties.H"
#include "core/types.H"
#include "mesh/mesh.H"
#include "state/stepDerived.H"

namespace wpd
{

class ConservedState;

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

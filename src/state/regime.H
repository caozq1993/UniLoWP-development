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

//- The only two representations of a cell in the solver.
//-  waveActive : A0 is numerically resolvable; the wave and particle
//-               channels coexist and U is advanced by Eq.(51).
//-  particleOnly: A0 is below the numerical resolution (near vacuum); the
//-               continuum moments cannot be represented, so U := U_P.
enum class CellRegime
{
    waveActive,
    particleOnly
};

//- Physical upper bound implied by the boundary data (no clipping): every
//- admissible state of this case satisfies h0 <= hMax and |u| <= uMax.
struct Envelope
{
    Real hMax = 0;
    Real uMax = 0;
};

PetscErrorCode makeEnvelope
(
    const Mesh&     mesh,
    const Props&    props,
    const GasModel& gas,
    Envelope&       envelope
);

class RegimeMap
{
public:

    void resize(const PetscInt nCells);

    //- Classify every owned cell from the start-of-step state.  Entering
    //- particleOnly is immediate; leaving it needs `regimeHysteresis`
    //- consecutive steps with A0 >= 10*etaNum.
    PetscErrorCode update
    (
        const Mesh&           mesh,
        const ConservedState& state,
        const StepDerived&    derived,
        const Props&          props
    );

    CellRegime operator[](const PetscInt c) const { return reg[c]; }

    PetscInt count(const CellRegime r) const;

private:

    std::vector<CellRegime> reg;
    std::vector<PetscInt>   hold;
};

}

#endif

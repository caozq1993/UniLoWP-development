#ifndef UNILOWP_RESTART_SERIALIZER_H
#define UNILOWP_RESTART_SERIALIZER_H

#include <petsc.h>

#include <string>

#include "core/mesh.H"
#include "state/particlePopulation.H"
#include "state/runState.H"

namespace unilowp
{

class RestartSerializer
{
public:

    RestartSerializer
    (
        const Mesh& meshIn,
        RunState&   stateIn
    );

    PetscErrorCode write
    (
        const std::string& filename,
        const PetscInt     step,
        const Real         time
    ) const;

    //- Restores the books, the live parcels and (v4) the quiet-background
    //- metadata; returns the stored step/time.  A v3 file leaves the
    //- background metadata computed at initialization untouched.
    PetscErrorCode read
    (
        const std::string& filename,
        PetscInt&          step,
        Real&              time
    ) const;

private:

    const Mesh& mesh;
    RunState&   state;
};

}

#endif

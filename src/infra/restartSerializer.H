#ifndef WPD_RESTART_SERIALIZER_H
#define WPD_RESTART_SERIALIZER_H

#include <petsc.h>

#include <string>

#include "infra/mesh.H"
#include "state/particlePopulation.H"
#include "state/runState.H"

namespace wpd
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

    //- Restores the books and the live parcels; returns the stored step/time.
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

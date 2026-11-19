#ifndef WPD_RESTART_IO_H
#define WPD_RESTART_IO_H

#include <petsc.h>

#include <string>

#include "mesh/mesh.H"
#include "channels/particleCloud.H"
#include "state/conservedState.H"

namespace wpd
{

class RestartIO
{
public:

    RestartIO
    (
        const Mesh&     meshIn,
        ConservedState& stateIn,
        ParticleCloud&  cloudIn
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

    const Mesh&     mesh;
    ConservedState& state;
    ParticleCloud&  cloud;
};

}

#endif

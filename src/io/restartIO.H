#ifndef WPD_RESTART_IO_H
#define WPD_RESTART_IO_H

#include <petsc.h>

#include <string>

#include "mesh/mesh.H"
#include "channels/particleCloud.H"
#include "state/conservedState.H"

//=====================================================================
//  Binary restart, io/restartIO.H
//
//  Format v3: magic, mesh size, the four books U and U_W, and every live
//  parcel of Eq.(73)-(75).  The file is serial-only, so the writer skips a
//  multi-rank run with a loud message instead of aborting at endTime.
//
//  Reading restores the books and the parcel pool only.  Everything that is
//  a function of the state (derived context, reconstruction, fields) is
//  rebuilt by the caller, which owns that ordering.
//=====================================================================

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

#ifndef WPD_SNAPSHOT_WRITER_H
#define WPD_SNAPSHOT_WRITER_H

#include <petsc.h>

#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "infra/hdfSnapshot.H"
#include "infra/mesh.H"
#include "operators/wave/wallProps.H"

namespace wpd
{

//- Snapshot output.  The only backend is parallel HDF5 + XDMF: one .h5 per
//- snapshot (nodes, cell centroids, six cell fields and the wall-face
//- diagnostics) plus the .xdmf collection ParaView opens.  There is no VTK
//- or CSV writer.
class SnapshotWriter
{
public:

    SnapshotWriter
    (
        const Mesh&     meshIn,
        const GasModel& gasIn,
        PetscBool       doubleIn,
        PetscInt        deflateIn
    );

    //- A time-averaged field (steadyAverage): one .h5 + .xdmf, no wall block.
    PetscErrorCode writeState
    (
        const std::string&       filename,
        const std::vector<Cons>& src
    ) const;

    //- One snapshot: fields, cell centroids and wall-face diagnostics.  The
    //- optional audit pointers add the U_W / U_P moments and the owning rank
    //- of every cell to the HDF5 file and the XDMF collection.
    PetscErrorCode writeSnapshot
    (
        const std::string&                  filename,
        const std::vector<Cons>&            src,
        const std::vector<WallProps::Data>& wallDiag,
        double                              time = 0.0,
        const std::vector<Cons>*            waveSt = nullptr,
        const std::vector<Cons>*            partSt = nullptr,
        const std::vector<PetscInt>*        cellRank = nullptr
    ) const;

private:

    const Mesh&     mesh;
    const GasModel& gas;
    PetscBool       useDouble;
    PetscInt        deflate;
    HdfWriter       hdf;
};

}

#endif

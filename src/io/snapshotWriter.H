#ifndef UNILOWP_SNAPSHOT_WRITER_H
#define UNILOWP_SNAPSHOT_WRITER_H

#include <petsc.h>

#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "io/hdfSnapshot.H"
#include "core/mesh.H"
#include "operators/wave/wallProps.H"

namespace unilowp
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

    //- One snapshot: six physical fields, cell centroids and wall-face
    //- diagnostics.
    PetscErrorCode writeSnapshot
    (
        const std::string&                  filename,
        const std::vector<ConservedState>&            src,
        const std::vector<WallProps::Data>& wallDiag,
        double                              time = 0.0,
        const std::string*                  collectionStem = nullptr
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

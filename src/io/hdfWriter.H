#ifndef WPD_HDF_WRITER_H
#define WPD_HDF_WRITER_H

#include <petsc.h>

#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "mesh/mesh.H"
#include "physics/wallProps.H"

namespace wpd
{

//- Parallel HDF5 snapshot writer.
//-
//- One .h5 per snapshot holding globally unique nodes (shared vertices are
//- stored once and referenced by global id), the cell centroids, the six
//- cell fields, and the wall-face diagnostics, plus a small .xdmf XML index
//- that ParaView reads directly as a temporal collection.  Every rank only
//- writes its own hyperslabs, so no gather to rank 0 is performed.
class HdfWriter
{
public:

    HdfWriter(const Mesh& meshIn, const GasModel& gasIn);

    PetscErrorCode write
    (
        const std::string&                  filename,
        const std::vector<Cons>&            src,
        double                              time,
        PetscBool                           useDouble,
        PetscInt                            deflate,
        const std::vector<WallProps::Data>& wall = {}
    ) const;

    //- True when the mesh has a single cell shape that XDMF can describe with
    //- an explicit topology type (triangle / quad / hex).
    bool supported() const;

private:

    const Mesh&     mesh;
    const GasModel& gas;
};

}

#endif

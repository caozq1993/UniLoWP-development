#ifndef WPD_HDF_SNAPSHOT_H
#define WPD_HDF_SNAPSHOT_H

#include <petsc.h>

#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "infra/mesh.H"
#include "operators/wave/wallProps.H"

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
        const std::vector<WallProps::Data>& wall = {},
        //- Optional audit fields: the wave and particle moments (U_W, U_P)
        //- and the owning rank of every cell (ghost cells carry -1).  When
        //- given, /Fields/{rhoW,uW,vW,wW,TW,rhoP,uP,vP,wP,TP,rank} are
        //- written and added to the XDMF collection.
        const std::vector<Cons>*            waveSt = nullptr,
        const std::vector<Cons>*            partSt = nullptr,
        const std::vector<PetscInt>*        cellRank = nullptr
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

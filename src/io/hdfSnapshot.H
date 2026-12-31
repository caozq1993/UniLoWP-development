#ifndef UNILOWP_HDF_SNAPSHOT_H
#define UNILOWP_HDF_SNAPSHOT_H

#include <petsc.h>
#include <hdf5.h>

#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "core/mesh.H"
#include "operators/wave/wallProps.H"

namespace unilowp
{

//- Parallel HDF5 snapshot writer.
//-
//- One .h5 per snapshot holding globally unique nodes (shared vertices are
//- stored once and referenced by global id), the cell centroids, the six
//- cell fields, and the wall-face diagnostics, plus a small .xdmf XML index
//- that ParaView reads directly as a temporal collection.  Node coordinates
//- are gathered to rank 0 (MPI_Gatherv) to deduplicate shared vertices into
//- global ids, which are scattered back (MPI_Scatterv); afterwards every rank
//- writes its own contiguous node hyperslabs via parallel HDF5.
class HdfWriter
{
public:

    HdfWriter(const Mesh& meshIn, const GasModel& gasIn);

    PetscErrorCode write
    (
        const std::string&                  filename,
        const std::vector<ConservedState>&            src,
        double                              time,
        PetscBool                           useDouble,
        PetscInt                            deflate,
        const std::vector<WallProps::Data>& wall = {},
        const std::string*                  collectionStem = nullptr
    ) const;

    //- True when the mesh has a single cell shape that XDMF can describe with
    //- an explicit topology type (triangle / quad / hex).
    bool supported() const;

private:

    struct WriteContext;

    //- Global cell vertex count shared by all ranks, or -1 when the mesh is
    //- not representable by a single XDMF topology.  Cached after first call.
    PetscInt globalVerticesPerCell() const;

    PetscErrorCode collectLocalCells
    (
        WriteContext& ctx,
        const std::vector<ConservedState>& src
    ) const;
    PetscErrorCode computeCellOffsets(WriteContext& ctx) const;
    PetscErrorCode computeGlobalNodes(WriteContext& ctx) const;
    PetscErrorCode openHdf5File
    (
        WriteContext& ctx,
        const std::string& filename
    ) const;
    PetscErrorCode writePointsHdf5(WriteContext& ctx) const;
    PetscErrorCode writeCellsAndFieldsHdf5(WriteContext& ctx) const;
    PetscErrorCode writeWallHdf5
    (
        WriteContext& ctx,
        const std::vector<WallProps::Data>& wall
    ) const;
    PetscErrorCode closeAndRenameHdf5(WriteContext& ctx) const;
    PetscErrorCode writeIndexAndXdmf
    (
        WriteContext& ctx,
        const std::string& filename,
        double time,
        const std::string* collectionStem
    ) const;

    hid_t makeSpace(const hsize_t* dims, const int nd) const;
    PetscErrorCode createSet
    (
        const WriteContext& ctx,
        const char* name,
        const hid_t type,
        const int nd,
        const hsize_t* dims,
        const hsize_t* chunkDims,
        hid_t& out
    ) const;
    void writeSlab
    (
        const WriteContext& ctx,
        const hid_t set,
        const hid_t type,
        const int nd,
        const hsize_t* start,
        const hsize_t* count,
        const void* buf
    ) const;

    const Mesh&     mesh;
    const GasModel& gas;

    mutable PetscInt globalVerticesPerCellCache = 0;
    mutable bool     globalVerticesPerCellCached = false;
};

}

#endif

#ifndef UNILOWP_MESH_H
#define UNILOWP_MESH_H

#include <petsc.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/meshTools.H"

namespace unilowp
{

//- Configuration is only referenced, never stored: mesh.C includes
//- caseConfig.H, the header does not.
struct CaseConfig;

//- Thin DMPlex wrapper exposing exactly what the WPD solver needs:
//- cells, faces, owner/neighbor, outward face frames, measures, patch lists.
struct MeshPatch : PatchSpec
{
    std::string name;
};

//- Exact uniform-sampling simplex of a cell: a 2-D triangle
//- (cellCenter, v0, v1) or a 3-D tetrahedron (cellCenter, v0, v1, v2).
struct CellSampleSimplex
{
    PetscInt v0 = -1;
    PetscInt v1 = -1;
    PetscInt v2 = -1;
    Real     cumWeight = 0;
};

//- Face class in a distributed DMPlex.
enum class FaceKind
{
    internal,    //- both support cells owned
    processor,   //- one owned cell and one ghost cell
    boundary,    //- physical boundary (owned cell, no neighbor)
    unused       //- ghost-only or not part of the owned update
};

class Mesh
{
public:

    MPI_Comm  comm;
    DM        dm;

    PetscInt  dim;
    PetscInt  cellStart, cellEnd;
    PetscInt  faceStart, faceEnd;
    PetscInt  vertexStart, vertexEnd;
    PetscInt  nCells, nFaces;

    //- CSR cell -> faces.
    std::vector<PetscInt> cellFaceOffsets;
    std::vector<PetscInt> cellFaceList;

    //- Faces.
    std::vector<PetscInt> faceOwner;     // cell-local index (non-ghost)
    std::vector<PetscInt> faceNeighbor;  // cell-local index, -1 at boundary
    std::vector<PetscInt> facePatch;     // patch index, -1 internal/processor
    std::vector<FaceKind> faceKind;
    std::vector<Vec3>     faceNormal;    // owner-outward unit normal
    std::vector<Vec3>     faceCenter;
    std::vector<Real>     faceArea;      // Cartesian face area


    //- Cells: ghost flag (1 = ghost), ghost owner rank and owned count.
    std::vector<unsigned char> cellIsGhost;
    std::vector<PetscInt> cellRemoteRank;
    PetscInt nOwnedCells = 0;

    //- Cells.
    std::vector<Vec3> cellCenter;
    std::vector<Real> cellVolume;
    //- sqrt(cellVolume), cached once for the per-parcel geometric tolerance.
    std::vector<Real> cellLength;
    //- Unique cell vertices, cached once so the per-parcel position sampler
    //- does not rebuild the cell topology on every draw.
    std::vector<std::vector<PetscInt>> cellVertexCache;

    //- Vertices (serial, local numbering).
    std::vector<Vec3> vertices;

    std::vector<MeshPatch> patches;

    Mesh();
    ~Mesh();

    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;

    PetscErrorCode create(MPI_Comm comm, const CaseConfig& props);
    PetscErrorCode destroy();

    inline PetscInt cellDmPointId(const PetscInt i) const { return cellStart + i; }
    inline PetscInt faceDmPointId(const PetscInt i) const { return faceStart + i; }
    inline PetscInt cellIndex(const PetscInt p) const { return p - cellStart; }
    inline PetscInt faceIndex(const PetscInt p) const { return p - faceStart; }
    inline bool isOwned(const PetscInt c) const { return !cellIsGhost[c]; }

    PetscInt faceCount(const PetscInt cell) const
    {
        return cellFaceOffsets[cell + 1] - cellFaceOffsets[cell];
    }

    PetscInt faceAt(const PetscInt cell, const PetscInt k) const
    {
        return cellFaceList[cellFaceOffsets[cell] + k];
    }

    Vec3 outwardNormal(const PetscInt cell, const PetscInt face) const
    {
        return (faceOwner[face] == cell) ? faceNormal[face]
                                         : -faceNormal[face];
    }

    PetscInt otherCell(const PetscInt cell, const PetscInt face) const
    {
        return (faceOwner[face] == cell) ? faceNeighbor[face]
                                         : faceOwner[face];
    }

    PetscErrorCode faceVertexPointIds
    (
        const PetscInt face,
        std::vector<PetscInt>& verts
    ) const;

    //- Cyclic vertex list of a cell as local vertex indices.
    PetscErrorCode orderedCellVertices
    (
        const PetscInt cell,
        std::vector<PetscInt>& verts
    ) const;

    //- Number of unique vertices of a cell; equals
    //- orderedCellVertices(cell, verts).size() via the cached vertex list.
    PetscInt orderedCellVertexCount(const PetscInt cell) const
    {
        return static_cast<PetscInt>(cellVertexCache[cell].size());
    }

    //- Read-only sampling decomposition for the Rust particle backend.
    const std::vector<std::vector<CellSampleSimplex>>&
    particleSampleSimplexes() const
    {
        return cellSampleSimplexes;
    }

private:

    PetscErrorCode buildConnectivity();
    PetscErrorCode buildGeometry();
    PetscErrorCode classifyPatches(const CaseConfig& props);
    PetscErrorCode readVertices();

    //- Exact sampling simplices (cell-centroid fan over all faces).
    std::vector<std::vector<CellSampleSimplex>> cellSampleSimplexes;

    //- Cached faceVertexPointIds results per local face.
    mutable std::vector<std::vector<PetscInt>> faceVertexPointCache;
    mutable std::vector<unsigned char> faceVertexPointCached;
};

}
#endif

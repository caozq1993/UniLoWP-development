#ifndef WPD_MESH_H
#define WPD_MESH_H

#include <petsc.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "properties.H"
#include "meshTools.H"

namespace wpd
{

//- Thin DMPlex wrapper exposing exactly what the WPD solver needs:
//- cells, faces, owner/neighbour, outward face frames, measures, patch lists.
struct MeshPatch
{
    std::string name;
    PatchKind   kind;
    std::vector<PetscInt> faces;   // face-local indices
    Real rho, T;
    Vec3 U;
    //- Per-patch Maxwell accommodation; < 0 keeps the global value.
    Real accommodation = -1.0;
    //- Wall temperature solved by BoundaryCondition::ghost() for an
    //- 'adiabaticWall' (zero net heat flux).  Written from a const ghost() so
    //- the parcel side (ParticleCloud::collideWall) can thermalise at the same
    //- value; < 0 means "not solved yet, use wallT".
    mutable Real TwSolved = -1.0;
};

//- Face class in a distributed DMPlex.
enum class FaceKind
{
    internal,    //- both support cells owned
    processor,   //- one owned cell and one ghost cell
    boundary,    //- physical boundary (owned cell, no neighbour)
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
    std::vector<unsigned char> cellGhost;
    std::vector<PetscInt> cellRemoteRank;
    PetscInt nOwnedCells = 0;

    //- Cells.
    std::vector<Vec3> cellCenter;
    std::vector<Real> cellVolume;
    //- Unique cell vertices, cached once so the per-parcel position sampler
    //- does not rebuild the cell topology on every draw.
    std::vector<std::vector<PetscInt>> cellVertexCache;
    //- Axis-aligned cell bounding boxes, cached for rejection sampling.
    std::vector<Vec3> cellBBoxLo, cellBBoxHi;

    //- Vertices (serial, local numbering).
    std::vector<Vec3> vertices;

    std::vector<MeshPatch> patches;

    Mesh();
    ~Mesh();

    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;

    PetscErrorCode create(MPI_Comm comm, const Props& props);
    PetscErrorCode destroy();

    inline PetscInt cellPoint(const PetscInt i) const { return cellStart + i; }
    inline PetscInt facePoint(const PetscInt i) const { return faceStart + i; }
    inline PetscInt cellIndex(const PetscInt p) const { return p - cellStart; }
    inline PetscInt faceIndex(const PetscInt p) const { return p - faceStart; }
    inline bool owned(const PetscInt c) const { return !cellGhost[c]; }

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

    //- Point-in-cell test for convex cells (half-space test).
    bool insideCell
    (
        const PetscInt cell,
        const Vec3&    x,
        const Real     tol
    ) const;

    //- Uniform point inside a convex cell (bounding-box rejection sampling).
    PetscErrorCode sampleCellPoint
    (
        const PetscInt cell,
        Rng&           rng,
        Vec3&          x
    ) const;

    PetscErrorCode faceVertexPoints
    (
        const PetscInt face,
        std::vector<PetscInt>& verts
    ) const;

    //- Cyclic vertex list of a cell as local vertex indices (VTK output).
    PetscErrorCode orderedCellVertices
    (
        const PetscInt cell,
        std::vector<PetscInt>& verts
    ) const;

private:

    PetscErrorCode buildConnectivity();
    PetscErrorCode buildGeometry();
    PetscErrorCode classifyPatches(const Props& props);
    PetscErrorCode readVertices();
};

}
#endif

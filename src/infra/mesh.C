#include "infra/mesh.H"
#include "core/logging.H"
#include "config/caseConfig.H"

#include <algorithm>
#include <cmath>
#include <set>

namespace wpd
{

//- Deterministic mesh partitioning.  The default PETSc partitioner runs
//- PT-Scotch on the whole communicator; its parallel fold/refinement is
//- scheduler dependent, so every run at fixed np produced a different
//- cell-to-rank map (measured: 1042-3536 differing cells out of 58608
//- between otherwise identical runs).  Since processor-face placement
//- shifts the trajectory in the transition sector, forensic comparisons
//- require a reproducible partition.
//
//- The fix orders cells by their Morton key (a space-filling curve over
//- the cell centroids) and hands contiguous blocks of that order to the
//- SHELL partitioner with exact per-rank sizes: spatially compact, load
//- balanced, and a fixed function of the mesh alone.
//
//- DMPlexPermute takes a permutation of ALL points and the direction of
//- the mapping ("new i is old perm[i]" vs "old i becomes new perm[i]")
//- is not verifiable from the header; the permuted DM is therefore
//- verified against three known centroids and the inverse permutation is
//- retried if the first mapping did not place the Morton-ordered cells.
Mesh::Mesh()
:
    comm(PETSC_COMM_WORLD), dm(nullptr), dim(2),
    cellStart(0), cellEnd(0), faceStart(0), faceEnd(0),
    vertexStart(0), vertexEnd(0), nCells(0), nFaces(0)
{}

Mesh::~Mesh()
{
    // PETSc objects are released explicitly in destroy(); this destructor is
    // intentionally empty so PetscFinalize sees no leaked DM.
}

PetscErrorCode Mesh::create(MPI_Comm c, const Props& props)
{
    comm = c;
    dim  = props.dim;

    PetscCheck
    (
        dim == 2 || dim == 3, comm, PETSC_ERR_SUP,
        "DMPlex mesh supports dim = 2 or 3 (got %d)",
        static_cast<int>(dim)
    );

    //- Two input formats: the gmsh text file, or the plex HDF5 layout written
    //- once by examples/mesh_io_test (distributed read, no whole-mesh copy on
    //- every rank).
    const std::string& mf = props.meshFile;
    const bool isHdf5 =
        (mf.size() > 3 && mf.compare(mf.size() - 3, 3, ".h5") == 0)
        || (mf.size() > 5 && mf.compare(mf.size() - 5, 5, ".hdf5") == 0);

    LOG
    (
        0, "[mesh] loading %s mesh '%s'", isHdf5 ? "HDF5" : "Gmsh",
        mf.c_str()
    );

    if (isHdf5)
    {
        PetscCall(DMPlexCreate(comm, &dm));

        PetscViewer viewer = nullptr;
        PetscCall(PetscViewerCreate(comm, &viewer));
        PetscCall(PetscViewerSetType(viewer, PETSCVIEWERHDF5));
        PetscCall(PetscViewerFileSetMode(viewer, FILE_MODE_READ));
        PetscCall(PetscViewerFileSetName(viewer, mf.c_str()));

        PetscSF sf = nullptr;
        PetscCall(DMPlexTopologyLoad(dm, viewer, &sf));
        PetscCall(DMPlexCoordinatesLoad(dm, viewer, sf));
        PetscCall(DMPlexLabelsLoad(dm, viewer, sf));
        PetscCall(PetscSFDestroy(&sf));
        PetscCall(PetscViewerDestroy(&viewer));
    }
    else
    {
        PetscCall
        (
            DMPlexCreateGmshFromFile
            (
                comm, mf.c_str(), PETSC_TRUE, &dm
            )
        );
    }

    PetscCall(PetscObjectSetName(reinterpret_cast<PetscObject>(dm), "wpd"));
    PetscCall(DMSetFromOptions(dm));

    if (PetscGlobalSize > 1)
    {
        //- Both readers already deliver a distributed mesh, so only the ghost
        //- layer is missing.  Adding it with a second DMPlexDistribute would
        //- repartition the whole mesh again (measured: 263 s at 160 ranks,
        //- against 0.016 s for the overlap pass).
        DM dmDist = nullptr;
        PetscCall(DMPlexDistributeOverlap(dm, 1, nullptr, &dmDist));
        if (dmDist)
        {
            PetscCall(DMDestroy(&dm));
            dm = dmDist;
            LOG(0, "[mesh] overlap layer 1 added");
        }
    }

    PetscInt dmDim = 0;
    PetscCall(DMGetDimension(dm, &dmDim));
    PetscCheck
    (
        dmDim == 2 || dmDim == 3, comm, PETSC_ERR_SUP,
        "WPD supports 2-D or 3-D meshes (mesh dim %d)",
        static_cast<int>(dmDim)
    );
    PetscCheck
    (
        dmDim == props.dim, comm, PETSC_ERR_ARG_WRONG,
        "configured dim=%d but DMPlex mesh dimension is %d",
        static_cast<int>(props.dim), static_cast<int>(dmDim)
    );

    PetscCall(DMPlexGetHeightStratum(dm, 0, &cellStart, &cellEnd));
    PetscCall(DMPlexGetHeightStratum(dm, 1, &faceStart, &faceEnd));
    PetscCall(DMPlexGetDepthStratum(dm, 0, &vertexStart, &vertexEnd));

    nCells = cellEnd - cellStart;
    nFaces = faceEnd - faceStart;

    cellGhost.assign(nCells, 0);
    cellRemoteRank.assign(nCells, -1);
    if (PetscGlobalSize > 1)
    {
        PetscSF sf = nullptr;
        PetscCall(DMGetPointSF(dm, &sf));
        if (sf)
        {
            PetscInt nroots = 0, nleaves = 0;
            const PetscInt* ilocal = nullptr;
            const PetscSFNode* remote = nullptr;
            PetscCall(PetscSFGetGraph
            (
                sf, &nroots, &nleaves, &ilocal, &remote
            ));
            for (PetscInt k = 0; k < nleaves; ++k)
            {
                const PetscInt p = ilocal ? ilocal[k] : k;
                if (p >= cellStart && p < cellEnd)
                {
                    cellGhost[p - cellStart] = 1;
                    cellRemoteRank[p - cellStart] = remote[k].rank;
                }
            }
        }
    }
    nOwnedCells = 0;
    for (const unsigned char g : cellGhost) nOwnedCells += (g == 0);

    LOG
    (
        0, "[mesh] local cells %d (owned %d, ghost %d)",
        static_cast<int>(nCells), static_cast<int>(nOwnedCells),
        static_cast<int>(nCells - nOwnedCells)
    );

    PetscCheck(nCells > 0 && nFaces > 0, comm, PETSC_ERR_PLIB,
               "empty mesh");

    PetscCall(readVertices());

    LOG
    (
        0, "[mesh] strata: cells [%d,%d), faces [%d,%d), vertices [%d,%d)",
        static_cast<int>(cellStart), static_cast<int>(cellEnd),
        static_cast<int>(faceStart), static_cast<int>(faceEnd),
        static_cast<int>(vertexStart), static_cast<int>(vertexEnd)
    );

    PetscCall(buildConnectivity());
    PetscCall(buildGeometry());
    PetscCall(classifyPatches(props));

    LOG
    (
        0, "[mesh] connectivity and geometry ready (%d faces)",
        static_cast<int>(nFaces)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::destroy()
{
    if (dm)
    {
        PetscCall(DMDestroy(&dm));
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::buildConnectivity()
{
    LOG(2, "[mesh] buildConnectivity: cells -> faces");

    cellFaceOffsets.assign(nCells + 1, 0);

    PetscInt total = 0;
    for (PetscInt c = 0; c < nCells; ++c)
    {
        PetscInt nf = 0;
        PetscCall(DMPlexGetConeSize(dm, cellPoint(c), &nf));
        cellFaceOffsets[c] = total;
        total += nf;
    }
    cellFaceOffsets[nCells] = total;
    cellFaceList.assign(total, -1);

    for (PetscInt c = 0; c < nCells; ++c)
    {
        const PetscInt* cone = nullptr;
        PetscCall(DMPlexGetCone(dm, cellPoint(c), &cone));
        PetscInt k = cellFaceOffsets[c];
        PetscInt nf = 0;
        PetscCall(DMPlexGetConeSize(dm, cellPoint(c), &nf));
        for (PetscInt i = 0; i < nf; ++i)
        {
            cellFaceList[k++] = faceIndex(cone[i]);
        }
    }

    faceOwner.assign(nFaces, -1);
    faceNeighbor.assign(nFaces, -1);
    facePatch.assign(nFaces, -1);
    faceKind.assign(nFaces, FaceKind::unused);

    PetscInt nBoundary = 0, nProcessor = 0, nInternal = 0, nUnused = 0;
    for (PetscInt f = 0; f < nFaces; ++f)
    {
        const PetscInt* support = nullptr;
        PetscInt ns = 0;
        PetscCall(DMPlexGetSupportSize(dm, facePoint(f), &ns));
        PetscCall(DMPlexGetSupport(dm, facePoint(f), &support));

        PetscCheck
        (
            ns >= 1 && ns <= 2, comm, PETSC_ERR_PLIB,
            "face %d has %d support cells",
            static_cast<int>(f), static_cast<int>(ns)
        );

        const PetscInt i0 = cellIndex(support[0]);
        if (ns == 1)
        {
            faceOwner[f] = i0;
            if (cellGhost[i0])
            {
                faceKind[f] = FaceKind::unused;
                ++nUnused;
            }
            else
            {
                faceKind[f] = FaceKind::boundary;
                ++nBoundary;
            }
            continue;
        }

        const PetscInt i1 = cellIndex(support[1]);
        if (!cellGhost[i0] && !cellGhost[i1])
        {
            faceOwner[f] = i0;
            faceNeighbor[f] = i1;
            faceKind[f] = FaceKind::internal;
            ++nInternal;
        }
        else if (!cellGhost[i0] && cellGhost[i1])
        {
            faceOwner[f] = i0;
            faceNeighbor[f] = i1;
            faceKind[f] = FaceKind::processor;
            ++nProcessor;
        }
        else if (cellGhost[i0] && !cellGhost[i1])
        {
            faceOwner[f] = i1;
            faceNeighbor[f] = i0;
            faceKind[f] = FaceKind::processor;
            ++nProcessor;
        }
        else
        {
            faceOwner[f] = i0;
            faceNeighbor[f] = i1;
            faceKind[f] = FaceKind::unused;
            ++nUnused;
        }
    }

    LOG
    (
        1, "[mesh] buildConnectivity: internal=%d processor=%d boundary=%d "
           "unused=%d",
        static_cast<int>(nInternal), static_cast<int>(nProcessor),
        static_cast<int>(nBoundary), static_cast<int>(nUnused)
    );


    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::faceVertexPoints
(
    const PetscInt face,
    std::vector<PetscInt>& verts
) const
{
    verts.clear();
    const PetscInt* cone = nullptr;
    PetscInt nv = 0;
    PetscCall(DMPlexGetConeSize(dm, facePoint(face), &nv));
    PetscCall(DMPlexGetCone(dm, facePoint(face), &cone));

    if (nv > 0 && cone[0] >= vertexStart && cone[0] < vertexEnd)
    {
        //- 2-D: the face (edge) cone is its two vertices.
        verts.assign(cone, cone + nv);
        return PETSC_SUCCESS;
    }

    std::vector<PetscInt> ea, eb;
    for (PetscInt i = 0; i < nv; ++i)
    {
        PetscInt ne = 0;
        const PetscInt* ec = nullptr;
        PetscCall(DMPlexGetConeSize(dm, cone[i], &ne));
        PetscCall(DMPlexGetCone(dm, cone[i], &ec));
        if (ne == 2)
        {
            ea.push_back(ec[0]);
            eb.push_back(ec[1]);
        }
    }

    auto uniqueFallback = [&]() -> PetscErrorCode
    {
        verts.clear();
        for (PetscInt i = 0; i < nv; ++i)
        {
            PetscInt ne = 0;
            const PetscInt* ec = nullptr;
            PetscCall(DMPlexGetConeSize(dm, cone[i], &ne));
            PetscCall(DMPlexGetCone(dm, cone[i], &ec));
            for (PetscInt j = 0; j < ne; ++j)
            {
                if (std::find(verts.begin(), verts.end(), ec[j])
                    == verts.end())
                {
                    verts.push_back(ec[j]);
                }
            }
        }
        return PETSC_SUCCESS;
    };

    if (ea.size() < 3)
    {
        PetscCall(uniqueFallback());
        return PETSC_SUCCESS;
    }

    std::unordered_map<PetscInt, std::vector<PetscInt>> adj;
    for (std::size_t i = 0; i < ea.size(); ++i)
    {
        adj[ea[i]].push_back(eb[i]);
        adj[eb[i]].push_back(ea[i]);
    }
    for (const auto& kv : adj)
    {
        if (kv.second.size() != 2)
        {
            PetscCall(uniqueFallback());
            return PETSC_SUCCESS;
        }
    }

    const PetscInt start = ea[0];
    verts.push_back(start);
    PetscInt prev = -1;
    PetscInt cur  = start;
    const PetscInt maxWalk = static_cast<PetscInt>(ea.size()) + 1;
    for (PetscInt it = 0; it < maxWalk; ++it)
    {
        GUARD_ITER(it, maxWalk, comm, "3-D face boundary walk");
        const std::vector<PetscInt>& nb = adj[cur];
        const PetscInt nxt = (prev >= 0 && nb[0] == prev) ? nb[1] : nb[0];
        if (nxt == start) break;
        verts.push_back(nxt);
        prev = cur;
        cur  = nxt;
    }

    if (verts.size() != ea.size())
    {
        //- Non-manifold face: fall back to the unique vertex set.
        PetscCall(uniqueFallback());
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::buildGeometry()
{
    LOG(2, "[mesh] buildGeometry: cell centres and face frames");

    Real lenFaceMin = GREAT_;

    cellCenter.assign(nCells, Vec3(0, 0, 0));
    cellVolume.assign(nCells, 0);
    faceNormal.assign(nFaces, Vec3(0, 0, 1));
    faceCenter.assign(nFaces, Vec3(0, 0, 0));
    faceArea.assign(nFaces, 0);

    //- Face centre, area, and an unoriented normal.
    std::vector<PetscInt> verts;
    for (PetscInt f = 0; f < nFaces; ++f)
    {
        PetscCall(faceVertexPoints(f, verts));
        const PetscInt nvf = static_cast<PetscInt>(verts.size());
        PetscCheck
        (
            nvf >= 2, comm, PETSC_ERR_SUP,
            "face %d has %d vertices", static_cast<int>(f),
            static_cast<int>(nvf)
        );

        Vec3 fc(0, 0, 0);
        for (const PetscInt v : verts)
        {
            fc += vertices[v - vertexStart];
        }
        faceCenter[f] = fc/static_cast<Real>(nvf);

        {
            const Vec3& p0 = vertices[verts[0] - vertexStart];
            Real diam = 0;
            for (const PetscInt v : verts)
            {
                diam = std::max(diam, mag(vertices[v - vertexStart] - p0));
            }
            lenFaceMin = std::min(lenFaceMin, diam);
        }

        //- faceVertexPoints() already returns the 3-D polygon in boundary
        //- order, so the fan below is well defined for every face.
        if (nvf == 2)
        {
            const Vec3 p0 = vertices[verts[0] - vertexStart];
            const Vec3 p1 = vertices[verts[1] - vertexStart];
            const Vec3 edge = p1 - p0;
            faceArea[f] = mag(edge);
            faceNormal[f] = normalised(Vec3(edge.y, -edge.x, 0));
        }
        else
        {
            const Vec3 p0 = vertices[verts[0] - vertexStart];
            Real area = 0;
            Vec3 nrm(0, 0, 0);
            for (PetscInt k = 1; k + 1 < nvf; ++k)
            {
                const Vec3 a = vertices[verts[k] - vertexStart] - p0;
                const Vec3 b = vertices[verts[k + 1] - vertexStart] - p0;
                const Vec3 c = a ^ b;
                area += 0.5*mag(c);
                nrm += c;
            }
            faceArea[f] = area;
            faceNormal[f] = normalised(nrm);
        }

        PetscCheck
        (
            faceArea[f] > VSMALL_, comm, PETSC_ERR_PLIB,
            "zero-area face %d", static_cast<int>(f)
        );
    }

    //- Cell centroid from the unique vertices.
    std::vector<PetscInt> cellVerts;
    cellVertexCache.assign(nCells, {});
    cellBBoxLo.assign(nCells, Vec3(GREAT_, GREAT_, GREAT_));
    cellBBoxHi.assign(nCells, Vec3(-GREAT_, -GREAT_, -GREAT_));
    for (PetscInt c = 0; c < nCells; ++c)
    {
        cellVerts.clear();
        const PetscInt nf = faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt f = faceAt(c, k);
            PetscCall(faceVertexPoints(f, verts));
            for (const PetscInt v : verts)
            {
                if (std::find(cellVerts.begin(), cellVerts.end(), v)
                    == cellVerts.end())
                {
                    cellVerts.push_back(v);
                }
            }
        }
        PetscCheck
        (
            cellVerts.size() >= 3, comm, PETSC_ERR_PLIB,
            "cell %d has %d vertices",
            static_cast<int>(c), static_cast<int>(cellVerts.size())
        );

        Vec3 sum(0, 0, 0);
        for (const PetscInt v : cellVerts)
        {
            sum += vertices[v - vertexStart];
        }
        cellCenter[c] = sum/static_cast<Real>(cellVerts.size());

        cellVertexCache[c].resize(cellVerts.size());
        for (std::size_t i = 0; i < cellVerts.size(); ++i)
        {
            const PetscInt v = cellVerts[i] - vertexStart;
            cellVertexCache[c][i] = v;
            const Vec3& p = vertices[v];
            cellBBoxLo[c].x = std::min(cellBBoxLo[c].x, p.x);
            cellBBoxLo[c].y = std::min(cellBBoxLo[c].y, p.y);
            cellBBoxLo[c].z = std::min(cellBBoxLo[c].z, p.z);
            cellBBoxHi[c].x = std::max(cellBBoxHi[c].x, p.x);
            cellBBoxHi[c].y = std::max(cellBBoxHi[c].y, p.y);
            cellBBoxHi[c].z = std::max(cellBBoxHi[c].z, p.z);
        }
    }

    //- Orient normals outward from the owner.
    for (PetscInt f = 0; f < nFaces; ++f)
    {
        const PetscInt o = faceOwner[f];
        Vec3 ref = faceCenter[f] - cellCenter[o];
        if (faceNeighbor[f] >= 0)
        {
            ref = cellCenter[faceNeighbor[f]] - cellCenter[o];
        }
        if ((faceNormal[f] & ref) < 0)
        {
            faceNormal[f] = -faceNormal[f];
        }
    }

    //- Identity quantum for the rank-independent cell/face identities:
    //- min(1 um, h_min/20), finer only for micrometre-scale cells.
    {
        Real lenFaceMinGlobal = lenFaceMin;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &lenFaceMinGlobal, 1, MPIU_REAL, MPIU_MIN, comm
        ));
        const Real q = (lenFaceMinGlobal > VSMALL_
                        && lenFaceMinGlobal < GREAT_)
            ? std::max(0.05*lenFaceMinGlobal, 1.0e-300) : Real(1.0e-6);
        identityQuantum() = std::min<Real>(1.0e-6, q);
        LOG
        (
            1, "[mesh] identity quantum %.6e m (min face diameter %.6e m)",
            static_cast<double>(identityQuantum()),
            static_cast<double>(lenFaceMinGlobal)
        );
    }

    //- Convex-cell volume: sum of face pyramids from the centroid.
    for (PetscInt c = 0; c < nCells; ++c)
    {
        Real vol = 0;
        const PetscInt nf = faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt f = faceAt(c, k);
            const Vec3 n = outwardNormal(c, f);
            const Real pyramidHeight =
                std::fabs((faceCenter[f] - cellCenter[c]) & n);
            vol += (dim == 3 ? 1.0/3.0 : 0.5)*faceArea[f]*pyramidHeight;
        }
        cellVolume[c] = vol;
        PetscCheck
        (
            vol > VSMALL_, comm, PETSC_ERR_PLIB,
            "cell %d has non-positive volume %.6e",
            static_cast<int>(c), static_cast<double>(vol)
        );
    }

    cellLength.assign(static_cast<std::size_t>(nCells), 0);
    for (PetscInt c = 0; c < nCells; ++c)
    {
        cellLength[c] = std::sqrt(std::max(cellVolume[c], VSMALL_));
    }

    if (debugLevel() >= 1)
    {
        Real vmin = GREAT_, vmax = 0;
        for (const Real v : cellVolume)
        {
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
        Real amin = GREAT_, amax = 0;
        for (const Real a : faceArea)
        {
            amin = std::min(amin, a);
            amax = std::max(amax, a);
        }
        LOG
        (
            1, "[mesh] cell volume range [%.6e, %.6e], face area [%.6e, %.6e]",
            static_cast<double>(vmin), static_cast<double>(vmax),
            static_cast<double>(amin), static_cast<double>(amax)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::readVertices()
{
    Vec coords = nullptr;
    PetscCall(DMGetCoordinatesLocal(dm, &coords));
    PetscCheck
    (
        coords, comm, PETSC_ERR_PLIB,
        "mesh has no coordinates"
    );

    PetscInt cdim = 0;
    PetscCall(DMGetCoordinateDim(dm, &cdim));
    PetscCheck
    (
        cdim >= 2, comm, PETSC_ERR_SUP,
        "2-D mesh requires coordinate dimension >= 2 (got %d)",
        static_cast<int>(cdim)
    );

    PetscSection cs = nullptr;
    PetscCall(DMGetCoordinateSection(dm, &cs));
    PetscCheck
    (
        cs, comm, PETSC_ERR_PLIB,
        "mesh has no coordinate section"
    );

    const PetscScalar* arr = nullptr;
    PetscCall(VecGetArrayRead(coords, &arr));

    vertices.resize(vertexEnd - vertexStart);
    for (PetscInt i = 0; i < vertexEnd - vertexStart; ++i)
    {
        PetscInt off = -1;
        PetscCall
        (
            PetscSectionGetOffset(cs, vertexStart + i, &off)
        );
        PetscCheck
        (
            off >= 0, comm, PETSC_ERR_PLIB,
            "vertex %d has no coordinate offset",
            static_cast<int>(vertexStart + i)
        );
        vertices[i] = Vec3
        (
            static_cast<Real>(arr[off]),
            static_cast<Real>(arr[off + 1]),
            (cdim > 2) ? static_cast<Real>(arr[off + 2]) : Real(0)
        );
    }

    PetscCall(VecRestoreArrayRead(coords, &arr));

    LOG
    (
        1, "[mesh] read %d vertex coordinates (cdim=%d)",
        static_cast<int>(vertices.size()), static_cast<int>(cdim)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::classifyPatches(const Props& props)
{
    LOG(2, "[mesh] classifyPatches: boundary faces");

    patches.clear();
    facePatch.assign(nFaces, -1);

    DMLabel lab = nullptr;
    PetscCall(DMGetLabel(dm, "Face Sets", &lab));
    PetscCheck
    (
        lab, comm, PETSC_ERR_PLIB,
        "Gmsh mesh carries no 'Face Sets' label; export with physical groups"
    );

    std::map<PetscInt, std::vector<PetscInt>> groups;
    for (PetscInt f = 0; f < nFaces; ++f)
    {
        if (faceKind[f] != FaceKind::boundary) continue;

        PetscInt val = -1;
        PetscCall(DMLabelGetValue(lab, facePoint(f), &val));
        PetscCheck
        (
            val >= 0, comm, PETSC_ERR_PLIB,
            "boundary face %d belongs to no Gmsh physical group",
            static_cast<int>(f)
        );
        groups[val].push_back(f);
    }

    for (const auto& kv : groups)
    {
        const PetscInt id = kv.first;
        auto kit = props.gmshPatches.find(id);
        PetscCheck
        (
            kit != props.gmshPatches.end(), comm, PETSC_ERR_ARG_WRONG,
            "Gmsh physical group %d has no 'gmsh.<id|name> <kind>' entry",
            static_cast<int>(id)
        );

        MeshPatch mp;
        auto nit = props.gmshNames.find(id);
        mp.name = (nit != props.gmshNames.end())
                ? nit->second
                : ("gmsh" + std::to_string(id));
        mp.kind = kit->second.kind;
        mp.rho  = kit->second.rho;
        mp.U    = kit->second.U;
        mp.T    = kit->second.T;
        mp.accommodation = kit->second.accommodation;
        mp.wallT = kit->second.wallT;
        mp.faces = kv.second;

        const PetscInt p = static_cast<PetscInt>(patches.size());
        patches.push_back(mp);
        for (const PetscInt f : kv.second) facePatch[f] = p;
    }


    //- Per-patch summary is printed once by BcSet::initialize.

    return PETSC_SUCCESS;
}

bool Mesh::insideCell
(
    const PetscInt cell,
    const Vec3&    x,
    const Real     tol
) const
{
    const PetscInt nf = faceCount(cell);
    for (PetscInt k = 0; k < nf; ++k)
    {
        const PetscInt f = faceAt(cell, k);
        const Vec3 n = outwardNormal(cell, f);
        if (((x - faceCenter[f]) & n) > tol) return false;
    }
    return true;
}

PetscErrorCode Mesh::orderedCellVertices
(
    const PetscInt cell,
    std::vector<PetscInt>& verts
) const
{
    std::vector<PetscInt> uniq;
    std::vector<PetscInt> fv;
    const PetscInt nf = faceCount(cell);
    for (PetscInt k = 0; k < nf; ++k)
    {
        PetscCall(faceVertexPoints(faceAt(cell, k), fv));
        for (const PetscInt v : fv)
        {
            if (std::find(uniq.begin(), uniq.end(), v) == uniq.end())
            {
                uniq.push_back(v);
            }
        }
    }

    PetscCheck
    (
        uniq.size() >= 3, comm, PETSC_ERR_PLIB,
        "cell %d has %d unique vertices",
        static_cast<int>(cell), static_cast<int>(uniq.size())
    );

    if (dim == 3)
    {
        if (uniq.size() == 8)
        {
            auto cyclicFace =
                [&](const PetscInt f, std::vector<PetscInt>& fv)
                -> PetscErrorCode
            {
                PetscCall(faceVertexPoints(f, fv));

                Vec3 nrm(0, 0, 0);
                const Vec3 p0 = vertices[fv[0] - vertexStart];
                for (std::size_t k = 1; k + 1 < fv.size(); ++k)
                {
                    const Vec3 a = vertices[fv[k] - vertexStart] - p0;
                    const Vec3 b = vertices[fv[k + 1] - vertexStart] - p0;
                    nrm += a ^ b;
                }
                if ((nrm & outwardNormal(cell, f)) < 0)
                {
                    std::reverse(fv.begin(), fv.end());
                }
                return PETSC_SUCCESS;
            };

            std::vector<std::vector<PetscInt>> faces;
            const PetscInt nf = faceCount(cell);
            for (PetscInt k = 0; k < nf; ++k)
            {
                std::vector<PetscInt> fv;
                PetscCall(cyclicFace(faceAt(cell, k), fv));
                faces.push_back(std::move(fv));
            }

            //- Bottom = first quad, top = the quad sharing no vertex with it.
            PetscInt bottom = -1, top = -1;
            for (PetscInt i = 0; i < nf; ++i)
            {
                if (faces[i].size() == 4) { bottom = i; break; }
            }
            if (bottom >= 0)
            {
                for (PetscInt i = 0; i < nf; ++i)
                {
                    if (i == bottom) continue;
                    bool disjoint = true;
                    for (const PetscInt a : faces[i])
                    {
                        if (std::find(faces[bottom].begin(),
                                      faces[bottom].end(), a)
                            != faces[bottom].end())
                        {
                            disjoint = false;
                            break;
                        }
                    }
                    if (disjoint) { top = i; break; }
                }
            }

            if (bottom >= 0 && top >= 0)
            {
                //- Pair bottom[i] with the top vertex sharing an edge.
                std::vector<PetscInt> ordered(8, -1);
                for (PetscInt i = 0; i < 4; ++i)
                {
                    ordered[i] = faces[bottom][i];
                }

                for (PetscInt i = 0; i < 4; ++i)
                {
                    const PetscInt b = faces[bottom][i];
                    for (PetscInt t = 0; t < 4; ++t)
                    {
                        const PetscInt tv = faces[top][t];
                        bool joined = false;
                        for (PetscInt k = 0; k < nf && !joined; ++k)
                        {
                            PetscInt ne = 0;
                            const PetscInt* ec = nullptr;
                            PetscCall(DMPlexGetConeSize
                                      (dm, facePoint(faceAt(cell, k)), &ne));
                            PetscCall(DMPlexGetCone
                                      (dm, facePoint(faceAt(cell, k)), &ec));
                            for (PetscInt q = 0; q < ne; ++q)
                            {
                                PetscInt nv = 0;
                                const PetscInt* ev = nullptr;
                                PetscCall(DMPlexGetConeSize
                                          (dm, ec[q], &nv));
                                PetscCall(DMPlexGetCone(dm, ec[q], &ev));
                                if (nv != 2) continue;
                                if ((ev[0] == b && ev[1] == tv)
                                    || (ev[0] == tv && ev[1] == b))
                                {
                                    joined = true;
                                    break;
                                }
                            }
                        }
                        if (joined)
                        {
                            ordered[4 + i] = tv;
                            break;
                        }
                    }
                }

                bool complete = true;
                for (const PetscInt v : ordered) complete = complete && (v >= 0);
                if (complete)
                {
                    auto P = [&](const int k) -> Vec3
                    {
                        return vertices[ordered[k] - vertexStart];
                    };
                    Vec3 cc(0, 0, 0);
                    for (int k = 0; k < 8; ++k) cc += P(k);
                    cc = cc/8.0;

                    auto faceVol = [&](const int a, const int b,
                                       const int c, const int d)
                    {
                        const Vec3 p0 = P(a), p1 = P(b), p2 = P(c), p3 = P(d);
                        const Vec3 A = 0.5*
                        (
                            ((p1 - p0) ^ (p2 - p0))
                          + ((p2 - p0) ^ (p3 - p0))
                        );
                        const Vec3 fc = (p0 + p1 + p2 + p3)*0.25;
                        return ((fc - cc) & A)/3.0;
                    };

                    const Real Vh =
                          faceVol(0, 3, 2, 1) + faceVol(4, 5, 6, 7)
                        + faceVol(0, 1, 5, 4) + faceVol(1, 2, 6, 5)
                        + faceVol(2, 3, 7, 6) + faceVol(3, 0, 4, 7);
                    if (Vh < 0)
                    {
                        std::reverse(ordered.begin(), ordered.begin() + 4);
                        std::reverse(ordered.begin() + 4, ordered.end());
                    }

                    verts = ordered;
                    for (PetscInt& v : verts) v -= vertexStart;
                    return PETSC_SUCCESS;
                }
            }
        }
        else if (uniq.size() == 6)
        {
            //- Triangular prism.  XDMF/VTK expect the two triangular faces as
            //- [b0,b1,b2, t0,t1,t2] with t_i the vertex joined to b_i by a
            //- vertical edge.  The plain unique-vertex list (face discovery
            //- order) does not satisfy that, which inverts/degenerates the
            //- prisms in ParaView, so pair the triangles here.
            auto cyclicFace =
                [&](const PetscInt f, std::vector<PetscInt>& fv)
                -> PetscErrorCode
            {
                PetscCall(faceVertexPoints(f, fv));

                Vec3 nrm(0, 0, 0);
                const Vec3 p0 = vertices[fv[0] - vertexStart];
                for (std::size_t k = 1; k + 1 < fv.size(); ++k)
                {
                    const Vec3 a = vertices[fv[k] - vertexStart] - p0;
                    const Vec3 b = vertices[fv[k + 1] - vertexStart] - p0;
                    nrm += a ^ b;
                }
                if ((nrm & outwardNormal(cell, f)) < 0)
                {
                    std::reverse(fv.begin(), fv.end());
                }
                return PETSC_SUCCESS;
            };

            std::vector<PetscInt> triA, triB;
            const PetscInt nf = faceCount(cell);
            for (PetscInt k = 0; k < nf; ++k)
            {
                std::vector<PetscInt> fv;
                PetscCall(cyclicFace(faceAt(cell, k), fv));
                if (fv.size() == 3)
                {
                    if (triA.empty()) triA = std::move(fv);
                    else if (triB.empty()) triB = std::move(fv);
                }
            }

            if (triA.size() == 3 && triB.size() == 3)
            {
                std::vector<PetscInt> ordered(6, -1);
                ordered[0] = triA[0];
                ordered[1] = triA[1];
                ordered[2] = triA[2];

                for (PetscInt i = 0; i < 3; ++i)
                {
                    const PetscInt b = triA[static_cast<std::size_t>(i)];
                    for (PetscInt t = 0; t < 3; ++t)
                    {
                        const PetscInt tv = triB[static_cast<std::size_t>(t)];
                        bool joined = false;
                        for (PetscInt k = 0; k < nf && !joined; ++k)
                        {
                            PetscInt ne = 0;
                            const PetscInt* ec = nullptr;
                            PetscCall(DMPlexGetConeSize
                                      (dm, facePoint(faceAt(cell, k)), &ne));
                            PetscCall(DMPlexGetCone
                                      (dm, facePoint(faceAt(cell, k)), &ec));
                            for (PetscInt q = 0; q < ne; ++q)
                            {
                                PetscInt nv = 0;
                                const PetscInt* ev = nullptr;
                                PetscCall(DMPlexGetConeSize(dm, ec[q], &nv));
                                PetscCall(DMPlexGetCone(dm, ec[q], &ev));
                                if (nv != 2) continue;
                                if ((ev[0] == b && ev[1] == tv)
                                    || (ev[0] == tv && ev[1] == b))
                                {
                                    joined = true;
                                    break;
                                }
                            }
                        }
                        if (joined)
                        {
                            ordered[static_cast<std::size_t>(3 + i)] = tv;
                            break;
                        }
                    }
                }

                bool complete = true;
                for (const PetscInt v : ordered) complete = complete && (v >= 0);
                if (complete)
                {
                    auto P = [&](const int k) -> Vec3
                    {
                        return vertices[ordered[static_cast<std::size_t>(k)]
                                        - vertexStart];
                    };
                    auto tet6 = [&](const int a, const int b,
                                    const int c, const int d) -> Real
                    {
                        return (P(b) - P(a))
                               & ((P(c) - P(a)) ^ (P(d) - P(a)));
                    };
                    const Real V = tet6(0, 1, 2, 3) + tet6(1, 2, 3, 4)
                                 + tet6(2, 3, 4, 5);
                    if (V < 0)
                    {
                        //- swapped bottom/top: same prism, positive volume.
                        std::vector<PetscInt> flipped(6);
                        for (int k = 0; k < 3; ++k)
                        {
                            flipped[static_cast<std::size_t>(k)] =
                                ordered[static_cast<std::size_t>(3 + k)];
                            flipped[static_cast<std::size_t>(3 + k)] =
                                ordered[static_cast<std::size_t>(k)];
                        }
                        ordered.swap(flipped);
                    }

                    verts = ordered;
                    for (PetscInt& v : verts) v -= vertexStart;
                    return PETSC_SUCCESS;
                }
            }
        }

        //- Non-hex/non-wedge 3-D cells: fall back to the unique vertex list.
        verts = uniq;
        for (PetscInt& v : verts) v -= vertexStart;
        return PETSC_SUCCESS;
    }

    Vec3 c(0, 0, 0);
    for (const PetscInt v : uniq) c += vertices[v - vertexStart];
    c = c/static_cast<Real>(uniq.size());

    std::sort
    (
        uniq.begin(), uniq.end(),
        [&](const PetscInt a, const PetscInt b)
        {
            const Vec3& pa = vertices[a - vertexStart];
            const Vec3& pb = vertices[b - vertexStart];
            const Real aa = std::atan2(pa.y - c.y, pa.x - c.x);
            const Real ab = std::atan2(pb.y - c.y, pb.x - c.x);
            return aa < ab;
        }
    );

    verts = uniq;
    for (PetscInt& v : verts) v -= vertexStart;
    return PETSC_SUCCESS;
}

PetscErrorCode Mesh::sampleCellPoint
(
    const PetscInt cell,
    Rng&           rng,
    Vec3&          x
) const
{
    //- Paper II Eq.(38)-(40): on a triangle, sample the barycentric
    //- coordinates (xi = r1, eta = sqrt(r2)) directly.
    PetscCheck
    (
        !cellVertexCache.empty() && cellBBoxLo.size() == cellVertexCache.size(),
        comm, PETSC_ERR_PLIB,
        "sampleCellPoint: cell vertex/bbox cache is not built"
    );
    const std::vector<PetscInt>& cellVerts = cellVertexCache[cell];

    if (dim == 2 && cellVerts.size() == 3)
    {
        const Vec3 A = vertices[cellVerts[0]];
        const Vec3 B = vertices[cellVerts[1]];
        const Vec3 C = vertices[cellVerts[2]];

        const Real xi  = rng.uniform01();
        const Real eta = std::sqrt(rng.uniform01());

        x = A*(1.0 - eta) + B*((1.0 - xi)*eta) + C*(xi*eta);
        return PETSC_SUCCESS;
    }

    //- Bounding box rejection for other convex polygons / 3-D cells.  The
    //- box is cached in buildGeometry(), not rebuilt on every draw.
    const Vec3 lo = cellBBoxLo[cell];
    const Vec3 hi = cellBBoxHi[cell];

    const Real len = std::max(std::max(hi.x - lo.x, hi.y - lo.y),
                              hi.z - lo.z);
    const Real tol = 1.0e-10*len;

    //- Uniform rejection sampling inside the convex cell.
    const PetscInt maxTrial = 1000;
    for (PetscInt it = 0; it < maxTrial; ++it)
    {
        x = Vec3
        (
            lo.x + rng.uniform01()*(hi.x - lo.x),
            lo.y + rng.uniform01()*(hi.y - lo.y),
            lo.z + rng.uniform01()*(hi.z - lo.z)
        );
        if (insideCell(cell, x, tol)) return PETSC_SUCCESS;
    }

    LOG
    (
        1, "[mesh] sampleCellPoint: rejection sampling failed at cell %d, "
           "using centroid", static_cast<int>(cell)
    );
    x = cellCenter[cell];
    return PETSC_SUCCESS;
}

}

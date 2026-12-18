#include "infra/hdfSnapshot.H"

#include "core/logging.H"
#include "numerics/kineticModel.H"

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace wpd
{

namespace
{

//- Exact bit pattern of the three coordinates: shared vertices are written
//- once and identified across ranks by bitwise equality (identical double
//- values straight from the mesh file).
struct CoordKey
{
    std::array<unsigned long long, 3> bits;

    bool operator==(const CoordKey& o) const { return bits == o.bits; }
};

struct CoordKeyHash
{
    std::size_t operator()(const CoordKey& k) const
    {
        std::size_t h = std::hash<unsigned long long>()(k.bits[0]);
        for (int i = 1; i < 3; ++i)
        {
            h ^= std::hash<unsigned long long>()(k.bits[i])
               + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

CoordKey makeKey(const Vec3& p)
{
    CoordKey k;
    std::memcpy(&k.bits[0], &p.x, sizeof(double));
    std::memcpy(&k.bits[1], &p.y, sizeof(double));
    std::memcpy(&k.bits[2], &p.z, sizeof(double));
    return k;
}

//- XDMF topology name from the vertex count and dimension.  In 3-D only the
//- wedge (5-degree prisms) and hexahedron are supported; tetrahedra and
//- pyramids would need the same canonical ordering work in
//- Mesh::orderedCellVertices before they can be enabled.
const char* xdmfTopology(const PetscInt verticesPerCell, const PetscInt dim)
{
    if (dim == 2) return (verticesPerCell == 3) ? "Triangle" : "Quadrilateral";
    return (verticesPerCell == 6) ? "Wedge" : "Hexahedron";
}

//- Full-precision textual time so distinct snapshots never collapse onto the
//- same XDMF time value (17 significant digits round-trip every double).
std::string timeStamp(const double t)
{
    std::ostringstream os;
    os << std::setprecision(17) << t;
    return os.str();
}

std::string stripExtension(const std::string& name)
{
    std::filesystem::path p(name);
    p.replace_extension("");
    return p.string();
}

//- '<dir>/<stem>_<stamp>' -> '<dir>/<stem>'
std::string defaultCollectionStem(const std::string& file)
{
    const std::string bare = stripExtension(file);
    const std::size_t us = bare.rfind('_');
    if (us == std::string::npos) return bare;
    for (std::size_t i = us + 1; i < bare.size(); ++i)
    {
        if (bare[i] < '0' || bare[i] > '9') return bare;
    }
    return bare.substr(0, us);
}

void h5Abort(MPI_Comm comm, const char* what, const char* file, const int line)
{
    std::fprintf(stderr, "[hdf5] %s failed at %s:%d\n", what, file, line);
    std::fflush(stderr);
    MPI_Abort(comm, static_cast<int>(PETSC_ERR_FILE_WRITE));
}

template <typename T>
T h5Id
(
    const T          id,
    MPI_Comm         comm,
    const char*      what,
    const char*      file,
    const int        line
)
{
    if (id < 0) h5Abort(comm, what, file, line);
    return id;
}

#define WPD_H5CALL(call)                                                       \
    do                                                                         \
    {                                                                          \
        const herr_t _wpdH5 = (call);                                          \
        if (_wpdH5 < 0) h5Abort(mesh.comm, #call, __FILE__, __LINE__);         \
    } while (0)

}

HdfWriter::HdfWriter(const Mesh& meshIn, const GasModel& gasIn)
:
    mesh(meshIn),
    gas(gasIn)
{}

PetscInt HdfWriter::globalVerticesPerCell() const
{
    PetscInt localNpe = -1;
    bool localOk = true;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;

        std::vector<PetscInt> verts;
        if (mesh.orderedCellVertices(c, verts) != PETSC_SUCCESS)
        {
            localOk = false;
            break;
        }
        if (verts.empty())
        {
            localOk = false;
            break;
        }
        if (localNpe < 0) localNpe = static_cast<PetscInt>(verts.size());
        else if (localNpe != static_cast<PetscInt>(verts.size()))
        {
            localOk = false;
            break;
        }
    }
    PetscInt bad = localOk ? 0 : 1;
    PetscInt badTotal = 0;
    MPI_Allreduce(&bad, &badTotal, 1, MPIU_INT, MPI_SUM, mesh.comm);
    if (badTotal > 0) return -1;

    const PetscInt sentinel = std::numeric_limits<PetscInt>::max();
    PetscInt lo = (localNpe < 0) ? sentinel : localNpe;
    PetscInt hi = (localNpe < 0) ? -1 : localNpe;
    MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPIU_INT, MPI_MIN, mesh.comm);
    MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPIU_INT, MPI_MAX, mesh.comm);

    if (hi < 0 || lo != hi) return -1;
    return hi;
}

bool HdfWriter::supported() const
{
    const PetscInt verticesPerCell = globalVerticesPerCell();
    if (verticesPerCell < 0) return false;

    if (mesh.dim == 2) return verticesPerCell == 3 || verticesPerCell == 4;
    //- 3-D: wedge (5-degree prisms) and hexahedron.
    return verticesPerCell == 6 || verticesPerCell == 8;
}

PetscErrorCode HdfWriter::write
(
    const std::string&                  filename,
    const std::vector<ConservedState>&            src,
    double                              time,
    PetscBool                           useDouble,
    PetscInt                            deflate,
    const std::vector<WallProps::Data>& wall,
    const std::vector<ConservedState>*            waveMoments,
    const std::vector<ConservedState>*            particleMoments,
    const std::vector<PetscInt>*        cellRank,
    const std::string*                  collectionStem
) const
{
    namespace fs = std::filesystem;

    const PetscInt verticesPerCell = globalVerticesPerCell();
    PetscCheck
    (
        verticesPerCell > 0, mesh.comm, PETSC_ERR_SUP,
        "HDF5 writer needs one cell shape per grid"
    );

    const int rank   = static_cast<int>(PetscGlobalRank);
    const int nRanks = static_cast<int>(PetscGlobalSize);
    const hid_t htype = useDouble ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
    const bool haveExtra = (waveMoments != nullptr && particleMoments != nullptr
                            && cellRank != nullptr);

    //- Owned cells: ordered vertices, VTK type, cell centroid and the six
    //- output fields.  The centroid makes the HDF5 self-sufficient for the
    //- Python post-processing.
    std::vector<std::vector<PetscInt>> cells;
    std::vector<double> centers;               // 3 values per cell
    std::vector<double> field;                 // 6 values per cell
    std::vector<double> waveField;             // 5 values per cell (audit)
    std::vector<double> partField;             // 5 values per cell (audit)
    std::vector<PetscInt> rankField;           // 1 value per cell (audit)
    std::vector<PetscInt> uniq;                // mesh vertex ids, first seen
    std::unordered_map<PetscInt, int> v2u;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;

        std::vector<PetscInt> verts;
        PetscCall(mesh.orderedCellVertices(c, verts));
        PetscCheck
        (
            static_cast<PetscInt>(verts.size()) == verticesPerCell,
            mesh.comm, PETSC_ERR_SUP,
            "HDF5 writer needs one cell shape per grid"
        );

        for (const PetscInt v : verts)
        {
            if (v2u.emplace(v, static_cast<int>(uniq.size())).second)
            {
                uniq.push_back(v);
            }
        }
        cells.push_back(std::move(verts));

        const Vec3& cc = mesh.cellCenter[c];
        centers.push_back(cc.x);
        centers.push_back(cc.y);
        centers.push_back(cc.z);

        const ConservedState& w = src[c];
        Real rho = 0, u = 0, vv = 0, ww = 0, T = 0;
        PrimitiveState p;
        if (conservedToPrimitive(w, gas, p))
        {
            rho = p.rho;
            u = p.U.x;
            vv = p.U.y;
            ww = p.U.z;
            T = p.T;
        }
        field.push_back(static_cast<double>(rho));
        field.push_back(static_cast<double>(u));
        field.push_back(static_cast<double>(vv));
        field.push_back(static_cast<double>(ww));
        field.push_back(static_cast<double>(T));
        field.push_back(static_cast<double>(rho*gas.R*T));

        //- Audit fields: the wave and particle moments of the same cell
        //- (U_W = U - U_P; both are written as five primitives each) and the
        //- owning rank.
        if (haveExtra)
        {
            const auto put5 = [this](const ConservedState& conservedState, std::vector<double>& out)
            {
                PrimitiveState q;
                if (conservedToPrimitive(conservedState, gas, q))
                {
                    out.push_back(static_cast<double>(q.rho));
                    out.push_back(static_cast<double>(q.U.x));
                    out.push_back(static_cast<double>(q.U.y));
                    out.push_back(static_cast<double>(q.U.z));
                    out.push_back(static_cast<double>(q.T));
                }
                else
                {
                    out.insert(out.end(), {0.0, 0.0, 0.0, 0.0, 0.0});
                }
            };            put5((*waveMoments)[c], waveField);
            put5((*particleMoments)[c], partField);
            rankField.push_back((*cellRank)[c]);
        }
    }

    const PetscInt nLocalCells = static_cast<PetscInt>(cells.size());
    const PetscInt nLocalU     = static_cast<PetscInt>(uniq.size());

    //- Global cell numbering: contiguous blocks per rank.
    std::vector<PetscInt> cellCounts(static_cast<std::size_t>(nRanks), 0);
    PetscCallMPI(MPI_Allgather
    (
        &nLocalCells, 1, MPIU_INT,
        cellCounts.data(), 1, MPIU_INT, mesh.comm
    ));

    std::vector<PetscInt> cellOffset(static_cast<std::size_t>(nRanks), 0);
    PetscInt nCellsTotal = 0;
    for (int r = 0; r < nRanks; ++r)
    {
        cellOffset[static_cast<std::size_t>(r)] = nCellsTotal;
        nCellsTotal += cellCounts[static_cast<std::size_t>(r)];
    }
    const PetscInt myCellOffset = cellOffset[static_cast<std::size_t>(rank)];

    //- Global node numbering.  Rank 0 walks the ranks in order and hands out
    //- ids to previously unseen coordinates, so every rank owns one contiguous
    //- id block and its points can be written with a single hyperslab.
    std::vector<PetscInt> uCounts(static_cast<std::size_t>(nRanks), 0);
    PetscCallMPI(MPI_Allgather
    (
        &nLocalU, 1, MPIU_INT,
        uCounts.data(), 1, MPIU_INT, mesh.comm
    ));

    std::vector<PetscInt> uOffset(static_cast<std::size_t>(nRanks), 0);
    PetscInt nUTotal = 0;
    for (int r = 0; r < nRanks; ++r)
    {
        uOffset[static_cast<std::size_t>(r)] = nUTotal;
        nUTotal += uCounts[static_cast<std::size_t>(r)];
    }

    PetscCheck
    (
        static_cast<std::uint64_t>(3)*static_cast<std::uint64_t>(nLocalU)
        <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()),
        mesh.comm, PETSC_ERR_MEM,
        "too many local nodes for one MPI_Gatherv call (%d)",
        static_cast<int>(nLocalU)
    );
    std::vector<double> localCoords(static_cast<std::size_t>(3*nLocalU));
    for (PetscInt i = 0; i < nLocalU; ++i)
    {
        const Vec3& p = mesh.vertices[uniq[static_cast<std::size_t>(i)]];
        localCoords[static_cast<std::size_t>(3*i + 0)] = p.x;
        localCoords[static_cast<std::size_t>(3*i + 1)] = p.y;
        localCoords[static_cast<std::size_t>(3*i + 2)] = p.z;
    }

    PetscCheck
    (
        static_cast<std::uint64_t>(3)*static_cast<std::uint64_t>(nUTotal)
        <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()),
        mesh.comm, PETSC_ERR_MEM,
        "too many total nodes for one MPI_Gatherv call (%d)",
        static_cast<int>(nUTotal)
    );
    std::vector<int> uCountsInt(static_cast<std::size_t>(nRanks));
    std::vector<int> uOffsetInt(static_cast<std::size_t>(nRanks));
    for (int r = 0; r < nRanks; ++r)
    {
        uCountsInt[static_cast<std::size_t>(r)] =
            static_cast<int>(uCounts[static_cast<std::size_t>(r)]);
        uOffsetInt[static_cast<std::size_t>(r)] =
            static_cast<int>(uOffset[static_cast<std::size_t>(r)]);
    }

    std::vector<double> allCoords;
    std::vector<PetscInt> gidAll;               // rank-0 only
    std::vector<PetscInt> nodeBase(static_cast<std::size_t>(nRanks), 0);
    std::vector<PetscInt> nodeCount(static_cast<std::size_t>(nRanks), 0);
    PetscInt nNodesTotal = 0;

    if (rank == 0)
    {
        allCoords.resize(static_cast<std::size_t>(3*nUTotal));

        std::vector<int> counts3(static_cast<std::size_t>(nRanks));
        std::vector<int> displs3(static_cast<std::size_t>(nRanks));
        for (int r = 0; r < nRanks; ++r)
        {
            counts3[static_cast<std::size_t>(r)] =
                3*uCountsInt[static_cast<std::size_t>(r)];
            displs3[static_cast<std::size_t>(r)] =
                3*uOffsetInt[static_cast<std::size_t>(r)];
        }

        PetscCallMPI(MPI_Gatherv
        (
            localCoords.data(), static_cast<int>(3*nLocalU), MPI_DOUBLE,
            allCoords.data(), counts3.data(), displs3.data(), MPI_DOUBLE,
            0, mesh.comm
        ));

        gidAll.resize(static_cast<std::size_t>(nUTotal));
        std::unordered_map<CoordKey, PetscInt, CoordKeyHash> seen;
        seen.reserve(static_cast<std::size_t>(nUTotal));

        PetscInt next = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            nodeBase[static_cast<std::size_t>(r)] = next;
            for (int k = 0; k < uCountsInt[static_cast<std::size_t>(r)]; ++k)
            {
                const std::size_t pos =
                    static_cast<std::size_t>(uOffsetInt[static_cast<std::size_t>(r)] + k);
                Vec3 p;
                p.x = allCoords[3*pos + 0];
                p.y = allCoords[3*pos + 1];
                p.z = allCoords[3*pos + 2];

                const auto ins = seen.emplace(makeKey(p), next);
                if (ins.second) ++next;
                gidAll[pos] = ins.first->second;
            }
            nodeCount[static_cast<std::size_t>(r)] =
                next - nodeBase[static_cast<std::size_t>(r)];
        }
        nNodesTotal = next;
    }
    else
    {
        PetscCallMPI(MPI_Gatherv
        (
            localCoords.data(), static_cast<int>(3*nLocalU), MPI_DOUBLE,
            nullptr, nullptr, nullptr, MPI_DOUBLE, 0, mesh.comm
        ));
    }

    std::vector<PetscInt> myGid(static_cast<std::size_t>(nLocalU), 0);
    PetscCallMPI(MPI_Scatterv
    (
        rank == 0 ? gidAll.data() : nullptr, uCountsInt.data(), uOffsetInt.data(),
        MPIU_INT, myGid.data(), static_cast<int>(nLocalU), MPIU_INT, 0, mesh.comm
    ));

    PetscCallMPI(MPI_Bcast(&nNodesTotal, 1, MPIU_INT, 0, mesh.comm));
    PetscCallMPI(MPI_Bcast(nodeBase.data(), nRanks, MPIU_INT, 0, mesh.comm));
    PetscCallMPI(MPI_Bcast(nodeCount.data(), nRanks, MPIU_INT, 0, mesh.comm));
    PetscCallMPI(MPI_Bcast(&nCellsTotal, 1, MPIU_INT, 0, mesh.comm));

    //- Parallel HDF5 file: every rank writes only its own hyperslabs.  Write
    //- to a temporary name and rename atomically after closing so a failure
    //- cannot leave a half-written snapshot under the final name.
    std::error_code ec;
    const fs::path path(filename);
    fs::path tmpPath = path;
    tmpPath += ".tmp";
    if (path.has_parent_path())
    {
        fs::create_directories(path.parent_path(), ec);
        PetscCheck
        (
            !ec, mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot create output directory '%s': %s",
            path.parent_path().string().c_str(), ec.message().c_str()
        );
    }

    const hid_t fapl = h5Id
    (
        H5Pcreate(H5P_FILE_ACCESS), mesh.comm, "H5Pcreate", __FILE__, __LINE__
    );
    WPD_H5CALL(H5Pset_fapl_mpio(fapl, mesh.comm, MPI_INFO_NULL));

    const hid_t file = h5Id
    (
        H5Fcreate(tmpPath.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl),
        mesh.comm, "H5Fcreate", __FILE__, __LINE__
    );

    const hid_t dxpl = h5Id
    (
        H5Pcreate(H5P_DATASET_XFER), mesh.comm, "H5Pcreate", __FILE__, __LINE__
    );
    WPD_H5CALL(H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_COLLECTIVE));

    //- Groups are created collectively by every rank (parallel HDF5 metadata
    //- operations must be called by the whole communicator).
    const hid_t grpPoints = h5Id
    (
        H5Gcreate2(file, "/Points", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        mesh.comm, "H5Gcreate2", __FILE__, __LINE__
    );
    const hid_t grpCells = h5Id
    (
        H5Gcreate2(file, "/Cells", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        mesh.comm, "H5Gcreate2", __FILE__, __LINE__
    );
    const hid_t grpFields = h5Id
    (
        H5Gcreate2(file, "/Fields", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        mesh.comm, "H5Gcreate2", __FILE__, __LINE__
    );

    auto makeSpace = [&](const hsize_t* dims, const int nd)
    {
        return h5Id
        (
            H5Screate_simple(nd, dims, nullptr),
            mesh.comm, "H5Screate_simple", __FILE__, __LINE__
        );
    };

    auto createSet = [&](const char* name, const hid_t type, const int nd,
                         const hsize_t* dims, const hsize_t* chunkDims,
                         hid_t& out) -> PetscErrorCode
    {
        const hid_t space = makeSpace(dims, nd);
        hid_t dcpl = H5P_DEFAULT;
        if (deflate > 0 && chunkDims != nullptr)
        {
            dcpl = h5Id
            (
                H5Pcreate(H5P_DATASET_CREATE),
                mesh.comm, "H5Pcreate", __FILE__, __LINE__
            );
            WPD_H5CALL(H5Pset_chunk(dcpl, nd, chunkDims));
            WPD_H5CALL(H5Pset_deflate(dcpl, static_cast<unsigned>(deflate)));
        }
        const hid_t set = h5Id
        (
            H5Dcreate2(file, name, type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT),
            mesh.comm, "H5Dcreate2", __FILE__, __LINE__
        );
        if (dcpl != H5P_DEFAULT) WPD_H5CALL(H5Pclose(dcpl));
        WPD_H5CALL(H5Sclose(space));
        out = set;
        return PETSC_SUCCESS;
    };

    auto writeSlab = [&](const hid_t set, const hid_t type, const int nd,
                         const hsize_t* start, const hsize_t* count,
                         const void* buf)
    {
        const hid_t fspace = h5Id
        (
            H5Dget_space(set), mesh.comm, "H5Dget_space", __FILE__, __LINE__
        );
        hid_t mspace = -1;
        if (count[0] == 0)
        {
            //- Collective transfer: every rank must issue the call, so empty
            //- ranks contribute a null selection instead of skipping it.
            WPD_H5CALL(H5Sselect_none(fspace));
            mspace = h5Id
            (
                H5Screate(H5S_NULL), mesh.comm, "H5Screate", __FILE__, __LINE__
            );
        }
        else
        {
            WPD_H5CALL(H5Sselect_hyperslab
            (
                fspace, H5S_SELECT_SET, start, nullptr, count, nullptr
            ));
            mspace = makeSpace(count, nd);
        }
        WPD_H5CALL(H5Dwrite(set, type, mspace, fspace, dxpl, buf));
        WPD_H5CALL(H5Sclose(mspace));
        WPD_H5CALL(H5Sclose(fspace));
    };

    //- Nodes: rank 0 lists them in rank order, each rank owns a contiguous run.
    {
        const hsize_t dims[2] =
        {
            static_cast<hsize_t>(nNodesTotal), 3
        };
        const hsize_t chunk[2] =
        {
            std::min<hsize_t>(static_cast<hsize_t>(nNodesTotal)
                              ? static_cast<hsize_t>(nNodesTotal) : 1, 65536), 3
        };
        hid_t set = -1;
        PetscCall(createSet("/Points/XYZ", htype, 2, dims, chunk, set));

        const PetscInt myBase  = nodeBase[static_cast<std::size_t>(rank)];
        const PetscInt myCount = nodeCount[static_cast<std::size_t>(rank)];

        std::vector<double> buf(static_cast<std::size_t>(3*myCount));
        if (myCount > 0)
        {
            //- The ids handed out to this rank are strictly increasing, so the
            //- owned nodes form one contiguous slab.
            PetscInt k = 0;
            for (PetscInt i = 0; i < nLocalU; ++i)
            {
                const PetscInt g = myGid[static_cast<std::size_t>(i)];
                if (g < myBase || g >= myBase + myCount) continue;
                const Vec3& p = mesh.vertices[uniq[static_cast<std::size_t>(i)]];
                buf[static_cast<std::size_t>(3*k + 0)] = p.x;
                buf[static_cast<std::size_t>(3*k + 1)] = p.y;
                buf[static_cast<std::size_t>(3*k + 2)] = p.z;
                ++k;
            }
            PetscCheck
            (
                k == myCount, mesh.comm, PETSC_ERR_PLIB,
                "HDF5 node slab mismatch (%d vs %d)",
                static_cast<int>(k), static_cast<int>(myCount)
            );
        }

        const hsize_t start[2] = {static_cast<hsize_t>(myBase), 0};
        const hsize_t count[2] = {static_cast<hsize_t>(myCount), 3};
        std::vector<float> tmp;
        const void* ptr = nullptr;
        if (useDouble)
        {
            ptr = static_cast<const void*>(buf.data());
        }
        else if (myCount > 0)
        {
            tmp.assign(buf.begin(), buf.end());
            ptr = static_cast<const void*>(tmp.data());
        }
        writeSlab(set, htype, 2, start, count, ptr);
        WPD_H5CALL(H5Dclose(set));
    }

    //- Cells: connectivity and the six fields.  The cell type is not stored:
    //- the XDMF topology element already names it, so nothing reads a
    //- per-cell type array.
    {
        const hsize_t cdims[2] =
        {
            static_cast<hsize_t>(nCellsTotal), static_cast<hsize_t>(verticesPerCell)
        };
        const hsize_t cchunk[2] =
        {
            std::min<hsize_t>(static_cast<hsize_t>(nCellsTotal)
                              ? static_cast<hsize_t>(nCellsTotal) : 1, 65536),
            static_cast<hsize_t>(verticesPerCell)
        };
        hid_t setConn = -1;
        PetscCall(createSet
        (
            "/Cells/Connectivity", H5T_NATIVE_INT32, 2, cdims, cchunk, setConn
        ));

        const hsize_t tdims[1] = {static_cast<hsize_t>(nCellsTotal)};
        const hsize_t tchunk[1] =
        {
            std::min<hsize_t>(static_cast<hsize_t>(nCellsTotal)
                              ? static_cast<hsize_t>(nCellsTotal) : 1, 65536)
        };

        const char* names[6] = {"rho", "u", "v", "w", "T", "p"};
        hid_t sets[6] = {0, 0, 0, 0, 0, 0};
        for (int f = 0; f < 6; ++f)
        {
            PetscCall(createSet
            (
                (std::string("/Fields/") + names[f]).c_str(),
                htype, 1, tdims, tchunk, sets[f]
            ));
        }
        std::vector<int32_t> conn
        (
            static_cast<std::size_t>(nLocalCells*verticesPerCell)
        );
        std::vector<double> fbuf(static_cast<std::size_t>(nLocalCells));

        for (PetscInt i = 0; i < nLocalCells; ++i)
        {
            const auto& verts = cells[static_cast<std::size_t>(i)];
            for (PetscInt k = 0; k < verticesPerCell; ++k)
            {
                const int u = v2u.at(verts[static_cast<std::size_t>(k)]);
                conn[static_cast<std::size_t>(i*verticesPerCell + k)] =
                    myGid[static_cast<std::size_t>(u)];
            }
        }

        const hsize_t cstart[2] = {static_cast<hsize_t>(myCellOffset), 0};
        const hsize_t ccount[2] =
        {
            static_cast<hsize_t>(nLocalCells), static_cast<hsize_t>(verticesPerCell)
        };
        writeSlab(setConn, H5T_NATIVE_INT32, 2, cstart, ccount, conn.data());

        const hsize_t tstart[1] = {static_cast<hsize_t>(myCellOffset)};
        const hsize_t tcount[1] = {static_cast<hsize_t>(nLocalCells)};

        for (int f = 0; f < 6; ++f)
        {
            for (PetscInt i = 0; i < nLocalCells; ++i)
            {
                fbuf[static_cast<std::size_t>(i)] =
                    field[static_cast<std::size_t>(6*i + f)];
            }
            std::vector<float> tmp;
            const void* ptr = nullptr;
            if (useDouble)
            {
                ptr = static_cast<const void*>(fbuf.data());
            }
            else if (nLocalCells > 0)
            {
                tmp.assign(fbuf.begin(), fbuf.end());
                ptr = static_cast<const void*>(tmp.data());
            }
            writeSlab(sets[f], htype, 1, tstart, tcount, ptr);
        }

        //- Audit fields (auditBadCells runs): U_W, U_P primitives and the
        //- owning rank of every cell.  Written with the same hyperslab
        //- pattern as the six main fields.
        if (haveExtra)
        {
            //- Slab writer for one per-cell double field; the dataset must
            //- already be created (PetscCall cannot cross the lambda).
            auto writeCellDoubles = [&](hid_t s,
                                        const std::vector<double>& vals)
            {
                std::vector<double> fb(static_cast<std::size_t>(nLocalCells));
                for (PetscInt i = 0; i < nLocalCells; ++i)
                {
                    fb[static_cast<std::size_t>(i)] =
                        vals[static_cast<std::size_t>(i)];
                }
                std::vector<float> tmp;
                const void* ptr = nullptr;
                if (useDouble)
                {
                    ptr = static_cast<const void*>(fb.data());
                }
                else if (nLocalCells > 0)
                {
                    tmp.assign(fb.begin(), fb.end());
                    ptr = static_cast<const void*>(tmp.data());
                }
                writeSlab(s, htype, 1, tstart, tcount, ptr);
            };

            const char* wnames[5] = {"rhoW", "uW", "vW", "wW", "TW"};
            const char* pnames[5] = {"rhoP", "uP", "vP", "wP", "TP"};
            for (int f = 0; f < 5; ++f)
            {
                //- waveField/partField hold 5 values per cell, already in
                //- dataset order: strip the interleave into one field.
                std::vector<double> col(static_cast<std::size_t>(nLocalCells));
                for (PetscInt i = 0; i < nLocalCells; ++i)
                {
                    col[static_cast<std::size_t>(i)] =
                        waveField[static_cast<std::size_t>(5*i + f)];
                }
                hid_t s = -1;
                PetscCall(createSet
                (
                    (std::string("/Fields/") + wnames[f]).c_str(),
                    htype, 1, tdims, tchunk, s
                ));
                writeCellDoubles(s, col);
                WPD_H5CALL(H5Dclose(s));

                for (PetscInt i = 0; i < nLocalCells; ++i)
                {
                    col[static_cast<std::size_t>(i)] =
                        partField[static_cast<std::size_t>(5*i + f)];
                }
                PetscCall(createSet
                (
                    (std::string("/Fields/") + pnames[f]).c_str(),
                    htype, 1, tdims, tchunk, s
                ));
                writeCellDoubles(s, col);
                WPD_H5CALL(H5Dclose(s));
            }

            hid_t sRank = -1;
            PetscCall(createSet
            (
                "/Fields/rank", H5T_NATIVE_INT32, 1, tdims, tchunk, sRank
            ));
            std::vector<int32_t> rb(static_cast<std::size_t>(nLocalCells));
            for (PetscInt i = 0; i < nLocalCells; ++i)
            {
                rb[static_cast<std::size_t>(i)] = static_cast<int32_t>(
                    rankField[static_cast<std::size_t>(i)]);
            }
            writeSlab(sRank, H5T_NATIVE_INT32, 1, tstart, tcount, rb.data());
            WPD_H5CALL(H5Dclose(sRank));
        }

        //- Cell centroids (N x 3), always float64: the Python post-processing
        //- matches these against mesh-derived centroids with tight tolerances
        //- (e.g. 5e-13 m in the axis/ring grouping), which float32 would break.
        //- The fields may still be compressed to float32.
        {
            const hsize_t ccdims[2] =
            {
                static_cast<hsize_t>(nCellsTotal), 3
            };
            const hsize_t ccchunk[2] =
            {
                std::min<hsize_t>(static_cast<hsize_t>(nCellsTotal)
                                  ? static_cast<hsize_t>(nCellsTotal) : 1, 65536), 3
            };
            hid_t setCC = -1;
            PetscCall(createSet
            (
                "/Cells/Centers", H5T_NATIVE_DOUBLE, 2, ccdims, ccchunk, setCC
            ));
            const void* ptr = (nLocalCells > 0)
                ? static_cast<const void*>(centers.data()) : nullptr;
            const hsize_t ccstart[2] = {static_cast<hsize_t>(myCellOffset), 0};
            const hsize_t cccount[2] =
            {
                static_cast<hsize_t>(nLocalCells), 3
            };
            writeSlab(setCC, H5T_NATIVE_DOUBLE, 2, ccstart, cccount, ptr);
            WPD_H5CALL(H5Dclose(setCC));
        }

        //- /Info/dim and /Info/npe for readers of cell layout and topology.
        {
            const hid_t grpInfo = h5Id
            (
                H5Gcreate2(file, "/Info", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                mesh.comm, "H5Gcreate2", __FILE__, __LINE__
            );
            const hsize_t one[1] = {1};
            hid_t setDim = -1;
            PetscCall(createSet
            (
                "/Info/dim", H5T_NATIVE_INT32, 1, one, nullptr, setDim
            ));
            const int32_t vDim = static_cast<int32_t>(mesh.dim);
            const hsize_t istart[1] = {0};
            const hsize_t icount[1] = {1};
            writeSlab(setDim, H5T_NATIVE_INT32, 1, istart, icount, &vDim);
            WPD_H5CALL(H5Dclose(setDim));
            hid_t setVerticesPerCell = -1;
            PetscCall(createSet
            (
                "/Info/npe", H5T_NATIVE_INT32, 1, one, nullptr, setVerticesPerCell
            ));
            const int32_t vVerticesPerCell = static_cast<int32_t>(verticesPerCell);
            writeSlab(setVerticesPerCell, H5T_NATIVE_INT32, 1, istart, icount, &vVerticesPerCell);
            WPD_H5CALL(H5Dclose(setVerticesPerCell));
            WPD_H5CALL(H5Gclose(grpInfo));
        }

        WPD_H5CALL(H5Dclose(setConn));
        for (int f = 0; f < 6; ++f) WPD_H5CALL(H5Dclose(sets[f]));
    }

    //- Wall-face diagnostics as /Wall/data (Nwall x 26), written rank-locally.
    //- Columns follow tools/wpd_io.py; the last three store wall ghost/slip
    //- velocity uGx,uGy,uGz.
    {
        constexpr int nWallCols = 26;
        PetscCall(WallProps::checkAdmission(mesh.comm, PetscGlobalRank, wall));
        std::vector<double> wlocal;
        wlocal.reserve(wall.size()*nWallCols);
        for (const WallProps::Data& d : wall)
        {
            wlocal.push_back(d.center.x);
            wlocal.push_back(d.center.y);
            wlocal.push_back(d.center.z);
            wlocal.push_back(d.normal.x);
            wlocal.push_back(d.normal.y);
            wlocal.push_back(d.normal.z);
            wlocal.push_back(d.polarAngle);
            wlocal.push_back(d.area);
            wlocal.push_back(d.p);
            wlocal.push_back(d.tau.x);
            wlocal.push_back(d.tau.y);
            wlocal.push_back(d.tau.z);
            wlocal.push_back(mag(d.tau));
            wlocal.push_back(d.q);
            wlocal.push_back(d.Tw);
            wlocal.push_back(d.Tghost);
            wlocal.push_back(d.rhoGhost);
            wlocal.push_back(d.Ughost.x);
            wlocal.push_back(d.Ughost.y);
            wlocal.push_back(d.Ughost.z);
            wlocal.push_back(d.eta);
            wlocal.push_back(d.a0);
            wlocal.push_back(d.normalHeight);
            wlocal.push_back(d.aspectRatio);
            wlocal.push_back(d.wallMeanFreePath);
            wlocal.push_back(d.radiusOverMeanFreePath);
        }

        const PetscInt nLocalW =
            static_cast<PetscInt>(wlocal.size()/nWallCols);
        PetscInt nWallTotal = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &nLocalW, &nWallTotal, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));

        if (nWallTotal > 0)
        {
            std::vector<PetscInt> wcounts(static_cast<std::size_t>(nRanks), 0);
            PetscCallMPI(MPI_Allgather
            (
                &nLocalW, 1, MPIU_INT,
                wcounts.data(), 1, MPIU_INT, mesh.comm
            ));
            PetscInt myWallOffset = 0;
            for (int r = 0; r < rank; ++r)
            {
                myWallOffset += wcounts[static_cast<std::size_t>(r)];
            }

            const hid_t grpWall = h5Id
            (
                H5Gcreate2(file, "/Wall", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                mesh.comm, "H5Gcreate2", __FILE__, __LINE__
            );
            const hsize_t wdims[2] =
            {
                static_cast<hsize_t>(nWallTotal),
                static_cast<hsize_t>(nWallCols)
            };
            const hsize_t wchunk[2] =
            {
                std::min<hsize_t>(static_cast<hsize_t>(nWallTotal), 65536),
                static_cast<hsize_t>(nWallCols)
            };
            hid_t setWall = -1;
            PetscCall(createSet
            (
                "/Wall/data", htype, 2, wdims, wchunk, setWall
            ));
            std::vector<float> tmp;
            const void* ptr = nullptr;
            if (useDouble)
            {
                ptr = static_cast<const void*>(wlocal.data());
            }
            else if (nLocalW > 0)
            {
                tmp.assign(wlocal.begin(), wlocal.end());
                ptr = static_cast<const void*>(tmp.data());
            }
            const hsize_t wstart[2] =
            {
                static_cast<hsize_t>(myWallOffset), 0
            };
            const hsize_t wcount[2] =
            {
                static_cast<hsize_t>(nLocalW),
                static_cast<hsize_t>(nWallCols)
            };
            writeSlab(setWall, htype, 2, wstart, wcount, ptr);
            WPD_H5CALL(H5Dclose(setWall));
            WPD_H5CALL(H5Gclose(grpWall));
        }
    }

    WPD_H5CALL(H5Pclose(dxpl));
    WPD_H5CALL(H5Gclose(grpPoints));
    WPD_H5CALL(H5Gclose(grpCells));
    WPD_H5CALL(H5Gclose(grpFields));
    WPD_H5CALL(H5Fclose(file));
    WPD_H5CALL(H5Pclose(fapl));

    PetscCallMPI(MPI_Barrier(mesh.comm));
    int renameOk = 1;
    if (rank == 0)
    {
        fs::rename(tmpPath, path, ec);
        if (ec) renameOk = 0;
    }
    PetscCallMPI(MPI_Bcast(&renameOk, 1, MPI_INT, 0, mesh.comm));
    if (!renameOk)
    {
        h5Abort(mesh.comm, "rename HDF5 snapshot", __FILE__, __LINE__);
    }

    //- Rank 0 appends this snapshot to the collection index and rewrites the
    //- XDMF file that ParaView opens.  Both are written through temporary
    //- files and renamed atomically.
    int indexOk = 1;
    if (rank == 0)
    {
        const std::string base =
            collectionStem ? *collectionStem : defaultCollectionStem(filename);
        const std::string indexPath = base + ".index";

        //- Drop any earlier record of the same snapshot file (re-runs must not
        //- pile up duplicate entries in the collection) and append this one.
        //- Also drop any record carrying this time: two grids at the same XDMF
        //- time are collapsed by ParaView into an empty dataset, so the index
        //- must keep one grid per distinct time.
        std::vector<std::array<std::string, 6>> rows;
        {
            std::ifstream in(indexPath);
            double tt = 0;
            int parsedCellCount = 0, parsedNodeCount = 0;
            int parsedVerticesPerCell = 0, parsedDim = 0;
            std::string fn;
            while
            (
                in >> tt >> parsedCellCount >> parsedNodeCount
                   >> parsedVerticesPerCell >> parsedDim >> fn
            )
            {
                if (fn == path.filename().string()) continue;
                if (tt == time) continue;
                rows.push_back
                (
                    {
                        timeStamp(tt), std::to_string(parsedCellCount),
                        std::to_string(parsedNodeCount),
                        std::to_string(parsedVerticesPerCell),
                        std::to_string(parsedDim), fn
                    }
                );
            }
        }
        rows.push_back({timeStamp(time), std::to_string(nCellsTotal),
                        std::to_string(nNodesTotal), std::to_string(verticesPerCell),
                        std::to_string(mesh.dim), path.filename().string()});

        const std::string indexTmp = indexPath + ".tmp";
        {
            std::ofstream idx(indexTmp, std::ios::trunc);
            for (const auto& r : rows)
            {
                idx << r[0] << ' ' << r[1] << ' ' << r[2] << ' '
                    << r[3] << ' ' << r[4] << ' ' << r[5] << '\n';
            }
            idx.flush();
            if (!idx.good()) indexOk = 0;
            idx.close();
            if (idx.fail()) indexOk = 0;
        }
        if (indexOk)
        {
            fs::rename(indexTmp, indexPath, ec);
            if (ec) indexOk = 0;
        }
        if (!indexOk)
        {
            std::error_code rmEc;
            fs::remove(indexTmp, rmEc);
        }

        const std::string xdmfPath = base + ".xdmf";
        const std::string xdmfTmp = xdmfPath + ".tmp";
        std::ofstream xml(xdmfTmp, std::ios::trunc);
        //- The Float datasets follow output.precision.double; the connectivity
        //- is always Int32, so its Precision stays 4 in both modes.
        const char* fprec = useDouble ? "8" : "4";
        xml << "<?xml version=\"1.0\"?>\n<Xdmf Version=\"3.0\">\n  <Domain>\n"
            << "    <Grid Name=\"" << fs::path(base).filename().string()
            << "\" GridType=\"Collection\" CollectionType=\"Temporal\">\n";
        for (const auto& r : rows)
        {
            xml << "      <Grid Name=\"t" << r[0] << "\" GridType=\"Uniform\">\n"
                << "        <Time Value=\"" << r[0] << "\"/>\n"
                << "        <Topology TopologyType=\""
                << xdmfTopology(std::stoi(r[3]), std::stoi(r[4]))
                << "\" NumberOfElements=\"" << r[1] << "\">\n"
                << "          <DataItem Dimensions=\"" << r[1] << ' ' << r[3]
                << "\" NumberType=\"Int\" Precision=\"4\" Format=\"HDF\">"
                << r[5] << ":/Cells/Connectivity</DataItem>\n"
                << "        </Topology>\n"
                << "        <Geometry GeometryType=\"XYZ\">\n"
                << "          <DataItem Dimensions=\"" << r[2]
                << " 3\" NumberType=\"Float\" Precision=\"" << fprec
                << "\" Format=\"HDF\">"
                << r[5] << ":/Points/XYZ</DataItem>\n"
                << "        </Geometry>\n";
            const char* names[6] = {"rho", "u", "v", "w", "T", "p"};
            for (const char* n : names)
            {
                xml << "        <Attribute Name=\"" << n
                    << "\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
                    << "          <DataItem Dimensions=\"" << r[1]
                    << "\" NumberType=\"Float\" Precision=\"" << fprec
                    << "\" Format=\"HDF\">"
                    << r[5] << ":/Fields/" << n << "</DataItem>\n"
                    << "        </Attribute>\n";
            }
            if (haveExtra)
            {
                const char* extra[10] =
                {
                    "rhoW", "uW", "vW", "wW", "TW",
                    "rhoP", "uP", "vP", "wP", "TP"
                };
                for (const char* n : extra)
                {
                    xml << "        <Attribute Name=\"" << n
                        << "\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
                        << "          <DataItem Dimensions=\"" << r[1]
                        << "\" NumberType=\"Float\" Precision=\"" << fprec
                        << "\" Format=\"HDF\">"
                        << r[5] << ":/Fields/" << n << "</DataItem>\n"
                        << "        </Attribute>\n";
                }
                xml << "        <Attribute Name=\"rank\" "
                    << "AttributeType=\"Scalar\" Center=\"Cell\">\n"
                    << "          <DataItem Dimensions=\"" << r[1]
                    << "\" NumberType=\"Int\" Precision=\"4\" Format=\"HDF\">"
                    << r[5] << ":/Fields/rank</DataItem>\n"
                    << "        </Attribute>\n";
            }
            xml << "      </Grid>\n";
        }
        xml << "    </Grid>\n  </Domain>\n</Xdmf>\n";
        xml.flush();
        if (!xml.good()) indexOk = 0;
        xml.close();
        if (xml.fail()) indexOk = 0;
        if (indexOk)
        {
            fs::rename(xdmfTmp, xdmfPath, ec);
            if (ec) indexOk = 0;
        }
        if (!indexOk)
        {
            std::error_code rmEc;
            fs::remove(xdmfTmp, rmEc);
        }

        if (indexOk)
        {
            LOG(1, "[io] wrote '%s' (%d nodes, %d cells, XDMF index)",
                path.filename().c_str(),
                static_cast<int>(nNodesTotal), static_cast<int>(nCellsTotal));
        }
    }

    PetscCallMPI(MPI_Bcast(&indexOk, 1, MPI_INT, 0, mesh.comm));
    if (!indexOk)
    {
        h5Abort(mesh.comm, "write snapshot index/XDMF", __FILE__, __LINE__);
    }

    return PETSC_SUCCESS;
}

}

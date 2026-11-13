#include "io/fieldWriter.H"

#include "physics/kineticModel.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace wpd
{

namespace
{

//- '<dir>/<stem><suffix><ext>', the companion-name convention of a snapshot.
std::string withSuffix(const std::string& filename, const char* suffix)
{
    std::string out = filename;
    const std::size_t dot = out.rfind('.');
    if (dot != std::string::npos) out.insert(dot, suffix);
    return out;
}

//- '<dir>/<stem>' (the snapshot name without its extension).
std::string withoutExtension(const std::string& filename)
{
    std::string out = filename;
    const std::size_t dot = out.rfind('.');
    if (dot != std::string::npos) out.erase(dot);
    return out;
}

}

FieldWriter::FieldWriter(const Mesh& meshIn, const GasModel& gasIn)
:
    mesh(meshIn),
    gas(gasIn)
{}

PetscErrorCode FieldWriter::writeState
(
    const std::string&       filename,
    const std::vector<Cons>& src
) const
{
    namespace fs = std::filesystem;

    const Real nDOF = static_cast<Real>(gas.nDOF);

    std::vector<double> local;
    local.reserve(static_cast<std::size_t>(7*mesh.nOwnedCells));

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        const Cons& w = src[c];
        Real rho = w.rho;
        Real u = 0, v = 0, wVel = 0, T = 0;
        if (rho > rhoFloorFlux)
        {
            u = w.rhoU.x/rho;
            v = w.rhoU.y/rho;
            wVel = w.rhoU.z/rho;
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/rho;
            T = (eInt > 0) ? 2.0*eInt/(nDOF*rho*gas.R) : Real(0);
        }
        else
        {
            rho = 0;
        }
        const Real p = rho*gas.R*T;

        local.push_back(mesh.cellCenter[c].x);
        local.push_back(mesh.cellCenter[c].y);
        if (mesh.dim == 3) local.push_back(mesh.cellCenter[c].z);
        local.push_back(rho);
        local.push_back(u);
        local.push_back(v);
        if (mesh.dim == 3) local.push_back(wVel);
        local.push_back(T);
        local.push_back(p);
    }

    const int nLocal = static_cast<int>(local.size());
    std::vector<int> counts(PetscGlobalSize, 0);
    PetscCallMPI(MPI_Gather
    (
        &nLocal, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, mesh.comm
    ));

    std::vector<int> displs(PetscGlobalSize, 0);
    int total = 0;
    for (int r = 0; r < static_cast<int>(PetscGlobalSize); ++r)
    {
        displs[r] = total;
        total += counts[r];
    }

    std::vector<double> all;
    if (PetscGlobalRank == 0) all.resize(static_cast<std::size_t>(total));

    PetscCallMPI(MPI_Gatherv
    (
        local.data(), nLocal, MPI_DOUBLE,
        all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, mesh.comm
    ));

    if (PetscGlobalRank == 0)
    {
        const fs::path path(filename);
        if (path.has_parent_path())
        {
            std::error_code ec;
            fs::create_directories(path.parent_path(), ec);
            PetscCheck
            (
                !ec, mesh.comm, PETSC_ERR_FILE_OPEN,
                "cannot create output directory"
            );
        }

        const PetscInt nCols = (mesh.dim == 3) ? 9 : 7;
        const PetscInt nRows = total/nCols;
        std::vector<PetscInt> order(static_cast<std::size_t>(nRows));
        for (PetscInt i = 0; i < nRows; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](const PetscInt a, const PetscInt b)
        {
            return all[nCols*a] < all[nCols*b];
        });

        std::ofstream out(filename);
        PetscCheck
        (
            out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot open output file '%s'", filename.c_str()
        );

        if (mesh.dim == 3)
        {
            out << "x,y,z,rho,u,v,w,T,p\n";
        }
        else
        {
            out << "x,y,rho,u,v,T,p\n";
        }
        out << std::setprecision(17);
        for (const PetscInt i : order)
        {
            for (PetscInt k = 0; k < nCols; ++k)
            {
                out << all[nCols*i + k];
                out << ((k == nCols - 1) ? '\n' : ',');
            }
        }

        LOG(0, "[io] wrote '%s' (%d cells)", filename.c_str(),
                  static_cast<int>(nRows));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode FieldWriter::writeSnapshot
(
    const std::string&                  filename,
    const std::vector<Cons>&            src,
    const std::vector<WallProps::Data>& wallDiag
) const
{
    PetscCall(writeState(filename, src));
    PetscCall(writeWallDiag(withSuffix(filename, "_wall"), wallDiag));
    PetscCall(writeVTK(withoutExtension(filename), src));

    return PETSC_SUCCESS;
}

PetscErrorCode FieldWriter::writeWallDiag
(
    const std::string&                  filename,
    const std::vector<WallProps::Data>& wallDiag
) const
{
    return WallProps::write(mesh.comm, PetscGlobalRank, wallDiag, filename);
}

PetscErrorCode FieldWriter::writeVTK
(
    const std::string&       stem,
    const std::vector<Cons>& src
) const
{
    namespace fs = std::filesystem;

    const fs::path stemPath(stem);
    if (stemPath.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(stemPath.parent_path(), ec);
        PetscCheck
        (
            !ec, mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot create VTK output directory"
        );
    }

    //- Owned cells only, with points duplicated per cell: this keeps every
    //- rank's piece self-contained (no ghost vertices or shared numbering).
    std::vector<std::vector<PetscInt>> conn;
    PetscInt nOwned = 0, nPoints = 0;
    conn.reserve(static_cast<std::size_t>(mesh.nOwnedCells));

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        std::vector<PetscInt> v;
        PetscCall(mesh.orderedCellVertices(c, v));
        PetscCheck
        (
            v.size() >= 3, mesh.comm, PETSC_ERR_PLIB,
            "VTK cell %d has %d vertices",
            static_cast<int>(c), static_cast<int>(v.size())
        );

        nPoints += static_cast<PetscInt>(v.size());
        conn.push_back(std::move(v));
        ++nOwned;
    }

    const Real nDOF = static_cast<Real>(gas.nDOF);
    const Real gamma = 1.0 + 2.0/nDOF;

    const std::string rankFile =
        stem + "_rank" + std::to_string(PetscGlobalRank) + ".vtu";

    std::ofstream out(rankFile);
    PetscCheck
    (
        out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open VTK piece '%s'", rankFile.c_str()
    );
    out << std::setprecision(10);

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
           "byte_order=\"LittleEndian\">\n";
    out << "<UnstructuredGrid>\n";
    out << "<Piece NumberOfPoints=\"" << nPoints
        << "\" NumberOfCells=\"" << nOwned << "\">\n";

    out << "<Points>\n<DataArray type=\"Float64\" NumberOfComponents=\"3\" "
           "format=\"ascii\">\n";
    for (const auto& cellVerts : conn)
    {
        for (const PetscInt v : cellVerts)
        {
            const Vec3& p = mesh.vertices[v];
            out << p.x << ' ' << p.y << ' ' << p.z << '\n';
        }
    }
    out << "</DataArray>\n</Points>\n";

    out << "<Cells>\n";
    out << "<DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    PetscInt p0 = 0;
    for (const auto& cellVerts : conn)
    {
        for (std::size_t k = 0; k < cellVerts.size(); ++k)
        {
            out << (p0 + static_cast<PetscInt>(k)) << ' ';
        }
        out << '\n';
        p0 += static_cast<PetscInt>(cellVerts.size());
    }
    out << "</DataArray>\n";
    out << "<DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    PetscInt off = 0;
    for (const auto& cellVerts : conn)
    {
        off += static_cast<PetscInt>(cellVerts.size());
        out << off << '\n';
    }
    out << "</DataArray>\n";
    out << "<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
    for (const auto& cellVerts : conn)
    {
        const int nv = static_cast<int>(cellVerts.size());
        int type = 7;                       // VTK_POLYGON
        if (mesh.dim == 3)
        {
            //- VTK ordering for wedge/pyramid is fixed by the DMPlex cone
            //- order only for the hex path used by the current wedge meshes;
            //- the prism/pyramid types are tagged so ParaView no longer sees
            //- them as generic polygons.
            switch (nv)
            {
                case 4:  type = 10; break;   // VTK_TETRA
                case 5:  type = 14; break;   // VTK_PYRAMID
                case 6:  type = 13; break;   // VTK_WEDGE
                case 8:  type = 12; break;   // VTK_HEXAHEDRON
                default: type = 7;  break;   // VTK_POLYGON
            }
        }
        else
        {
            type = (nv == 3) ? 5 : 9;        // VTK_TRIANGLE / VTK_QUAD
        }
        out << type << '\n';
    }
    out << "</DataArray>\n</Cells>\n";

    const char* names2[] = {"rho", "u", "v", "T", "p", "Ma"};
    const char* names3[] = {"rho", "u", "v", "w", "T", "p", "Ma"};
    const char* const* names = (mesh.dim == 3) ? names3 : names2;
    const int nField = (mesh.dim == 3) ? 7 : 6;

    //- Evaluate the primitive state ONCE per owned cell, then emit one pass
    //- per field.  Previously every field repeated the same density /
    //- momentum / energy conversion, i.e. 6-7x redundant work per write.
    std::vector<Real> fields[7];
    for (int k = 0; k < nField; ++k)
    {
        fields[k].reserve(static_cast<std::size_t>(nOwned));
    }
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Cons& w = src[c];
        Real rho = w.rho, u = 0, v = 0, wVel = 0, T = 0;
        if (rho > rhoFloorFlux)
        {
            u = w.rhoU.x/rho;
            v = w.rhoU.y/rho;
            wVel = (mesh.dim == 3) ? w.rhoU.z/rho : Real(0);
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/rho;
            T = (eInt > 0) ? 2.0*eInt/(nDOF*rho*gas.R) : Real(0);
        }
        else
        {
            rho = 0;
        }
        const Real speed = (mesh.dim == 3)
            ? std::sqrt(u*u + v*v + wVel*wVel) : std::sqrt(u*u + v*v);
        const Real mach = speed
            /std::sqrt(gamma*gas.R*std::max(T, Real(1e-30)));

        fields[0].push_back(rho);
        fields[1].push_back(u);
        fields[2].push_back(v);
        if (mesh.dim == 3)
        {
            fields[3].push_back(wVel);
            fields[4].push_back(T);
            fields[5].push_back(rho*gas.R*T);
            fields[6].push_back(mach);
        }
        else
        {
            fields[3].push_back(T);
            fields[4].push_back(rho*gas.R*T);
            fields[5].push_back(mach);
        }
    }

    out << "<CellData Scalars=\"rho\">\n";
    for (int k = 0; k < nField; ++k)
    {
        out << "<DataArray type=\"Float64\" Name=\"" << names[k]
            << "\" format=\"ascii\">\n";
        for (const Real value : fields[k]) out << value << '\n';
        out << "</DataArray>\n";
    }
    out << "</CellData>\n";
    out << "</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";

    if (PetscGlobalRank == 0)
    {
        const std::string pvtuFile = stem + ".pvtu";
        std::ofstream pv(pvtuFile);
        PetscCheck
        (
            pv.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot open PVTU file '%s'", pvtuFile.c_str()
        );

        const std::string base = fs::path(stem).filename().string();
        pv << "<?xml version=\"1.0\"?>\n";
        pv << "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" "
              "byte_order=\"LittleEndian\">\n";
        pv << "<PUnstructuredGrid GhostLevel=\"0\">\n";
        pv << "<PPoints>\n<PDataArray type=\"Float64\" "
              "NumberOfComponents=\"3\"/>\n</PPoints>\n";
        pv << "<PCellData>\n";
        for (int k = 0; k < nField; ++k)
        {
            pv << "<PDataArray type=\"Float64\" Name=\"" << names[k]
               << "\"/>\n";
        }
        pv << "</PCellData>\n";
        for (int r = 0; r < static_cast<int>(PetscGlobalSize); ++r)
        {
            pv << "<Piece Source=\"" << base << "_rank" << r
               << ".vtu\"/>\n";
        }
        pv << "</PUnstructuredGrid>\n</VTKFile>\n";

        LOG
        (
            0, "[io] wrote '%s' (%d pieces, open the .pvtu in ParaView)",
            pvtuFile.c_str(), static_cast<int>(PetscGlobalSize)
        );
    }

    return PETSC_SUCCESS;
}

}

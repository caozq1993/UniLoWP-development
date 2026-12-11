#include "infra/snapshotWriter.H"

#include <string>

namespace wpd
{

namespace
{

//- '<dir>/<stem>' (the snapshot name without its extension).
std::string withoutExtension(const std::string& filename)
{
    std::string out = filename;
    const std::size_t dot = out.rfind('.');
    if (dot != std::string::npos) out.erase(dot);
    return out;
}

}

SnapshotWriter::SnapshotWriter
(
    const Mesh&     meshIn,
    const GasModel& gasIn,
    PetscBool       doubleIn,
    PetscInt        deflateIn
)
:
    mesh(meshIn),
    gas(gasIn),
    useDouble(doubleIn),
    deflate(deflateIn),
    hdf(meshIn, gasIn)
{}

PetscErrorCode SnapshotWriter::writeState
(
    const std::string&       filename,
    const std::vector<Cons>& src
) const
{
    //- Time-mean field: one standalone .h5/.xdmf, no wall block.
    PetscCheck
    (
        hdf.supported(), mesh.comm, PETSC_ERR_SUP,
        "HDF5 output needs one cell shape per grid (triangle/quad/hex)"
    );
    const std::vector<WallProps::Data> noWall;
    PetscCall(hdf.write
    (
        withoutExtension(filename) + ".h5", src, 0.0, useDouble, deflate, noWall
    ));
    return PETSC_SUCCESS;
}

PetscErrorCode SnapshotWriter::writeSnapshot
(
    const std::string&                  filename,
    const std::vector<Cons>&            src,
    const std::vector<WallProps::Data>& wallDiag,
    double                              time,
    const std::vector<Cons>*            waveSt,
    const std::vector<Cons>*            partSt,
    const std::vector<PetscInt>*        cellRank
) const
{
    PetscCheck
    (
        hdf.supported(), mesh.comm, PETSC_ERR_SUP,
        "HDF5 output needs one cell shape per grid (triangle/quad/hex)"
    );
    PetscCall(hdf.write
    (
        withoutExtension(filename) + ".h5", src, time, useDouble, deflate,
        wallDiag, waveSt, partSt, cellRank
    ));
    return PETSC_SUCCESS;
}

}

#include "io/snapshotWriter.H"

#include <filesystem>
#include <string>

namespace unilowp
{

namespace
{

//- Replace the final extension with .h5 without being confused by dots in
//- parent directories.
std::string hdfFilename(const std::string& filename)
{
    std::filesystem::path p(filename);
    p.replace_extension(".h5");
    return p.string();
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

PetscErrorCode SnapshotWriter::writeSnapshot
(
    const std::string&                  filename,
    const std::vector<ConservedState>&            src,
    const std::vector<WallProps::Data>& wallDiag,
    double                              time,
    const std::string*                  collectionStem
) const
{
    PetscCheck
    (
        hdf.supported(), mesh.comm, PETSC_ERR_SUP,
        "HDF5 output supports uniform or mixed triangle/quad/hex/wedge meshes"
    );
    PetscCall(hdf.write
    (
        hdfFilename(filename), src, time, useDouble, deflate,
        wallDiag, collectionStem
    ));
    return PETSC_SUCCESS;
}

}

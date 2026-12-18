#include "infra/snapshotWriter.H"

#include <filesystem>
#include <string>

namespace wpd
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
    const std::vector<ConservedState>*            waveMoments,
    const std::vector<ConservedState>*            particleMoments,
    const std::vector<PetscInt>*        cellRank,
    const std::string*                  collectionStem
) const
{
    PetscCheck
    (
        hdf.supported(), mesh.comm, PETSC_ERR_SUP,
        "HDF5 output needs one cell shape per grid (triangle/quad/hex)"
    );
    PetscCall(hdf.write
    (
        hdfFilename(filename), src, time, useDouble, deflate,
        wallDiag, waveMoments, particleMoments, cellRank, collectionStem
    ));
    return PETSC_SUCCESS;
}

}

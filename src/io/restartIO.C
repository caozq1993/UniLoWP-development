#include "io/restartIO.H"

#include "core/logging.H"

#include <cstdint>
#include <filesystem>
#include <fstream>

namespace wpd
{

namespace
{

//- Guard against reading an older particle layout (no version byte since v3).
constexpr std::int32_t kRestartMagic = 0x55474b59;

}

RestartIO::RestartIO
(
    const Mesh&     meshIn,
    ConservedState& stateIn,
    ParticleCloud&  cloudIn
)
:
    mesh(meshIn),
    state(stateIn),
    cloud(cloudIn)
{}

PetscErrorCode RestartIO::write
(
    const std::string& filename,
    const PetscInt     step,
    const Real         time
) const
{
    namespace fs = std::filesystem;

    //- PETSc binary restart is serial-only.  A multi-rank run that has already
    //- reached endTime must not abort while writing an optional file: skip it
    //- with a loud message instead (the snapshots carry the full state).
    if (PetscGlobalSize > 1)
    {
        LOG
        (
            0, "[io] restart.write skipped: PETSc binary restart is "
            "serial-only (run with -np 1 to produce '%s')",
            filename.c_str()
        );
        return PETSC_SUCCESS;
    }

    const fs::path path(filename);
    if (path.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
    }

    std::ofstream out(filename, std::ios::binary);
    PetscCheck
    (
        out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open restart file '%s'", filename.c_str()
    );

    //- Format v3: magic guards against reading an older layout.  Particles are
    //- plain Eq.(73)-(75) parcels (no emission-state byte since v3).
    const std::int32_t magic = kRestartMagic;
    const std::int64_t nc = mesh.nCells;
    const std::int64_t np = cloud.count();
    const std::int64_t st = step;
    const double t = time;

    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
    out.write(reinterpret_cast<const char*>(&np), sizeof(np));
    out.write(reinterpret_cast<const char*>(&st), sizeof(st));
    out.write(reinterpret_cast<const char*>(&t), sizeof(t));

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const double a[5] = {state.total[c].rho, state.total[c].rhoU.x, state.total[c].rhoU.y,
                             state.total[c].rhoU.z, state.total[c].rhoE};
        const double b[5] = {state.wave[c].rho, state.wave[c].rhoU.x, state.wave[c].rhoU.y,
                             state.wave[c].rhoU.z, state.wave[c].rhoE};
        out.write(reinterpret_cast<const char*>(a), sizeof(a));
        out.write(reinterpret_cast<const char*>(b), sizeof(b));
    }

    for (std::size_t i = 0; i < cloud.alive.size(); ++i)
    {
        if (!cloud.alive[i]) continue;
        const double a[8] = {cloud.x[i], cloud.y[i], cloud.z[i],
                             cloud.vx[i], cloud.vy[i], cloud.vz[i],
                             cloud.ei[i], cloud.mass[i]};
        const std::int64_t ci = cloud.cell[i];
        const std::int64_t key = cloud.RNGKey[i];
        out.write(reinterpret_cast<const char*>(a), sizeof(a));
        out.write(reinterpret_cast<const char*>(&ci), sizeof(ci));
        out.write(reinterpret_cast<const char*>(&key), sizeof(key));
    }

    LOG
    (
        0, "[io] wrote restart '%s' (step %d, t=%.6e, %d parcels)",
        filename.c_str(), static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(cloud.count())
    );

    return PETSC_SUCCESS;
}

PetscErrorCode RestartIO::read
(
    const std::string& filename,
    PetscInt&          step,
    Real&              time
) const
{
    PetscCheck
    (
        PetscGlobalSize == 1, mesh.comm, PETSC_ERR_SUP,
        "binary restart is serial-only"
    );

    std::ifstream in(filename, std::ios::binary);
    PetscCheck
    (
        in.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open restart file '%s'", filename.c_str()
    );

    std::int32_t magic = 0;
    std::int64_t nc = 0, np = 0, st = 0;
    double t = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&nc), sizeof(nc));
    in.read(reinterpret_cast<char*>(&np), sizeof(np));
    in.read(reinterpret_cast<char*>(&st), sizeof(st));
    in.read(reinterpret_cast<char*>(&t), sizeof(t));

    PetscCheck
    (
        magic == kRestartMagic, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "'%s' is not a format-v3 WPD restart (older particle layouts are "
        "incompatible with Eq.(73)-(75))", filename.c_str()
    );
    PetscCheck
    (
        nc == mesh.nCells, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "restart cell count %d does not match the mesh %d",
        static_cast<int>(nc), static_cast<int>(mesh.nCells)
    );
    PetscCheck
    (
        np >= 0 && np <= 1000000000LL, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "invalid restart particle count %d", static_cast<int>(np)
    );

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        double a[5], b[5];
        in.read(reinterpret_cast<char*>(a), sizeof(a));
        in.read(reinterpret_cast<char*>(b), sizeof(b));
        state.total[c] = Cons(a[0], Vec3(a[1], a[2], a[3]), a[4]);
        state.wave[c] = Cons(b[0], Vec3(b[1], b[2], b[3]), b[4]);
    }

    const std::size_t n = static_cast<std::size_t>(np);
    cloud.x.resize(n);      cloud.y.resize(n);     cloud.z.resize(n);
    cloud.vx.resize(n);     cloud.vy.resize(n);    cloud.vz.resize(n);
    cloud.ei.resize(n);     cloud.mass.resize(n);
    cloud.cell.resize(n);   cloud.RNGKey.resize(n);
    cloud.alive.assign(n, 1);

    for (std::size_t i = 0; i < n; ++i)
    {
        double a[8];
        std::int64_t ci = 0, key = 0;
        in.read(reinterpret_cast<char*>(a), sizeof(a));
        in.read(reinterpret_cast<char*>(&ci), sizeof(ci));
        in.read(reinterpret_cast<char*>(&key), sizeof(key));

        cloud.x[i] = a[0]; cloud.y[i] = a[1]; cloud.z[i] = a[2];
        cloud.vx[i] = a[3]; cloud.vy[i] = a[4]; cloud.vz[i] = a[5];
        cloud.ei[i] = a[6]; cloud.mass[i] = a[7];
        cloud.cell[i] = static_cast<PetscInt>(ci);
        cloud.RNGKey[i] = static_cast<PetscInt>(key);
    }
    cloud.nAlive = static_cast<PetscInt>(n);

    step = static_cast<PetscInt>(st);
    time = static_cast<Real>(t);

    return PETSC_SUCCESS;
}

}

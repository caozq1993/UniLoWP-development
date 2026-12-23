#include "infra/restartSerializer.H"

#include "core/logging.H"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>

namespace wpd
{

namespace
{

//- Magic guards against reading an older layout.
//-   v3: U, U_W and Eq.(73)-(75) parcels (no background metadata);
//-   v4: adds per-cell cellMode, backgroundState and the three background
//-       resolution scales so a hot restart restores the quiet-background
//-       decomposition exactly.
constexpr std::int32_t kRestartMagicV3 = 0x55474b59;
constexpr std::int32_t kRestartMagicV4 = 0x55474b5a;

constexpr std::size_t kHeaderBytes =
    sizeof(std::int32_t) + 3*sizeof(std::int64_t) + sizeof(double);
constexpr std::size_t kCellBytesV3 = 2*5*sizeof(double);
constexpr std::size_t kCellBytesV4 =
    2*5*sizeof(double) + sizeof(std::uint8_t) + 5*sizeof(double)
    + 3*sizeof(double);
constexpr std::size_t kParticleBytes =
    8*sizeof(double) + sizeof(std::int64_t) + sizeof(std::uint64_t);

bool writeExact(std::ostream& out, const void* data, const std::size_t n)
{
    out.write
    (
        reinterpret_cast<const char*>(data),
        static_cast<std::streamsize>(n)
    );
    return out.good();
}

bool readExact(std::istream& in, void* data, const std::size_t n)
{
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n));
    return !in.fail()
        && static_cast<std::size_t>(in.gcount()) == n;
}

bool finiteArray(const double* a, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}

}

RestartSerializer::RestartSerializer
(
    const Mesh& meshIn,
    RunState&   stateIn
)
:
    mesh(meshIn),
    state(stateIn)
{}

PetscErrorCode RestartSerializer::write
(
    const std::string& filename,
    const PetscInt     step,
    const Real         time
) const
{
    namespace fs = std::filesystem;

    PetscCheck
    (
        PetscGlobalSize == 1, mesh.comm, PETSC_ERR_SUP,
        "binary restart writing is serial-only (run with -np 1 to write '%s')",
        filename.c_str()
    );

    const fs::path path(filename);
    if (path.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        PetscCheck
        (
            !ec, mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot create restart directory '%s': %s",
            path.parent_path().string().c_str(), ec.message().c_str()
        );
    }

    //- Write to a temporary file and rename atomically, so a crash or a full
    //- disk cannot destroy the previous usable restart.
    fs::path tmpPath = path;
    tmpPath += ".tmp";

    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    PetscCheck
    (
        out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open temporary restart file '%s'", tmpPath.string().c_str()
    );

    //- Format v4: magic guards against reading an older layout.  Particles are
    //- plain Eq.(73)-(75) parcels; each cell also carries its quiet-background
    //- metadata (mode, background state, resolution scales).
    const std::int32_t magic = kRestartMagicV4;
    const std::int64_t cellCount = mesh.nCells;
    const std::int64_t particleCount = state.particles.count();
    const std::int64_t stepValue = step;
    const double t = time;

    bool ok = true;
    ok = ok && writeExact(out, &magic, sizeof(magic));
    ok = ok && writeExact(out, &cellCount, sizeof(cellCount));
    ok = ok && writeExact(out, &particleCount, sizeof(particleCount));
    ok = ok && writeExact(out, &stepValue, sizeof(stepValue));
    ok = ok && writeExact(out, &t, sizeof(t));

    for (PetscInt c = 0; c < mesh.nCells && ok; ++c)
    {
        const double a[5] = {state.total[c].rho, state.total[c].rhoU.x, state.total[c].rhoU.y,
                             state.total[c].rhoU.z, state.total[c].rhoE};
        const double b[5] = {state.waveMoments[c].rho, state.waveMoments[c].rhoU.x, state.waveMoments[c].rhoU.y,
                             state.waveMoments[c].rhoU.z, state.waveMoments[c].rhoE};
        const std::uint8_t mode =
            static_cast<std::uint8_t>(state.cellMode[c]);
        const double g[5] = {state.backgroundState[c].rho,
                             state.backgroundState[c].rhoU.x,
                             state.backgroundState[c].rhoU.y,
                             state.backgroundState[c].rhoU.z,
                             state.backgroundState[c].rhoE};
        const double s[3] = {state.backgroundMassScale[c],
                             state.backgroundEnergyScale[c],
                             state.backgroundMomentumScale[c]};
        ok = ok && writeExact(out, a, sizeof(a));
        ok = ok && writeExact(out, b, sizeof(b));
        ok = ok && writeExact(out, &mode, sizeof(mode));
        ok = ok && writeExact(out, g, sizeof(g));
        ok = ok && writeExact(out, s, sizeof(s));
    }

    for (std::size_t i = 0; i < state.particles.alive.size() && ok; ++i)
    {
        if (!state.particles.alive[i]) continue;
        const double a[8] = {state.particles.x[i], state.particles.y[i], state.particles.z[i],
                             state.particles.vx[i], state.particles.vy[i], state.particles.vz[i],
                             state.particles.internalEnergy[i], state.particles.mass[i]};
        const std::int64_t ci = state.particles.cell[i];
        const std::uint64_t key = state.particles.rngKey[i];
        ok = ok && writeExact(out, a, sizeof(a));
        ok = ok && writeExact(out, &ci, sizeof(ci));
        ok = ok && writeExact(out, &key, sizeof(key));
    }

    out.flush();
    ok = ok && out.good();
    out.close();
    ok = ok && !out.fail();

    if (!ok)
    {
        std::error_code ec;
        fs::remove(tmpPath, ec);
        PetscCheck
        (
            false, mesh.comm, PETSC_ERR_FILE_WRITE,
            "failed to write temporary restart '%s'", tmpPath.string().c_str()
        );
    }

    std::error_code ec;
    fs::rename(tmpPath, path, ec);
    if (ec)
    {
        std::error_code rmEc;
        fs::remove(tmpPath, rmEc);
        PetscCheck
        (
            false, mesh.comm, PETSC_ERR_FILE_WRITE,
            "cannot rename '%s' to '%s': %s",
            tmpPath.string().c_str(), path.string().c_str(), ec.message().c_str()
        );
    }

    LOG
    (
        0, "[io] wrote restart '%s' (step %d, t=%.6e, %d parcels)",
        filename.c_str(), static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(state.particles.count())
    );

    return PETSC_SUCCESS;
}

PetscErrorCode RestartSerializer::read
(
    const std::string& filename,
    PetscInt&          step,
    Real&              time
) const
{
    namespace fs = std::filesystem;

    PetscCheck
    (
        PetscGlobalSize == 1, mesh.comm, PETSC_ERR_SUP,
        "binary restart is serial-only"
    );

    std::error_code sizeEc;
    const std::uintmax_t fileSize = fs::file_size(filename, sizeEc);
    PetscCheck
    (
        !sizeEc, mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot stat restart file '%s': %s",
        filename.c_str(), sizeEc.message().c_str()
    );

    std::ifstream in(filename, std::ios::binary);
    PetscCheck
    (
        in.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open restart file '%s'", filename.c_str()
    );

    std::int32_t magic = 0;
    std::int64_t cellCount = 0, particleCount = 0, stepValue = 0;
    double t = 0;
    PetscCheck
    (
        readExact(in, &magic, sizeof(magic))
        && readExact(in, &cellCount, sizeof(cellCount))
        && readExact(in, &particleCount, sizeof(particleCount))
        && readExact(in, &stepValue, sizeof(stepValue))
        && readExact(in, &t, sizeof(t)),
        mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "truncated restart header in '%s'", filename.c_str()
    );

    const bool isV4 = (magic == kRestartMagicV4);
    PetscCheck
    (
        isV4 || magic == kRestartMagicV3,
        mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "'%s' is not a format-v3/v4 WPD restart (older particle layouts are "
        "incompatible with Eq.(73)-(75))", filename.c_str()
    );
    PetscCheck
    (
        cellCount == mesh.nCells, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "restart cell count %d does not match the mesh %d",
        static_cast<int>(cellCount), static_cast<int>(mesh.nCells)
    );
    PetscCheck
    (
        particleCount >= 0 && particleCount <= 1000000000LL, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "invalid restart particle count %d", static_cast<int>(particleCount)
    );
    PetscCheck
    (
        stepValue >= 0 && stepValue <= std::numeric_limits<PetscInt>::max(),
        mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "invalid restart step %lld", static_cast<long long>(stepValue)
    );
    PetscCheck
    (
        std::isfinite(t) && t >= 0,
        mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "invalid restart time %.17g", t
    );

    const std::size_t cellBytes = isV4 ? kCellBytesV4 : kCellBytesV3;
    const std::uintmax_t expectedSize =
        static_cast<std::uintmax_t>(kHeaderBytes)
        + static_cast<std::uintmax_t>(cellCount)*cellBytes
        + static_cast<std::uintmax_t>(particleCount)*kParticleBytes;
    PetscCheck
    (
        fileSize == expectedSize,
        mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "restart '%s' size %llu does not match expected %llu bytes",
        filename.c_str(),
        static_cast<unsigned long long>(fileSize),
        static_cast<unsigned long long>(expectedSize)
    );

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        double a[5] = {}, b[5] = {};
        PetscCheck
        (
            readExact(in, a, sizeof(a)) && readExact(in, b, sizeof(b)),
            mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
            "truncated restart cell record %d in '%s'",
            static_cast<int>(c), filename.c_str()
        );
        PetscCheck
        (
            finiteArray(a, 5) && finiteArray(b, 5),
            mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
            "non-finite restart cell record %d in '%s'",
            static_cast<int>(c), filename.c_str()
        );
        state.total[c] = ConservedState(a[0], Vec3(a[1], a[2], a[3]), a[4]);
        state.waveMoments[c] = ConservedState(b[0], Vec3(b[1], b[2], b[3]), b[4]);

        if (isV4)
        {
            std::uint8_t mode = 0;
            double g[5] = {}, s[3] = {};
            PetscCheck
            (
                readExact(in, &mode, sizeof(mode))
                && readExact(in, g, sizeof(g))
                && readExact(in, s, sizeof(s)),
                mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
                "truncated restart background record %d in '%s'",
                static_cast<int>(c), filename.c_str()
            );
            PetscCheck
            (
                mode <= static_cast<std::uint8_t>(CellMode::QuietBackground)
                && finiteArray(g, 5) && finiteArray(s, 3)
                && g[0] >= 0 && g[4] >= 0
                && s[0] >= 0 && s[1] >= 0 && s[2] >= 0,
                mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
                "invalid restart background record %d in '%s'",
                static_cast<int>(c), filename.c_str()
            );
            state.cellMode[c] = static_cast<CellMode>(mode);
            state.backgroundState[c] =
                ConservedState(g[0], Vec3(g[1], g[2], g[3]), g[4]);
            state.backgroundMassScale[c] = s[0];
            state.backgroundEnergyScale[c] = s[1];
            state.backgroundMomentumScale[c] = s[2];
        }
    }

    const std::size_t n = static_cast<std::size_t>(particleCount);
    state.particles.x.resize(n);      state.particles.y.resize(n);     state.particles.z.resize(n);
    state.particles.vx.resize(n);     state.particles.vy.resize(n);    state.particles.vz.resize(n);
    state.particles.internalEnergy.resize(n);     state.particles.mass.resize(n);
    state.particles.cell.resize(n);   state.particles.rngKey.resize(n);
    state.particles.alive.assign(n, 1);

    for (std::size_t i = 0; i < n; ++i)
    {
        double a[8] = {};
        std::int64_t ci = 0;
        std::uint64_t key = 0;
        PetscCheck
        (
            readExact(in, a, sizeof(a))
            && readExact(in, &ci, sizeof(ci))
            && readExact(in, &key, sizeof(key)),
            mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
            "truncated restart particle record %llu in '%s'",
            static_cast<unsigned long long>(i), filename.c_str()
        );
        PetscCheck
        (
            finiteArray(a, 8)
            && ci >= 0 && ci < mesh.nCells
            && ci <= std::numeric_limits<PetscInt>::max()
            && a[7] >= 0 && a[6] >= 0,
            mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
            "invalid restart particle record %llu in '%s'",
            static_cast<unsigned long long>(i), filename.c_str()
        );

        state.particles.x[i] = a[0]; state.particles.y[i] = a[1]; state.particles.z[i] = a[2];
        state.particles.vx[i] = a[3]; state.particles.vy[i] = a[4]; state.particles.vz[i] = a[5];
        state.particles.internalEnergy[i] = a[6]; state.particles.mass[i] = a[7];
        state.particles.cell[i] = static_cast<PetscInt>(ci);
        state.particles.rngKey[i] = key;
    }
    state.particles.aliveCount = static_cast<PetscInt>(n);

    step = static_cast<PetscInt>(stepValue);
    time = static_cast<Real>(t);

    return PETSC_SUCCESS;
}

}

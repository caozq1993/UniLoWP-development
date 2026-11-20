#include "channels/particleCloud.H"
#include "physics/reconstruction.H"
#include "physics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

//- The particle cloud itself: construction, per-cell budget, the step
//- driver and the survival (relaxation sink) of each parcel.
namespace wpd
{
ParticleCloud::ParticleCloud()
:
    mesh(nullptr), props(nullptr), nAlive(0),
    nAbsorbed(0),
    nSymHits(0), nVacuumEscape(0), pSymImpulse(0),
    nMigratedOut(0), nMigratedIn(0)
{}
ParticleCloud::~ParticleCloud()
{
    // Data lives in std::vectors; no PETSc objects to release.
}
PetscErrorCode ParticleCloud::init
(
    Mesh&           meshIn,
    const Props&    propsIn,
    const GasModel& gasIn
)
{
    mesh  = &meshIn;
    props = &propsIn;
    gas   = gasIn;

    const PetscInt nf = mesh->nFaces;
    crossedMass.assign(nf, 0);
    crossedEnergy.assign(nf, 0);
    crossedMomentum.assign(nf, Vec3(0, 0, 0));
    sourceCarry.assign(mesh->nCells, 0);

    LOG(0, "[particles] cloud initialised on %d cells, %d faces",
              static_cast<int>(mesh->nCells), static_cast<int>(nf));
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::addParticle
(
    const PetscInt  celli,
    const Vec3&     pos,
    const Vec3&     v,
    const Real      eint,
    const Real      massIn,
    const PetscInt  key
)
{
    PetscCheck
    (
        celli >= 0 && celli < mesh->nCells, mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "addParticle: invalid cell %d", static_cast<int>(celli)
    );
    PetscCheck
    (
        mesh->owned(celli), mesh->comm, PETSC_ERR_PLIB,
        "addParticle: ghost cell %d", static_cast<int>(celli)
    );
    PetscCheck
    (
        massIn > 0 && std::isfinite(massIn), mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "addParticle: invalid parcel mass %.6e",
        static_cast<double>(massIn)
    );

    x.push_back(pos.x);
    y.push_back(pos.y);
    z.push_back(pos.z);
    vx.push_back(v.x);
    vy.push_back(v.y);
    vz.push_back(v.z);
    ei.push_back(eint);
    mass.push_back(massIn);
    cell.push_back(celli);
    RNGKey.push_back(key);
    alive.push_back(1);

    ++nAlive;
    return PETSC_SUCCESS;
}

void ParticleCloud::resetLedger()
{
    std::fill(crossedMass.begin(), crossedMass.end(), Real(0));
    std::fill(crossedEnergy.begin(), crossedEnergy.end(), Real(0));
    std::fill(crossedMomentum.begin(), crossedMomentum.end(), Vec3(0, 0, 0));
}

PetscErrorCode ParticleCloud::evolve
(
    const Real dt,
    const PetscInt step
)
{
    LOG(2, "[particles] evolve Eq.(73): step=%d dt=%.6e nAlive=%d",
              static_cast<int>(step), static_cast<double>(dt),
              static_cast<int>(nAlive));

    nSymHits = 0;
    nDiffuseHits = 0;
    nVacuumEscape = 0;
    pSymImpulse = 0;
    if (patchHits.size() != mesh->patches.size())
    {
        patchHits.assign(mesh->patches.size(), 0);
    }
    std::fill(patchHits.begin(), patchHits.end(), 0);
    outbox.clear();
    nMigratedOut = 0;
    nMigratedIn = 0;

    const PetscInt n0 = static_cast<PetscInt>(alive.size());
    for (PetscInt ip = 0; ip < n0; ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "particle %d sits in invalid cell %d",
            static_cast<int>(ip), static_cast<int>(c)
        );

        PetscCall(fly(ip, dt, step));
    }

    LOG
    (
        2,
        "[particles] full-dt transport done: alive=%d specHits=%d "
        "diffHits=%d vacuumEscapes=%d symImpulse=%.6e",
        static_cast<int>(nAlive), static_cast<int>(nSymHits),
        static_cast<int>(nDiffuseHits),
        static_cast<int>(nVacuumEscape), static_cast<double>(pSymImpulse)
    );

    if (step <= 1)
    {
        PetscInt lh = 0, lx = 0;
        for (const PetscInt hitCount : patchHits)
        {
            lh += hitCount;
            lx = std::max(lx, hitCount);
        }
        PetscInt red[5] = {lh, nDiffuseHits, nSymHits, nVacuumEscape, 0};
        PetscCallMPI
        (
            MPI_Allreduce(MPI_IN_PLACE, red, 4, MPIU_INT, MPI_SUM, mesh->comm)
        );
        PetscCallMPI
        (
            MPI_Allreduce(&lx, &red[4], 1, MPIU_INT, MPI_MAX, mesh->comm)
        );
        LOG
        (
            0, "[g2] boundary crossings (global): total=%d "
            "diffuse=%d specular=%d escape=%d maxLocal=%d nPatches=%d",
            static_cast<int>(red[0]), static_cast<int>(red[1]),
            static_cast<int>(red[2]), static_cast<int>(red[3]),
            static_cast<int>(red[4]),
            static_cast<int>(mesh->patches.size())
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::applySurvival
(
    const Real dt,
    const PetscInt step,
    const std::vector<Real>& nu
)
{
    PetscCheck
    (
        nu.size() >= static_cast<std::size_t>(mesh->nCells), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE, "applySurvival: nu has %d entries for %d cells",
        static_cast<int>(nu.size()), static_cast<int>(mesh->nCells)
    );

    nAbsorbed = 0;
    PetscInt candidates = 0, survived = 0;
    Real absorbedMass = 0, survivedMass = 0, rMin = 1, rMax = 0;
    for (PetscInt ip = 0; ip < static_cast<PetscInt>(alive.size()); ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells && mesh->owned(c), mesh->comm,
            PETSC_ERR_PLIB,
            "applySurvival: particle %d terminal cell %d is invalid or unowned",
            static_cast<int>(ip), static_cast<int>(c)
        );
        const Real rate = nu[c];
        PetscCheck
        (
            rate >= 0 && std::isfinite(rate), mesh->comm, PETSC_ERR_FP,
            "applySurvival: invalid collision rate %.6e in cell %d",
            static_cast<double>(rate), static_cast<int>(c)
        );
        const Real r = std::exp(-dt*rate);
        rMin = std::min(rMin, r);
        rMax = std::max(rMax, r);
        ++candidates;

        Rng rng
        (
            cellStreamSeed(stepStreamSeed(props->seed, step, 2), RNGKey[ip])
        );
        if (r >= 1.0 || rng.uniform01() < r)
        {
            ++survived;
            survivedMass += mass[ip];
        }
        else
        {
            alive[ip] = 0;
            --nAlive;
            ++nAbsorbed;
            absorbedMass += mass[ip];
        }
    }

    PetscInt counts[3] = {candidates, survived, nAbsorbed};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, mesh->comm
    ));
    Real masses[2] = {survivedMass, absorbedMass};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, masses, 2, MPIU_REAL, MPI_SUM, mesh->comm
    ));
    Real rBounds[2] = {rMin, rMax};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, rBounds, 1, MPIU_REAL, MPI_MIN, mesh->comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, rBounds + 1, 1, MPIU_REAL, MPI_MAX, mesh->comm
    ));
    LOG
    (
        2, "[particles] survival Eq.(74): step=%d candidates=%d survived=%d "
        "absorbed=%d massSurvived=%.6e massAbsorbed=%.6e r=[%.4e,%.4e]",
        static_cast<int>(step), static_cast<int>(counts[0]),
        static_cast<int>(counts[1]), static_cast<int>(counts[2]),
        static_cast<double>(masses[0]), static_cast<double>(masses[1]),
        static_cast<double>(rBounds[0]), static_cast<double>(rBounds[1])
    );
    return PETSC_SUCCESS;
}

}

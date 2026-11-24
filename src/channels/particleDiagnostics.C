#include "channels/particleCloud.H"
#include "physics/reconstruction.H"
#include "physics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

//- Particle moments, heat flux, per-cell counts and compaction.
//- Read-only apart from compact(), which drops dead parcels.
namespace wpd
{
PetscErrorCode ParticleCloud::moments(std::vector<Cons>& wp)
{
    //- reweight() already swept the population at the end of the step, so
    //- its cache is the post-survival, post-source state that this routine
    //- used to recompute.  The fallback covers initialize() and restart,
    //- where no reweight has run yet.
    if (!momentsValid)
    {
        momentsCache.assign(mesh->nCells, Cons());
        cellMass.assign(static_cast<std::size_t>(mesh->nCells), Real(0));

        const std::size_t n = alive.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!alive[i]) continue;
            const PetscInt c = cell[i];
            PetscCheck
            (
                c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
                "moment: particle in invalid cell"
            );

            const Real rhoContribution = mass[i]/mesh->cellVolume[c];
            const Vec3 v(vx[i], vy[i], vz[i]);              // parcel velocity
            momentsCache[c].rho  += rhoContribution;        // rho^p
            momentsCache[c].rhoU += rhoContribution*activeVector(v, mesh->dim);
            momentsCache[c].rhoE += rhoContribution*(0.5*magSqr(v) + ei[i]);
            cellMass[c] += mass[i];                         // same order as reconcile
        }
        momentsValid = true;
    }

    wp = momentsCache;
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::refreshLiveMass()
{
    cellMass.assign(static_cast<std::size_t>(mesh->nCells), Real(0));

    const std::size_t n = alive.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;
        const PetscInt c = cell[i];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "refreshLiveMass: particle in invalid cell"
        );
        cellMass[c] += mass[i];
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::heatFlux
(
    const std::vector<Cons>& tot,
    std::vector<Vec3>&       q,
    std::vector<SymTensor>*  pi
) const
{
    PetscCheck
    (
        tot.size() >= static_cast<std::size_t>(mesh->nCells), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE, "heatFlux: tot has %d entries for %d cells",
        static_cast<int>(tot.size()), static_cast<int>(mesh->nCells)
    );

    q.assign(static_cast<std::size_t>(mesh->nCells), Vec3(0, 0, 0));
    if (pi) pi->assign(static_cast<std::size_t>(mesh->nCells), SymTensor());

    std::vector<Vec3> u
    (
        static_cast<std::size_t>(mesh->nCells), Vec3(0, 0, 0)
    );
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        if (tot[c].rho > VSMALL_)
        {
            u[c] = activeVector(tot[c].rhoU, mesh->dim)/tot[c].rho;
        }
    }

    const std::size_t n = alive.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;
        const PetscInt c = cell[i];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "heatFlux: particle in invalid cell"
        );

        const Vec3 v(vx[i], vy[i], vz[i]);
        const Vec3 cc = v - u[c];
        const Real w0 = mass[i]/mesh->cellVolume[c];
        q[c] += w0*(0.5*magSqr(cc))*activeVector(cc, mesh->dim);

        if (pi)
        {
            SymTensor& s = (*pi)[c];
            s.xx += w0*cc[0]*cc[0];
            s.yy += w0*cc[1]*cc[1];
            s.zz += w0*cc[2]*cc[2];
            s.xy += w0*cc[0]*cc[1];
            s.xz += w0*cc[0]*cc[2];
            s.yz += w0*cc[1]*cc[2];
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::countPerCell(std::vector<PetscInt>& n) const
{
    n.assign(static_cast<std::size_t>(mesh->nCells), 0);
    const std::size_t nPar = alive.size();
    for (std::size_t i = 0; i < nPar; ++i)
    {
        if (!alive[i]) continue;
        ++n[static_cast<std::size_t>(cell[i])];
    }
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::compact()
{
    const std::size_t n = alive.size();
    std::size_t write = 0;

    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;

        if (write != i)
        {
            x[write] = x[i];
            y[write] = y[i];
            z[write] = z[i];
            vx[write] = vx[i];
            vy[write] = vy[i];
            vz[write] = vz[i];
            ei[write] = ei[i];
            mass[write] = mass[i];
            cell[write] = cell[i];
            RNGKey[write] = RNGKey[i];
        }
        ++write;
    }

    x.resize(write);
    y.resize(write);
    z.resize(write);
    vx.resize(write);
    vy.resize(write);
    vz.resize(write);
    ei.resize(write);
    mass.resize(write);
    cell.resize(write);
    RNGKey.resize(write);
    alive.assign(write, 1);
    nAlive = static_cast<PetscInt>(write);

    LOG
    (
        2, "[particles] compact: %d parcels retained", static_cast<int>(nAlive)
    );

    return PETSC_SUCCESS;
}

}

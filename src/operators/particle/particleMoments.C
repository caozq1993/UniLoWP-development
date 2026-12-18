#include "operators/particle/particleOperator.H"
#include "operators/particle/particleWorkspace.H"
#include "numerics/reconstruction.H"
#include "numerics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

//- Particle moments, heat flux, per-cell counts and compaction.
//- Read-only apart from compact(), which drops dead parcels.
namespace wpd
{
PetscErrorCode ParticleOperator::particleMoments(std::vector<ConservedState>& wp)
{
    //- reweight() already swept the population at the end of the step, so
    //- its cache is the post-survival, post-source state that this routine
    //- used to recompute.  The fallback covers initialize() and restart,
    //- where no reweight has run yet.
    if (!momentsCacheValid)
    {
        cachedMoments.assign(mesh->nCells, ConservedState());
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
            cachedMoments[c].rho  += rhoContribution;        // rho^p
            cachedMoments[c].rhoU += rhoContribution*activeVector(v, mesh->dim);
            cachedMoments[c].rhoE += rhoContribution*(0.5*magSqr(v) + internalEnergy[i]);
            cellMass[c] += mass[i];                         // same order as reconcile
        }
        momentsCacheValid = true;
    }

    wp = cachedMoments;
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleOperator::refreshLiveMass()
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

//- Heat flux (and optional pressure tensor) of the particle ensemble
//- against the given macroscopic state, taken from the start-of-step
//- population.
PetscErrorCode particleHeatFlux
(
    const ParticlePopulation& pop,
    const Mesh&               mesh,
    const std::vector<ConservedState>&  tot,
    std::vector<Vec3>&        q,
    std::vector<SymTensor>*   pi
)
{
    PetscCheck
    (
        tot.size() >= static_cast<std::size_t>(mesh.nCells), mesh.comm,
        PETSC_ERR_ARG_OUTOFRANGE, "heatFlux: tot has %d entries for %d cells",
        static_cast<int>(tot.size()), static_cast<int>(mesh.nCells)
    );

    q.assign(static_cast<std::size_t>(mesh.nCells), Vec3(0, 0, 0));
    if (pi) pi->assign(static_cast<std::size_t>(mesh.nCells), SymTensor());

    std::vector<Vec3> u
    (
        static_cast<std::size_t>(mesh.nCells), Vec3(0, 0, 0)
    );
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (tot[c].rho > 0)
        {
            u[c] = activeVector(tot[c].rhoU, mesh.dim)/tot[c].rho;
        }
    }

    const std::size_t n = pop.alive.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!pop.alive[i]) continue;
        const PetscInt c = pop.cell[i];
        PetscCheck
        (
            c >= 0 && c < mesh.nCells, mesh.comm, PETSC_ERR_PLIB,
            "heatFlux: particle in invalid cell"
        );

        const Vec3 v(pop.vx[i], pop.vy[i], pop.vz[i]);
        const Vec3 cc = v - u[c];
        const Real w0 = pop.mass[i]/mesh.cellVolume[c];
        q[c] += w0*(0.5*magSqr(cc))*activeVector(cc, mesh.dim);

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

}

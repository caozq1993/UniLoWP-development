#include "channels/particleCloud.H"
#include "physics/reconstruction.H"
#include "physics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

//- Wall collisions: specular reflection and the diffuse/adiabatic wall
//- Maxwellian, including the wall momentum impulse ledger.
namespace wpd
{
PetscErrorCode ParticleCloud::collideWall
(
    PetscInt ip,
    Rng&     rng,
    const PetscInt face
)
{
    const Vec3 n = mesh->faceNormal[face];   // owner-outward
    Vec3 v(vx[ip], vy[ip], vz[ip]);
    Real eip = ei[ip];

    //- wall velocity from the patch; diffuse collisions are sampled in that frame
    Vec3 Uw(0, 0, 0);
    const PetscInt patch = mesh->facePatch[face];
    if (patch >= 0) Uw = mesh->patches[patch].U;

    Vec3 vrel = v - Uw;

    const Real alpha = (patch >= 0
        && mesh->patches[patch].accommodation >= 0.0)
        ? mesh->patches[patch].accommodation : props->wallAccommodation;
    if (rng.uniform01() > alpha)
    {
        vrel = vrel - 2.0*(vrel & n)*n;   // specular, wall frame
    }
    else
    {
        //- Isothermal wall: wallT.  Adiabatic wall: the temperature the ghost
        //- solved for zero net heat flux this step (cached on the patch,
        //- one-step lag because the parcel pass runs before the flux pass).
        Real Tw = (props->wallT > 0) ? props->wallT : props->Tref;
        if (patch >= 0 && mesh->patches[patch].kind == PatchKind::adiabaticWall
            && mesh->patches[patch].TwSolved > 0)
        {
            Tw = mesh->patches[patch].TwSolved;
        }
        const Real sig = std::sqrt(std::max(gas.R*Tw, VSMALL_));
        const Real un = sig*std::sqrt
        (
            std::max(-2.0*std::log(std::max(1.0 - rng.uniform01(), VSMALL_)),
                     Real(0))
        );

        //- Face-local tangent frame; the least-aligned global axis is used,
        //- so a z-normal wall keeps two independent tangential directions.
        Vec3 e[3];
        faceFrame(n, mesh->dim, Vec3(0, 0, 1), e);

        const Vec3 e3 = (mesh->dim >= 3) ? e[2] : Vec3(0, 0, 1); // 3rd direction
        Vec3 vt(0, 0, 0);                                       // tangential part
        if (mesh->dim >= 2) vt += sig*rng.gaussNormal()*e[1];
        vt += sig*rng.gaussNormal()*e3;

        vrel = -un*n + vt;
        eip = 0.5*static_cast<Real>(
                  std::max<PetscInt>(gas.nDOF - 3, 0))
             *gas.R*Tw;
    }

    v = Uw + vrel;

    vx[ip] = v.x;
    vy[ip] = v.y;
    vz[ip] = v.z;
    ei[ip] = eip;

    return PETSC_SUCCESS;
}

}

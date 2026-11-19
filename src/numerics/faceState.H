#ifndef WPD_FACE_STATE_H
#define WPD_FACE_STATE_H

#include <cmath>

#include "physics/kineticModel.H"
#include "physics/reconstruction.H"

namespace wpd
{

inline void fillTangentialGrad
(
    FaceGrad&          fgrad,
    const FaceTanGrad& tg,
    const Vec3         e[3],
    const PetscInt     nd
)
{
    for (PetscInt d = 1; d < nd; ++d)
    {
        fgrad.drho[d] = tg.rho & e[d];
        fgrad.dT[d]   = tg.T   & e[d];
    }

    Real dub[3][3] = {};
    for (PetscInt d = 1; d < nd; ++d)
    {
        dub[d][0] = tg.u0 & e[d];
        dub[d][1] = tg.u1 & e[d];
        dub[d][2] = tg.u2 & e[d];
    }
    for (PetscInt a = 0; a < nd; ++a)
    {
        for (PetscInt d = 1; d < nd; ++d)
        {
            Real dv = 0;
            for (PetscInt b = 0; b < nd; ++b) dv += dub[d][b]*e[a][b];
            fgrad.du[a][d] = dv;
        }
    }
}

}

#endif

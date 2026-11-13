#ifndef WPD_FACE_STATE_H
#define WPD_FACE_STATE_H

#include <cmath>

#include "physics/kineticModel.H"
#include "physics/reconstruction.H"

//=====================================================================
//  Face-state helpers shared by the wave and particle channels,
//  numerics/faceState.H
//=====================================================================

namespace wpd
{

//- Realizability cleaning for a RECONSTRUCTED face state.  A non-finite or
//- non-positive limited state falls back to the zero state: the face flux
//- then receives only the neighbour half-space contribution, which is the
//- physical one-sided flux of a vacuum face.  No density floor is applied.
inline void sanitiseFace(Cons& W, const GasModel& gas)
{
    if (!std::isfinite(W.rho) || !(W.rho > 0))
    {
        W = Cons();
        return;
    }
    const Real eKin = 0.5*magSqr(W.rhoU)/W.rho;
    const Real eMin = eKin + 1.0e-12*W.rho*gas.R;
    if (!(W.rhoE >= eMin)) W.rhoE = eMin;
}

//- Fill the tangential part of the face gradient from the reconstructed
//- slopes.  The three projections (tg.u0 & e[d], tg.u1 & e[d], tg.u2 & e[d])
//- do not depend on the test direction, so they are formed once per face
//- instead of once per (a,d) pair.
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

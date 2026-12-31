#ifndef UNILOWP_FACE_STATE_H
#define UNILOWP_FACE_STATE_H

#include <cmath>

#include "numerics/kineticModel.H"
#include "numerics/reconstruction.H"

namespace unilowp
{

inline void fillTangentialGrad
(
    FaceGradient&          faceGradient,
    const FaceTangentialGradient& tangentialGrad,
    const Vec3         e[3],
    const PetscInt     nd
)
{
    for (PetscInt d = 1; d < nd; ++d)
    {
        faceGradient.drho[d] = tangentialGrad.rho & e[d];
        faceGradient.dT[d]   = tangentialGrad.T   & e[d];
    }

    Real dub[3][3] = {};
    for (PetscInt d = 1; d < nd; ++d)
    {
        dub[d][0] = tangentialGrad.u0 & e[d];
        dub[d][1] = tangentialGrad.u1 & e[d];
        dub[d][2] = tangentialGrad.u2 & e[d];
    }
    for (PetscInt a = 0; a < nd; ++a)
    {
        for (PetscInt d = 1; d < nd; ++d)
        {
            Real dv = 0;
            for (PetscInt b = 0; b < nd; ++b) dv += dub[d][b]*e[a][b];
            faceGradient.du[a][d] = dv;
        }
    }
}

//- Over-relaxed correction of the face-normal derivative (Jasak, thesis
//- Eq.3.32-3.34; same split as OpenFOAM's nonOrthDeltaCoeffs +
//- non-orthogonal correction).
//-
//- The two-point part already uses the over-relaxed coefficient
//- A/(d.n), but that coefficient alone reproduces a linear field only when
//- the center line d is normal to the face.  On a skew face the remainder
//-
//-     k_f = S_f - A d/(d.n) = -A tan(theta) t
//-
//- still has to be projected on the gradient, which leaves a purely
//- tangential correction to the normal component:
//-
//-     dPhi/dn = (Phi_N - Phi_O)/(d.n) - tan(theta) dPhi/dt.
//-
//- Without it the operator is not linear-exact: on a graded triangular mesh
//- the per-cell residual reaches ~0.3 of |grad Phi|, while it is exactly
//- zero on a rectangular (orthogonal) mesh.  Must be called AFTER
//- fillTangentialGrad(), because the correction needs the tangential parts.
inline void applySkewCorrection
(
    FaceGradient&      g,
    const Vec3&    d,
    const Vec3     e[3],
    const PetscInt nd
)
{
    const Real dN = d & e[0];
    if (std::fabs(dN) < VSMALL) return;

    for (PetscInt k = 1; k < nd; ++k)
    {
        const Real tk = (d & e[k])/dN;
        if (tk == 0) continue;
        g.drho[0] -= tk*g.drho[k];
        g.dT[0]   -= tk*g.dT[k];
        for (PetscInt a = 0; a < nd; ++a)
        {
            g.du[a][0] -= tk*g.du[a][k];
        }
    }
}

}

#endif

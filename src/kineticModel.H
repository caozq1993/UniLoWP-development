#ifndef WPD_KINETIC_MODEL_H
#define WPD_KINETIC_MODEL_H

#include <cmath>

#include "meshTools.H"

//=====================================================================
//  Kinetic model layer, kineticModel.H
//  Reference: Liu & Xu, "Wave-Particle Decomposition for Kinetic
//  Equations I: Theory and Numerics", arXiv:2606.26915.
//
//  This header holds everything that depends on the gas model but not on
//  the spatial discretisation:
//
//    * GasModel               -- R, nDOF, Pr (monatomic / diatomic)
//    * horizonWeights()       -- Eq.(60): A0 = 1-e^{-eta}, A1 = 1-(1+eta)e^{-eta}
//    * maxwellHalfMoments()   -- Eq.(3)/(4): half-space Maxwellian moments
//    * consToPrim()/primToCons()
//    * fluxTowardsWall(), reflectedWallDensity() -- diffuse-wall mass balance
//    * faceFrame() and the face-local momentum helpers used by the flux
//
//  Nothing here allocates or touches the mesh, so it can be unit-tested
//  against the paper's closed forms (tools/flux_test.C).
//=====================================================================

namespace wpd
{

//- Vacuum floor used in every quotient of the conserved state.  rho -> 0
//- makes T and |u| meaningless, so both are evaluated only above it.
constexpr Real rhoFloorFlux = 1.0e-12;

constexpr int VELDIM = 3;
constexpr int NQMAX  = VELDIM + 2;

//- Gas model of the relaxation target.  nDOF counts translational (always
//- three, even in 2-D, because v_z carries energy) plus rotational degrees
//- of freedom, so gamma = 1 + 2/nDOF and a diatomic gas is nDOF = 5.
struct GasModel
{
    Real     R    = 1.0;
    PetscInt nDOF = 3;
    Real     Pr   = 1.0;   //- Shakhov Prandtl number; 1 for BGK

    Real gamma() const { return 1.0 + 2.0/static_cast<Real>(nDOF); }
    Real cv() const    { return R/(gamma() - 1.0); }
    Real cp() const    { return gamma()*cv(); }
};

//- Eq.(60): horizon decay weights.  A0 is the equilibrium share of the wave,
//- A1 the share of its first-order (Navier-Stokes) correction.  Both vanish
//- as eta -> 0 (free molecular) and both tend to one as eta -> infinity
//- (continuum).  eta is floored at zero and exp is cut at eta = 40 so a
//- diverging horizon cannot produce NaN or a needless underflow.
inline void horizonWeights
(
    const Real eta,
    Real&      A0,
    Real&      A1
)
{
    if (!(eta >= 0) || !std::isfinite(eta))
    {
        A0 = 0;
        A1 = 0;
        return;
    }
    const Real em = (eta > 40.0) ? Real(0) : std::exp(-eta);
    A0 = 1.0 - em;
    A1 = 1.0 - (1.0 + eta)*em;
}

//- Half-space Maxwellian moments, Eq.(3) of the paper.  Returns the mass
//- (A), normal-momentum (B), normal energy (C) and normal heat (D) moments of
//- the positive (u_n > 0) or negative (u_n < 0) half of a Maxwellian with
//- density rho, normal velocity Un and most probable speed sig = sqrt(R T).
inline void maxwellHalfMoments
(
    const Real rho,
    const Real Un,
    const Real sig,
    const bool positive,
    Real& A, Real& B, Real& C, Real& D
)
{
    if (rho <= 0 || sig <= 0)
    {
        A = B = C = D = 0;
        return;
    }

    const Real a   = Un/sig;
    const Real phi = 0.39894228040143267794*std::exp(-0.5*a*a);
    const Real Phi = 0.5*(1.0 + std::erf(a*0.70710678118654752440));

    if (positive)
    {
        A = rho*Phi;
        B = rho*sig    *(a*Phi + phi);
        C = rho*sig*sig*((a*a + 1.0)*Phi + a*phi);
        D = rho*sig*sig*sig
           *((a*a*a + 3.0*a)*Phi + (a*a + 2.0)*phi);
    }
    else
    {
        const Real Pm = 1.0 - Phi;
        A = rho*Pm;
        B = rho*sig    *(a*Pm - phi);
        C = rho*sig*sig*((a*a + 1.0)*Pm - a*phi);
        D = rho*sig*sig*sig
           *((a*a*a + 3.0*a)*Pm - (a*a + 2.0)*phi);
    }
}

//- Conserved -> primitive.  A cell below the vacuum floor reports a zero
//- state instead of a quotient of two zeros.
inline void consToPrim
(
    const Cons&     W,
    const GasModel& gas,
    Prim&           prim
)
{
    if (W.rho <= rhoFloorFlux)
    {
        prim.rho = 0;
        prim.U   = Vec3(0, 0, 0);
        prim.T   = 0;
        return;
    }

    prim.rho = W.rho;
    prim.U   = W.rhoU/W.rho;
    const Real p = (gas.gamma() - 1.0)
                 *(W.rhoE - 0.5*magSqr(W.rhoU)/W.rho);
    prim.T = std::max(p/(W.rho*gas.R), Real(0));
}

//- Eq.(26): mass flux of a half-space towards a wall.  sgn = +1 means the
//- face normal points from the owner into the wall, so the incoming half is
//- the negative one.
inline Real fluxTowardsWall
(
    const Real rho,
    const Real Un,
    const Real sig,
    const int  sgn
)
{
    Real A, B, C, D;
    if (sgn > 0)
    {
        maxwellHalfMoments(rho, Un, sig, false, A, B, C, D);
        return -B;
    }
    maxwellHalfMoments(rho, Un, sig, true, A, B, C, D);
    return B;
}

//- Eq.(27): density of the reflected wall Maxwellian from exact mass balance.
inline Real reflectedWallDensity
(
    const int   dir,
    const Real  Rgas,
    const Real  rhoIn,
    const Vec3& UIn,
    const Real  TIn,
    const Vec3& Uw,
    const Real  Tw,
    const int   sgn
)
{
    const Real sigIn = std::sqrt(std::max(Rgas*TIn, VSMALL_));
    const Real sigW  = std::sqrt(std::max(Rgas*Tw,  VSMALL_));
    const Real fin = fluxTowardsWall(rhoIn, UIn[dir], sigIn, sgn);
    const Real fw  = fluxTowardsWall(1.0, Uw[dir], sigW, -sgn);
    return (fw > 0) ? fin/fw : Real(0);
}

//- Face-local orthonormal frame: e[0] = outward unit normal, e[1..] tangential.
inline void faceFrame
(
    const Vec3& nrm,
    const int   nd,
    const Vec3& planeNormal,
    Vec3        e[3]
)
{
    e[0] = nrm;
    e[1] = Vec3(0, 0, 0);
    e[2] = Vec3(0, 0, 0);

    if (nd == 2)
    {
        e[1] = normalised(planeNormal ^ nrm);
    }
    else if (nd >= 3)
    {
        int ax = 0;
        Real amin = GREAT_;
        for (int d = 0; d < 3; ++d)
        {
            if (std::fabs(nrm[d]) < amin) { amin = std::fabs(nrm[d]); ax = d; }
        }
        Vec3 axis(0, 0, 0);
        axis[ax] = 1.0;
        e[1] = normalised(axis ^ nrm);
        e[2] = nrm ^ e[1];
    }
}

inline Vec3 localise(const Vec3& U, const Vec3 e[3], const int nd)
{
    Vec3 Ul(0, 0, 0);
    for (int a = 0; a < nd; ++a) Ul[a] = U & e[a];
    return Ul;
}

inline Vec3 delocalise(const Vec3& Ul, const Vec3 e[3], const int nd)
{
    Vec3 U(0, 0, 0);
    for (int a = 0; a < nd; ++a) U += Ul[a]*e[a];
    return U;
}

inline Vec3 globalMomentumFlux(const Real F[], const Vec3 e[3], const int nd)
{
    Vec3 Fmom = F[1]*e[0];
    if (nd > 1) Fmom += F[2]*e[1];
    if (nd > 2) Fmom += F[3]*e[2];
    return Fmom;
}

//- Primitive gradients of one face, expressed in the face frame:
//-   drho[a] = d rho / d x_a,  dT[a] = d T / d x_a,  du[a][b] = d U_a / d x_b.
struct FaceGrad
{
    Real drho[3];
    Real dT[3];
    Real du[3][3];

    FaceGrad()
    {
        for (int a = 0; a < 3; ++a)
        {
            drho[a] = 0;
            dT[a] = 0;
            for (int b = 0; b < 3; ++b) du[a][b] = 0;
        }
    }
};

}

#endif

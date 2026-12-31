#ifndef UNILOWP_KINETIC_MODEL_H
#define UNILOWP_KINETIC_MODEL_H

#include <cmath>
#include <vector>

#include "config/gasModel.H"
#include "core/meshTools.H"

namespace unilowp
{

constexpr int VELDIM = 3;
constexpr int NQMAX  = VELDIM + 2;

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

    A0 = -std::expm1(-eta);

    if (eta < 1.0e-2)
    {
        const Real em = std::exp(-eta);
        Real term = 0.5*eta*eta;
        Real sum  = term;
        for (int n = 3; n <= 40; ++n)
        {
            term *= eta/static_cast<Real>(n);
            sum  += term;
            if (term < 1.0e-20*sum) break;
        }
        A1 = em*sum;
        return;
    }

    //- Drop the neglected tail (1+eta)*exp(-eta) only once it is below machine
    //- precision, rather than comparing against a hand-rounded eta cutoff.
    const Real em   = std::exp(-eta);
    const Real tail = (1.0 + eta)*em;
    A1 = (tail < MACHINE_EPS) ? Real(1) : 1.0 - tail;
}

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

    //- Half-space probabilities via erfc, never 1 - Phi: for |a| > ~11.5
    //- the complementary mass 1 - Phi(a) falls below the double-precision
    //- spacing of Phi ~ 1 and silently rounds to zero, dropping the side's
    //- moments entirely.  erfc carries full relative precision down to the
    //- denormal range, so the exponentially thin tail of an adverse-drift
    //- half space keeps its true (tiny) moments.
    const Real Phi = 0.5*std::erfc(-a*0.70710678118654752440);
    const Real Pm  = 0.5*std::erfc( a*0.70710678118654752440);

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
        A = rho*Pm;
        B = rho*sig    *(a*Pm - phi);
        C = rho*sig*sig*((a*a + 1.0)*Pm - a*phi);
        D = rho*sig*sig*sig
           *((a*a*a + 3.0*a)*Pm - (a*a + 2.0)*phi);
    }
}

//- Conserved -> primitive, as a pure algebraic conversion of a realizable
//- state.  Vacuum classification belongs to the caller's realizability mask
//- (e.g. isResolvable), not to an absolute density floor: scaling a state by an
//- arbitrarily small wave share must leave U and T unchanged.  A zero or
//- non-realizable input reports a zero primitive state and returns false.
inline bool conservedToPrimitive
(
    const ConservedState&     W,
    const GasModel& gas,
    PrimitiveState&           prim
)
{
    prim.rho = 0;
    prim.U   = Vec3(0, 0, 0);
    prim.T   = 0;

    if (!(W.rho > 0) || !std::isfinite(W.rho) || !std::isfinite(W.rhoE))
    {
        return false;
    }

    const Real eInt = internalEnergyDensity(W);
    if (!(eInt > 0) || !std::isfinite(eInt)) return false;

    const Real T = (gas.gamma() - 1.0)*eInt/(W.rho*gas.R);
    if (!(T > 0) || !std::isfinite(T)) return false;

    const Vec3 U = W.rhoU/W.rho;
    if (!std::isfinite(U.x) || !std::isfinite(U.y) || !std::isfinite(U.z))
    {
        return false;
    }

    prim.rho = W.rho;
    prim.U   = U;
    prim.T   = T;
    return true;
}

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
    const Real sigIn = std::sqrt(std::max(Rgas*TIn, VSMALL));
    const Real sigW  = std::sqrt(std::max(Rgas*Tw,  VSMALL));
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
        e[1] = normalized(planeNormal ^ nrm);
    }
    else if (nd >= 3)
    {
        int ax = 0;
        Real amin = GREAT;
        for (int d = 0; d < 3; ++d)
        {
            if (std::fabs(nrm[d]) < amin) { amin = std::fabs(nrm[d]); ax = d; }
        }
        Vec3 axis(0, 0, 0);
        axis[ax] = 1.0;
        e[1] = normalized(axis ^ nrm);
        e[2] = nrm ^ e[1];
    }
}

inline Vec3 globalToFaceFrame(const Vec3& U, const Vec3 e[3], const int nd)
{
    Vec3 Ul(0, 0, 0);
    for (int a = 0; a < nd; ++a) Ul[a] = U & e[a];
    return Ul;
}

inline Vec3 faceFrameToGlobal(const Vec3& Ul, const Vec3 e[3], const int nd)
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
struct FaceGradient
{
    Real drho[3];
    Real dT[3];
    Real du[3][3];

    FaceGradient()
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

#ifndef WPD_KINETIC_MODEL_H
#define WPD_KINETIC_MODEL_H

#include <cmath>
#include <vector>

#include "config/gasModel.H"
#include "core/meshTools.H"

namespace wpd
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

    const Real em = (eta > 40.0) ? Real(0) : std::exp(-eta);
    A1 = 1.0 - (1.0 + eta)*em;
}

//- Horizon kernel moments
//-   A_k(eta) = 1 - exp(-eta) * sum_{j=0..k} eta^j/j!,   k = 0..3.
//- They are the normalised time moments of the exponential horizon kernel:
//-   int_0^{T_h} exp(-nu*sigma) sigma^k dsigma
//-       = k!/nu^{k+1} * A_k(nu*T_h),
//- so A_0 and A_1 are exactly the weights of horizonWeights() and a constant
//- target integrated over the whole horizon reproduces A_0*H and
//- tau*A_1*H.
//
//- Small eta: 1 - e^{-eta} sum_{j<=k} eta^j/j! = e^{-eta} sum_{n>=k+1} eta^n/n!
//- has only positive terms, so it carries no cancellation.  The series is
//- summed until its terms are negligible against the partial sum, which
//- makes the helper accurate for every eta below 50.  Above that, e^{-eta}
//- is below 2e-22 and the direct form is exact to double precision.
inline Real kernelAK
(
    const Real eta,
    const int  k
)
{
    if (!(eta > 0) || !std::isfinite(eta)) return 0;
    const int kk = (k < 0) ? 0 : ((k > 3) ? 3 : k);

    if (eta < 50.0)
    {
        Real term = 1.0;   //- eta^n/n! at n = 0
        Real sum  = 0.0;
        constexpr int nMax = 400;
        for (int n = 0; n <= nMax; ++n)
        {
            if (n > kk) sum += term;
            term *= eta/static_cast<Real>(n + 1);
            if (n > kk && term < 1.0e-20*sum) break;
        }
        return std::exp(-eta)*sum;
    }

    Real poly = 1.0;
    Real term = 1.0;
    for (int j = 1; j <= kk; ++j)
    {
        term *= eta/static_cast<Real>(j);
        poly += term;
    }
    return 1.0 - std::exp(-eta)*poly;
}

//- One segment [sigma_k, sigma_k+1] of a characteristic integral with a
//- target H that is linear in the characteristic time,
//-   H(sigma) = Hk + (sigma - sigma_k)*Sk,     tau = 1/nu,
//-   z = (sigma_k+1 - sigma_k)/tau,            E = exp(-sigma_k/tau).
//- The moments are those of the exponential kernel, normalised by tau:
//-   K0 = E*(A_0(z)*Hk + tau*A_1(z)*Sk)
//-      = (1/tau) * int_segment exp(-sigma/tau) H dsigma,
//-   K1 = E*(tau*A_1(z)*Hk + 2*tau^2*A_2(z)*Sk)
//-      = (1/tau) * int_segment exp(-sigma/tau) (sigma - sigma_k) H dsigma.
//- The caller adds sigma_k*K0 to K1 for the full first moment.  The tau
//- normalisation is the one of Eq.(60): a constant target over the whole
//- horizon gives K0 = A_0(eta)*H and K1_total = tau*A_1(eta)*H.
inline void segmentK0K1
(
    const Real  z,
    const Real  E,
    const Real  tau,
    const Real  Hk,
    const Real  Sk,
    Real&       K0,
    Real&       K1
)
{
    K0 = 0;
    K1 = 0;
    //- A degenerate segment contributes nothing; a zero Hk is a valid zero
    //- contribution and passes the isfinite test.
    if (!(z > 0) || !std::isfinite(z) || !std::isfinite(E)
        || !(tau > 0) || !std::isfinite(tau)
        || !std::isfinite(Hk) || !std::isfinite(Sk))
    {
        return;
    }

    const Real A0 = kernelAK(z, 0);
    const Real A1 = kernelAK(z, 1);
    const Real A2 = kernelAK(z, 2);

    K0 = E*(A0*Hk + tau*A1*Sk);
    K1 = E*(tau*A1*Hk + 2.0*tau*tau*A2*Sk);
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
//- state.  Vacuum classification belongs to the caller (StepDerived's
//- resolution mask), not to an absolute density floor: scaling a state by an
//- arbitrarily small wave share must leave U and T unchanged.  A zero or
//- non-realizable input reports a zero primitive state and returns false.
inline bool consToPrim
(
    const Cons&     W,
    const GasModel& gas,
    Prim&           prim
)
{
    prim.rho = 0;
    prim.U   = Vec3(0, 0, 0);
    prim.T   = 0;

    if (!(W.rho > 0) || !std::isfinite(W.rho) || !std::isfinite(W.rhoE))
    {
        return false;
    }

    const Real eInt = W.rhoE - 0.5*magSqr(W.rhoU)/W.rho;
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

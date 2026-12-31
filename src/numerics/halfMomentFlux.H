#ifndef UNILOWP_HALF_MOMENT_FLUX_H
#define UNILOWP_HALF_MOMENT_FLUX_H

#include <cmath>
#include <quadmath.h>

#include "numerics/kineticModel.H"

namespace unilowp
{
namespace halfmoment
{

//- Polynomial monomials in PECULIAR coordinates c = xi - U0:
//-   en, et1, et2 = exponents of peculiar normal/tangential velocities
//-   c_n, c_t1, c_t2, es = exponent of internal squared velocity S_int with
//-   E[S_int^es] = sig^(2es)*prod_{j<es}(nExtra + 2*j), nExtra = dof - nd.
//- Coefficients use hardware 80-bit extended precision (long double, dynamic
//- range ~1e-4932..1e4932) so log-density gradients on near-vacuum subnormal
//- densities (rho0 ~ 1e-317, where drho/rho0 can exceed double's max 1e308)
//- never overflow, without paying software __float128 multiply cost inside
//- the polynomial-pair inner loops.
struct Term
{
    long double c;
    int en, et1, et2, es;
};

struct Poly
{
    static constexpr int MAX_TERMS = 64;
    int n = 0;
    Term t[MAX_TERMS];

    void add(long double c, int en, int et1, int et2, int es)
    {
        if (c == 0.0L) return;
        for (int i = 0; i < n; ++i)
        {
            if (t[i].en == en && t[i].et1 == et1 && t[i].et2 == et2 && t[i].es == es)
            {
                t[i].c += c;
                return;
            }
        }
        if (n < MAX_TERMS)
        {
            t[n].c = c;
            t[n].en = en;
            t[n].et1 = et1;
            t[n].et2 = et2;
            t[n].es = es;
            ++n;
        }
    }
};

//- Expansion basis eta in peculiar velocity (orthogonal under G^0 with Gram
//- diagonals rho*gdiag, gdiag = [1, sig^2, ..., sig^2, (dof/2)*sig^4]):
//-   m = 0      -> 1
//-   m = 1 + j  -> c_j (j = 0..nd-1, j=0 is normal)
//-   m = nd + 1 -> H_c = 0.5*(c_n^2 + c_t1^2 [+c_t2^2] + S_int) - e_th
//- where e_th = (dof/2)*sig^2.  Spans the exact same polynomial space as lab
//- conserved moments {1, xi_j, E_lab} (WPD-I Eq.(53)) with well-conditioned
//- Gram matrix independent of U0/T0.
inline Poly basisPoly(const int m, const int nd, const long double e_th)
{
    Poly p;
    if (m == 0)
    {
        p.add(1.0L, 0, 0, 0, 0);
    }
    else if (m == nd + 1)
    {
        p.add(0.5L, 2, 0, 0, 0);
        p.add(0.5L, 0, 2, 0, 0);
        if (nd >= 3) p.add(0.5L, 0, 0, 2, 0);
        p.add(0.5L, 0, 0, 0, 1);
        p.add(-e_th, 0, 0, 0, 0);
    }
    else
    {
        const int j = m - 1;
        if (j == 0) p.add(1.0L, 1, 0, 0, 0);
        else if (j == 1) p.add(1.0L, 0, 1, 0, 0);
        else p.add(1.0L, 0, 0, 1, 0);
    }
    return p;
}

//- Physical conserved moment weight Psi_m(xi) = (1, xi_j, E_lab) in peculiar
//- coordinates via xi_j = c_j + U0_j.
inline Poly physPoly(const int m, const int nd, const double U0[])
{
    Poly p;
    if (m == 0)
    {
        p.add(1.0L, 0, 0, 0, 0);
    }
    else if (m == nd + 1)
    {
        p.add(0.5L, 2, 0, 0, 0);
        p.add(0.5L, 0, 2, 0, 0);
        if (nd >= 3) p.add(0.5L, 0, 0, 2, 0);
        p.add(0.5L, 0, 0, 0, 1);
        long double usq = 0.0L;
        for (int j = 0; j < nd; ++j)
        {
            const long double uj = static_cast<long double>(U0[j]);
            usq += uj*uj;
            if (j == 0) p.add(uj, 1, 0, 0, 0);
            else if (j == 1) p.add(uj, 0, 1, 0, 0);
            else p.add(uj, 0, 0, 1, 0);
        }
        p.add(0.5L*usq, 0, 0, 0, 0);
    }
    else
    {
        const int j = m - 1;
        if (j == 0) { p.add(1.0L, 1, 0, 0, 0); p.add(U0[0], 0, 0, 0, 0); }
        else if (j == 1) { p.add(1.0L, 0, 1, 0, 0); p.add(U0[1], 0, 0, 0, 0); }
        else { p.add(1.0L, 0, 0, 1, 0); p.add(U0[2], 0, 0, 0, 0); }
    }
    return p;
}

//- Multiply polynomial in c by peculiar velocity c_j.
inline Poly mulByC(const Poly& src, const int j)
{
    Poly p;
    for (int i = 0; i < src.n; ++i)
    {
        int en = src.t[i].en;
        int et1 = src.t[i].et1;
        int et2 = src.t[i].et2;
        if (j == 0) ++en;
        else if (j == 1) ++et1;
        else ++et2;
        p.add(src.t[i].c, en, et1, et2, src.t[i].es);
    }
    return p;
}

inline void appendScaled(Poly& dst, const Poly& src, const long double scale)
{
    for (int i = 0; i < src.n; ++i)
    {
        dst.add(scale*src.t[i].c, src.t[i].en, src.t[i].et1, src.t[i].et2, src.t[i].es);
    }
}

inline Poly lambdaPoly(const long double lam[], const int nd, const long double e_th)
{
    const int N = nd + 2;
    Poly p;
    for (int m = 0; m < N; ++m)
    {
        if (lam[m] == 0.0L) continue;
        appendScaled(p, basisPoly(m, nd, e_th), lam[m]);
    }
    return p;
}

//- Physical flux weight u_n * Psi_m(xi) = (c_n + U0_n) * physPoly_m in c.
inline Poly fluxWeightPoly(const int m, const int nd, const double U0[])
{
    const Poly base = physPoly(m, nd, U0);
    Poly p = mulByC(base, 0);
    appendScaled(p, base, static_cast<long double>(U0[0]));
    return p;
}

//- Spatial derivative polynomial a(xi) = sum_{k=0}^{nd-1} xi_k (lambda_k . eta)
//- with xi_k = c_k + U0_k and lambda_k in eta basis.
inline Poly buildSpatialPoly(
    const long double lambda[3][5], const int nd, const long double e_th, const double U0[])
{
    Poly p;
    for (int k = 0; k < nd; ++k)
    {
        const Poly ak = lambdaPoly(lambda[k], nd, e_th);
        appendScaled(p, mulByC(ak, k), 1.0L);
        appendScaled(p, ak, static_cast<long double>(U0[k]));
    }
    return p;
}

//- Central (peculiar) half-space moments M_k^+ = int_{u>0} (u-Un)^k G_n(u) du
//- and M_k^- = int_{u<0} (u-Un)^k G_n(u) du.  Half-normal quadrature weights
//- and erfc/exp are evaluated in __float128, and the short recurrence
//-   M_0^+ = rho*Phi, M_1^+ = sig^2*dens,
//-   M_k^+ = sig^2*dens*(-Un)^(k-1) + (k-1)*sig^2*M_{k-2}^+  (k >= 2),
//-   M_k^-(Un) = (-1)^k M_k^+(-Un)
//- is accumulated in __float128 before rounding to hardware long double.
//- Here dens = rho/(sqrt(2*pi)*sig)*exp(-Un^2/(2*sig^2)) = G_c(-Un).
struct CentralHalfI
{
    long double p[16];
    long double m[16];
};

inline void halfCentralPlusQ(
    const __float128 rQ, const __float128 uQ, const __float128 sQ, __float128 out[16])
{
    const __float128 twoQ = static_cast<__float128>(2.0);
    const __float128 halfQ = static_cast<__float128>(0.5);
    const __float128 piQ = strtoflt128("3.141592653589793238462643383279502884", nullptr);
    const __float128 sqrt2Q = sqrtq(twoQ);
    const __float128 aQ = uQ/sQ;
    const __float128 s2Q = sQ*sQ;
    const __float128 dens = (rQ/(sqrtq(twoQ*piQ)*sQ))*expq(-halfQ*aQ*aQ);

    out[0] = rQ*halfQ*erfcq(-aQ/sqrt2Q);
    out[1] = s2Q*dens;
    const __float128 negU = -uQ;
    __float128 powTerm = negU;
    for (int k = 2; k < 16; ++k)
    {
        out[k] = s2Q*dens*powTerm + static_cast<__float128>(k - 1)*s2Q*out[k - 2];
        powTerm *= negU;
    }
}

inline void halfCentralNormalMoments(
    const long double rho, const long double Un, const long double sig, CentralHalfI& I)
{
    const __float128 rQ = static_cast<__float128>(rho);
    const __float128 sQ = static_cast<__float128>(sig);
    __float128 qp[16], qm[16];
    halfCentralPlusQ(rQ, static_cast<__float128>(Un), sQ, qp);
    halfCentralPlusQ(rQ, -static_cast<__float128>(Un), sQ, qm);
    for (int k = 0; k < 16; ++k)
    {
        I.p[k] = static_cast<long double>(qp[k]);
        I.m[k] = static_cast<long double>((k % 2) ? -qm[k] : qm[k]);
    }
}

struct MomentEvalCtx
{
    CentralHalfI I;
    long double cm[8] = {};   //- tangential central normal moments E[c_t^k]
    long double sm[4] = {};   //- internal-mode moments E[S_int^es]
};

inline MomentEvalCtx makeMomentEvalCtx(
    const GasModel& gas, const int nd, const long double rho, const long double U0n,
    const long double sig)
{
    MomentEvalCtx c;
    halfCentralNormalMoments(rho, U0n, sig, c.I);
    const long double s2 = sig*sig;
    const long double nExtra = static_cast<long double>(gas.dof() - nd);
    for (int k = 0; k < 8; ++k)
    {
        if (k % 2) { c.cm[k] = 0.0L; continue; }
        long double v = 1.0L;
        for (int j = 1; j <= k; j += 2) v *= static_cast<long double>(j)*s2;
        c.cm[k] = v;
    }
    for (int es = 0; es < 4; ++es)
    {
        long double pr = 1.0L, s = 1.0L;
        for (int j = 0; j < es; ++j)
        {
            pr *= (nExtra + static_cast<long double>(2*j));
            s *= s2;
        }
        c.sm[es] = pr*s;
    }
    return c;
}

//- int_{side} polyA * polyB G dxi (both in peculiar c coordinates)
inline long double evalPolyPairSide(
    const Poly& polyA, const Poly& polyB,
    const bool sidePlus, const MomentEvalCtx& ctx)
{
    long double sum = 0.0L;
    for (int a = 0; a < polyA.n; ++a)
    {
        const Term& ta = polyA.t[a];
        const long double ca = ta.c;
        const int e0 = ta.en, e1 = ta.et1, e2 = ta.et2, es0 = ta.es;
        for (int b = 0; b < polyB.n; ++b)
        {
            const Term& tb = polyB.t[b];
            const long double m = sidePlus ? ctx.I.p[e0 + tb.en] : ctx.I.m[e0 + tb.en];
            sum += ca * tb.c * m * ctx.cm[e1 + tb.et1] * ctx.cm[e2 + tb.et2] * ctx.sm[es0 + tb.es];
        }
    }
    return sum;
}

//- Spatial logarithmic derivative coefficients in eta basis (WPD-I Eq.(54)):
//- a^(m) = d_{x_m} ln G^0 projected onto orthogonal peculiar basis eta:
//-   c_0 = (d_{x_m} rho)/rho0,  c_{1+j} = (d_{x_m} U_j)/sig^2,
//-   c_{N-1} = (d_{x_m} T)/(R*T0^2).
inline bool solveSpatialLambdas(
    const GasModel& gas, const int nd, const double rho0, const double U0[],
    const double T0, const FaceGradient& g, long double lamOut[3][5]
)
{
    (void)U0;
    const int N = nd + 2;
    for (int m = 0; m < 3; ++m)
        for (int j = 0; j < 5; ++j) lamOut[m][j] = 0.0L;

    if (!(rho0 > 0) || !(T0 > 0) || !std::isfinite(rho0) || !std::isfinite(T0)
        || !(gas.R > 0)) return false;

    const long double rhoL = static_cast<long double>(rho0);
    const long double RL = static_cast<long double>(gas.R);
    const long double TL = static_cast<long double>(T0);
    const long double sig2L = RL*TL;
    for (int m = 0; m < nd; ++m)
    {
        long double c[5] = {};
        c[0] = static_cast<long double>(g.drho[m])/rhoL;
        for (int j = 0; j < nd; ++j) c[1 + j] = static_cast<long double>(g.du[j][m])/sig2L;
        c[N - 1] = static_cast<long double>(g.dT[m])/(RL*TL*TL);
        for (int j = 0; j < N; ++j)
        {
            if (!std::isfinite(c[j])) return false;
            lamOut[m][j] = c[j];
        }
    }
    return true;
}

//- Core wave interface flux moment evaluation from half-space integration of
//-   f_W = G^0 [ b0 + ba a(xi) + bt a_t(xi) ] (WPD-I Eq.(56)-(59)).
//- a(xi) = sum_m u_m (lambda_m . eta) is the single continuous spatial
//- derivative polynomial of G^0, shared by both half-spaces so the two
//- half-space integrals sum to the full-space moment of Eq.(57).
//- a_t = ct . eta is fixed by conservation compatibility Eq.(55)
//-   int psi (a + a_t) G^0 dxi = 0.
//- Since eta is orthogonal under G^0 and spans the same polynomial space as
//- psi, compatibility projected on eta_l is diagonal:
//-   ct_l = -(int_{all xi} eta_l a G^0)/(rho0*g_l).
//- Physical flux integrals use lab weights xi_n*Psi_m(xi) (fluxWeightPoly).
inline bool computeHalfMomentWaveFluxCore(
    const GasModel& gas, const int nd, const double rho0, const double U0[],
    const double T0, const long double lambda[3][5],
    const double b0, const double ba, const double bt,
    double F[5]
)
{
    for (int m = 0; m < 5; ++m) F[m] = 0.0;
    if (!(rho0 > 0) || !(T0 > 0) || !(gas.R > 0)) return false;

    const int N = nd + 2;
    const long double dofL = static_cast<long double>(gas.dof());
    const long double rhoL = static_cast<long double>(rho0);
    const long double sig2L = static_cast<long double>(gas.R)*static_cast<long double>(T0);
    const long double e_th = 0.5L*dofL*sig2L;
    const long double varH = 0.5L*dofL*sig2L*sig2L;

    const long double U0nL = static_cast<long double>(U0[0]);
    const MomentEvalCtx ctx = makeMomentEvalCtx(gas, nd, rhoL, U0nL, sqrtl(sig2L));
    const Poly polyA = buildSpatialPoly(lambda, nd, e_th, U0);
    Poly one;
    one.add(1.0L, 0, 0, 0, 0);

    long double ct[5] = {};
    const long double g0L = rhoL;
    const long double gjL = rhoL*sig2L;
    const long double gEL = rhoL*varH;
    for (int l = 0; l < N; ++l)
    {
        const Poly el = basisPoly(l, nd, e_th);
        const long double rhs = -(evalPolyPairSide(el, polyA, true, ctx)
                                + evalPolyPairSide(el, polyA, false, ctx));
        const long double gL = (l == 0) ? g0L : ((l < N - 1) ? gjL : gEL);
        ct[l] = rhs/gL;
        if (!std::isfinite(ct[l])) return false;
    }

    const Poly lamTPoly = lambdaPoly(ct, nd, e_th);
    const long double b0L = static_cast<long double>(b0);
    const long double baL = static_cast<long double>(ba);
    const long double btL = static_cast<long double>(bt);

    for (int m = 0; m < N; ++m)
    {
        const Poly wm = fluxWeightPoly(m, nd, U0);
        const long double fP = b0L*evalPolyPairSide(wm, one, true, ctx)
                             + baL*evalPolyPairSide(wm, polyA, true, ctx)
                             + btL*evalPolyPairSide(wm, lamTPoly, true, ctx);
        const long double fM = b0L*evalPolyPairSide(wm, one, false, ctx)
                             + baL*evalPolyPairSide(wm, polyA, false, ctx)
                             + btL*evalPolyPairSide(wm, lamTPoly, false, ctx);
        F[m] = static_cast<double>(fP + fM);
        if (!std::isfinite(F[m])) return false;
    }
    return true;
}

}
}

#endif

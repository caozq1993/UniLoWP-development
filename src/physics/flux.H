#ifndef WPD_FLUX_H
#define WPD_FLUX_H

#include <cmath>

#include "physics/kineticModel.H"
#include "physics/relaxTarget.H"
#include "state/kineticHorizon.H"

namespace wpd
{

inline void nsStress
(
    const Real      mu,
    const GasModel& gas,
    const FaceGrad& g,
    const int       dir,
    const int       nd,
    Real            tn[3],
    Real&           qn
)
{
    Real div = 0;
    for (int b = 0; b < nd; ++b) div += g.du[b][b];

    const Real bulk = (2.0/3.0)*mu*div;
    for (int a = 0; a < nd; ++a)
    {
        const Real visc = mu*(g.du[a][dir] + g.du[dir][a]);
        tn[a] = (a == dir) ? (visc - bulk) : visc;
    }

    qn = -gas.cp()*mu*g.dT[dir];
}

//- Eq.(59) b_t term: the time-derivative moment of the equilibrium flux.
inline void integralDtMoment
(
    const int       dir,
    const int       nd,
    const Real      rho,
    const Vec3&     U,
    const Real      T,
    const GasModel& gas,
    const FaceGrad& g,
    Real            Mdt[NQMAX],
    const bool      wallFace
)
{
    if (rho <= 0)
    {
        for (int n = 0; n < nd + 2; ++n) Mdt[n] = 0;
        return;
    }

    const Real p   = rho*gas.R*T;
    const Real cpR = gas.cp()/gas.R;
    const Real enthalpyTotal = 0.5*magSqr(U) + cpR*gas.R*T;

    Real dt_rho = 0;
    Real dt_mom[3] = {0, 0, 0};
    Real dt_en = 0;

    for (int e = 0; e < nd; ++e)
    {
        const Real dFe_rho = U[e]*g.drho[e] + rho*g.du[e][e];

        Real dFe_mom[3] = {0, 0, 0};
        for (int b = 0; b < nd; ++b)
        {
            const Real conv = U[b]*U[e]*g.drho[e];
            if (b == e)
            {
                dFe_mom[b] = conv + 2.0*rho*U[e]*g.du[e][e]
                           + gas.R*(T*g.drho[e] + rho*g.dT[e]);
            }
            else if (e < b)
            {
                dFe_mom[b] = conv + rho*U[b]*g.du[e][e]
                           + rho*U[e]*g.du[b][e];
            }
            else
            {
                dFe_mom[b] = conv + rho*U[e]*g.du[b][e]
                           + rho*U[b]*g.du[e][e];
            }
        }

        Real su = 0;
        for (int a = 0; a < nd; ++a) su += U[a]*g.du[a][e];
        const Real dFe_en = enthalpyTotal*dFe_rho
                          + rho*U[e]*(su + cpR*gas.R*g.dT[e]);

        dt_rho -= dFe_rho;
        for (int b = 0; b < nd; ++b) dt_mom[b] -= dFe_mom[b];
        dt_en -= dFe_en;
    }

    Real dt_U[3] = {0, 0, 0};
    for (int a = 0; a < nd; ++a)
    {
        dt_U[a] = (dt_mom[a] - U[a]*dt_rho)/rho;
    }

    Real dt_K = 0;
    for (int a = 0; a < nd; ++a) dt_K += U[a]*dt_mom[a];
    dt_K -= 0.5*magSqr(U)*dt_rho;
    const Real dt_p = (gas.gamma() - 1.0)*(dt_en - dt_K);

    if (wallFace)
    {
        for (int n = 0; n < nd + 2; ++n) Mdt[n] = 0;
        Mdt[1 + dir] = dt_p;
        return;
    }

    const Real dt_T = (dt_p - gas.R*T*dt_rho)/(rho*gas.R);

    Real fluxEquil[NQMAX] = {};
    fluxEquil[0] = rho*U[dir];
    for (int a = 0; a < nd; ++a)
    {
        fluxEquil[1 + a] = rho*U[a]*U[dir] + ((a == dir) ? p : Real(0));
    }
    fluxEquil[1 + nd] = rho*U[dir]*enthalpyTotal;

    for (int n = 0; n < nd + 2; ++n)
    {
        Mdt[n] = dt_rho*(fluxEquil[n]/rho);
    }

    for (int a = 0; a < nd; ++a)
    {
        Mdt[0] += dt_U[a]*((a == dir) ? rho : Real(0));
        for (int b = 0; b < nd; ++b)
        {
            Mdt[1 + b] += dt_U[a]
                       *(rho*(((b == a) ? U[dir] : Real(0))
                             + ((a == dir) ? U[b] : Real(0))));
        }

        Real dFe_en = 0;
        if (a == dir)
        {
            Real st = 0;
            for (int e = 0; e < nd; ++e)
            {
                if (e != dir) st += U[e]*U[e];
            }
            dFe_en = rho*(1.5*U[dir]*U[dir] + 0.5*st + cpR*gas.R*T);
        }
        else
        {
            dFe_en = rho*U[a]*U[dir];
        }
        Mdt[1 + nd] += dt_U[a]*dFe_en;
    }

    Mdt[1 + dir] += dt_T*rho*gas.R;
    Mdt[1 + nd] += dt_T*(cpR*rho*U[dir]*gas.R);
}

struct GksState
{
    Real rho = 0;
    Vec3 U{0, 0, 0};
    Real T   = 0;
    Real p   = 0;
};

inline GksState interfaceState
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const Cons&     consL,
    const Cons&     consR,
    PetscInt*       nFallback = nullptr
)
{
    Prim primitiveL, primitiveR;
    const bool validL = consToPrim(consL, gas, primitiveL);
    const bool validR = consToPrim(consR, gas, primitiveR);

    GksState st;

    //- No usable input side at all: a genuinely empty interface.  Callers
    //- treat this as vacuum (zero equilibrium group); this is the normal
    //- path of a vacuum face, not a defect, and is not counted.
    if (!validL && !validR) return st;

    //- Per-side half-space moments.  An invalid side stays exactly zero and
    //- its primitives are never read, so no NaN can enter the combination
    //- through a 0*NaN product.  No density floor belongs on the INPUT
    //- sides: a projected side may carry rho*A0 below any physical vacuum
    //- threshold while its U and T remain well defined.  (The combined
    //- state below is subject to a representability floor, see there.)
    Real AL = 0, BL = 0, CL = 0, sL = 0;
    Real AR = 0, BR = 0, CR = 0, sR = 0;
    Real dMom;   //- discarded third normal moment (not needed here)
    if (validL)
    {
        sL = std::sqrt(gas.R*primitiveL.T);
        maxwellHalfMoments(primitiveL.rho, primitiveL.U[dir], sL, true,
                           AL, BL, CL, dMom);
    }
    if (validR)
    {
        sR = std::sqrt(gas.R*primitiveR.T);
        maxwellHalfMoments(primitiveR.rho, primitiveR.U[dir], sR, false,
                           AR, BR, CR, dMom);
    }

    const Real nTan = static_cast<Real>(gas.nDOF - 1);

    st.rho = AL + AR;
    for (int a = 0; a < nd; ++a)
    {
        if (a == dir)
        {
            st.U[a] = (BL + BR)/st.rho;
        }
        else
        {
            const Real uL = validL ? primitiveL.U[a] : Real(0);
            const Real uR = validR ? primitiveR.U[a] : Real(0);
            st.U[a] = (uL*AL + uR*AR)/st.rho;
        }
    }
    //- Internal energy WITHOUT the bulk-thermal subtraction.  The direct
    //- form E/rho - |U|^2/2 is a large-large difference: wherever the bulk
    //- energy dominates (strong shocks, oblique layers), its leading digits
    //- cancel and eint can lose its sign - the historical trigger of the
    //- fallback.  The identical quantity rearranges exactly (Pythagoras
    //- decomposition of the mixture of the two half-space distributions)
    //- into a sum of non-negative terms:
    //-   e = 1/2 [ wL^2 vL + wR^2 vR + wL wR (drn^2 + vL + vR) ]  normal
    //-     + 1/2 sum_t [ wL (uL_t - U_t)^2 + wR (uR_t - U_t)^2 ]  tangential drift
    //-     + 1/2 nTan (wL sL^2 + wR sR^2)                         tangential thermal
    //- with w_s = A_s/rho, v_s = C_s/A_s - (B_s/A_s)^2 the conditional
    //- normal variance of side s (>= 0 exactly) and drn the normal drift
    //- difference of the two half-space means.  Every term is a variance or
    //- a squared drift, so eint > 0 by construction whenever a usable side
    //- contributes (its thermal term alone is positive).
    Real vL = 0, vR = 0, m1L = 0, m1R = 0;
    if (validL && AL > 0)
    {
        m1L = BL/AL;
        vL  = std::max(CL/AL - m1L*m1L, Real(0));
    }
    if (validR && AR > 0)
    {
        m1R = BR/AR;
        vR  = std::max(CR/AR - m1R*m1R, Real(0));
    }
    const Real wL  = AL/st.rho;
    const Real wR  = AR/st.rho;
    const Real drn = m1L - m1R;

    Real eint = 0.5*(wL*wL*vL + wR*wR*vR + wL*wR*(drn*drn + vL + vR));
    for (int a = 0; a < nd; ++a)
    {
        if (a == dir) continue;
        if (validL)
        {
            const Real dL = primitiveL.U[a] - st.U[a];
            eint += 0.5*wL*dL*dL;
        }
        if (validR)
        {
            const Real dR = primitiveR.U[a] - st.U[a];
            eint += 0.5*wR*dR*dR;
        }
    }
    eint += 0.5*nTan*(wL*sL*sL + wR*sR*sR);
    const Real T = eint*(gas.gamma() - 1.0)/gas.R;

    //- The combination above is a sum of non-negative terms, hence
    //- realizable whenever the inputs are: rho > 0 and eint > 0 hold by
    //- construction.  Reaching the fallback below therefore means a
    //- non-finite input has leaked through, never physics.  A failed
    //- combination must NOT be silently clamped to T = 0: that state is
    //- not the moment of any distribution and feeds a bogus pressure into
    //- the flux groups.
    //- Representability floor: the interface state feeds divisions by rho
    //- downstream (the Chapman-Enskog time moment divides by the interface
    //- density), so a combined mass in the denormal range cannot be a
    //- usable equilibrium state.  This is NOT a physical vacuum threshold:
    //- it sits ~200 orders below any flow density and far below the
    //- projected wave shares, and the erfc-based half-space moments can
    //- produce such denormal slivers only where BOTH half spaces are
    //- exponentially thin tails (a free-molecular density minimum) - the
    //- same faces for which the combination carries no measurable state.
    //- The fallback ladder below handles them; for projected inputs the
    //- scale invariance of consToPrim returns the correctly A0-scaled
    //- state there, so the projection scaling is preserved.
    constexpr Real ifaceRhoFloor = 1.0e-250;
    if (st.rho > ifaceRhoFloor && std::isfinite(st.rho) && eint > 0
        && std::isfinite(T) && std::isfinite(magSqr(st.U)))
    {
        st.T = T;
        st.p = st.rho*gas.R*T;
        return st;
    }

    if (nFallback != nullptr) ++*nFallback;

    //- Exactly one usable side: fall back to that side's own conserved
    //- state, which consToPrim already accepted as realizable.
    if (validL != validR)
    {
        Prim p;
        if (consToPrim(validL ? consL : consR, gas, p))
        {
            st.rho = p.rho;
            st.U   = p.U;
            st.T   = p.T;
            st.p   = p.rho*gas.R*p.T;
            return st;
        }
        return GksState();   //- unreachable for a side consToPrim accepted
    }

    //- Two usable sides: the realizable set G = {rho > 0, eInt > 0} is
    //- convex (Zhang & Shu, JCP 229 (2010), Lemma 2.1), so the 50/50 mix of
    //- the two projected conserved states is realizable whenever both are.
    {
        Cons mix;
        mix.rho  = 0.5*(consL.rho  + consR.rho);
        mix.rhoU = 0.5*(consL.rhoU + consR.rhoU);
        mix.rhoE = 0.5*(consL.rhoE + consR.rhoE);
        Prim p;
        if (consToPrim(mix, gas, p))
        {
            st.rho = p.rho;
            st.U   = p.U;
            st.T   = p.T;
            st.p   = p.rho*gas.R*p.T;
            return st;
        }
    }
    return GksState();
}

//- Conservative face-normal derivative, used by the A1 group (Eq.54).
//- The two-point part (Phi_N - Phi_O)/(d.n) is the over-relaxed coefficient;
//- the tangential remainder is removed by faceState.H::applySkewCorrection.
struct FaceGradCons
{
    Real drho      = 0;
    Real drhoU[3]  = {0, 0, 0};
    Real drhoE     = 0;
};

inline void consGradToPrim
(
    const FaceGradCons& gc,
    const Real          rho,
    const Vec3&         U,
    const Real          T,
    const GasModel&     gas,
    const int           dir,
    FaceGrad&           g
)
{
    if (!(rho > 0))
    {
        g.drho[dir] = 0;
        g.dT[dir]   = 0;
        for (int a = 0; a < 3; ++a) g.du[a][dir] = 0;
        return;
    }

    g.drho[dir] = gc.drho;
    for (int a = 0; a < 3; ++a)
    {
        g.du[a][dir] = (gc.drhoU[a] - U[a]*gc.drho)/rho;
    }

    Real uDotRhoU = 0;
    for (int a = 0; a < 3; ++a) uDotRhoU += U[a]*gc.drhoU[a];

    g.dT[dir] = ((gas.gamma() - 1.0)
                 *(gc.drhoE - uDotRhoU + 0.5*magSqr(U)*gc.drho)
                 - gas.R*T*gc.drho)/(rho*gas.R);
}

struct GksParts
{
    Real fluxEquil[NQMAX];    //- b0 group, sum of both half spaces
    Real fluxVisc[NQMAX];     //- b_a term: NS stress + Fourier heat (+Shakhov)
    Real Mdt[NQMAX];          //- b_t term: time-derivative moment, FULL state
    Real MdtProj[NQMAX];      //- b_t term: time-derivative moment, projected
};

inline void halfSpaceFlux
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const Real      rho,
    const Vec3&     U,
    const Real      sig,
    const bool      positive,
    Real            F[NQMAX]
)
{
    for (int n = 0; n < NQMAX; ++n) F[n] = 0;
    if (rho <= 0 || sig <= 0) return;

    Real A, B, C, D;
    maxwellHalfMoments(rho, U[dir], sig, positive, A, B, C, D);

    Real st = 0;
    for (int a = 0; a < nd; ++a)
    {
        if (a != dir) st += U[a]*U[a];
    }
    const Real nTan = static_cast<Real>(gas.nDOF - 1);

    F[0] = B;                                  //- mass
    for (int a = 0; a < nd; ++a)
    {
        F[1 + a] = (a == dir) ? C : U[a]*B;    //- normal / tangential momentum
    }
    //- Energy flux:  int xi_n 0.5|xi|^2 f = 0.5[D + (|Ut|^2 + (nDOF-1)sigma^2) B],
    //- where B (not A) is the signed normal mass moment that carries the flux.
    F[1 + nd] = 0.5*(D + (st + nTan*sig*sig)*B);
}

inline void wallInterfaceFlux
(
    const int       nd,
    const GasModel& gas,
    const Cons&     consIn,      //- incident state at the face
    const Cons&     consWall,    //- emitted state imposed at the wall
    Real            F[NQMAX]
)
{
    Prim in, em;
    consToPrim(consIn, gas, in);
    consToPrim(consWall, gas, em);

    Real Fi[NQMAX], Fe[NQMAX];
    halfSpaceFlux
    (
        0, nd, gas, in.rho, in.U,
        std::sqrt(std::max(gas.R*in.T, Real(0))), true, Fi
    );
    halfSpaceFlux
    (
        0, nd, gas, em.rho, em.U,
        std::sqrt(std::max(gas.R*em.T, Real(0))), false, Fe
    );

    for (int n = 0; n < NQMAX; ++n) F[n] = Fi[n] + Fe[n];
}

inline bool wallParticleNetFlux
(
    const int       nd,
    const GasModel& gas,
    const Real      rho,
    const Vec3&     U,        //- global frame
    const Real      T,
    const Vec3      e[3],     //- face frame, e[0] = outward normal
    const Vec3&     Uw,       //- wall velocity (global frame)
    const Real      Tw,
    Real            F[NQMAX]  //- local-frame net flux, F[0] = 0
)
{
    if (!(rho > 0) || !(T > 0) || !std::isfinite(T)) return false;

    const Vec3 Ul  = localise(U, e, nd);
    const Vec3 UwL = localise(Uw, e, nd);

    const Real rhoW = reflectedWallDensity
    (
        0, gas.R, rho, Ul, T, UwL, Tw, -1
    );
    if (!(rhoW > 0)) return false;

    const Real eIntIn = 0.5*static_cast<Real>(gas.nDOF)*gas.R*T;
    const Real eIntW  = 0.5*static_cast<Real>(gas.nDOF)*gas.R*Tw;

    Cons inc, emit;
    inc.rho  = rho;
    emit.rho = rhoW;
    for (int a = 0; a < nd; ++a)
    {
        inc.rhoU[a]  = rho*Ul[a];
        emit.rhoU[a] = rhoW*UwL[a];
    }
    inc.rhoE  = rho*(0.5*magSqr(Ul) + eIntIn);
    emit.rhoE = rhoW*(0.5*magSqr(UwL) + eIntW);

    wallInterfaceFlux(nd, gas, inc, emit, F);
    F[0] = 0;   //- exact by Eq.(27); zero explicitly against round-off.
    return true;
}

inline bool wallParticleFaceCorrection
(
    const int       nd,
    const GasModel& gas,
    const Real      rhoP,
    const Vec3&     UP,       //- particle-book mean velocity (global)
    const Real      TP,
    const Vec3&     dUdn,     //- limited normal slope of u (global, 3 comps)
    const Real      dTdn,
    const Real      dFace,
    const Vec3      e[3],
    const Vec3&     Uw,
    const Real      Tw,
    Vec3&           dMom,     //- global-frame momentum correction
    Real&           dEnergy
)
{
    Real F0[NQMAX] = {}, F1[NQMAX] = {};
    const bool ok0 = wallParticleNetFlux
    (
        nd, gas, rhoP, UP, TP, e, Uw, Tw, F0
    );
    const bool ok1 = wallParticleNetFlux
    (
        nd, gas, rhoP, UP + dFace*dUdn, TP + dFace*dTdn, e, Uw, Tw, F1
    );
    if (!ok0 || !ok1) return false;

    dMom    = globalMomentumFlux(F1, e, nd) - globalMomentumFlux(F0, e, nd);
    dEnergy = F1[1 + nd] - F0[1 + nd];
    return true;
}

inline void computeGksParts
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const Cons&     conservedL,
    const Cons&     conservedR,
    const Real      nuFace,
    const FaceGrad& g,
    const bool      wallFace,
    const bool      wantDt,
    GksParts&       parts,
    const Cons*     projL = nullptr,
    const Cons*     projR = nullptr,
    PetscInt*       nIfFallback = nullptr
)
{
    for (int n = 0; n < NQMAX; ++n)
    {
        parts.fluxEquil[n]    = 0;
        parts.fluxVisc[n]     = 0;
        parts.Mdt[n]          = 0;
        parts.MdtProj[n]      = 0;
    }

    //- FULL-state interface state: it carries the transport coefficients
    //- (mu = p/nu) and the Chapman-Enskog time moment.  Transport properties
    //- are gas properties and do not scale with the wave share.
    const GksState stF = interfaceState
    (
        dir, nd, gas, conservedL, conservedR, nIfFallback
    );
    const GksState* stE = &stF;
    GksState stProj;
    if (projL != nullptr && projR != nullptr)
    {
        //- Wave-projected interface state.  Plan F: the b0 group no longer
        //- reads this state (it sums the projected states' half-space fluxes
        //- directly, see below); the interface state remains only as the
        //- carrier of the equilibrium-evolution half of the time moment,
        //- where a single (rho, U, T) triple is required.  The kinetic
        //- compatibility construction is kept unmodified: the former E1'
        //- conservative-mixture relaxation was removed together with its
        //- consumer, and its interface-pressure-drive purpose is now served
        //- by the half-space b0 itself (the dense side keeps its own
        //- emission strength, the vacuum side enters only at O(A0)).
        stProj = interfaceState
        (
            dir, nd, gas, *projL, *projR, nIfFallback
        );
        stE = &stProj;
    }
    const Real rho = stF.rho;
    const Vec3& U  = stF.U;
    const Real T   = stF.T;
    const Real p   = stF.p;

    //- Eq.(61): mu = p tau, so a face with tau = 1/nuFace has mu = p/nuFace.
    const Real mu = (nuFace > SMALL_) ? p/nuFace : Real(0);

    Real tn[3] = {0, 0, 0};
    Real qn = 0;
    nsStress(mu, gas, g, dir, nd, tn, qn);

    //- A0 group: the equilibrium flux of the single interface state U_Gamma of
    //- Eq.(57).  The compatibility condition fixes that state, so this group is
    //- a central Euler flux; the two-sided free-flight share of the same
    //- variable belongs to the particle channel, not here.
    if (wallFace)
    {
        parts.fluxEquil[0] = 0;
        for (int a = 0; a < nd; ++a)
        {
            parts.fluxEquil[1 + a] = (a == dir) ? p : Real(0);
        }
        parts.fluxEquil[1 + nd] = 0;
    }
    else if (stE != &stF)
    {
        //- Plan F: the b0 group is the direct sum of the two half-space
        //- Maxwellian fluxes of the projected states - the free-flight share
        //- each side brings to the interface, evaluated on its OWN state.
        //-
        //- Exact limits:
        //- * uniform face (identical states): the two half-space moments
        //-   add to the full moments, so b0 equals the exact Euler flux of
        //-   the state - the paper's b0*F_eq is reproduced bit-for-bit.
        //- * rest contact discontinuity (u = 0, p equal): mass flux is
        //-   exactly zero (contact preservation) and the momentum flux is
        //-   p/2 + p/2 = p, identical to the central Euler form.
        //- * static pressure jump (u = 0, p_L > p_R): each side emits its
        //-   thermal effusion rho_s*Phi(0)*c_s/sqrt(2pi) OUTWARD on both
        //-   faces, so a confined over-pressure relaxes instead of being
        //-   flux-locked; the former interface state mixed the dense
        //-   density with the momentum-weighted drift and let a noisy
        //-   drift pump mass through BOTH faces of a dense pocket.
        //-
        //- Away from these limits the difference to the Euler flux of the
        //- compatibility state is the kinetic upwinding of the two-beam
        //- mixture (directional second moments instead of the isotropic
        //- pressure of the averaged state) - second order on smooth faces,
        //- first-order Riemann response across genuine discontinuities.
        //-
        //- An invalid side contributes nothing (rho = 0 makes halfSpaceFlux
        //- return zeros before any primitive is read), which is the natural
        //- per-side form of the vacuum face.
        Prim primL, primR;
        const bool okL = consToPrim(*projL, gas, primL);
        const bool okR = consToPrim(*projR, gas, primR);
        Real fHalf[NQMAX];
        halfSpaceFlux
        (
            dir, nd, gas, okL ? primL.rho : Real(0), primL.U,
            (okL && primL.T > 0) ? std::sqrt(gas.R*primL.T) : Real(0),
            true, fHalf
        );
        for (int n = 0; n < nd + 2; ++n) parts.fluxEquil[n] = fHalf[n];
        halfSpaceFlux
        (
            dir, nd, gas, okR ? primR.rho : Real(0), primR.U,
            (okR && primR.T > 0) ? std::sqrt(gas.R*primR.T) : Real(0),
            false, fHalf
        );
        for (int n = 0; n < nd + 2; ++n) parts.fluxEquil[n] += fHalf[n];
    }
    else
    {
        //- The equilibrium (b0) group is the Euler flux of the interface
        //- state: the FULL state in legacy (boundary) mode.  The caller
        //- applies the group weight (A0Face in legacy mode).
        const GksState& st = *stE;
        if (!(st.rho > 0))
        {
            for (int n = 0; n < nd + 2; ++n) parts.fluxEquil[n] = 0;
        }
        else
        {
            const Real cpR = gas.cp()/gas.R;
            parts.fluxEquil[0] = st.rho*st.U[dir];
            for (int a = 0; a < nd; ++a)
            {
                parts.fluxEquil[1 + a] = st.rho*st.U[a]*st.U[dir]
                    + ((a == dir) ? st.p : Real(0));
            }
            parts.fluxEquil[1 + nd] = st.rho*st.U[dir]
                *(0.5*magSqr(st.U) + cpR*gas.R*st.T);
        }
    }

    //- The A1 group is a Navier-Stokes correction measured against the same
    //- interface equilibrium flux.
    Real fluxEqCenter[NQMAX];
    for (int n = 0; n < nd + 2; ++n) fluxEqCenter[n] = parts.fluxEquil[n];

    //- The Shakhov target changes only the normal energy flux, by
    //- (1/Pr - 1) q_n.  It is part of the first-order group.
    const Real qShakhov = shakhovHeatFluxCorrection(gas, qn);

    Real fluxFull[NQMAX] = {};
    for (int n = 0; n < nd + 2; ++n) fluxFull[n] = fluxEqCenter[n];
    for (int a = 0; a < nd; ++a) fluxFull[1 + a] -= tn[a];

    Real ue = 0;
    for (int a = 0; a < nd; ++a) ue += U[a]*tn[a];
    fluxFull[1 + nd] -= ue;
    fluxFull[1 + nd] += qn + qShakhov;

    for (int n = 0; n < nd + 2; ++n)
    {
        parts.fluxVisc[n] = fluxFull[n] - parts.fluxEquil[n];
    }

    if (wantDt)
    {
        integralDtMoment
        (
            dir, nd, rho, U, T, gas, g, parts.Mdt, wallFace
        );
        if (stE != &stF)
        {
            //- The equilibrium-evolution half of b_t follows the projected
            //- state; the full-state moment is kept for the Chapman-Enskog
            //- half.  The interface-equivalent wave share also scales the
            //- density gradient, while the intensive U/T gradients stay
            //- unchanged.  A0 is a face weight, not a differentiated field,
            //- so no rho*grad(A0) term is introduced at a vacuum interface.
            //-
            //- On a uniform face A_Gamma = A0_ij, stE = (A0*rho, U, T), and
            //- Mdt is homogeneous under (rho, drho) -> A0*(rho, drho) at
            //- fixed (U, T, dU, dT).  Hence MdtProj = A0_ij*Mdt exactly and
            //- the split reduces to the paper's single bt*Mdt form.
            FaceGrad gProj = g;
            const Real a0Gamma = (stF.rho > 0)
                               ? stE->rho/stF.rho : Real(0);
            for (int e = 0; e < nd; ++e) gProj.drho[e] *= a0Gamma;
            integralDtMoment
            (
                dir, nd, stE->rho, stE->U, stE->T, gas, gProj,
                parts.MdtProj, wallFace
            );
        }
        else
        {
            for (int n = 0; n < NQMAX; ++n) parts.MdtProj[n] = parts.Mdt[n];
        }
    }
}

//- Terms absent from the pure-Maxwellian, G_t = 0 characteristic-wall K0
//- integral.  Its spatial equilibrium-target variation already carries the
//- ordinary NS part, so only the wall time moment and Shakhov q_n belong here.
inline void characteristicWallCorrection
(
    const int          nd,
    const GasModel&    gas,
    const GksState&    st,
    const FaceGrad&    g,
    const FaceWeights& w,
    const Real         dtStep,
    Real&              normalMom,
    Real&              energy
)
{
    normalMom = 0;
    energy = 0;
    if (!(st.rho > 0) || !(st.T > 0) || !(st.p > 0)
        || !(w.nuFace > SMALL_))
    {
        return;
    }

    //- A0/A1/bt of this wall face come from the single FaceWeights object, so
    //- they cannot differ from the ones used by the wave flux itself.
    const Real bt = (dtStep > VSMALL_)
        ? (0.5*dtStep*w.A0Face - w.A1Face*w.tauFace) : Real(0);

    Real Mdt[NQMAX] = {};
    integralDtMoment(0, nd, st.rho, st.U, st.T, gas, g, Mdt, true);
    normalMom = bt*Mdt[1];

    const Real mu = st.p/w.nuFace;
    Real tn[3] = {0, 0, 0};
    Real qn = 0;
    nsStress(mu, gas, g, 0, nd, tn, qn);
    energy = w.A1Face*shakhovHeatFluxCorrection(gas, qn);
}

inline void waveFlux
(
    const int          dir,
    const int          nd,
    const GasModel&    gas,
    const Cons&        consL,
    const Cons&        consR,
    const FaceGrad&    g,
    const bool         wallFace,
    const FaceWeights& w,        //- single face eta with its A0/A1/tau
    const Real         dtStep,
    Real               F[NQMAX],
    const bool         mirrorFace = false,
    const Cons*        projL = nullptr,
    const Cons*        projR = nullptr,
    PetscInt*          nIfFallback = nullptr
)
{
    //- Eq.(43) of WPD-I and Eq.(45)-(46) of WPD-II: the wave flux is the
    //- Euler flux of the single face state U_Gamma weighted by A0(etaFace),
    //- plus the Navier-Stokes correction weighted by A1(etaFace).  A0 and A1
    //- are face quantities, and both come from the same FaceWeights object
    //- built by KineticHorizon, so the equilibrium, viscous and time-moment
    //- groups can never use different horizon weights.
    //- Two input modes:
    //- 1. Wave-projection mode (projL/projR given, internal and processor
    //-    faces): each side's wave share A0_k scales its own reconstructed
    //-    state (rho, rhoU, rhoE together; U and T are intensives), and the
    //-    equilibrium group enters with weight 1.  Plan F: the b0 group is
    //-    the direct sum of the two projected states' half-space Maxwellian
    //-    fluxes.  On a uniform face the two half spaces add to the full
    //-    moments, so b0 is the exact Euler flux of the state - the paper's
    //-    b0*F_eq is reproduced exactly.  On a dense-vacuum face the vacuum
    //-    side enters only at O(A0), and a static pressure jump relaxes by
    //-    each side's own thermal effusion instead of being flux-locked by
    //-    the momentum-weighted mixture the previous interface state built.
    //-    The NS group keeps the FULL-state transport coefficients with the
    //-    face weight A1_ij, and the time moment splits into the projected
    //-    equilibrium-evolution half (dt/2) and the full-state Chapman-Enskog
    //-    half (-A1*tau).
    //- 2. Legacy mode (no projection, boundary faces): the imposed ghost has
    //-    no wave-particle split of its own, so the owner cell's A0Face
    //-    weights the equilibrium group and the state inputs are the full
    //-    reconstructed states.
    const bool includeDt = (dtStep > VSMALL_);
    const bool proj = (projL != nullptr && projR != nullptr && !wallFace);

    GksParts p;
    computeGksParts
    (
        dir, nd, gas, consL, consR, w.nuFace, g,
        wallFace, includeDt, p,
        proj ? projL : nullptr, proj ? projR : nullptr, nIfFallback
    );

    if (proj)
    {
        for (int n = 0; n < nd + 2; ++n)
        {
            F[n] = p.fluxEquil[n];
            if (!mirrorFace)
            {
                F[n] += w.A1Face*p.fluxVisc[n];
                if (includeDt)
                {
                    F[n] += 0.5*dtStep*p.MdtProj[n]
                          - w.A1Face*w.tauFace*p.Mdt[n];
                }
            }
        }
        return;
    }

    const Real bt = includeDt
        ? (0.5*dtStep*w.A0Face - w.A1Face*w.tauFace) : Real(0);

    for (int n = 0; n < nd + 2; ++n)
    {
        F[n] = w.A0Face*p.fluxEquil[n];
        if (!mirrorFace)
        {
            F[n] += w.A1Face*p.fluxVisc[n] + bt*p.Mdt[n];
        }
    }
}

}

#endif

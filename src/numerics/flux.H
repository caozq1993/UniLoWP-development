#ifndef UNILOWP_FLUX_H
#define UNILOWP_FLUX_H

#include <cmath>

#include "numerics/kineticModel.H"
#include "numerics/halfMomentFlux.H"
#include "numerics/relaxTarget.H"
#include "numerics/horizon.H"

namespace unilowp
{

inline void nsStress
(
    const Real      mu,
    const GasModel& gas,
    const FaceGradient& g,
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

    //- Base BGK heat flux q_NS=-cp*mu*gradT; the Shakhov correction
    //- (1/Pr-1) q_NS below gives total q=-kappa*gradT with
    //- kappa=cp*mu/Pr (GasModel::thermalConductivity).  For nDOF=3 this is
    //- Eq.(61): kappa=5*R*p*tau/(2*Pr).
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
    const FaceGradient& g,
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
            Real tangentSpeedSq = 0;
            for (int e = 0; e < nd; ++e)
            {
                if (e != dir) tangentSpeedSq += U[e]*U[e];
            }
            dFe_en = rho*(1.5*U[dir]*U[dir] + 0.5*tangentSpeedSq + cpR*gas.R*T);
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

struct WaveInterfaceState
{
    Real rho = 0;
    Vec3 U{0, 0, 0};
    Real T   = 0;
    Real p   = 0;
};

inline WaveInterfaceState interfaceState
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const ConservedState&     consL,
    const ConservedState&     consR,
    PetscInt*       nFallback = nullptr
)
{
    PrimitiveState primitiveL, primitiveR;
    const bool validL = conservedToPrimitive(consL, gas, primitiveL);
    const bool validR = conservedToPrimitive(consR, gas, primitiveR);

    WaveInterfaceState waveState;

    //- Both sides unusable: empty interface (normal vacuum path).
    if (!validL && !validR) return waveState;

    //- Half-space moments; an invalid side contributes exact zeros.  No
    //- input density floor is used so A0-projected wave states stay valid.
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

    const Real nTan = (gas.dof() - 1.0);

    waveState.rho = AL + AR;
    if (!(waveState.rho > 0) || !std::isfinite(waveState.rho))
    {
        return WaveInterfaceState();
    }
    for (int a = 0; a < nd; ++a)
    {
        if (a == dir)
        {
            waveState.U[a] = (BL + BR)/waveState.rho;
        }
        else
        {
            const Real uL = validL ? primitiveL.U[a] : Real(0);
            const Real uR = validR ? primitiveR.U[a] : Real(0);
            waveState.U[a] = (uL*AL + uR*AR)/waveState.rho;
        }
    }
    //- Variance decomposition of the mixture internal energy: avoids the
    //- cancellation of E/rho - |U|^2/2 and is non-negative by construction.
    //-   e = normal + tangential drift + tangential thermal terms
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
    const Real wL  = AL/waveState.rho;
    const Real wR  = AR/waveState.rho;
    const Real drn = m1L - m1R;

    Real eint = 0.5*(wL*wL*vL + wR*wR*vR + wL*wR*(drn*drn + vL + vR));
    for (int a = 0; a < nd; ++a)
    {
        if (a == dir) continue;
        if (validL)
        {
            const Real dL = primitiveL.U[a] - waveState.U[a];
            eint += 0.5*wL*dL*dL;
        }
        if (validR)
        {
            const Real dR = primitiveR.U[a] - waveState.U[a];
            eint += 0.5*wR*dR*dR;
        }
    }
    eint += 0.5*nTan*(wL*sL*sL + wR*sR*sR);
    const Real T = eint*(gas.gamma() - 1.0)/gas.R;

    //- Reject only non-finite/denormal mixtures that cannot form a usable
    //- equilibrium state; a projected near-vacuum state is a normal empty
    //- interface, not a numerical fallback.
    constexpr Real IFACE_RHO_FLOOR = 1.0e-250;
    if (waveState.rho <= IFACE_RHO_FLOOR)
    {
        return WaveInterfaceState();
    }
    if (std::isfinite(waveState.rho) && eint > 0
        && std::isfinite(T) && std::isfinite(magSqr(waveState.U)))
    {
        waveState.T = T;
        waveState.p = waveState.rho*gas.R*T;
        return waveState;
    }

    //- Only a failure of the two-sided compatibility mixture is a true
    //- interface fallback; one-sided/empty interfaces are ordinary vacuum
    //- closures.
    if (nFallback != nullptr && validL && validR) ++*nFallback;

    //- Exactly one usable side: fall back to that side's own conserved
    //- state, which conservedToPrimitive already accepted as realizable.
    if (validL != validR)
    {
        PrimitiveState p;
        if (conservedToPrimitive(validL ? consL : consR, gas, p))
        {
            waveState.rho = p.rho;
            waveState.U   = p.U;
            waveState.T   = p.T;
            waveState.p   = p.rho*gas.R*p.T;
            return waveState;
        }
        return WaveInterfaceState();   //- unreachable for a side conservedToPrimitive accepted
    }

    //- Two usable sides: a 50/50 conserved mix is realizable by convexity
    //- of G = {rho > 0, eInt > 0}.
    {
        ConservedState mix;
        mix.rho  = 0.5*(consL.rho  + consR.rho);
        mix.rhoU = 0.5*(consL.rhoU + consR.rhoU);
        mix.rhoE = 0.5*(consL.rhoE + consR.rhoE);
        PrimitiveState p;
        if (conservedToPrimitive(mix, gas, p))
        {
            waveState.rho = p.rho;
            waveState.U   = p.U;
            waveState.T   = p.T;
            waveState.p   = p.rho*gas.R*p.T;
            return waveState;
        }
    }
    return WaveInterfaceState();
}

//- Exact UGKWP-I Eq.(21) interface Maxwellian G^0 built from half-space
//- CONSERVATIVE moment sums W_0 = int_{u>0} psi g_L + int_{u<0} psi g_R
//- (mass, momentum and energy moments summed independently, then inverted
//- by standard conservedToPrimitive), giving the UGKWP-I Eq.(21) target
//- Maxwellian G^0 without the approximate variance decomposition of
//- interfaceState().  Moment systems on G^0 are evaluated in peculiar
//- velocity coordinates inside halfMomentFlux.H (no temperature floor).
inline WaveInterfaceState targetG0HalfSpace
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const ConservedState& fullL,
    const ConservedState& fullR
)
{
    PrimitiveState pL, pR;
    const bool validL = conservedToPrimitive(fullL, gas, pL);
    const bool validR = conservedToPrimitive(fullR, gas, pR);

    WaveInterfaceState st;
    if (!validL && !validR) return st;

    const Real nTan = gas.dof() - 1.0;
    Real rho0 = 0, momN = 0, rhoE0 = 0;
    Vec3 momT(0, 0, 0);

    if (validL)
    {
        const Real sig2 = gas.R*pL.T;
        Real A, B, C, D;
        maxwellHalfMoments(pL.rho, pL.U[dir], std::sqrt(sig2), true, A, B, C, D);
        rho0 += A;
        momN += B;
        Real utSq = 0;
        for (int a = 0; a < nd; ++a)
            if (a != dir) { utSq += pL.U[a]*pL.U[a]; momT[a] += pL.U[a]*A; }
        rhoE0 += Real(0.5)*(C + (utSq + nTan*sig2)*A);
    }
    if (validR)
    {
        const Real sig2 = gas.R*pR.T;
        Real A, B, C, D;
        maxwellHalfMoments(pR.rho, pR.U[dir], std::sqrt(sig2), false, A, B, C, D);
        rho0 += A;
        momN += B;
        Real utSq = 0;
        for (int a = 0; a < nd; ++a)
            if (a != dir) { utSq += pR.U[a]*pR.U[a]; momT[a] += pR.U[a]*A; }
        rhoE0 += Real(0.5)*(C + (utSq + nTan*sig2)*A);
    }
    if (!(rho0 > 0) || !std::isfinite(rho0) || !(momN == momN)) return WaveInterfaceState();

    ConservedState w0;
    w0.rho  = rho0;
    w0.rhoE = rhoE0;
    w0.rhoU = Vec3(0, 0, 0);
    for (int a = 0; a < nd; ++a)
    {
        w0.rhoU[a] = (a == dir) ? momN : momT[a];
    }

    PrimitiveState p0;
    if (!conservedToPrimitive(w0, gas, p0)) return WaveInterfaceState();
    st.rho = p0.rho;
    st.U   = p0.U;
    st.T   = p0.T;
    st.p   = p0.rho*gas.R*p0.T;
    return st;
}

//- Conservative face-normal derivative, used by the A1 group (Eq.54).
//- The two-point part (Phi_N - Phi_O)/(d.n) is the over-relaxed coefficient;
//- the tangential remainder is removed by faceState.H::applySkewCorrection.
struct ConservedGradient
{
    Real drho      = 0;
    Real drhoU[3]  = {0, 0, 0};
    Real drhoE     = 0;
};

inline void consGradToPrim
(
    const ConservedGradient& gc,
    const Real          rho,
    const Vec3&         U,
    const Real          T,
    const GasModel&     gas,
    const int           dir,
    FaceGradient&           g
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
    Real fluxEquil[NQMAX];    //- b0 group: Euler flux of U_Gamma
    Real fluxVisc[NQMAX];     //- a_ij group: NS stress + Fourier heat (+Shakhov)
    Real Mdt[NQMAX];          //- a_t group: time-derivative moment of U_Gamma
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

    Real tangentSpeedSq = 0;
    for (int a = 0; a < nd; ++a)
    {
        if (a != dir) tangentSpeedSq += U[a]*U[a];
    }
    const Real nTan = (gas.dof() - 1.0);

    F[0] = B;                                  //- mass
    for (int a = 0; a < nd; ++a)
    {
        F[1 + a] = (a == dir) ? C : U[a]*B;    //- normal / tangential momentum
    }
    //- Energy flux:  int xi_n 0.5|xi|^2 f = 0.5[D + (|Ut|^2 + (nDOF-1)sigma^2) B],
    //- where B (not A) is the signed normal mass moment that carries the flux.
    F[1 + nd] = 0.5*(D + (tangentSpeedSq + nTan*sig*sig)*B);
}

inline void wallInterfaceFlux
(
    const int       nd,
    const GasModel& gas,
    const ConservedState&     consIn,      //- incident state at the face
    const ConservedState&     consWall,    //- emitted state imposed at the wall
    Real            F[NQMAX]
)
{
    PrimitiveState in, em;
    conservedToPrimitive(consIn, gas, in);
    conservedToPrimitive(consWall, gas, em);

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

    const Vec3 Ul  = globalToFaceFrame(U, e, nd);
    const Vec3 UwL = globalToFaceFrame(Uw, e, nd);

    const Real rhoW = reflectedWallDensity
    (
        0, gas.R, rho, Ul, T, UwL, Tw, -1
    );
    if (!(rhoW > 0)) return false;

    const Real eIntIn = 0.5*gas.dof()*gas.R*T;
    const Real eIntW  = 0.5*gas.dof()*gas.R*Tw;

    ConservedState inc, emit;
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

inline void computeWaveInterfaceParts
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const ConservedState&     conservedL,
    const ConservedState&     conservedR,
    const ConservedState&     fullL,
    const ConservedState&     fullR,
    const Real      nuFace,
    const FaceGradient& g,
    const bool      wallFace,
    const Real      waveL,
    const Real      waveR,
    const bool      wantDt,
    GksParts&       parts,
    PetscInt*       nIfFallback = nullptr
)
{
    for (int n = 0; n < NQMAX; ++n)
    {
        parts.fluxEquil[n] = 0;
        parts.fluxVisc[n]  = 0;
        parts.Mdt[n]       = 0;
    }

    //- Wall closure and compatibility fallback diagnostics use the single
    //- interface target state U_Gamma fixed by conservative compatibility of
    //- the upwind reconstructed states.  On a one-sided vacuum face the dead
    //- side is zero and interfaceState returns the half-space compatibility
    //- Maxwellian of the live side.  Internal and processor fluid faces use
    //- the projected half-space wave flux below; transport properties are gas
    //- properties of the full compatibility state and do not scale with the
    //- wave share.
    //-
    //- M_ij*lambda_m and M_ij*lambda_t are not assembled explicitly here:
    //- for a Maxwellian target the closed-form nsStress() and
    //- integralDtMoment() below are algebraically identical to Eq.(54)-(55)
    //- (verified to round-off for nDOF=3).  The nDOF>3 case is the formal
    //- single-temperature extension outside the paper's monatomic 5-moment M.
    const WaveInterfaceState stEuler = interfaceState
    (
        dir, nd, gas, conservedL, conservedR, nIfFallback
    );
    const WaveInterfaceState stFull = interfaceState
    (
        dir, nd, gas, fullL, fullR, nullptr
    );
    const Real rho = stEuler.rho;
    const Vec3& U  = stEuler.U;
    const Real T   = stEuler.T;
    const Real p   = stEuler.p;

    //- Eq.(61): mu = p tau, so a face with tau = 1/nuFace has mu = p/nuFace.
    //- Transport properties are gas properties of the full compatibility
    //- state; they do not scale with the projected wave share.
    const Real pFull = (stFull.rho > 0) ? stFull.p : p;
    const Real mu = (nuFace > SMALL) ? pFull/nuFace : Real(0);

    Real tn[3] = {0, 0, 0};
    Real qn = 0;
    nsStress(mu, gas, g, dir, nd, tn, qn);

    //- A0 group.  The trajectory-honest wave part is the per-side weighted
    //- sum of the two half-space equilibrium fluxes:
    //-   F_W^{eq} = w_L F_half^+ (U_L) + w_R F_half^- (U_R).
    //- On a uniform interface (w_L=w_R=w) this equals w times the full Euler
    //- flux; on a dense-vacuum interface the dense side emits with full
    //- strength while the vacuum noise gets weight w_R -> 0.  Solid walls
    //- retain the existing WPD-II wall closure.
    if (wallFace)
    {
        parts.fluxEquil[0] = 0;
        for (int a = 0; a < nd; ++a)
        {
            parts.fluxEquil[1 + a] = (a == dir) ? p : Real(0);
        }
        parts.fluxEquil[1 + nd] = 0;
    }
    else
    {
        //- Projected half-space wave flux (the only fluid-face closure):
        //-   F_W^eq = w_L F_half^+(U_L) + w_R F_half^-(U_R).
        PrimitiveState pL, pR;
        if (conservedToPrimitive(fullL, gas, pL))
        {
            Real FL[NQMAX] = {};
            const Real sigL = std::sqrt(std::max(gas.R*pL.T, Real(0)));
            halfSpaceFlux(dir, nd, gas, pL.rho, pL.U, sigL, true, FL);
            for (int n = 0; n < nd + 2; ++n)
            {
                parts.fluxEquil[n] += waveL*FL[n];
            }
        }
        if (conservedToPrimitive(fullR, gas, pR))
        {
            Real FR[NQMAX] = {};
            const Real sigR = std::sqrt(std::max(gas.R*pR.T, Real(0)));
            halfSpaceFlux(dir, nd, gas, pR.rho, pR.U, sigR, false, FR);
            for (int n = 0; n < nd + 2; ++n)
            {
                parts.fluxEquil[n] += waveR*FR[n];
            }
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

    const Vec3& Uvisc = (stFull.rho > 0 && std::isfinite(magSqr(stFull.U)))
        ? stFull.U : U;
    Real ue = 0;
    for (int a = 0; a < nd; ++a) ue += Uvisc[a]*tn[a];
    fluxFull[1 + nd] -= ue;
    fluxFull[1 + nd] += qn + qShakhov;

    for (int n = 0; n < nd + 2; ++n)
    {
        parts.fluxVisc[n] = fluxFull[n] - parts.fluxEquil[n];
    }

    if (wantDt)
    {
        //- Eq.(55): the time derivative moment.  Fluid faces evaluate it on
        //- the full compatibility state (the projected weights are carried by
        //- the Euler group), avoiding the nonlinear mixture of projected
        //- states corrupting the time correction on near-vacuum faces.  Wall
        //- faces keep the ghost-cell compatibility state.
        const Real rhoMdt = wallFace ? rho : stFull.rho;
        const Vec3& UMdt  = wallFace ? U : stFull.U;
        const Real TMdt   = wallFace ? T : stFull.T;
        integralDtMoment
        (
            dir, nd, rhoMdt, UMdt, TMdt, gas, g, parts.Mdt, wallFace
        );
    }
}

inline void waveFlux
(
    const int          dir,
    const int          nd,
    const GasModel&    gas,
    const ConservedState&        consL,
    const ConservedState&        consR,
    const ConservedState&        fullL,
    const ConservedState&        fullR,
    const FaceGradient&    g,
    const bool         wallFace,
    const FaceWeights& w,        //- single face eta with its A0/A1/tau
    const Real         dtStep,
    Real               F[NQMAX],
    const bool         mirrorFace = false,
    PetscInt*          nIfFallback = nullptr
)
{
    //- WPD-II ghost-cell boundary / wall flux closure: per-side weighted
    //- half-space equilibrium flux plus A1 NS/Shakhov and time-moment terms.
    //- Interior/processor fluid faces use waveFluxIntegral() below.
    const bool includeDt = (dtStep > VSMALL);

    GksParts p;
    computeWaveInterfaceParts
    (
        dir, nd, gas, consL, consR, fullL, fullR, w.nuFace, g,
        wallFace, w.weightL, w.weightR,
        includeDt, p, nIfFallback
    );

    const Real a0 = wallFace ? w.A0Face : Real(1);
    //- On an interior fluid face fluxVisc already contains the full
    //- -tau*Dt NS moment, so only the equilibrium time average 0.5*dt*A0*Mdt
    //- remains.  On a solid wall the ghost-cell construction splits the
    //- normal pressure time derivative into Mdt (wallFace branch of
    //- integralDtMoment), while fluxVisc carries only viscous stress/heat;
    //- the WPD-II Eq.(45)-(46) wall closure therefore retains the
    //- -A1*tau*Mdt pressure-relaxation term.
    const Real wallDt = wallFace ? w.A1Face*w.tauFace : Real(0);
    const Real bt = includeDt ? (0.5*dtStep*w.A0Face - wallDt) : Real(0);
    for (int n = 0; n < nd + 2; ++n)
    {
        F[n] = a0*p.fluxEquil[n];
        if (!mirrorFace)
        {
            F[n] += w.A1Face*p.fluxVisc[n] + bt*p.Mdt[n];
        }
    }
}

//- Interior/processor fluid wave flux: WPD-I Eq.(56)-(59) horizon-integrated
//- kinetic flux FW = <(xi.n) psi G^0 (b0 + ba a + bt a_t)> at Navier-Stokes
//- level, with Eq.(61) Shakhov Prandtl correction applied with A1 once
//- (Eq.(63), Remark 1).  G^0 satisfies conservative compatibility
//- int psi G^0 = W_0 with W_0 = int_{u>0} psi g_L + int_{u<0} psi g_R
//- (UGKWP-I Eq.(21)).  On a one-sided non-live vacuum neighbour (trajectory
//- weight w = 0) the vacuum side emits nothing and the live side emits its
//- own half-space Maxwellian flux times its trajectory weight (no backflow).
inline bool waveFluxIntegral
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const ConservedState& fullL,
    const ConservedState& fullR,
    const FaceGradient& g,
    const Real      weightL,
    const Real      weightR,
    const Real      nuFace,
    const Real      horizonTimeFace,
    const Real      dtStep,
    Real            F[NQMAX]
)
{
    for (int n = 0; n < NQMAX; ++n) F[n] = 0;

    const bool emitL = (weightL > 0);
    const bool emitR = (weightR > 0);
    if (!emitL && !emitR) return true;

    if (!emitL || !emitR)
    {
        PrimitiveState p;
        if (emitL)
        {
            if (!conservedToPrimitive(fullL, gas, p)) return true;
            Real FL[NQMAX] = {};
            halfSpaceFlux(dir, nd, gas, p.rho, p.U, std::sqrt(gas.R*p.T), true, FL);
            for (int n = 0; n < nd + 2; ++n) F[n] = weightL*FL[n];
        }
        else
        {
            if (!conservedToPrimitive(fullR, gas, p)) return true;
            Real FR[NQMAX] = {};
            halfSpaceFlux(dir, nd, gas, p.rho, p.U, std::sqrt(gas.R*p.T), false, FR);
            for (int n = 0; n < nd + 2; ++n) F[n] = weightR*FR[n];
        }
        return true;
    }

    const WaveInterfaceState st = targetG0HalfSpace(dir, nd, gas, fullL, fullR);
    if (!(st.rho > 0) || !(st.T > 0) || !std::isfinite(st.T)) return true;

    const Real nu = std::max(nuFace, Real(0));
    const Real tau = (nu > SMALL) ? (Real(1)/nu) : Real(0);
    const Real eta = std::max(horizonTimeFace, Real(0))*nu;
    Real A0 = 0, A1 = 0;
    horizonWeights(eta, A0, A1);

    const Real b0 = A0;
    const Real ba = -A1*tau;
    const Real bt = Real(0.5)*dtStep*A0 - A1*tau;

    const Real rho0 = st.rho;
    const Real T0 = st.T;
    double U0[3] = {static_cast<double>(st.U[0]), 0.0, 0.0};
    if (nd >= 2) U0[1] = static_cast<double>(st.U[1]);
    if (nd >= 3) U0[2] = static_cast<double>(st.U[2]);

    long double lam[3][5] = {};
    if (!halfmoment::solveSpatialLambdas(gas, nd, rho0, U0, T0, g, lam)) return false;
    double Fcore[5] = {};
    if (!halfmoment::computeHalfMomentWaveFluxCore
        (gas, nd, rho0, U0, T0, lam, b0, ba, bt, Fcore)) return false;

    for (int n = 0; n < nd + 2; ++n) F[n] = static_cast<Real>(Fcore[n]);

    //- Shakhov Prandtl correction to heat flux (Eq.(61): kappa = cp*mu/Pr):
    //- scale only the Fourier heat-flux excess by A1 so transport activation
    //- A1 is applied once (Remark 1), matching Eq.(63) kappa_W = A1*kappa.
    Real tnTmp[3] = {0, 0, 0}, qnBase = 0;
    const Real mu0 = (rho0*gas.R*T0)*tau;
    nsStress(mu0, gas, g, dir, nd, tnTmp, qnBase);
    F[1 + nd] += A1*shakhovHeatFluxCorrection(gas, qnBase);
    return true;
}

}

#endif

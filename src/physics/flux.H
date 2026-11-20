#ifndef WPD_FLUX_H
#define WPD_FLUX_H

#include <cmath>

#include "physics/kineticModel.H"
#include "physics/relaxTarget.H"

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
    const Cons&     consR
)
{
    Prim primitiveL, primitiveR;
    consToPrim(consL, gas, primitiveL);
    consToPrim(consR, gas, primitiveR);

    const Real sL = std::sqrt(gas.R*primitiveL.T);
    const Real sR = std::sqrt(gas.R*primitiveR.T);

    Real AL, BL, CL, DL, AR, BR, CR, DR;
    maxwellHalfMoments(primitiveL.rho, primitiveL.U[dir], sL, true,
                       AL, BL, CL, DL);
    maxwellHalfMoments(primitiveR.rho, primitiveR.U[dir], sR, false,
                       AR, BR, CR, DR);

    Real stL = 0, stR = 0;
    for (int a = 0; a < nd; ++a)
    {
        if (a == dir) continue;
        stL += primitiveL.U[a]*primitiveL.U[a];
        stR += primitiveR.U[a]*primitiveR.U[a];
    }

    const Real nTan = static_cast<Real>(gas.nDOF - 1);
    const Real E_f = 0.5*(CL + (stL + nTan*sL*sL)*AL)
                   + 0.5*(CR + (stR + nTan*sR*sR)*AR);

    GksState st;
    if (!(AL + AR > SMALL_)) return st;

    st.rho = AL + AR;
    for (int a = 0; a < nd; ++a)
    {
        st.U[a] = ((a == dir) ? (BL + BR) : (primitiveL.U[a]*AL
                                           + primitiveR.U[a]*AR))/st.rho;
    }
    const Real eint = E_f/st.rho - 0.5*magSqr(st.U);
    st.T = std::max(eint*(gas.gamma() - 1.0)/gas.R, Real(0));
    st.p = st.rho*gas.R*st.T;
    return st;
}

//- Conservative face-normal derivative, used by the A1 group (Eq.54).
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
    if (!(rho > SMALL_))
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
    Real fluxEquilPos[NQMAX]; //- b0 group, owner half space (xi_n > 0)
    Real fluxEquilNeg[NQMAX]; //- b0 group, neighbour half space (xi_n < 0)
    Real fluxVisc[NQMAX];     //- b_a term: NS stress + Fourier heat (+Shakhov)
    Real Mdt[NQMAX];          //- b_t term: time-derivative moment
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
    if (!(rho > VSMALL_) || !(T > 0) || !std::isfinite(T)) return false;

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
    GksParts&       parts
)
{
    for (int n = 0; n < NQMAX; ++n)
    {
        parts.fluxEquil[n]    = 0;
        parts.fluxEquilPos[n] = 0;
        parts.fluxEquilNeg[n] = 0;
        parts.fluxVisc[n]     = 0;
        parts.Mdt[n]          = 0;
    }

    const GksState st = interfaceState(dir, nd, gas, conservedL, conservedR);
    const Real rho = st.rho;
    const Vec3& U  = st.U;
    const Real T   = st.T;
    const Real p   = st.p;

    //- Eq.(61): mu = p tau, so a face with tau = 1/nuFace has mu = p/nuFace.
    const Real mu = (nuFace > SMALL_) ? p/nuFace : Real(0);

    Real tn[3] = {0, 0, 0};
    Real qn = 0;
    nsStress(mu, gas, g, dir, nd, tn, qn);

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
        const Real s0 = std::sqrt(gas.R*T);
        halfSpaceFlux(dir, nd, gas, rho, U, s0, true,  parts.fluxEquilPos);
        halfSpaceFlux(dir, nd, gas, rho, U, s0, false, parts.fluxEquilNeg);
        for (int n = 0; n < nd + 2; ++n)
        {
            parts.fluxEquil[n] =
                parts.fluxEquilPos[n] + parts.fluxEquilNeg[n];
        }
    }

    //- The Shakhov target changes only the normal energy flux, by
    //- (1/Pr - 1) q_n.  It is part of the first-order group.
    const Real qShakhov = shakhovHeatFluxCorrection(gas, qn);

    Real fluxFull[NQMAX];
    for (int n = 0; n < nd + 2; ++n) fluxFull[n] = parts.fluxEquil[n];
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
    }
}

inline void waveFlux
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const Cons&     consL,
    const Cons&     consR,
    const FaceGrad& g,
    const bool      wallFace,
    const Real      etaCellL,   //- cell eta of the L side (not a face average)
    const Real      etaCellR,   //- cell eta of the R side (not a face average)
    const Real      nuFace,     //- face collision frequency (harmonic mean)
    const Real      dtStep,
    Real            F[NQMAX],
    const bool      mirrorFace = false
)
{
    //- Eq.(60) is applied per cell, not per face: the wave half space that
    //- enters through the L side carries the horizon weight A0(etaCellL) of
    //- the cell on that side, and the particle channel of that same cell
    //- carries exp(-etaCellL).  Only this pairing keeps the identity
    //- A0(eta_c) + exp(-eta_c) = 1 at a face where eta jumps, and it makes
    //- a free-molecular (eta -> 0) neighbour invisible to the wave flux of
    //- the continuum side.
    Real A0CellL, A1CellL, A0CellR, A1CellR;
    horizonWeights(etaCellL, A0CellL, A1CellL);
    horizonWeights(etaCellR, A0CellR, A1CellR);

    //- A1 (NS group) and b_t stay face averaged: they are first- and
    //- second-order corrections and carry no mass, so no split is involved.
    const Real A1Face = 0.5*(A1CellL + A1CellR);

    //- Face-average eta.  Its A0 is used only for the imposed wall state;
    //- the mass-carrying A0 above stays per cell.  A1FaceMeanEta is retained
    //- for the face-mean horizon weight (not used by the flux, which takes
    //- the arithmetic mean A1Face of the two cell values).
    const Real etaFace = 0.5*(etaCellL + etaCellR);
    Real A0Face, A1FaceMeanEta;
    horizonWeights(etaFace, A0Face, A1FaceMeanEta);

    const bool includeDt = (dtStep > VSMALL_);

    GksParts p;
    computeGksParts
    (
        dir, nd, gas, consL, consR, nuFace, g,
        wallFace, includeDt, p
    );

    const Real tauFace = (nuFace > SMALL_) ? 1.0/nuFace : Real(0);
    const Real bt = includeDt
        ? (0.5*dtStep*A0Face - A1Face*tauFace) : Real(0);

    for (int n = 0; n < nd + 2; ++n)
    {
        if (wallFace)
        {
            //- Wall states are imposed, not split: keep the face weight.
            F[n] = A0Face*p.fluxEquil[n];
        }
        else
        {
            F[n] = A0CellL*p.fluxEquilPos[n]
                 + A0CellR*p.fluxEquilNeg[n];
        }
        if (!mirrorFace)
        {
            F[n] += A1Face*p.fluxVisc[n] + bt*p.Mdt[n];
        }
    }
}

}

#endif

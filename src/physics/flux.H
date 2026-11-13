#ifndef WPD_FLUX_H
#define WPD_FLUX_H

#include <cmath>

#include "physics/kineticModel.H"
#include "physics/relaxTarget.H"

//=====================================================================
//  WPD wave flux, flux.H
//  Reference: Liu & Xu, "Wave-Particle Decomposition for Kinetic
//  Equations I: Theory and Numerics", arXiv:2606.26915, Sec. 2.4 and 3.1.
//
//  The wave component is the local relaxation history
//
//      W = A0(eta) G0 - A1(eta) tau D_t G0 + O(tau^2 D_t^2 G0),      (41)
//      A0 = 1 - e^{-eta},   A1 = 1 - (1+eta) e^{-eta},   eta = T/tau. (42)
//
//  At a cell interface the paper truncates the horizon integral at T_ij
//  and keeps the time integral over the step [0,dt], Eq.(56)-(59):
//
//      f_W,ij(t,xi) = G0 [ A0 - A1 tau a_ij + (A0 t - A1 tau) a_t,ij ],
//      F_W,ij = (xi.n) psi G0 (b0 + b_a a_ij + b_t a_t,ij),
//      b0 = A0,   b_a = -A1 tau,   b_t = dt/2 A0 - A1 tau .
//
//  In the discrete flux below:
//    * F_E   is the gas-kinetic interface equilibrium, i.e. the b0 term
//            (half-space moment matching of the two reconstructed states);
//    * F_NS  is the b_a term, the Navier-Stokes stress and Fourier heat of
//            the reconstructed face gradients, with the Shakhov heat-flux
//            correction q*(1/Pr - 1) folded into the same first-order group
//            so that A1 multiplies it exactly once (Remark 1);
//    * M_dt  is the b_t term, the time-derivative moment of the equilibrium
//            flux required by the paper's [0,dt] time average.
//
//  INVARIANTS (paper Sec. 4):
//    eta -> 0 : A0, A1 -> 0, the wave flux vanishes, F -> F_P  (rarefied);
//    eta -> inf: A0, A1 -> 1, F_W -> F_E + F_NS, the particle share
//                e^{-eta} -> 0                                  (continuum).
//=====================================================================

namespace wpd
{

//- Navier-Stokes stress and normal heat flux from the face primitive
//- gradients (Newtonian, Fourier).  qn is the BGK Fourier heat; the Shakhov
//- correction is added by computeGksParts.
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

    //- BGK Fourier heat: kappa = cp * mu (Pr = 1).  computeGksParts adds
    //- (1/Pr - 1) qn, so the total is cp * mu / Pr * dT -- the same kappa
    //- used by the second-order sampler in solver.C.  Writing
    //- cp/R here (dimensionless) dropped one factor R, i.e. a 208x heat
    //- flux deficit for argon in SI units.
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
    const Real H   = 0.5*magSqr(U) + cpR*gas.R*T;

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
        const Real dFe_en = H*dFe_rho + rho*U[e]*(su + cpR*gas.R*g.dT[e]);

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
    fluxEquil[1 + nd] = rho*U[dir]*H;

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

//- The SINGLE interface equilibrium G0_ij of paper Eq.(52)-(55).  The two
//- reconstructed half-space distributions are matched into one Maxwellian
//- (rho_ij, U_ij, T_ij), and the wave coefficients a_m and a_t are then
//- perturbations of THAT same G0.  Eq.(57) writes b0, b_a and b_t all
//- multiplying one G0_ij, so the A0, A1 and b_t groups must share it.
struct GksState
{
    Real rho = 0;
    Vec3 U{0, 0, 0};
    Real T   = 0;
    Real p   = 0;
};

//- Half-space moment matching of the two reconstructed states:
//-   rho_ij = sum_s <f_s^+->_1,   rho_ij U_ij = sum_s <xi f_s^+->_1,
//-   rho_ij (|U_ij|^2/2 + e_ij) = sum_s <|xi|^2/2 f_s^+->_1 .
//- A numerical-vacuum face (no particles crossing either way) returns the
//- zero state, which is the physical one-sided limit.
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

//- Map dU/dn of the conserved variables to the primitive gradients of
//- Eq.(61)-(63), linearised about the interface state (rho, U, T).  This is
//- the exact inverse of U = (rho, rho u, rho E):
//-
//-   du_a = (d(rho u_a) - u_a d rho)/rho,
//-   dT   = [(gamma-1)(d(rho E) - u.d(rho u) + |u|^2/2 d rho)
//-           - R T d rho]/(rho R).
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
    Real fluxEquil[NQMAX];   //- b0 = A0_ij group: F(G0_ij)
    Real fluxVisc[NQMAX];    //- b_a term: NS stress + Fourier heat (+Shakhov)
    Real Mdt[NQMAX];         //- b_t term: time-derivative moment
};

//- Exact flux of ONE half-space Maxwellian, i.e. the contribution of
//- f_L^+ (positive = true) or f_R^- (positive = false) to the interface
//- moments.  The flux is a linear functional of the distribution, so the two
//- halves of the SAME interface state G0_ij add up to its full flux, and
//- computeGksParts sums them before applying the single A0_ij of Eq.(60).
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

//- Wall interface flux: the net half-space moment of the incident (cell-side)
//- state and the wall-emitted state.  Both states must already be in the face
//- frame (e0 = outward normal), so xi_n > 0 leaves the domain.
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

//- Net diffuse-wall flux functional Phi(rho, U, T) of the particle book.
//-   incident half-space : Maxwellian (rho, U, T);
//-   emitted half-space  : (Uw, Tw) Maxwellian whose density is fixed by
//-                         Eq.(27), so the mass component is exactly zero
//-                         (paper II, Sec. 3.1: the normal mass flux of each
//-                         component vanishes at a diffuse wall).
//- Phi is the functional used by the one-sided correction of the particle
//- channel; see docs/WALL_PARTICLE_ONESIDED_CORRECTION.md.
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

//- One-sided face-value correction of the PARTICLE channel at a wall:
//-
//-   delta F = Phi(rho_P, u_P + d du/dn, T_P + d dT/dn) - Phi(rho_P, u_P, T_P)
//-
//- with d the cell-centre-to-face distance and (du/dn, dT/dn) the LIMITED
//- one-sided normal slopes of the cell.  Derivation: the parcel ensemble
//- samples the mass density from the in-cell reconstruction but its velocity
//- and temperature are the cell means, so the parcel book equals the particle
//- flux at the cell centroid; Phi is linear in the density, which the sampler
//- already carries, so the density must NOT be extrapolated again.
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

//- One-sided interface equilibrium and its first-order corrections.
//- The interface equilibrium is the half-space moment matching of the two
//- reconstructed states (the gas-kinetic GKS construction, paper Eq.(52)-(55)
//- with the coefficients a_m determined by the reconstructed slopes).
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
        parts.fluxEquil[n] = 0;
        parts.fluxVisc[n]  = 0;
        parts.Mdt[n]       = 0;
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
        //- Wall split: the equilibrium channel carries pressure only.  Mass is
        //- exactly zero because the ghost is the mass-balanced emitted
        //- Maxwellian; wall shear and heat ride the A1 group.
        parts.fluxEquil[0] = 0;
        for (int a = 0; a < nd; ++a)
        {
            parts.fluxEquil[1 + a] = (a == dir) ? p : Real(0);
        }
        parts.fluxEquil[1 + nd] = 0;
    }
    else
    {
        //- Eq.(57) b0 group: (xi.n) psi G0_ij with ONE interface equilibrium.
        //- The flux is linear in the distribution, so F(G0_ij) is exactly the
        //- xi.n>0 half of G0_ij plus its xi.n<0 half; summing the two halves
        //- here leaves a single A0_ij multiplying the result.
        const Real s0 = std::sqrt(gas.R*T);
        Real Fp[NQMAX], Fm[NQMAX];
        halfSpaceFlux(dir, nd, gas, rho, U, s0, true,  Fp);
        halfSpaceFlux(dir, nd, gas, rho, U, s0, false, Fm);
        for (int n = 0; n < nd + 2; ++n)
        {
            parts.fluxEquil[n] = Fp[n] + Fm[n];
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

//- Paper Eq.(57)-(59): the WPD wave interface flux.
//-   F_W = A0_ij F(G0_ij) + A1_ij F_NS + b_t M_dt ,
//-   b_t = dt/2 A0_ij - A1_ij tau_ij .
//-
//- On a MIRROR face (symmetry, wedge, slip wall) the ghost is the specular
//- image of the owner state, so the exact boundary condition is the pure
//- equilibrium flux: mass and tangential momentum zero, normal momentum p.
//- The A1/b_t group is a one-sided normal-gradient correction and must not
//- act there -- the mirror has d/dn = 0, and a symmetry plane carries no
//- viscous traction.  The A0 term is retained: on the single-cell wedge layer
//- the two wedge faces must keep their pressure so that the cylindrical area
//- difference of the radial faces is balanced (the surface integral of a
//- uniform pressure over a closed wedge cell is exactly zero).
//-
//- Eq.(60) defines a single horizon weight per interface,
//-
//-   eta_ij = T_ij/tau_ij,  A0_ij = 1 - e^{-eta_ij},  A1_ij = 1-(1+eta)e^{-eta},
//-
//- and Eq.(57) applies that A0_ij to ONE G0_ij.  T and tau are cell
//- quantities, so the interface value is the arithmetic mean of the two
//- sides: T_ij = (T_i + T_j)/2 and tau_ij = 1/nu_ij, hence
//- eta_ij = T_ij/tau_ij = (T_i + T_j) nu_ij/2.  Applying a different A0 to
//- each half-space background would make the b_a correction act on a state
//- the b0 group never carried, i.e. it would no longer be the expansion of a
//- single G0_ij.  A1 multiplies the first-order group exactly once
//- (Remark 1); the factor tau in b_t is required by the time average.
inline void waveFlux
(
    const int       dir,
    const int       nd,
    const GasModel& gas,
    const Cons&     consL,
    const Cons&     consR,
    const FaceGrad& g,
    const bool      wallFace,
    const Real      TL,
    const Real      TR,
    const Real      nuFace,
    const Real      dtStep,
    Real            F[NQMAX],
    const bool      mirrorFace = false
)
{
    //- Eq.(60): eta_ij = T_ij/tau_ij with T_ij = (TL+TR)/2, tau_ij = 1/nuFace.
    const Real eta = 0.5*(TL + TR)*nuFace;

    Real A0, A1;
    horizonWeights(eta, A0, A1);

    const bool includeDt = (dtStep > VSMALL_);

    GksParts p;
    computeGksParts
    (
        dir, nd, gas, consL, consR, nuFace, g,
        wallFace, includeDt, p
    );

    const Real tauFace = (nuFace > SMALL_) ? 1.0/nuFace : Real(0);
    const Real bt = includeDt ? (0.5*dtStep*A0 - A1*tauFace) : Real(0);

    for (int n = 0; n < nd + 2; ++n)
    {
        F[n] = A0*p.fluxEquil[n];
        if (!mirrorFace)
        {
            F[n] += A1*p.fluxVisc[n] + bt*p.Mdt[n];
        }
    }
}

}

#endif

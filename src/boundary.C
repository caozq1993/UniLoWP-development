#include "boundary.H"
#include "logging.H"

#include <cmath>

namespace wpd
{

//- Standard normal density and the erfc-based distribution function, used by
//- the one-way influx and by the flux-weighted normal sampler.
namespace
{
inline Real phi(const Real a)
{
    return 0.3989422804014327*std::exp(-0.5*a*a);
}
inline Real Phi(const Real a)
{
    return 0.5*std::erfc(-a/std::sqrt(2.0));
}

//- Adiabatic (zero net heat flux) DIFFUSE wall temperature.
//-
//- The emitted Maxwellian is at rest with the density that mass balance gives
//- (reflectedWallDensity), so the only remaining condition is energy:
//-     E_out(Tw) = E_in(cell) ,
//- with both sides taken as half-space energy fluxes (the same moments the
//- flux kernel uses).  E_out increases monotonically with Tw, so a bisection is
//- unconditionally safe; 40 steps give ~1e-12 relative on the bracket.
inline Real adiabaticWallT
(
    const Real Rgas,
    const PetscInt nDOF,
    const Real rhoIn,
    const Vec3& UIn,
    const Real TIn,
    const int dir
)
{
    Real A, B, C, D;
    const Real sigIn = std::sqrt(std::max(Rgas*TIn, VSMALL_));
    maxwellHalfMoments(rhoIn, UIn[dir], sigIn, false, A, B, C, D);

    Real st = 0;
    for (int a = 0; a < 3; ++a)
    {
        if (a != dir) st += UIn[a]*UIn[a];
    }
    const Real nTan = static_cast<Real>(nDOF - 1);
    const Real Ein = -0.5*(D + (st + nTan*sigIn*sigIn)*B);   // > 0, toward wall

    Real lo = 0.2*TIn, hi = 5.0*TIn;
    for (int it = 0; it < 40; ++it)
    {
        const Real Tw = 0.5*(lo + hi);
        const Real rw = reflectedWallDensity
        (
            0, Rgas, rhoIn, UIn, TIn, Vec3(0, 0, 0), Tw, -1
        );
        const Real sigW = std::sqrt(std::max(Rgas*Tw, VSMALL_));
        maxwellHalfMoments(std::max(rw, Real(0)), Real(0), sigW,
                           true, A, B, C, D);
        const Real Eout = 0.5*(D + nTan*sigW*sigW*B);
        if (Eout < Ein) lo = Tw; else hi = Tw;
    }
    return 0.5*(lo + hi);
}
}

BoundaryCondition::BoundaryCondition(const MeshPatch& mp)
:
    kind_(mp.kind),
    name_(mp.name),
    rho_(mp.rho),
    T_(mp.T),
    U_(mp.U)
{

    switch (kind_)
    {
        case PatchKind::symmetry:
        case PatchKind::wedge:
        case PatchKind::slipWall:
            action_ = ParticleAction::specular;
            break;
        case PatchKind::isothermalWall:
        case PatchKind::adiabaticWall:
            action_ = ParticleAction::diffuse;
            break;
        case PatchKind::periodic:
            action_ = ParticleAction::periodic;
            break;
        default:
            action_ = ParticleAction::escape;
            break;
    }

    switch (kind_)
    {
        case PatchKind::inlet:
            law_ = InfluxLaw::oneWayDrifting;
            break;
        case PatchKind::reservoir:
            law_ = InfluxLaw::halfMaxwellAtRest;
            break;
        default:
            law_ = InfluxLaw::none;
            break;
    }
}

//----------------------------------------------------------------------------
//  Channel (1): the analytic / wave ghost state.
//----------------------------------------------------------------------------
void BoundaryCondition::ghost(const GhostIn& in, GhostOut& out) const
{
    const MeshPatch& mp = *in.mp;
    const PetscInt nd = in.nd;
    const Real Rgas = in.Rgas;
    const Vec3 e0 = in.n;
    const Real rg = in.rg;
    const Vec3 Ug = in.Ug;
    const Real Tg = in.Tg;

    Cons& ghost = out.state;
    out.isWall = false;

    switch (kind_)
    {
        case PatchKind::symmetry:
        case PatchKind::wedge:
        case PatchKind::slipWall:
        {
            out.isWall = true;
            if (rg <= rhoFloorFlux || Tg <= 0)
            {
                //- Degenerate (vacuum) owner: keep a well-defined mirror
                //- instead of a zero ghost.  A zero ghost makes consToPrim
                //- report T = 0, which turns the face derivative into
                //- 2*(0 - Tg)/h and the wave flux into a one-sided flux.
                const Real rhoSafe = std::max(rg, rhoFloorFlux);
                const Real tSafe   = (Tg > 0)
                    ? Tg : std::max(in.wallT, VSMALL_);
                const Vec3 Ughost = Ug - 2.0*(Ug & e0)*e0;
                ghost.rho  = rhoSafe;
                ghost.rhoU = rhoSafe*localise(Ughost, in.e, nd);
                ghost.rhoE = 0.5*rhoSafe
                    *(magSqr(Ughost) + static_cast<Real>(in.nDOF)*Rgas*tSafe);
                break;
            }
            const Vec3 Ughost = Ug - 2.0*(Ug & e0)*e0;
            ghost.rho  = rg;
            ghost.rhoU = rg*localise(Ughost, in.e, nd);
            ghost.rhoE = 0.5*rg
                *(magSqr(Ughost) + static_cast<Real>(in.nDOF)*Rgas*Tg);
            break;
        }

        case PatchKind::isothermalWall:
        {
            out.isWall = true;
            if (rg <= rhoFloorFlux || Tg <= 0)
            {
                //- Near-vacuum owner: impose a defined wall Maxwellian
                //- (rho -> floor, T = wallT) instead of a zero ghost, so the
                //- face derivative stays finite and the flux stays two-sided.
                const Vec3 UwL = localise(mp.U, in.e, nd);
                const Real rhoSafe = std::max(rg, rhoFloorFlux);
                const Real tSafe   = (in.wallT > 0)
                    ? in.wallT : std::max(Tg, VSMALL_);
                ghost.rho  = rhoSafe;
                ghost.rhoU = rhoSafe*UwL;
                ghost.rhoE = 0.5*rhoSafe
                    *(magSqr(UwL) + static_cast<Real>(in.nDOF)*Rgas*tSafe);
                break;
            }
            const Vec3 UgL = localise(Ug, in.e, nd);
            const Vec3 UwL = localise(mp.U, in.e, nd);
            const Real rgRef = reflectedWallDensity
            (
                0, Rgas, rg, UgL, Tg, UwL, in.wallT, -1
            );

            const Real alpha = (mp.accommodation >= 0.0)
                ? mp.accommodation : in.wallAcc;
            Vec3 Uspec = UgL;
            Uspec[0] = -Uspec[0];
            const Real eRef = 0.5*rgRef
                *(magSqr(UwL)
                  + static_cast<Real>(in.nDOF)*Rgas*in.wallT);
            const Real eSpec = 0.5*rg
                *(magSqr(Uspec)
                  + static_cast<Real>(in.nDOF)*Rgas*Tg);

            ghost.rho  = alpha*rgRef + (1.0 - alpha)*rg;
            ghost.rhoU = alpha*(rgRef*UwL) + (1.0 - alpha)*(rg*Uspec);
            ghost.rhoE = alpha*eRef + (1.0 - alpha)*eSpec;
            break;
        }

        //----------------------------------------------- adiabaticWall
        case PatchKind::adiabaticWall:
        {
            //- Fully diffuse (no-slip) wall with ZERO net heat flux: the wall
            //- temperature is the one that makes the emitted half-space energy
            //- flux equal the incident one (adiabaticWallT), so nothing is
            //- added or removed through the wall.  The solved value is cached
            //- on the patch for the parcel side (collideWall), which cannot see
            //- the face state.
            out.isWall = true;
            if (rg <= rhoFloorFlux || Tg <= 0)
            {
                //- Near-vacuum owner: the zero-heat-flux balance has no
                //- incident energy to match, so use a defined rest
                //- Maxwellian at the fallback temperature instead of a zero
                //- ghost (which would make the face derivative T = 0).
                const Real rhoSafe = std::max(rg, rhoFloorFlux);
                const Real tSafe   = (Tg > 0)
                    ? Tg : std::max(in.wallT, VSMALL_);
                ghost.rho  = rhoSafe;
                ghost.rhoU = Vec3(0, 0, 0);
                ghost.rhoE = 0.5*rhoSafe
                    *static_cast<Real>(in.nDOF)*Rgas*tSafe;
                break;
            }
            const Vec3 UgL = localise(Ug, in.e, nd);
            const Real Tw = adiabaticWallT(Rgas, in.nDOF, rg, UgL, Tg, 0);
            mp.TwSolved = Tw;

            const Real rgRef = reflectedWallDensity
            (
                0, Rgas, rg, UgL, Tg, Vec3(0, 0, 0), Tw, -1
            );
            ghost.rho  = rgRef;
            ghost.rhoU = Vec3(0, 0, 0);
            ghost.rhoE = 0.5*rgRef*static_cast<Real>(in.nDOF)*Rgas*Tw;
            break;
        }

        case PatchKind::inlet:
        {
            out.isWall = false;
            const Real cExt = std::sqrt
            (
                Rgas*mp.T*(1.0 + 2.0/static_cast<Real>(in.nDOF))
            );
            const Real MnInlet = -(mp.U & e0)/std::max(cExt, VSMALL_);
            const bool gateInlet = (MnInlet < 1.0);
            if (gateInlet && rg > rhoFloorFlux && Tg > 0
                && rg*Rgas*Tg >= mp.rho*Rgas*mp.T)
            {
                const Vec3 UgL = localise(Ug, in.e, nd);
                ghost.rho  = rg;
                ghost.rhoU = rg*UgL;
                ghost.rhoE = 0.5*rg
                    *(magSqr(UgL)
                      + static_cast<Real>(in.nDOF)*Rgas*Tg);
                break;
            }
            const Vec3 UgL = localise(mp.U, in.e, nd);
            ghost.rho  = mp.rho;
            ghost.rhoU = mp.rho*UgL;
            ghost.rhoE = 0.5*mp.rho
                *(magSqr(UgL)
                  + static_cast<Real>(in.nDOF)*Rgas*mp.T);
            break;
        }

        //------------------------------------------------------ reservoir
        case PatchKind::reservoir:
        {
            //- Reservoir = fixed pressure and temperature, gas AT REST:
            //- (rho_, T_) is the quiescent state, so p_res = rho_ R T_.
            //- The ghost is imposed UNCONDITIONALLY (no pressure gate) and
            //- only its v_n < 0 half is consumed, hence inflow for p_int < p_res,
            //- outflow for p_int > p_res, and zero net mass flux exactly at
            //- p_int = p_res -- the fixed point of the mass balance
            //- (tools/bc_test.C checks M = 0 there).  The face pressure
            //- (p_int + p_res)/2 pulls p toward p_res from both sides, so an
            //- over-pressured cell is pushed back.
            out.isWall = false;
            if (rho_ <= rhoFloorFlux || T_ <= 0)
            {
                ghost = Cons();
                break;
            }
            ghost.rho  = rho_;
            ghost.rhoU = Vec3(0, 0, 0);
            ghost.rhoE = 0.5*rho_*static_cast<Real>(in.nDOF)*Rgas*T_;
            break;
        }

        //--------------------------------------------------------------- periodic
        case PatchKind::periodic:
        {
            //- The periodic image of a homogeneous direction is the cell itself
            //- (one cell layer), so the ghost is the zero-gradient copy.
            out.isWall = false;
            const Vec3 UgL = localise(Ug, in.e, nd);
            ghost.rho  = rg;
            ghost.rhoU = rg*UgL;
            ghost.rhoE = 0.5*rg
                *(magSqr(UgL)
                  + static_cast<Real>(in.nDOF)*Rgas*Tg);
            break;
        }

        case PatchKind::vacuum:
        {
            out.isWall = false;
            ghost = Cons();
            break;
        }

        default:
        {
            out.isWall = false;
            const Vec3 UgL = localise(Ug, in.e, nd);
            ghost.rho  = rg;
            ghost.rhoU = rg*UgL;
            ghost.rhoE = 0.5*rg
                *(magSqr(UgL)
                  + static_cast<Real>(in.nDOF)*Rgas*Tg);
            break;
        }
    }
}

//----------------------------------------------------------------------------
//  Channel (3): one-way kinetic influx of the patch state.
//    N = rho*[ sigma*phi(a) - Un*Phi(-a) ],   a = Un/sigma
//  The net through the face is N - N_out(cell), which equals rho*Un when the
//  cell sits at the patch state -- the invariant the straight-duct test
//  checks.
//----------------------------------------------------------------------------
BoundaryCondition::Inflow BoundaryCondition::inflow(const Vec3& n) const
{
    Inflow st;
    st.rho = rho_;
    st.T   = T_;

    //- 'inlet' enters with the patch state drifting: the patch velocity
    //- projected on the OUTWARD normal (negative on inflow).  'reservoir'
    //- always enters with gas at rest, whatever the patch says.
    st.Un = (kind_ == PatchKind::inlet) ? (U_ & n) : Real(0);
    return st;
}

Real BoundaryCondition::influxMass
(
    const Real rho,
    const Real Un,
    const Real sig,
    const Real freeShare
) const
{
    switch (law_)
    {
        case InfluxLaw::none:
            return 0;

        case InfluxLaw::halfMaxwellAtRest:
            return freeShare*rho*sig*0.3989422804014327;

        case InfluxLaw::oneWayDrifting:
        {
            const Real a = Un/sig;
            const Real f = rho*(sig*phi(a) - Un*Phi(-a));
            return freeShare*std::max(f, Real(0));
        }
    }
    return 0;
}

Real BoundaryCondition::sampleNormal
(
    const Real Un,
    const Real sig,
    Rng& rng
) const
{
    if (law_ == InfluxLaw::halfMaxwellAtRest)
    {
        //- Flux-weighted half-Maxwellian at rest: u = sigma*sqrt(-2 ln R).
        return -sig*std::sqrt
        (
            std::max(-2.0*std::log(std::max(1.0 - rng.uniform01(), VSMALL_)),
                     Real(0))
        );
    }

    //- Drifting: p(u) ~ u*exp(-(u-U)^2/2 sigma^2), u>0.  Rejection on
    //- N(U,sigma) cut to u>0 with acceptance u/uMax.
    const Real U    = -Un;
    const Real uMax = std::max(U, Real(0)) + 6.0*sig;
    for (PetscInt it = 0; it < 1000; ++it)
    {
        const Real u = U + sig*rng.gaussNormal();
        if (!(u > 0) || u > uMax) continue;
        if (rng.uniform01()*uMax > u) continue;
        return -u;
    }
    return -std::max(U, Real(0));
}

void BoundaryCondition::accountInjection
(
    const Real m
) const
{
    injM_ += m;
}

void BoundaryCondition::accountEscape
(
    const Real m
) const
{
    escM_ += m;
}

PetscErrorCode BcSet::initialize(const std::vector<MeshPatch>& mp)
{
    bc_.clear();
    bc_.reserve(mp.size());
    for (const MeshPatch& p : mp)
    {
        //- 'reservoir' feeds its parcels with a half-Maxwellian AT REST
        //- (InfluxLaw::halfMaxwellAtRest: sampleNormal/influxMass ignore U),
        //- and its ghost is at rest too, so a nonzero patch velocity is
        //- silently meaningless.  Warn instead of letting a configuration
        //- believe it sets a moving reservoir.
        if (p.kind == PatchKind::reservoir && mag(p.U) > SMALL_)
        {
            WARN
            (
                "[bc] patch '%s' kind=reservoir IGNORES U=%g %g %g "
                "(reservoir gas is at rest by definition)",
                p.name.c_str(), static_cast<double>(p.U.x),
                static_cast<double>(p.U.y), static_cast<double>(p.U.z)
            );
        }
        bc_.emplace_back(p);
    }

    LOG
    (
        0, "[bc] %d boundary conditions initialised",
        static_cast<int>(bc_.size())
    );
    for (const BoundaryCondition& b : bc_)
    {
        LOG
        (
            0, "[bc] patch '%s' kind=%s influx=%s",
            b.name().c_str(), patchKindName(b.kind()),
            influxLawName(b.law())
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode BcSet::printLedger(MPI_Comm comm) const
{
    //- CUMMULATIVE since t = 0 (no per-step reset) and LOCAL to the calling
    //- rank (patch lists are distributed, and report() has already returned
    //- on ranks other than 0).  Named accordingly; do not read it as a
    //- per-step flux.
    (void)comm;
    for (const BoundaryCondition& b : bc_)
    {
        const Real inj = b.injectedMass(), esc = b.escapedMass();
        if (inj == 0 && esc == 0) continue;
        LOG
        (
            0, "[bc-ledger] cumulative r%d %-12s injected=%.6e escaped=%.6e net=%.6e",
            static_cast<int>(PetscGlobalRank), b.name().c_str(),
            static_cast<double>(inj), static_cast<double>(esc),
            static_cast<double>(inj - esc)
        );
    }
    return PETSC_SUCCESS;
}

}

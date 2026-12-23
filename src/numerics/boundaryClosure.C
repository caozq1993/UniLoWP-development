#include "numerics/boundaryClosure.H"
#include "core/logging.H"

#include <cmath>
#include <cstdio>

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

}

BoundaryCondition::BoundaryCondition(const MeshPatch& patch)
:
    kind_(patch.kind),
    name_(patch.name),
    rho_(patch.rho),
    T_(patch.T),
    U_(patch.U),
    wallT_(patch.wallT)
{

    switch (kind_)
    {
        case PatchKind::symmetry:
        case PatchKind::wedge:
        case PatchKind::adiabaticSpecularWall:
            particleAction_ = ParticleAction::specular;
            break;
        case PatchKind::isothermalWall:
            particleAction_ = ParticleAction::diffuse;
            break;
        case PatchKind::periodic:
            particleAction_ = ParticleAction::periodic;
            break;
        default:
            particleAction_ = ParticleAction::escape;
            break;
    }

    switch (kind_)
    {
        case PatchKind::inlet:
        case PatchKind::subsonicInlet:
            influxLaw_ = InfluxLaw::oneWayDrifting;
            break;
        case PatchKind::reservoir:
            influxLaw_ = InfluxLaw::halfMaxwellAtRest;
            break;
        default:
            influxLaw_ = InfluxLaw::none;
            break;
    }
}

void BoundaryCondition::computeGhostState(const GhostIn& in, GhostOut& out) const
{
    const MeshPatch& patch = *in.patch;
    const PetscInt dimension = in.dimension;
    const Real gasConstant = in.gasConstant;
    const Vec3 e0 = in.n;
    const Real interiorDensity = in.interiorDensity;
    const Vec3 interiorVelocity = in.interiorVelocity;
    const Real interiorTemperature = in.interiorTemperature;

    ConservedState& ghost = out.state;
    out.isWall = false;

    switch (kind_)
    {
        case PatchKind::symmetry:
        case PatchKind::wedge:
        case PatchKind::adiabaticSpecularWall:
        {
            out.isWall = true;
            if (!(interiorDensity > 0) || !(interiorTemperature > 0))
            {
                ghost = ConservedState();
                break;
            }
            const Vec3 Ughost = interiorVelocity - 2.0*(interiorVelocity & e0)*e0;
            ghost.rho  = interiorDensity;
            ghost.rhoU = interiorDensity*globalToFaceFrame(Ughost, in.e, dimension);
            ghost.rhoE = 0.5*interiorDensity
                *(magSqr(Ughost) + in.dof*gasConstant*interiorTemperature);
            break;
        }

        case PatchKind::isothermalWall:
        {
            out.isWall = true;
            if (!(interiorDensity > 0) || !(interiorTemperature > 0))
            {
                ghost = ConservedState();
                break;
            }
            const Vec3 UgL = globalToFaceFrame(interiorVelocity, in.e, dimension);
            const Vec3 UwL = globalToFaceFrame(patch.U, in.e, dimension);
            const Real rgRef = reflectedWallDensity
            (
                0, gasConstant, interiorDensity, UgL, interiorTemperature, UwL, in.wallT, -1
            );

            const Real alpha = (patch.accommodation >= 0.0)
                ? patch.accommodation : in.wallAccommodation;
            Vec3 Uspec = UgL;
            Uspec[0] = -Uspec[0];
            const Real eRef = 0.5*rgRef
                *(magSqr(UwL)
                  + in.dof*gasConstant*in.wallT);
            const Real eSpec = 0.5*interiorDensity
                *(magSqr(Uspec)
                  + in.dof*gasConstant*interiorTemperature);

            ghost.rho  = alpha*rgRef + (1.0 - alpha)*interiorDensity;
            ghost.rhoU = alpha*(rgRef*UwL) + (1.0 - alpha)*(interiorDensity*Uspec);
            ghost.rhoE = alpha*eRef + (1.0 - alpha)*eSpec;
            break;
        }

        case PatchKind::inlet:
        case PatchKind::subsonicInlet:
        {
            out.isWall = false;
            const Vec3 UgL = globalToFaceFrame(patch.U, in.e, dimension);
            ghost.rho  = patch.rho;
            ghost.rhoU = patch.rho*UgL;
            ghost.rhoE = 0.5*patch.rho
                *(magSqr(UgL)
                  + in.dof*gasConstant*patch.T);
            break;
        }

        //------------------------------------------------------ reservoir
        case PatchKind::reservoir:
        {
            out.isWall = false;
            if (!(rho_ > 0) || !(T_ > 0))
            {
                ghost = ConservedState();
                break;
            }
            ghost.rho  = rho_;
            ghost.rhoU = Vec3(0, 0, 0);
            ghost.rhoE = 0.5*rho_*in.dof*gasConstant*T_;
            break;
        }

        //--------------------------------------------------------------- periodic
        case PatchKind::periodic:
        {
            //- The periodic image of a homogeneous direction is the cell itself
            //- (one cell layer), so the ghost is the zero-gradient copy.
            out.isWall = false;
            const Vec3 UgL = globalToFaceFrame(interiorVelocity, in.e, dimension);
            ghost.rho  = interiorDensity;
            ghost.rhoU = interiorDensity*UgL;
            ghost.rhoE = 0.5*interiorDensity
                *(magSqr(UgL)
                  + in.dof*gasConstant*interiorTemperature);
            break;
        }

        //------------------------------------------------ zero-gradient outlet
        case PatchKind::zeroGradientOutlet:
        {
            out.isWall = false;
            if (!(interiorDensity > 0) || !(interiorTemperature > 0))
            {
                ghost = ConservedState();
                break;
            }
            const Vec3 UgL = globalToFaceFrame(interiorVelocity, in.e, dimension);
            ghost.rho  = interiorDensity;
            ghost.rhoU = interiorDensity*UgL;
            ghost.rhoE = 0.5*interiorDensity
                *(magSqr(UgL) + in.dof*gasConstant*interiorTemperature);
            break;
        }

        //------------------------------------------------------ ambient outlet
        case PatchKind::outlet:
        {
            out.isWall = false;
            if (!(interiorDensity > 0) || !(interiorTemperature > 0))
            {
                ghost = ConservedState();
                break;
            }
            const Vec3 UgL = globalToFaceFrame(interiorVelocity, in.e, dimension);
            const Real gamma = 1.0 + 2.0/in.dof;
            const Real a = std::sqrt(gamma*gasConstant*interiorTemperature);
            const Real normalVelocity = UgL[0];

            //- Supersonic outflow has no incoming characteristic; extrapolate
            //- the interior state.  A configured outlet is otherwise driven by
            //- its ambient rho/T pressure state.
            if (normalVelocity >= a || !(rho_ > 0) || !(T_ > 0))
            {
                ghost.rho  = interiorDensity;
                ghost.rhoU = interiorDensity*UgL;
                ghost.rhoE = 0.5*interiorDensity
                    *(magSqr(UgL) + in.dof*gasConstant*interiorTemperature);
                break;
            }

            //- Subsonic backflow: impose the external ambient state at rest.
            if (normalVelocity < 0)
            {
                ghost.rho  = rho_;
                ghost.rhoU = Vec3(0, 0, 0);
                ghost.rhoE = 0.5*rho_
                    *in.dof*gasConstant*T_;
                break;
            }

            //- Subsonic outflow: impose the external static pressure from
            //- rho_out*R*T_out while extrapolating the interior temperature
            //- and velocity through the ghost state.
            const Real pOut = rho_*gasConstant*T_;
            const Real rgOut = std::max(pOut/(gasConstant*interiorTemperature), Real(0));
            if (!(rgOut > 0))
            {
                ghost.rho  = interiorDensity;
                ghost.rhoU = interiorDensity*UgL;
                ghost.rhoE = 0.5*interiorDensity
                    *(magSqr(UgL) + in.dof*gasConstant*interiorTemperature);
                break;
            }
            ghost.rho  = rgOut;
            ghost.rhoU = rgOut*UgL;
            ghost.rhoE = 0.5*rgOut
                *(magSqr(UgL) + in.dof*gasConstant*interiorTemperature);
            break;
        }

        default:
        {
            out.isWall = false;
            const Vec3 UgL = globalToFaceFrame(interiorVelocity, in.e, dimension);
            ghost.rho  = interiorDensity;
            ghost.rhoU = interiorDensity*UgL;
            ghost.rhoE = 0.5*interiorDensity
                *(magSqr(UgL)
                  + in.dof*gasConstant*interiorTemperature);
            break;
        }
    }
}

BoundaryCondition::Inflow BoundaryCondition::computeInflowState(const Vec3& n) const
{
    Inflow inflowState;
    inflowState.rho = rho_;
    inflowState.T   = T_;

    inflowState.normalVelocity
        = (kind_ == PatchKind::inlet || kind_ == PatchKind::subsonicInlet)
        ? (U_ & n) : Real(0);
    return inflowState;
}

Real BoundaryCondition::influxMass
(
    const Real rho,
    const Real normalVelocity,
    const Real thermalSpeed,
    const Real freeShare
) const
{
    switch (influxLaw_)
    {
        case InfluxLaw::none:
            return 0;

        case InfluxLaw::halfMaxwellAtRest:
            return freeShare*rho*thermalSpeed*0.3989422804014327;

        case InfluxLaw::oneWayDrifting:
        {
            const Real a = normalVelocity/thermalSpeed;
            const Real f = rho*(thermalSpeed*phi(a) - normalVelocity*Phi(-a));
            return freeShare*std::max(f, Real(0));
        }
    }
    return 0;
}

Real BoundaryCondition::sampleNormal
(
    const Real normalVelocity,
    const Real thermalSpeed,
    Rng& rng
) const
{
    if (influxLaw_ == InfluxLaw::halfMaxwellAtRest)
    {
        //- Flux-weighted half-Maxwellian at rest: u = sigma*sqrt(-2 ln R).
        return -thermalSpeed*std::sqrt
        (
            std::max(-2.0*std::log(std::max(1.0 - rng.uniform01(), VSMALL_)),
                     Real(0))
        );
    }

    //- Drifting: p(u) ~ u*exp(-(u-U)^2/2 sigma^2), u>0.
    const Real U    = -normalVelocity;
    const Real uMax = std::max(U, Real(0)) + 6.0*thermalSpeed;
    const Real sig2 = thermalSpeed*thermalSpeed;

    //- Near-rest / net-outflow limit: the normal proposal has vanishing
    //- acceptance as U -> 0.  Use a Gamma(2, lambda) proposal instead; its
    //- likelihood ratio is exact (no truncation) and stays bounded.
    if (U <= 0.5*thermalSpeed)
    {
        const Real lam   = std::max(-U/sig2, 1.0/thermalSpeed);
        const Real uStar = U + lam*sig2;
        const Real gMax  = (uStar > 0)
            ? (-0.5*uStar*uStar/sig2 + (U/sig2 + lam)*uStar)
            : Real(0);

        for (PetscInt it = 0; it < 10000; ++it)
        {
            const Real r1 = std::max(1.0 - rng.uniform01(), VSMALL_);
            const Real r2 = std::max(1.0 - rng.uniform01(), VSMALL_);
            const Real u  = -(std::log(r1) + std::log(r2))/lam;
            const Real g  = -0.5*u*u/sig2 + (U/sig2 + lam)*u;
            if (std::log(std::max(rng.uniform01(), VSMALL_)) < g - gMax)
            {
                return -u;
            }
        }
        const Real r1 = std::max(1.0 - rng.uniform01(), VSMALL_);
        const Real r2 = std::max(1.0 - rng.uniform01(), VSMALL_);
        return (std::log(r1) + std::log(r2))/lam;
    }

    //- Strong inflow: rejection on N(U,sigma) cut to 0 < u <= uMax with
    //- acceptance u/uMax.
    for (PetscInt it = 0; it < 10000; ++it)
    {
        const Real u = U + thermalSpeed*rng.gaussNormal();
        if (!(u > 0) || u > uMax) continue;
        if (rng.uniform01()*uMax > u) continue;
        return -u;
    }
    return -std::max(U, Real(0));
}

PetscErrorCode BoundaryConditionSet::initialize(const std::vector<MeshPatch>& patch)
{
    conditions_.clear();
    conditions_.reserve(patch.size());
    for (const MeshPatch& p : patch)
    {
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
        conditions_.emplace_back(p);
    }

    LOG
    (
        0, "[bc] %d boundary conditions initialised",
        static_cast<int>(conditions_.size())
    );
    for (const BoundaryCondition& b : conditions_)
    {
        char twBuf[32];
        if (b.wallT() > 0)
        {
            std::snprintf(twBuf, sizeof(twBuf), "%g K (patch)", b.wallT());
        }
        else
        {
            std::snprintf(twBuf, sizeof(twBuf), "global");
        }
        LOG
        (
            0, "[bc] patch '%s' kind=%s influx=%s Tw=%s",
            b.name().c_str(), patchKindName(b.kind()),
            influxLawName(b.influxLaw()), twBuf
        );
    }

    return PETSC_SUCCESS;
}

}

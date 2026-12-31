#include "numerics/boundaryClosure.H"
#include "core/logging.H"

#include <cmath>
#include <cstdio>

namespace unilowp
{

BoundaryCondition::BoundaryCondition(const MeshPatch& patch)
:
    patchKind(patch.kind),
    patchName(patch.name),
    patchDensity(patch.rho),
    patchTemperature(patch.T),
    wallTemperature(patch.wallT)
{

    switch (patchKind)
    {
        case PatchKind::symmetry:
        case PatchKind::wedge:
        case PatchKind::adiabaticSpecularWall:
            actionKind = ParticleAction::specular;
            break;
        case PatchKind::isothermalWall:
            actionKind = ParticleAction::diffuse;
            break;
        case PatchKind::periodic:
            actionKind = ParticleAction::periodic;
            break;
        default:
            actionKind = ParticleAction::escape;
            break;
    }

    switch (patchKind)
    {
        case PatchKind::inlet:
        case PatchKind::subsonicInlet:
            influxLawType = InfluxLaw::oneWayDrifting;
            break;
        case PatchKind::reservoir:
            influxLawType = InfluxLaw::halfMaxwellAtRest;
            break;
        default:
            influxLawType = InfluxLaw::none;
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

    switch (patchKind)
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
            if (!(patchDensity > 0) || !(patchTemperature > 0))
            {
                ghost = ConservedState();
                break;
            }
            ghost.rho  = patchDensity;
            ghost.rhoU = Vec3(0, 0, 0);
            ghost.rhoE = 0.5*patchDensity*in.dof*gasConstant*patchTemperature;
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
            if (normalVelocity >= a || !(patchDensity > 0) || !(patchTemperature > 0))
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
                ghost.rho  = patchDensity;
                ghost.rhoU = Vec3(0, 0, 0);
                ghost.rhoE = 0.5*patchDensity
                    *in.dof*gasConstant*patchTemperature;
                break;
            }

            //- Subsonic outflow: impose the external static pressure from
            //- rho_out*R*T_out while extrapolating the interior temperature
            //- and velocity through the ghost state.
            const Real pOut = patchDensity*gasConstant*patchTemperature;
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

PetscErrorCode BoundaryConditionSet::initialize(const std::vector<MeshPatch>& patch)
{
    boundaryConditions.clear();
    boundaryConditions.reserve(patch.size());
    for (const MeshPatch& p : patch)
    {
        if (p.kind == PatchKind::reservoir && mag(p.U) > SMALL)
        {
            WARN
            (
                "[bc] patch '%s' kind=reservoir IGNORES U=%g %g %g "
                "(reservoir gas is at rest by definition)",
                p.name.c_str(), static_cast<double>(p.U.x),
                static_cast<double>(p.U.y), static_cast<double>(p.U.z)
            );
        }
        boundaryConditions.emplace_back(p);
    }

    LOG
    (
        0, "[bc] %d boundary conditions initialised",
        static_cast<int>(boundaryConditions.size())
    );
    for (const BoundaryCondition& b : boundaryConditions)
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

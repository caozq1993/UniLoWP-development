#ifndef UNILOWP_BOUNDARY_CLOSURE_H
#define UNILOWP_BOUNDARY_CLOSURE_H

#include <petsc.h>

#include <string>
#include <vector>

#include "core/mesh.H"
#include "numerics/kineticModel.H"
#include "config/caseConfig.H"
#include "core/meshTools.H"

namespace unilowp
{

//- How parcels are injected at a boundary face, channel (3).
enum class InfluxLaw
{
    none,              //- no injection
    halfMaxwellAtRest, //- U = 0: N = rho*sigma/sqrt(2*pi)
    oneWayDrifting     //- N = rho*[sigma*phi(a) - normalVelocity*Phi(-a)]
};

inline const char* influxLawName(const InfluxLaw law)
{
    switch (law)
    {
        case InfluxLaw::none:              return "none";
        case InfluxLaw::halfMaxwellAtRest: return "halfMaxwellAtRest";
        case InfluxLaw::oneWayDrifting:    return "oneWayDrifting";
    }
    return "unknown";
}

//- What a parcel does when it reaches the face, channel (2).
enum class ParticleAction
{
    escape,    //- leaves the domain (outlet, vacuum, inlet, reservoir)
    specular,  //- elastic mirror reflection (symmetry, wedge, adiabaticSpecularWall)
    diffuse,   //- thermalised wall collision (isothermalWall)
    periodic   //- re-enter at the opposite face of the same cell, same velocity
};

//- Everything a ghost state may depend on, channel (1).
struct GhostIn
{
    const MeshPatch* patch = nullptr;
    Real  interiorDensity = 0;                 //- interior density at the face
    Vec3  interiorVelocity{0, 0, 0};            //- interior velocity, GLOBAL frame
    Real  interiorTemperature = 0;                 //- interior temperature
    Vec3  n{0, 0, 0};             //- cell-outward face normal
    Vec3  e[3];                   //- face frame, e[0] = n
    PetscInt dimension = 2;
    Real  dof = 3.0;
    Real  gasConstant = 1;
    Real  wallT = 1;
    Real  wallAccommodation = 1;
};

struct GhostOut
{
    ConservedState state;
    bool isWall = false;
};

class BoundaryCondition
{
public:
    BoundaryCondition() = default;
    explicit BoundaryCondition(const MeshPatch& patch);

    PatchKind kind() const { return patchKind; }
    const std::string& name() const { return patchName; }
    InfluxLaw influxLaw() const { return influxLawType; }
    ParticleAction particleAction() const { return actionKind; }
    //- Per-patch wall temperature; < 0 = the global wallT applies.
    Real wallT() const { return wallTemperature; }

    //- Channel (1): analytic ghost state.
    void computeGhostState(const GhostIn& in, GhostOut& out) const;

private:
    PatchKind   patchKind   = PatchKind::undefined;
    std::string patchName;
    InfluxLaw   influxLawType    = InfluxLaw::none;
    ParticleAction actionKind = ParticleAction::escape;

    //- Reservoir static state (inlet closure reads the MeshPatch state).
    Real patchDensity = 0, patchTemperature = 0;
    //- Per-patch isothermal-wall temperature; < 0 = use the global wallT.
    Real wallTemperature = -1.0;
};

//- The whole boundary set, indexed like MeshPatch.
class BoundaryConditionSet
{
public:
    PetscErrorCode initialize(const std::vector<MeshPatch>& patch);

    const BoundaryCondition& operator[](const PetscInt p) const
    {
        return boundaryConditions[p];
    }

private:
    std::vector<BoundaryCondition> boundaryConditions;
};

}

#endif

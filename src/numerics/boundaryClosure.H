#ifndef WPD_BOUNDARY_CLOSURE_H
#define WPD_BOUNDARY_CLOSURE_H

#include <petsc.h>

#include <string>
#include <vector>

#include "infra/mesh.H"
#include "numerics/kineticModel.H"
#include "config/caseConfig.H"
#include "core/meshTools.H"

namespace wpd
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
    PetscInt nDOF = 3;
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

    PatchKind kind() const { return kind_; }
    const std::string& name() const { return name_; }
    InfluxLaw influxLaw() const { return influxLaw_; }
    ParticleAction particleAction() const { return particleAction_; }
    //- Per-patch wall temperature; < 0 = the global wallT applies.
    Real wallT() const { return wallT_; }

    //- Channel (1): analytic ghost state.
    void computeGhostState(const GhostIn& in, GhostOut& out) const;

    struct Inflow
    {
        Real rho = 0;
        Real T = 0;
        //- SIGNED outward normal velocity (U.n), negative on inflow.
        Real normalVelocity = 0;
    };
    Inflow computeInflowState(const Vec3& n) const;

    //- Channel (3): one-way mass flux and the matching normal-velocity
    //- sample, so metering and sampling use the same law.
    Real influxMass
    (
        const Real rho, const Real normalVelocity, const Real thermalSpeed, const Real freeShare
    ) const;
    Real sampleNormal(const Real normalVelocity, const Real thermalSpeed, Rng& rng) const;

private:
    PatchKind   kind_   = PatchKind::undefined;
    std::string name_;
    InfluxLaw   influxLaw_    = InfluxLaw::none;
    ParticleAction particleAction_ = ParticleAction::escape;

    //- Reservoir / inlet state: the static state of the gas.
    Real rho_ = 0, T_ = 0;
    Vec3 U_{0, 0, 0};
    //- Per-patch isothermal-wall temperature; < 0 = use the global wallT.
    Real wallT_ = -1.0;
};

//- The whole boundary set, indexed like MeshPatch.
class BoundaryConditionSet
{
public:
    PetscErrorCode initialize(const std::vector<MeshPatch>& patch);

    const BoundaryCondition& operator[](const PetscInt p) const
    {
        return conditions_[p];
    }
    BoundaryCondition& operator[](const PetscInt p) { return conditions_[p]; }

private:
    std::vector<BoundaryCondition> conditions_;
};

}

#endif

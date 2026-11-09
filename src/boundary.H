#ifndef WPD_BOUNDARY_H
#define WPD_BOUNDARY_H

#include <petsc.h>

#include <string>
#include <vector>

#include "mesh.H"
#include "kineticModel.H"
#include "properties.H"
#include "meshTools.H"

//=====================================================================
//  Boundary conditions, boundary.H
//  Reference: Liu & Xu, arXiv:2606.26915, Sec. 3.3.
//
//  A boundary patch has THREE channels that must describe the same physics:
//
//    (1) ghost()          -- the analytic/wave face state of Eq.(56)-(59);
//    (2) particleAction() -- what an outgoing parcel does at the face;
//    (3) influxMass()/sampleNormal() -- how parcels enter the domain.
//
//  They live in ONE BoundaryCondition object so a patch can no longer be
//  changed in one channel and left stale in another.  The standard kinds
//  are, by behaviour:
//
//    symmetry, wedge, slipWall  specular (adiabatic) reflection, no mass,
//                               energy or shear transfer
//    isothermalWall             diffuse/specular Maxwell mix at Tw
//    adiabaticWall              fully diffuse at the Tw that makes the net
//                               wall heat flux zero (solved per face)
//    inlet                      fixed drifting state (rho_,U_,T_)
//    reservoir                  fixed (rho_,T_), gas at rest, imposed ghost
//    outlet                     transmissive (zero gradient), parcels leave
//    vacuum                     empty ghost, parcels leave
//=====================================================================

namespace wpd
{

//- How parcels are injected at a boundary face, channel (3).
enum class InfluxLaw
{
    none,              //- no injection
    halfMaxwellAtRest, //- U = 0: N = rho*sigma/sqrt(2*pi)
    oneWayDrifting     //- N = rho*[sigma*phi(a) - Un*Phi(-a)]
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
    specular,  //- elastic mirror reflection (symmetry, wedge, slipWall)
    diffuse,   //- thermalised wall collision (isothermalWall, adiabaticWall)
    periodic   //- re-enter at the opposite face of the same cell, same velocity
};

//- Everything a ghost state may depend on, channel (1).
struct GhostIn
{
    const MeshPatch* mp = nullptr;
    Real  rg = 0;                 //- interior density at the face
    Vec3  Ug{0, 0, 0};            //- interior velocity, GLOBAL frame
    Real  Tg = 0;                 //- interior temperature
    Vec3  n{0, 0, 0};             //- cell-outward face normal
    Vec3  e[3];                   //- face frame, e[0] = n
    PetscInt nd = 2;
    PetscInt nDOF = 3;
    Real  Rgas = 1;
    Real  wallT = 1;
    Real  wallAcc = 1;
};

struct GhostOut
{
    Cons state;
    bool isWall = false;
};

class BoundaryCondition
{
public:
    BoundaryCondition() = default;
    explicit BoundaryCondition(const MeshPatch& mp);

    PatchKind kind() const { return kind_; }
    const std::string& name() const { return name_; }
    InfluxLaw law() const { return law_; }
    ParticleAction particleAction() const { return action_; }

    //- Channel (1): analytic ghost state.
    void ghost(const GhostIn& in, GhostOut& out) const;

    //- The state the parcels must be injected with.  Channel (1) and
    //- channel (3) use the same state: 'inlet' enters with the patch drift,
    //- 'reservoir' with the patch (rho,T) at rest.
    struct Inflow
    {
        Real rho = 0;
        Real T = 0;
        //- SIGNED outward normal velocity (U.n), negative on inflow.
        Real Un = 0;
    };
    Inflow inflow(const Vec3& n) const;

    //- Channel (3): one-way mass flux and the matching normal-velocity
    //- sample, so metering and sampling use the same law.
    Real influxMass
    (
        const Real rho, const Real Un, const Real sig, const Real freeShare
    ) const;
    Real sampleNormal(const Real Un, const Real sig, Rng& rng) const;

    //- Per-patch ledger (cumulative, audited by report()).
    void accountInjection(const Real m) const;
    void accountEscape(const Real m) const;
    Real injectedMass() const { return injM_; }
    Real escapedMass() const { return escM_; }

private:
    PatchKind   kind_   = PatchKind::undefined;
    std::string name_;
    InfluxLaw   law_    = InfluxLaw::none;
    ParticleAction action_ = ParticleAction::escape;

    //- Reservoir / inlet state: the static state of the gas.
    Real rho_ = 0, T_ = 0;
    Vec3 U_{0, 0, 0};

    //- Per-step ledger (mutable: the parcel channel holds a const view).
    mutable Real injM_ = 0;
    mutable Real escM_ = 0;
};

//- The whole boundary set, indexed like MeshPatch.
class BcSet
{
public:
    PetscErrorCode initialize(const std::vector<MeshPatch>& mp);

    const BoundaryCondition& operator[](const PetscInt p) const
    {
        return bc_[p];
    }
    BoundaryCondition& operator[](const PetscInt p) { return bc_[p]; }

    PetscErrorCode printLedger(MPI_Comm comm) const;

private:
    std::vector<BoundaryCondition> bc_;
};

}

#endif

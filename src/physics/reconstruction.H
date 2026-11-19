#ifndef WPD_RECONSTRUCTION_H
#define WPD_RECONSTRUCTION_H

#include <array>
#include <vector>

#include "config/properties.H"
#include "mesh/mesh.H"
#include "physics/kineticModel.H"
#include "physics/relaxTarget.H"

namespace wpd
{

//- One reconstructed increment per face side, laid out as
//-   (rho, rhoU_x, rhoU_y, rhoU_z, rhoE).
using ConsInc = std::array<Real, 5>;

struct FaceTanGrad
{
    Vec3 rho{0, 0, 0};
    Vec3 T{0, 0, 0};
    Vec3 u0{0, 0, 0};
    Vec3 u1{0, 0, 0};
    Vec3 u2{0, 0, 0};
};

struct FacePack
{
    Cons        tot;
    Cons        cell;
    FaceTanGrad tan;
};

class Reconstruction
{
public:

    Reconstruction
    (
        Mesh&     meshIn,
        const PetscInt  ndIn,
        const GasModel& gasIn
    );

    //- Slope limiter of every reconstructed increment ('limiter' key).
    LimiterKind limiter = LimiterKind::vanLeer;

    PetscErrorCode update(const std::vector<Cons>& tot);

    //- Reconstructed interface state of side `owner` (owner or neighbour)
    //- of `face`, with the momentum expressed in the FACE frame e[].
    Cons faceState
    (
        const std::vector<Cons>&   tot,
        const bool                 owner,
        const PetscInt             cell,
        const PetscInt             face,
        const Vec3                 e[3]
    ) const;

    //- Limited tangential gradient of the face, already averaged over the
    //- two sides (processor faces include the exchanged neighbour value).
    const FaceTanGrad& faceTangentialGrad(const PetscInt face) const
    {
        return tanGrad[face];
    }

    Real directionalSlope
    (
        const std::vector<Real>& phi,
        const PetscInt           cell,
        const Vec3&              t
    ) const;

    CellGrad cellGradient(const PetscInt cell) const;

    //- Processor-face neighbours, valid after update().
    std::vector<FacePack> nbrPacks;
    std::vector<char>     hasNbr;
    std::vector<PetscInt> procRank;

private:

    Mesh& mesh;
    PetscInt    nd;
    GasModel    gas;

    std::vector<ConsInc>  incOwner;
    std::vector<ConsInc>  incNbr;
    std::vector<FaceTanGrad> tanGrad;

    //- Primitive values of every cell, used by the directional slope.
    std::vector<Real> pRho, pT, pU0, pU1, pU2;

    PetscErrorCode computePrimitiveValues(const std::vector<Cons>& tot);
    PetscErrorCode computeFaceIncrements(const std::vector<Cons>& tot);
    PetscErrorCode computeTangentialGradients();
    PetscErrorCode exchangeFacePacks(const std::vector<Cons>& tot);

    FaceTanGrad sideTangentialGrad
    (
        const PetscInt cell,
        const Vec3     e[3]
    ) const;

    struct DirStencil
    {
        PetscInt jP = -1;
        PetscInt jN = -1;
        Real     lP = 0;
        Real     lN = 0;
        Real     dRef = 0;
        bool     valid = false;
    };

    DirStencil dirStencil(const PetscInt cell, const Vec3& t) const;

    Real slopeFromStencil
    (
        const std::vector<Real>& phi,
        const PetscInt           cell,
        const DirStencil&        s
    ) const;
};

}

#endif

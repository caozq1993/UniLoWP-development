#ifndef WPD_RECONSTRUCTION_H
#define WPD_RECONSTRUCTION_H

#include <array>
#include <vector>

#include "config/caseConfig.H"
#include "infra/mesh.H"
#include "numerics/kineticModel.H"
#include "numerics/relaxTarget.H"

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
    //- Owner-side cell eta and collision frequency (B4): a ghost cell cannot
    //- recompute them from its truncated local face set, so the processor-face
    //- flux must use the owner's values on both ranks.
    Real        etaCell = 0.0;
    Real        nu      = 0.0;
    //- Owner-side horizon time and wave share A0 of the cell, for the paper
    //- face closure (eta_ij = T_ij*nu_ij) and the wave-projection inputs.
    Real        Tcell   = 0.0;
    Real        a0Cell  = 1.0;
    //- Mass-limiter factor of the remote owner cell (B3).
    Real        theta = 1.0;
    //- Symmetric positivity factor of the remote owner cell (B4).
    Real        pos = 1.0;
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

    PetscErrorCode update
    (
        const std::vector<Cons>&   tot,
        const std::vector<Real>*   etaCell = nullptr,
        const std::vector<Real>*   nu      = nullptr,
        const std::vector<Real>*   horizonTime = nullptr,
        const std::vector<Real>*   a0Cell = nullptr
    );

    //- Exchange the per-cell mass-limiter factor of the processor-face
    //- neighbour cells (B3).  Fills nbrPacks[f].theta for every matched
    //- processor face; the factor of a face is the min of both sides.
    PetscErrorCode exchangeTheta(const std::vector<Real>& theta);

    //- Exchange the per-cell symmetric positivity factor of the
    //- processor-face neighbour cells (B4).  Same matching as the theta
    //- exchange; fills nbrPacks[f].pos for every matched processor face.
    PetscErrorCode exchangePos(const std::vector<Real>& pos);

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

    //- Least-squares cell gradients of the five primitive fields: exact for a
    //- linear field on any convex cell, so a uniform flow gives exactly zero
    //- tangential contamination.  Replaces the direction-pair stencil, which
    //- is under-determined on a triangle.
    std::vector<Vec3> gRho, gT, gU0, gU1, gU2;

    PetscErrorCode computePrimitiveValues(const std::vector<Cons>& tot);
    PetscErrorCode computeCellGradients();
    PetscErrorCode computeFaceIncrements(const std::vector<Cons>& tot);
    PetscErrorCode computeTangentialGradients();
    PetscErrorCode exchangeFacePacks
    (
        const std::vector<Cons>&  tot,
        const std::vector<Real>*  etaCell,
        const std::vector<Real>*  nu,
        const std::vector<Real>*  horizonTime,
        const std::vector<Real>*  a0Cell
    );

    //- Shared implementation of the processor-face factor exchanges.
    PetscErrorCode exchangeFactor
    (
        const std::vector<Real>& values,
        Real FacePack::*         member,
        const char*              what
    );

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
        //- Only one side has a neighbour aligned with the direction: the
        //- slope is the one-sided difference on that side, not zero.
        bool     oneSided = false;
        bool     positiveSide = true;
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

#ifndef WPD_RECONSTRUCTION_H
#define WPD_RECONSTRUCTION_H

#include <array>
#include <vector>

#include "mesh.H"
#include "kineticModel.H"
#include "relaxTarget.H"

//=====================================================================
//  Second-order reconstruction and the paper's van Leer limiter,
//  reconstruction.H
//  Reference: Liu & Xu, arXiv:2606.26915, Eq.(53)-(55) and Eq.(64):
//
//      delta phi_i = VL(phi_i - phi_{i-1}, phi_{i+1} - phi_i),
//      VL(a,b) = (sgn a + sgn b)/2 * 2|a||b|/(|a|+|b|+eps),
//
//  with the interface states taken from phi_i +/- delta/2.  The paper
//  obtains the interface spatial derivatives from these RECONSTRUCTED
//  SLOPES (Eq.53-55, M_ij lambda_m = d_{x_m} U0_ij); it does not use a
//  cell-centred Green-Gauss gradient.  This module therefore builds
//
//    * the reconstructed interface state on both sides of a face,
//    * the limited DIRECTIONAL SLOPE of every primitive variable along the
//      two face-tangent directions, evaluated by the same 1-D identity
//      (phi_i - phi_{i-}), (phi_{i+} - phi_i) with the two most aligned
//      neighbours, and
//    * the owner-side face packs that make a processor face see the same
//      reconstructed state and tangential derivative on both ranks.
//
//  On a uniform 1-D mesh the directional slope is exactly Eq.(64).
//=====================================================================

namespace wpd
{

class BcSet;                                      // boundary.H

//- One reconstructed increment per face side, laid out as
//-   (rho, rhoU_x, rhoU_y, rhoU_z, rhoE).
using ConsInc = std::array<Real, 5>;

//- Limited tangential gradient of one face, expressed as a GLOBAL vector in
//- the face-tangent plane (the normal component is carried separately by the
//- reconstructed-state difference).  The vector form is frame independent,
//- so the two ranks of a processor face average the same physical vector.
struct FaceTanGrad
{
    Vec3 rho{0, 0, 0};
    Vec3 T{0, 0, 0};
    Vec3 u0{0, 0, 0};
    Vec3 u1{0, 0, 0};
    Vec3 u2{0, 0, 0};
};

//- Owner-side payload of a processor face.  `tot` is the reconstructed face
//- state of the owner; `cell` is the owner's CELL-CENTRE state (global
//- momentum), which the NS (A1) group needs for the face-normal derivative.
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
        const GasModel& gasIn,
        const Props*    propsIn = nullptr
    );

    //- Wall values W_w (Eq.26) are taken from the same BoundaryCondition
    //- objects the flux uses; set after BcSet::initialize().
    BcSet* bcs = nullptr;

    //- Full pass: primitive values, reconstructed increments, limited
    //- tangential gradients, processor-face exchange.  Call once per step,
    //- before the wave flux.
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

    //- Eq.(64) along a unit direction t for any cell field phi.  Public so the
    //- horizon material derivative D_t T = d_t T + u.grad T of Eq.(66) is also
    //- formed from a reconstructed slope, never from a Green-Gauss gradient.
    Real directionalSlope
    (
        const std::vector<Real>& phi,
        const PetscInt           cell,
        const Vec3&              t
    ) const;

    //- Limited cell-centred gradient of the primitive fields, assembled from
    //- the same reconstructed directional slopes (Eq.64) along the nd mesh
    //- axes.  It is the in-cell field the second-order particle sampler uses;
    //- a homogeneous direction with no neighbour pair returns a zero slope.
    CellGrad cellGradient(const PetscInt cell) const;

    //- Processor-face neighbours, valid after update().
    std::vector<FacePack> nbrPacks;
    std::vector<char>     hasNbr;
    std::vector<PetscInt> procRank;

private:

    Mesh& mesh;
    PetscInt    nd;
    GasModel    gas;
    const Props* props = nullptr;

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

    //- Neighbour pair that straddles a direction t, plus the rescaled
    //- spacing.  Building it once per (cell, direction) lets all five
    //- primitive fields reuse the same neighbour scan.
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

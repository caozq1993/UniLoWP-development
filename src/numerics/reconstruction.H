#ifndef UNILOWP_RECONSTRUCTION_H
#define UNILOWP_RECONSTRUCTION_H

#include <array>
#include <vector>

#include "config/caseConfig.H"
#include "core/mesh.H"
#include "numerics/kineticModel.H"
#include "numerics/relaxTarget.H"

namespace unilowp
{

//- One reconstructed PRIMITIVE increment per face side, laid out as
//-   (rho, u_x, u_y, u_z, T)  in 3-D,
//-   (rho, u_x, u_y, T)       in 2-D.
//- The conserved update stays in U = (rho, rhoU, rhoE); only the reconstruction
//- variables are primitive, as described in WPD-I Sec.3.1.  Reconstructing T
//- directly lets the limiter bound the temperature instead of only the total
//- energy, while the vacuum validity flag keeps the T=0 placeholder of an
//- empty cell out of the limiter.
using PrimitiveIncrement = std::array<Real, 5>;

struct FaceTangentialGradient
{
    Vec3 rho{0, 0, 0};
    Vec3 T{0, 0, 0};
    Vec3 u0{0, 0, 0};
    Vec3 u1{0, 0, 0};
    Vec3 u2{0, 0, 0};
};

struct FacePack
{
    ConservedState        totalState;
    ConservedState        cellState;
    FaceTangentialGradient tangentialGradient;
    //- Owner-side cell eta and collision frequency for positivity exchange: a ghost cell cannot
    //- recompute them from its truncated local face set, so the processor-face
    //- flux must use the owner's values on both ranks.
    Real        cellEta = 0.0;
    Real        nu      = 0.0;
    //- Owner-side horizon time of the cell, for the WPD-II face closure
    //- (T_ij distance-weighted between the two cells).
    Real        cellTemperature = 0.0;
    //- Mass-limiter factor of the remote owner cell.
    Real        theta = 1.0;
    //- Symmetric positivity factor of the remote owner cell.
    Real        positivityFactor = 1.0;
    //- Quiet-background mode of the remote owner cell (automatic layer).
    std::uint8_t cellMode = 0;
    //- Analytic equilibrium background state of the remote owner cell.
    ConservedState backgroundState;
    Real cellVolume = 0.0;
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
    LimiterKind limiter = LimiterKind::venkatakrishnan;

    PetscErrorCode update
    (
        const std::vector<ConservedState>&   tot,
        const std::vector<Real>*   cellEta = nullptr,
        const std::vector<Real>*   nu      = nullptr,
        const std::vector<Real>*   horizonTime = nullptr,
        const std::vector<CellMode>* cellMode = nullptr,
        const std::vector<ConservedState>* backgroundState = nullptr
    );

    //- Exchange the per-cell mass-limiter factor of the processor-face
    //- neighbor cells.  Fills neighborPacks[f].theta for every matched
    //- processor face; the factor of a face is the min of both sides.
    PetscErrorCode exchangeTheta(const std::vector<Real>& theta);

    //- Exchange the per-cell symmetric positivity factor of the
    //- processor-face neighbor cells.  Same matching as the theta
    //- exchange; fills neighborPacks[f].positivityFactor for every matched processor face.
    PetscErrorCode exchangePositivity(const std::vector<Real>& pos);

    //- Reconstructed interface state of side `owner` (owner or neighbor)
    //- of `face`, with the momentum expressed in the FACE frame e[].
    ConservedState faceState
    (
        const std::vector<ConservedState>&   tot,
        const bool                 owner,
        const PetscInt             cell,
        const PetscInt             face,
        const Vec3                 e[3]
    ) const;

    //- Limited tangential gradient of the face, already averaged over the
    //- two sides (processor faces include the exchanged neighbor value).
    const FaceTangentialGradient& faceTangentialGrad(const PetscInt face) const
    {
        return tangentialGrad[face];
    }

    //- Unlimited Green-Gauss divergence (g/V) of a scalar cell field from
    //- linearly interpolated face values (no slope limiter).
    Vec3 fieldDivergence(const std::vector<Real>& phi, PetscInt c) const;

    CellGradient cellGradient(const PetscInt cell) const;

    //- Processor-face neighbours, valid after update().
    std::vector<FacePack> neighborPacks;
    std::vector<char>     hasNeighborPack;
    std::vector<PetscInt> processorRank;

private:

    Mesh& mesh;
    PetscInt    nd;
    GasModel    gas;

    std::vector<PrimitiveIncrement>  incOwner;
    std::vector<PrimitiveIncrement>  incNbr;
    std::vector<FaceTangentialGradient> tangentialGrad;

    //- Primitive values of every cell, used by the directional slope and the
    //- face reconstruction.  pValid is false for a vacuum/non-realizable cell:
    //- its zero rho/T placeholder must never enter a slope, a limiter jump, or
    //- a face state as if it were a physical value.
    std::vector<Real> pRho, pT, pU0, pU1, pU2;
    std::vector<char> pValid;

    //- Limited primitive gradients from the Green-Gauss + Barth-
    //- Jespersen reconstruction.  They are the single source of the normal,
    //- tangential and horizon-temperature slopes.
    std::vector<Vec3> gRho, gT, gU0, gU1, gU2;

    //- Reusable workspaces for computeCellGradients(): sized on demand and
    //- cleared by std::fill instead of per-call/per-iteration reallocation.
    std::vector<Vec3> workURho, workUT, workUU0, workUU1, workUU2;
    std::vector<Vec3> workNRho, workNT, workNU0, workNU1, workNU2;
    std::vector<PrimitiveIncrement> workLo, workHi;

    PetscErrorCode computePrimitiveValues(const std::vector<ConservedState>& tot);
    PetscErrorCode computeCellGradients();
    PetscErrorCode computeFaceIncrements();
    PetscErrorCode computeTangentialGradients();
    PetscErrorCode exchangeFacePacks
    (
        const std::vector<ConservedState>&  tot,
        const std::vector<Real>*  cellEta,
        const std::vector<Real>*  nu,
        const std::vector<Real>*  horizonTime,
        const std::vector<CellMode>* cellMode,
        const std::vector<ConservedState>* backgroundState = nullptr
    );

    //- Shared implementation of the processor-face factor exchanges.
    PetscErrorCode exchangeFactor
    (
        const std::vector<Real>& values,
        Real FacePack::*         member,
        const char*              what
    );

    //- Frozen processor-factor exchange topology, built on the first
    //- exchangeFactor() call.  Face centres, processor ranks and the mesh are
    //- static after update(), so the send packing order and the local target
    //- face of every receive slot never change across subsequent exchanges.
    bool factorMapBuilt = false;
    PetscInt factorNMatched = 0;
    std::vector<PetscInt> factorSendFaces;
    std::vector<PetscInt> factorSendCounts;
    std::vector<PetscInt> factorSDisp;
    std::vector<PetscInt> factorRecvCounts;
    std::vector<PetscInt> factorRDisp;
    std::vector<PetscInt> factorRecvSlotToFace;

    //- Reusable value buffers for the cached-topology exchangeFactor() path.
    std::vector<Real> exFactorSend;
    std::vector<Real> exFactorRecv;

    FaceTangentialGradient sideTangentialGrad
    (
        const PetscInt cell,
        const Vec3     e[3]
    ) const;
};

}

#endif

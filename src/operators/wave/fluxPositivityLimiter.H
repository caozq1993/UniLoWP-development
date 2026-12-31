#ifndef UNILOWP_FLUX_POSITIVITY_LIMITER_H
#define UNILOWP_FLUX_POSITIVITY_LIMITER_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "core/mesh.H"
#include "numerics/reconstruction.H"

namespace unilowp
{

//- Face-symmetric positivity limiter for the Eq.(51) total face increment.
//- Single-pass cell bounds use closed-form long-double ray roots; coupling and
//- final zero-flux fallback terminate by monotone finite-state descent on the
//- double values of the cell factors, with no fixed iteration-count budgets.
class FluxPositivityLimiter
{
public:
    FluxPositivityLimiter(const Mesh& meshIn, Reconstruction& reconstructionIn);

    struct Inputs
    {
        Real dt;
        const std::vector<Real>& faceMassFlux;
        const std::vector<Real>& faceEnergyFlux;
        const std::vector<Vec3>& faceMom;
        const std::vector<Vec3>& wallCorrMom;
        const std::vector<Real>& wallCorrEnergy;
        const std::vector<Real>& cellTheta;
        const Real* crossedMass;
        const Vec3* crossedMomentum;
        const Real* crossedEnergy;
        const std::vector<ConservedState>& total;
    };

    struct Outputs
    {
        std::vector<Real>& outFacePosFactor;
        std::vector<Real>& outFaceStepMass;
        std::vector<Vec3>& outFaceStepMomentum;
        std::vector<Real>& outFaceStepEnergy;
        std::vector<Real>& outWavePreMass;
        std::vector<Real>& outWavePreEnergy;
    };

    PetscErrorCode apply(const Inputs& in, const Outputs out);

    PetscInt posLimitedCells() const { return nPosLimited; }
    PetscInt posLimitedFaces() const { return nPosFaces; }
    PetscInt invalidBaseCells() const { return nInvalidBase; }

private:
    Real faceFactor(const PetscInt f, const std::vector<Real>& cellFactors) const;
    void accumulate(const std::vector<Real>& cellFactors);
    Real cellFactor(const PetscInt c, const std::vector<ConservedState>& total);

    const Mesh& mesh;
    Reconstruction& reconstruction;

    //- Reused scratch buffers, allocated once at the first mesh size.
    std::vector<Real> cellFactors;
    std::vector<Real> outMass;
    std::vector<Real> outEnergy;
    std::vector<Vec3> outMomentum;
    std::vector<Real> preMass;
    std::vector<Vec3> preMomentum;
    std::vector<Real> preEnergy;

    PetscInt nPosLimited = 0;
    PetscInt nPosFaces = 0;
    PetscInt nInvalidBase = 0;
};

}

#endif

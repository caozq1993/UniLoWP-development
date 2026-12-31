#include "state/quietRegime.H"

#include "config/caseConfig.H"
#include "config/gasModel.H"
#include "config/initFields.H"
#include "core/logging.H"
#include "core/mesh.H"

#include <algorithm>
#include <cmath>
#include <string>

namespace unilowp
{

PetscErrorCode QuietRegime::initialize
(
    const Mesh& mesh,
    const CaseConfig& props,
    const GasModel& gas,
    const std::vector<ConservedState>& total,
    const Real rhoRef,
    const Real TRef
)
{

    if (!props.quietBackground)
    {
        for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
        {
            cellModes[cell] = CellMode::Active;
            backgroundStates[cell] = ConservedState();
            massScaleFactors[cell] = 0;
            energyScaleFactors[cell] = 0;
            momentumScaleFactors[cell] = 0;
        }
        LOG(0, "[regime] quiet background disabled (quietBackground off)");
        return PETSC_SUCCESS;
    }

    //- Automatic quiet ambient background derived from the initial field
    //- regions.  The ambient region is the lowest-pressure quiescent region
    //- that (a) has a higher-pressure source either in another initial region
    //- or in an inlet/reservoir boundary patch and (b) meets an initial state
    //- on an open outlet boundary (outlet or zeroGradientOutlet).  This
    //- selects a nozzle-to-vacuum ambient without a pressure-ratio threshold,
    //- while rejecting a closed Sod shock tube (no open boundary) and a
    //- uniform moving freestream.
    const Real velocityScale = std::sqrt(std::max(gas.R*TRef, VSMALL));
    auto closeRelative = [](const Real lhs, const Real rhs, const Real scale) -> bool
    {
        const Real difference = std::fabs(lhs - rhs);
        const Real magnitude = std::max
        (
            {std::fabs(lhs), std::fabs(rhs), std::fabs(scale),
             VSMALL}
        );
        return difference <= Real(1.0e-9)*magnitude;
    };
    auto matchesBackground = [&](const ConservedState& cellState,
                                 const ConservedState& backgroundState,
                                 const bool zeroBackground) -> bool
    {
        if (zeroBackground)
        {
            return isExactVacuum(cellState)
                || (std::fabs(cellState.rho) <= VSMALL
                    && std::fabs(cellState.rhoE) <= VSMALL
                    && std::fabs(cellState.rhoU.x) <= VSMALL
                    && std::fabs(cellState.rhoU.y) <= VSMALL
                    && std::fabs(cellState.rhoU.z) <= VSMALL);
        }
        const Real energyScale = std::max
        (
            std::fabs(backgroundState.rhoE),
            backgroundState.rho*std::max
            (
                gas.R*TRef,
                magSqr(backgroundState.rhoU
                    /std::max(backgroundState.rho, VSMALL))
            )
        );
        return closeRelative(cellState.rho, backgroundState.rho,
                   backgroundState.rho)
            && closeRelative(cellState.rhoE, backgroundState.rhoE, energyScale)
            && closeRelative(cellState.rhoU.x, backgroundState.rhoU.x,
                   backgroundState.rho*velocityScale)
            && closeRelative(cellState.rhoU.y, backgroundState.rhoU.y,
                   backgroundState.rho*velocityScale)
            && closeRelative(cellState.rhoU.z, backgroundState.rhoU.z,
                   backgroundState.rho*velocityScale);
    };

    bool hasBackground = false;
    ConservedState background;
    std::string backgroundRegionName;
    if (props.initFieldsHdf5.empty())
    {
        std::vector<InitRegion> regions;
        PetscCall(readInitFields(mesh.comm, props.initFieldsFile, regions));
        PetscInt ambientRegionIndex = -1;
        Real ambientPressure = GREAT;
        Real sourcePressureMax = 0;
        for (PetscInt regionIndex = 0;
             regionIndex < static_cast<PetscInt>(regions.size());
             ++regionIndex)
        {
            const InitRegion& region = regions[regionIndex];
            const Vec3 velocity = region.hasU ? region.U : Vec3(0, 0, 0);
            const Real thermalSpeedSquared =
                std::max(gas.R*region.T, Real(0));
            const Real velocitySquared = magSqr(velocity);
            const bool quiescent = (thermalSpeedSquared > 0)
                ? (velocitySquared <= Real(1.0e-12)*thermalSpeedSquared)
                : (velocitySquared == 0);
            const Real pressure =
                region.rho*gas.R*std::max(region.T, Real(0));
            sourcePressureMax = std::max(sourcePressureMax, pressure);
            if (quiescent && pressure < ambientPressure)
            {
                ambientRegionIndex = regionIndex;
                ambientPressure = pressure;
            }
        }
        //- The high-pressure source may be another initFields region or a
        //- high-pressure inlet/reservoir boundary patch.  This covers the
        //- common case where the initial field is a single uniform ambient
        //- region and the chamber state is supplied only by the inlet BC.
        Real localInletPressureMax = 0;
        for (const MeshPatch& patch : mesh.patches)
        {
            const bool isHighPressureSource = (patch.kind == PatchKind::inlet
                || patch.kind == PatchKind::subsonicInlet
                || patch.kind == PatchKind::reservoir);
            if (isHighPressureSource && patch.rho > 0 && patch.T > 0)
            {
                localInletPressureMax = std::max
                (
                    localInletPressureMax,
                    patch.rho*gas.R*patch.T
                );
            }
        }
        Real inletPressureMax = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &localInletPressureMax, &inletPressureMax, 1,
            MPIU_REAL, MPI_MAX, mesh.comm
        ));
        sourcePressureMax = std::max(sourcePressureMax, inletPressureMax);
        if (ambientRegionIndex >= 0 && sourcePressureMax > ambientPressure)
        {
            const InitRegion& ambientRegion = regions[ambientRegionIndex];
            const Vec3 ambientVelocity =
                ambientRegion.hasU ? ambientRegion.U : Vec3(0, 0, 0);
            ConservedState ambientConserved;
            ambientConserved.rho  = ambientRegion.rho;
            ambientConserved.rhoU = ambientRegion.rho*ambientVelocity;
            ambientConserved.rhoE = 0.5*ambientRegion.rho
                *(magSqr(ambientVelocity)
                  + gas.dof()*gas.R*ambientRegion.T);
            const bool zeroBackground = (ambientConserved.rho == 0.0
                && ambientConserved.rhoE == 0.0);

            bool matchesOpenBoundaryLocally = false;
            for (PetscInt face = 0; face < mesh.nFaces; ++face)
            {
                if (mesh.faceKind[face] != FaceKind::boundary) continue;
                const PetscInt patchIndex = mesh.facePatch[face];
                if (patchIndex < 0) continue;
                const PatchKind patchKind = mesh.patches[patchIndex].kind;
                if (patchKind != PatchKind::outlet
                    && patchKind != PatchKind::zeroGradientOutlet)
                {
                    continue;
                }
                const PetscInt owner = mesh.faceOwner[face];
                if (!mesh.isOwned(owner)) continue;
                if (matchesBackground(total[owner], ambientConserved,
                        zeroBackground))
                {
                    matchesOpenBoundaryLocally = true;
                    break;
                }
            }
            const int localOpenFlag = matchesOpenBoundaryLocally ? 1 : 0;
            int openBoundaryMatches = 0;
            PetscCallMPI(MPI_Allreduce
            (
                &localOpenFlag, &openBoundaryMatches, 1,
                MPI_INT, MPI_MAX, mesh.comm
            ));
            if (openBoundaryMatches)
            {
                hasBackground = true;
                backgroundRegionName = ambientRegion.name;
                background = ambientConserved;
            }
        }
    }

    for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
    {
        cellModes[cell] = CellMode::Active;
        backgroundStates[cell] =
            hasBackground ? background : ConservedState();
    }
    if (!hasBackground)
    {
        LOG(0, "[regime] quiet background: none (no quiescent low-pressure "
               "region meeting an open outlet boundary in initFields)");
        return PETSC_SUCCESS;
    }

    const bool zeroBackground = (background.rho == 0.0
        && background.rhoE == 0.0);
    PetscInt localQuietCellCount = 0, localOwnedCellCount = 0;
    for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
    {
        if (!mesh.isOwned(cell)) continue;
        ++localOwnedCellCount;
        if (matchesBackground(total[cell], background, zeroBackground))
        {
            cellModes[cell] = CellMode::QuietBackground;
            backgroundStates[cell] = background;
            ++localQuietCellCount;
        }
    }
    PetscInt quietCellCount = 0, ownedCellCount = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &localQuietCellCount, &quietCellCount, 1,
        MPIU_INT, MPI_SUM, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        &localOwnedCellCount, &ownedCellCount, 1,
        MPIU_INT, MPI_SUM, mesh.comm
    ));
    if (quietCellCount == 0)
    {
        for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
        {
            cellModes[cell] = CellMode::Active;
            backgroundStates[cell] = ConservedState();
            massScaleFactors[cell] = 0;
            energyScaleFactors[cell] = 0;
            momentumScaleFactors[cell] = 0;
        }
        LOG(0, "[regime] quiet background: none (ambient region '%s' matches "
               "no initial cells)", backgroundRegionName.c_str());
        return PETSC_SUCCESS;
    }

    const Real referenceDensity = std::max(rhoRef, VSMALL);
    const Real tScale = std::max(TRef, VSMALL);
    const Real eScale = zeroBackground
        ? Real(0.5)*gas.dof()*gas.R*tScale
        : std::max
          (
              std::fabs(background.rhoE)/std::max(background.rho, VSMALL),
              Real(0.5)*gas.dof()*gas.R*tScale
          );
    const Real uScale = zeroBackground
        ? std::sqrt(gas.R*tScale)
        : std::max
          (
              std::sqrt(gas.R*tScale),
              mag(background.rhoU)/std::max(background.rho, VSMALL)
          );
    const Real nRef = static_cast<Real>(
        std::max<PetscInt>(props.refParcelsPerCell, 1));
    for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
    {
        const Real rhoScale = zeroBackground ? referenceDensity : background.rho;
        const Real massScale = std::max(
            rhoScale*mesh.cellVolume[cell]/nRef, VSMALL);
        massScaleFactors[cell] = massScale;
        energyScaleFactors[cell] = massScale*eScale;
        momentumScaleFactors[cell] = massScale*uScale;
    }

    LOG
    (
        0, "[regime] quiet background: rho=%.6e T=%.3f U=(%.3e,%.3e,%.3e) "
        "quietCells=%d/%d exactZero=%d region='%s'",
        static_cast<double>(background.rho),
        static_cast<double>(background.rho > 0
            ? 2.0*(background.rhoE
                   - 0.5*magSqr(background.rhoU)/background.rho)
              /(gas.dof()*background.rho*gas.R) : Real(0)),
        static_cast<double>(background.rhoU.x
            /std::max(background.rho, VSMALL)),
        static_cast<double>(background.rhoU.y
            /std::max(background.rho, VSMALL)),
        static_cast<double>(background.rhoU.z
            /std::max(background.rho, VSMALL)),
        static_cast<int>(quietCellCount), static_cast<int>(ownedCellCount),
        static_cast<int>(zeroBackground), backgroundRegionName.c_str()
    );
    return PETSC_SUCCESS;
}

}

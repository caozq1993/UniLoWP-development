#ifndef UNILOWP_QUIET_REGIME_H
#define UNILOWP_QUIET_REGIME_H

#include <petsc.h>

#include <cstdint>
#include <vector>

#include "core/types.H"

namespace unilowp
{

class Mesh;
class CaseConfig;
class GasModel;

//- Owns the automatic quiet-background state: per-cell mode, equilibrium
//- background and the three background resolution scales.  Modeled as an
//- equilibrium reference layer only; never alters WPD-I decomposition formulas.
class QuietRegime
{
public:

    void resize(const PetscInt nCells)
    {
        const std::size_t n = static_cast<std::size_t>(nCells);
        cellModes.assign(n, CellMode::Active);
        backgroundStates.assign(n, ConservedState());
        massScaleFactors.assign(n, Real(0));
        energyScaleFactors.assign(n, Real(0));
        momentumScaleFactors.assign(n, Real(0));
    }

    bool isQuiet(const PetscInt c) const
    {
        return cellModes[static_cast<std::size_t>(c)] == CellMode::QuietBackground;
    }

    bool isQuiescentInterface(const PetscInt owner, const PetscInt neighbor) const
    {
        return isQuiet(owner) && isQuiet(neighbor);
    }

    bool isQuiescentInterfaceCode(const PetscInt owner, const std::uint8_t neighborMode) const
    {
        return isQuiet(owner)
            && neighborMode == static_cast<std::uint8_t>(CellMode::QuietBackground);
    }

    bool sourceSuppressed(const PetscInt c) const
    {
        return isQuiet(c);
    }

    const ConservedState& background(const PetscInt c) const
    {
        return backgroundStates[static_cast<std::size_t>(c)];
    }

    Real massScale(const PetscInt c) const
    {
        return massScaleFactors[static_cast<std::size_t>(c)];
    }

    Real energyScale(const PetscInt c) const
    {
        return energyScaleFactors[static_cast<std::size_t>(c)];
    }

    Real momentumScale(const PetscInt c) const
    {
        return momentumScaleFactors[static_cast<std::size_t>(c)];
    }

    //- Contiguous views for MPI face-pack exchange and the Rust cell_mode array.
    const std::vector<CellMode>& modes() const { return cellModes; }
    const std::vector<ConservedState>& backgrounds() const { return backgroundStates; }

    void activate(const PetscInt c)
    {
        cellModes[static_cast<std::size_t>(c)] = CellMode::Active;
    }

    void setRecord
    (
        const PetscInt c,
        const CellMode mode,
        const ConservedState& bg,
        const Real ms,
        const Real es,
        const Real ps
    )
    {
        const std::size_t i = static_cast<std::size_t>(c);
        cellModes[i] = mode;
        backgroundStates[i] = bg;
        massScaleFactors[i] = ms;
        energyScaleFactors[i] = es;
        momentumScaleFactors[i] = ps;
    }

    PetscErrorCode initialize
    (
        const Mesh& mesh,
        const CaseConfig& props,
        const GasModel& gas,
        const std::vector<ConservedState>& total,
        const Real rhoRef,
        const Real TRef
    );

private:

    std::vector<CellMode>       cellModes;
    std::vector<ConservedState> backgroundStates;
    std::vector<Real>           massScaleFactors;
    std::vector<Real>           energyScaleFactors;
    std::vector<Real>           momentumScaleFactors;
};

}

#endif

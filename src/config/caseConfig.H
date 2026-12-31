#ifndef UNILOWP_CASE_CONFIG_H
#define UNILOWP_CASE_CONFIG_H

#include <petsc.h>

#include <map>
#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/meshTools.H"

namespace unilowp
{

enum class LimiterKind
{
    venkatakrishnan,
    vanLeer,
    minmod,
    mc,
    superbee,
    koren,
    vanAlbada,
    none
};

//- Name used by the properties printout and the reconstruction log.
const char* limiterName(LimiterKind kind);

struct CaseConfig
{
    //- External mesh only: a Gmsh .msh file, read at start-up.  There is no
    //- built-in box/triangle generator.
    PetscInt dim;
    std::string meshFile;

    //- Gmsh physical-group id -> patch specification (kind + inlet state).
    std::map<PetscInt, PatchSpec> gmshPatches;
    std::map<PetscInt, std::string> gmshNames;

    //- Gas model.
    Real R;
    Real omega;
    Real alpha;
    Real referenceTemperature;
    Real referenceViscosity;
    Real referenceDiameter;
    PetscInt nDOF;

    Real meanFreePath(Real rho) const;

    std::string initFieldsFile;

    //- Optional h5 snapshot for a hot start: when set, the field state is
    //- read from the snapshot's Fields (rho, u, v, w, T) with per-cell
    //- centroid matching, and initFieldsFile is not required.
    std::string initFieldsHdf5;

    PetscInt refParcelsPerCell;  // N_r: reference parcels per cell
    Real moleculeMass;         // input: molecule mass [kg]; R = k_B/m follows
    PetscInt seed;             // RNG seed

    Real CFL_l;

    //- Relative tolerance of the conservation audit (Eq.(51) ledger).
    Real defectTol;

    std::string collisionModel;// bgk | shakhov
    Real prandtl;              // Prandtl number
    //- Non-paper Shakhov source guard defaults: scaled heat-flux parameter cap
    //- and inflow parcel cap multiplier (both > 0, settable via input.conf).
    Real shakhovQMax;
    Real parcelCapFactor;
    //- Optional explicit gamma (0 = derive from nDOF).  Diagnostic override
    //- for cases with a fractional effective thermal DOF.
    Real gammaOverride = 0.0;

    //- Slope limiter of the second-order reconstruction ('limiter' key,
    //- optional, default venkatakrishnan; vanleer matches the paper's Eq.64).
    LimiterKind limiter;

    Real endTime;
    PetscBool adjustTimeStep;
    Real deltaT;
    Real maxCo;
    PetscInt reportInterval;
    Real writeInterval;
    //- Snapshot cadence in time steps (0 keeps the time-based writeInterval).
    PetscInt writeEverySteps;
    //- Maximum processor-face migration rounds per particle step.
    //- 0 = auto: max(50, number of MPI ranks).
    PetscInt maxMigrationRounds;
    //- Automatic quiet-background ambient mode (default on; set 'off' to disable).
    PetscBool quietBackground;

    //- Optional steady-state monitor: compare the owned conserved state with
    //- the state one window earlier.  'off' disables the check.
    PetscBool steadyCheck;
    Real      steadyTol;
    PetscInt  steadyWindow;
    PetscInt  steadyMinSteps;
    PetscInt  steadyConsecutive;

    //- Optional dt-weighted online statistics.  Cells and wall faces share
    //- the same absolute physical-time window and are written together.
    PetscBool onlineAverage;
    Real      averageStartTime;
    Real      averageEndTime;

    //- Boundary conditions.  wallAccommodation is CASE DATA: it is required
    //- whenever a diffuse isothermalWall exists.
    Real wallAccommodation;
    Real wallT;

    //- Output / debugging.
    std::string outputFile;
    //- HDF5 dataset precision: single (float32) | double.
    PetscBool   outputDoublePrecision;
    //- HDF5 deflate level (0 = no compression).
    PetscInt    outputCompression;
    //- 'debug' is the on/off switch; debugLevel selects the verbosity when
    //- enabled (1 = diagnostics, 2 = per-cell/per-face detail).
    PetscBool   debug;
    PetscInt    debugLevel;
    std::string restartFile;
    PetscBool restartWrite;

    CaseConfig();
};

inline GasModel makeGasModel(const CaseConfig& p)
{
    GasModel g;
    g.R    = p.R;
    g.nDOF = p.nDOF;
    g.gammaOverride = p.gammaOverride;
    g.prandtl = (p.collisionModel == "shakhov") ? p.prandtl : Real(1);
    return g;
}

//- Flat "key value..." configuration reader (runs case-relative).
PetscErrorCode readCaseConfig
(
    MPI_Comm     comm,
    const char*  filename,
    CaseConfig&       props
);

PetscErrorCode printProperties
(
    const CaseConfig& props,
    const char*  configFile = nullptr
);

}
#endif

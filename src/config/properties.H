#ifndef WPD_PROPERTIES_H
#define WPD_PROPERTIES_H

#include <petsc.h>

#include <map>
#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/meshTools.H"

namespace wpd
{

//- Numerical guards of the state cleaning.  They are SOLVER constants, not
//- user input: none of them clips a physical state, they only keep a quotient
//- or a detection test well defined.
//-   eIntFloor         internal-energy floor [J/m^3] (updateTotalState).
//-   samplingMassFloor no wave->particle sampling below this cell mass;
//-                     0 means "sample any dM > 0".
//-   vacRefillFrac     target fraction of the nearest live cell in the
//-                     dead-cell refill, vacRefillEvery its sweep cadence.
constexpr Real eIntFloor           = 1.0e-12;
constexpr Real samplingMassFloor   = 0.0;
constexpr Real vacRefillFrac       = 1.0e-2;
constexpr PetscInt vacRefillEvery  = 1;

//- Vacuum DETECTION threshold, the only vacuum vocabulary of the solver:
//-
//-     vacRho = max(vacuumFloor, vacuumRatio*rhoMax)
//-
//- A cell with rho <= vacRho cannot carry a pressure signal, because T and
//- |u| are quotients of numerically dead numbers there.  Exactly one
//- predicate answers that question -- Solver::isVacuum() -- and every
//- consumer asks it: the CFL activity test, the interface relaxation time,
//- the dead-cell refill and the reported extrema.
//-
//- It is NOT a floor.  No state is ever clipped to vacRho, and a cell that
//- later receives mass becomes live again on its own.  vacuumFloor only
//- keeps the test defined when rhoMax itself is ~0 (a domain starting empty).
//- Defaults: 1e-7 of the run maximum, 1e-12 kg/m^3 absolute.

//- Slope limiter of the second-order reconstruction, Eq.(64) of the paper.
//- Every entry acts on the same pair (a,b) -- the upwind one-sided difference
//- and the jump to the far cell -- and returns the limited slope, so the
//- switch never touches the stencil, only the limiter function:
//-
//-   vanLeer   2|a||b|/(|a|+|b|)                  (paper Eq.64, default)
//-   minmod    min(|a|,|b|)                       most diffusive, most robust
//-   mc        min(|a+b|/2, 2|a|, 2|b|)           monotonized central
//-   superbee  max(min(2|a|,|b|), min(|a|,2|b|))   most compressive
//-   koren     (|a|+2|b|)/3 clamped to [0, 2|a| and 2|b|]
//-   vanAlbada |a||b|(|a|+|b|)/(a^2+b^2)          smooth, no clipping
//-   none      (a+b)/2                            unlimited second order
//-
//- All except 'none' return 0 at a local extremum (opposite signs), which is
//- what keeps the contact and the rarefaction corner from being extrapolated.
enum class LimiterKind
{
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

struct Props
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
    //- VSS scattering exponent; 1 is the VHS limit.  It acts ONLY on the
    //- reported mean free path (momentum-transfer cross-section
    //- sigma_M = (1-<cos theta>) pi d^2 = 2/(alpha+1) pi d^2) and never on
    //- mu, so for a given muRef/dRef the flow is bitwise unchanged.
    Real alpha;
    Real Tref;
    Real muRef;
    //- DSMC-style gas definition: molecular diameter at Tref.  When given,
    //- muRef is DERIVED from it by the VHS law, exactly as in a DSMC code, so
    //- the gas is fully described by (moleculeMass, omega, dRef) and mixtures
    //- can later carry one diameter per species.  Exactly one of dRef/muRef is
    //- accepted, so 'dRef > 0' already says which form was given and no
    //- separate flag is stored.
    Real dRef;
    PetscInt nDOF;

    //- Mean free path of the gas at density rho [m].  The temperature cancels
    //- (p = rho R T), so a density alone fixes it.  It is evaluated at the
    //- reference state the flow itself provides (inlet state, else the densest
    //- initial cell) and printed once at start-up as lambda_ref; no separate
    //- "reference density" exists in the input.
    Real meanFreePath(Real rho) const;

    //- Initial field.  It is entirely CASE DATA and comes from the required
    //- region file (see initFields.H): the solver has no built-in initial
    //- state and no base state.  The regions are applied in file order, so a
    //- later region overrides an earlier one, and every cell of the domain
    //- must be covered.
    std::string initFieldsFile;

    //- Particle resolution is set by a per-cell reference count, not by a
    //- global weight.  'refParcelsPerCell' is N_r, the number of
    //- reference parcels a cell carries in the free-molecular limit:
    //-
    //-     m_p,i      = rho_i V_i / N_r      parcel mass of cell i
    //-     N_target,i = e^{-eta_i} N_r       resident parcels (WPD share)
    //-
    //- so a continuum cell (eta >> 1) keeps almost none and a rarefied cell
    //- keeps N_r.  The parcel mass is a per-cell derived quantity, and the
    //- number of parcels a cell carries is a controlled input, not an
    //- outcome of a global weight.  The relative statistical error of a cell
    //- is 1/sqrt(N_target) = e^{-eta/2}/sqrt(N_r) <= 1/sqrt(N_r).
    PetscInt refParcelsPerCell;  // N_r: reference parcels per cell
    Real moleculeMass;         // input: molecule mass [kg]; R = k_B/m follows
    PetscInt seed;             // RNG seed

    //- Vacuum detection: vacRho = max(vacuumFloor, vacuumRatio*rhoMax).
    //- Optional in input.conf; the defaults are 1e-12 and 1e-7.
    Real vacuumFloor;          // absolute [kg/m^3]
    Real vacuumRatio;          // relative to the run maximum

    //- The sub-grid refill of numerically dead cells (repopulateVacuumCells)
    //- and its cadence are solver constants; see the numericalGuards block
    //- at the top of this header.

    //- WPD local kinetic horizon, Eq.(50):
    //-   T_i = CFL_l * Delta t_i,loc,
    //-   Delta t_i,loc = V_i / sum_j |Gamma_ij|(|u_i.n_ij| + a_i),
    //- where CFL_l is the local-horizon CFL number of the paper (CFL_l = 1
    //- in all of its tests).  eta_i = T_i/tau_i is the horizon-to-relaxation
    //- ratio that replaces the WPD time-step ratio x = nu*dt in the split.
    Real CFL_l;

    Real tCapMargin;           // T_cap = tCapMargin*T_stag (2.0)
    std::string collisionModel;// bgk | shakhov
    Real prandtl;              // Prandtl number
    //- Slope limiter of the second-order reconstruction ('limiter' key,
    //- optional, default vanLeer = the paper's Eq.64).
    LimiterKind limiter;
    //- P0-2 (H3): any cell-level repair OUTSIDE Eq.(51) -- envelope caps, the
    //- internal-energy floor, the realizable-ball momentum rescale, the
    //- negative-deficit redistribution, a vacuum refill, or an exhausted flux
    //- limiter -- becomes a hard error with the offending cell quoted instead
    //- of a silent projection.  Default 1: report-worthy runs must pass it.
    PetscBool strictConservation;

    //- Time control, OpenFOAM style: either a fixed global deltaT or an
    //- adaptive deltaT limited by maxCo.  endTime is the only termination
    //- time; there is no user-facing maximum step count.
    Real endTime;
    PetscBool adjustTimeStep;
    Real deltaT;
    Real maxCo;
    PetscInt reportInterval;
    Real writeInterval;
    //- Snapshot cadence in time steps (0 keeps the time-based writeInterval).
    PetscInt writeEverySteps;

    //- Optional steady-state monitor: compare the owned conserved state with
    //- the state one window earlier.  0 disables the check.
    PetscBool steadyCheck;
    Real      steadyTol;
    PetscInt  steadyWindow;
    PetscInt  steadyMinSteps;

    //- Steady-window averaging of the cell state.  Every time step inside
    //- [steadyAverageStart, steadyAverageEnd] contributes with its dt weight,
    //- so the sample count is set by the two times rather than by snapshots.
    //- The mean is written as the companion '<stem>_mean.csv'.
    PetscBool steadyAverage;
    Real      steadyAverageStart;
    Real      steadyAverageEnd;

    //- Boundary conditions.  wallAccommodation is CASE DATA: it is required
    //- whenever a diffuse wall (isothermalWall / adiabaticWall) exists.
    Real wallAccommodation;
    Real wallT;

    //- Wall-flux time averaging.  A single step is a very noisy wall sample
    //- (a diffuse wall absorbs only a handful of parcels per face per step),
    //- so the default reports the time mean over the sampling window
    //- [wallAvgStart*endTime, endTime].  Set 'wallAverage 0' to write the
    //- instantaneous value of the final step instead.  wallAvgStart is the
    //- FRACTION of endTime where the window opens; it must lie after the
    //- start-up transient or the mean is biased by it.
    PetscBool wallAverage;
    Real      wallAvgStart;

    //- Output / debugging.
    std::string outputFile;
    PetscInt debug;
    std::string restartFile;
    PetscBool restartWrite;

    Props();
};

//- Single conversion point from case configuration to the immutable gas model
//- used by every kernel.  Nothing outside this function should read
//- Props::R / nDOF / prandtl.
inline GasModel makeGasModel(const Props& p)
{
    GasModel g;
    g.R    = p.R;
    g.nDOF = p.nDOF;
    g.Pr   = (p.collisionModel == "shakhov") ? p.prandtl : Real(1);
    return g;
}

//- Flat "key value..." configuration reader (runs case-relative).
PetscErrorCode readProperties
(
    MPI_Comm     comm,
    const char*  filename,
    Props&       props
);

PetscErrorCode printProperties(const Props& props);

}
#endif

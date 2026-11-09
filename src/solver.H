#ifndef WPD_SOLVER_H
#define WPD_SOLVER_H

#include <petsc.h>

#include <string>
#include <vector>

#include "boundary.H"
#include "fields.H"
#include "kineticModel.H"
#include "mesh.H"
#include "meshTools.H"
#include "particleCloud.H"
#include "properties.H"
#include "reconstruction.H"
#include "relaxTarget.H"

//=====================================================================
//  WPD+MC solver, solver.H
//  Reference: Liu & Xu, arXiv:2606.26915, Sec. 3 and Fig. 3.
//
//  One time step (Fig. 3):
//
//    U^n, U_P^n, U_W^n = U^n - U_P^n                       (79)
//    recover primitives -> tau, G, local horizon T, A0, A1  (50),(60)
//    wave flux F_W,ij (Eq.57-59)  +  MC particles -> F_P,ij, U_P^{n+1}
//    U^{n+1} = U^n - dt/V sum_f A_f (F_W,ij + F_P,ij)        (51)
//    U_W^{n+1} = U^{n+1} - U_P^{n+1}                         (80)
//
//  The split is at the PDE level: T_c is the local mesh-scale evolution
//  time (Eq.50), NOT the global time step, so the particle fraction is
//  e^{-T_c/tau_c} and is independent of the smallest cell in the mesh.
//=====================================================================

namespace wpd
{

struct Totals
{
    Real mass = 0;
    Vec3 mom{0, 0, 0};
    Real energy = 0;
};

//- Per-wall-face diagnostics (P3).  p_w is the normal momentum flux (the
//- pressure the gas exerts on the wall), tau the tangential momentum flux
//- vector (global frame), q_w the energy flux toward the wall.  The wave and
//- particle channels are reported separately so the split can be audited.
//- CP/CF/CQ use the freestream state of the inlet patch.
struct WallDiag
{
    Vec3     centre{0, 0, 0};
    Vec3     normal{0, 0, 0};
    Real     theta = 0;        // polar angle of the face centre [deg]
    Real     area = 0;
    Real     p = 0, pWave = 0, pPart = 0;
    Vec3     tau{0, 0, 0}, tauWave{0, 0, 0}, tauPart{0, 0, 0};
    Real     q = 0, qWave = 0, qPart = 0;
    //- Tw is the IMPOSED wall temperature (isothermal: props.wallT, adiabatic:
    //- the solved zero-heat-flux value).  Tghost/rhoGhost are the ghost state
    //- the face actually sees, kept separate so the two are never confused.
    Real     Tw = 0;
    Real     Tghost = 0, rhoGhost = 0;
    Real     thetaF = 1;       // positivity limiter actually applied
    Real     CP = 0, CF = 0, CQ = 0;
};

class Solver
{
public:

    Mesh&     mesh;
    const Props&    props;
    GasModel        gas;

    Fields          fields;
    ParticleCloud   cloud;
    Reconstruction  recon;

    //- All boundary conditions, one per MeshPatch, shared by the wave and
    //- parcel channels.
    BcSet           bcs;

    PetscInt        nd;
    PetscInt        ncomp;

    //- Conservative books:
    //-   tot  : total conservative state U
    //-   wp   : particle moments U_P  (Eq.72)
    //-   wave : wave book U_W = U - U_P (Eq.80), diagnostic/IO
    //-   dw   : the step increment -(dt/V) sum A (F_W + F_P) (Eq.51)
    std::vector<Cons> tot, wave, wp, dw;

    std::vector<Real> nu;

    //- Wall-face diagnostics of the latest step (owned wall faces only).
    std::vector<WallDiag> wallDiag;

    //- Time averaging of the wall fluxes: one step is a very noisy sample
    //- (a diffuse wall absorbs only a handful of parcels per face per step),
    //- so wallDiag reports the time mean over the sampling window
    //- [props.wallAvgStart*endTime, endTime] instead of a single-step value.
    std::vector<WallDiag> wallAccum;
    std::vector<Real>     wallAccumW;
    Real                  wallAvgFrom = 0;

    //- Steady-window average of the cell state (props.steadyAverage).  One
    //- sample per time step inside [start, end], weighted by its dt, so the
    //- variance falls as the window length rather than as the snapshot count.
    //- The mean is written as the companion '<stem>_mean.csv'.
    std::vector<Cons> meanAccum;
    Real              meanW = 0;
    PetscInt          meanSteps = 0;

    //- Cumulative boundary mass ledger (positive = out of the fluid domain),
    //- indexed by PatchKind.  It makes the boundary wave + particle flux
    //- budget comparable with the global mass drift.
    static constexpr PetscInt nPatchKinds = 11;
    Real bcWaveOut[11] = {};
    Real bcPartOut[11] = {};

    //- Freestream normalization from the inlet patch (initialize()).
    Real fsRho = 0, fsT = 0, fsU = 0, fsP = 0, fsQ = 0, fsQref = 0;

    //- WPD horizon (Eq.50, Eq.60):
    //-   cellWidth[c] = Delta_c = V_c/A_max,c
    //-   horizon[c]   = T_c     = CFL_l * V_c / sum_f (|u.n_f|+a) A_f
    //-   eta[c]       = T_c/tau_c
    //-   A0, A1       = 1-e^{-eta}, 1-(1+eta)e^{-eta}
    std::vector<Real> cellWidth, horizon, eta, A0, A1;

    //- Eq.(66) particle source factor alpha_i = max(0, 1 - D_t T_i), where
    //- T is the local KINETIC HORIZON (Eq.50); Tprev/prevDt form d_t T.
    std::vector<Real> alphaSrc, Tprev;
    //- Eq.(66): alpha is per velocity node, alpha_k = max(0, 1 - d_t T_i
    //- - xi_k . grad T_i).  dHdtCell holds d_t T_i and horizonGrad the three
    //- directional (van Leer limited) slopes of the local horizon.
    std::vector<Vec3> horizonGrad;
    std::vector<Real> dHdtCell;
    Real prevDt = 0;

    //- Eq.(4): the relaxation target G of every cell, and the limited cell
    //- gradient that carries the in-cell field of the second-order sampler.
    //- One definition feeds both the wave channel (through the face flux) and
    //- the particle channel (through sampleWPD).
    std::vector<RelaxTarget> target;
    std::vector<CellGrad>    cgrad;

    //- Wall residual stencil.  The parcel ledger books the cell-averaged
    //- kinetic residual (tau_ij = Pi_ij - p delta_ij, q_P) at the CELL CENTROID,
    //- while a wall face needs it at the face, half a cell outward.  The
    //- one-sided extrapolation uses a second sample one cell inward along the
    //- wall normal.  wallNormal is zero outside the stencil and wallInward is
    //- -1 there; cellStress/cellHeat hold the full-cell residuals.
    std::vector<Vec3>      wallNormal;
    std::vector<PetscInt>  wallInward;
    std::vector<SymTensor> cellStress;
    std::vector<Vec3>      cellHeat;

    //- A direction with exactly one cell layer is homogeneous: its
    //- symmetry/wedge faces are mesh artefacts, not physical walls, and are
    //- excluded from the horizon and the CFL sum (this is what makes the
    //- 1-D strip reproduce the paper's T = CFL_l h/(2(|u|+a))).
    PetscBool homogeneous[3] = {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE};

    PetscInt step;
    Real     time;
    PetscBool firstStep;

    Real     lastDt = 0;
    Real     lastDrho = 0;
    Real     lastDrhoU = 0;
    Real     lastDrhoE = 0;
    Real     lastMinRho = 0;

    //- Wall ghost state of every boundary face (only wall faces are filled),
    //- recorded by computeWaveFlux for the wall diagnostics.
    std::vector<Real> wallRhoF;
    std::vector<Real> wallTF;

    double   wallStart = 0;
    PetscInt nReportRows = 0;

    //- Per-step density context shared by every pass: the largest density of
    //- this step and the vacuum threshold derived from it.
    //-   vacRho = max(vacuumFloor, vacuumRatio*rhoMax)
    //- Below it a cell cannot carry a pressure signal, so T=rhoE/rho and
    //- |u|=rhoU/rho are meaningless there.  This is a detection threshold
    //- only: no state is clipped to it, and a cell that gains mass becomes
    //- live again by itself.
    Real vacRho = 0;

    //- Particle resolution of every cell, recomputed from the start-of-step
    //- state right after computeHorizon():
    //-   parcelMassCell[c]    = rho_c * V_c / N_r            [kg]
    //-   parcelCountTarget[c] = e^{-eta_c} * N_r
    //- The first is the mass scale the source sampler delivers at, the second
    //- is the live count the cell should hold (the WPD particle share of the
    //- N_r = refParcelsPerCell reference parcels).
    std::vector<Real> parcelMassCell;
    std::vector<Real> parcelCountTarget;

    //- Realizability envelope (upper side): no state of this gas exceeds the
    //- stagnation temperature T_cap or the stagnation-enthalpy speed u_cap.
    Real tCap = 0;
    Real uCap = 0;
    Real energySink = 0;
    PetscInt nEnergyCapped = 0;

    //- Optional steady monitor (not a time average): it compares the owned
    //- conserved state with the state `steadyWindow` steps earlier.
    PetscBool steadyFlag = PETSC_FALSE;
    std::vector<Cons> totRef;
    PetscInt steadyRefStep = -1;

    Solver(Mesh& meshIn, const Props& propsIn);
    ~Solver();

    PetscErrorCode initialize();

    PetscErrorCode evolution(const Real dt);

    //- CFL step from the macroscopic state (Eq.50).
    PetscErrorCode computeDeltaT(Real& dt);

    PetscErrorCode checkSteady();
    PetscBool steadyReached() const;

    PetscErrorCode report(const char* tag);
    PetscErrorCode writeState(const std::string& filename);
    //- Cell CSV writer shared by the instantaneous state and the steady-window
    //- mean; 'companions' also writes the wall CSV and the VTK snapshot.
    PetscErrorCode writeStateImpl
    (
        const std::string&       filename,
        const std::vector<Cons>& src,
        const PetscBool          companions
    );
    PetscErrorCode writeVTK(const std::string& stem);
    //- Companion CSV of the wall-face diagnostics filled by computeWaveFlux.
    PetscErrorCode writeWallDiag(const std::string& filename);
    PetscErrorCode writeRestart(const std::string& filename);
    PetscErrorCode readRestart(const std::string& filename);

    PetscErrorCode totalsBook(Totals& t) const;
    PetscErrorCode totalsWave(Totals& t) const;
    PetscErrorCode totalsParticle(Totals& t) const;

    PetscInt particleCount() const { return cloud.count(); }

    //- The one vacuum test of the solver.  rho <= vacRho means the cell is
    //- numerically dead: its T and |u| carry no physics.  Every pass asks this
    //- question, so they can never disagree about which cells are alive.
    bool isVacuumRho(const Real rho) const { return !(rho > vacRho); }
    bool isVacuum(const PetscInt c) const { return isVacuumRho(tot[c].rho); }

private:

    PetscErrorCode updateWaveState();
    PetscErrorCode finishStep();
    PetscErrorCode writeFields();

    PetscErrorCode computeHomogeneousAxes();
    PetscErrorCode computeCellWidths();
    PetscErrorCode computeHorizon();
    PetscErrorCode buildWallStencils();
    //- Per-cell parcel mass and live-count target from rho, V and eta.
    PetscErrorCode computeParcelResolution();

    PetscErrorCode updateParticleMoments();
    PetscErrorCode updateStepContext();
    PetscErrorCode updateTotalState();
    PetscErrorCode updateNu();
    PetscErrorCode updateSourceFactor(const Real dt);
    PetscErrorCode computeRelaxationTarget();
    PetscErrorCode updateGradients();

    //- True when the face lies on a homogeneous (mesh-artefact) direction.
    PetscBool homogeneousFace(const PetscInt face) const;

    Real nuOfState(const Cons& w) const;

    PetscErrorCode computeWaveFlux(const Real dt);
    PetscErrorCode applyIncrement();

    //- Conservative repopulation of a genuinely empty cell: split a parcel of
    //- an owned neighbour and move half of it (with the same velocity and
    //- internal energy) into the empty cell, transferring the matching
    //- moments from the neighbour's total book.  No density floor and no
    //- mass creation: the split halves sum to the original parcel.
    PetscErrorCode repopulateVacuumCells();

    PetscErrorCode setInitialState();
};

}

#include "solverI.H"

#endif

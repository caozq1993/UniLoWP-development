#ifndef WPD_COUPLING_PORT_H
#define WPD_COUPLING_PORT_H

//- preCICE coupling hook (reserved; not implemented in this revision).
//-
//- The redesigned step flow exposes exactly the two places a partitioned
//- coupling needs, so a later adapter requires no changes to the numerical
//- core:
//-
//-   * Data exchange point : between Kinetics::prepare() (frozen StepFrame)
//-     and StepOperator::advance(), and/or between the wave pass and the
//-     commit inside StepOperator.  A CouplingPort would receive the frozen
//-     StepFrame (read-only views of the start-of-step state) and the
//-     boundary state held by BoundaryRuntime (ghost states, TwSolved, the
//-     cumulative ledger), which is everything a plume-surface exchange
//-     needs in physical units.
//-
//-   * Time-window control : RunLoop::stepOnce() builds the frame and calls
//-     TimeControl::select(); a coupled run constrains the selected dt to the
//-     preCICE window (maxDt), which is a one-line clamp in stepOnce().
//-
//- NOT an output backend: snapshots (SnapshotWriter) are one-way
//- observations, while a coupling port is bidirectional, owns a wall-clock
//- window contract and may require state rollback.  Do not reuse the writer
//- interface for it.
//-
//- Sketch of the intended interface (no preCICE dependency here):
//
//   class CouplingPort
//   {
//   public:
//       // Open/close the participant.
//       virtual PetscErrorCode initialize(const Mesh&, const Props&) = 0;
//       virtual PetscErrorCode finalize() = 0;
//
//       // Before StepOperator::advance: exchange boundary data for the
//       // upcoming window; returns the dt ceiling imposed by the window.
//       virtual PetscErrorCode exchange
//       (
//           const StepFrame& fr,          // frozen start-of-step context
//           const BoundaryRuntime& br,    // TwSolved, ghost state, ledger
//           Real& maxDt
//       ) = 0;
//
//       // After the step: confirm convergence, optionally roll back.
//       virtual PetscErrorCode advanceWindow(Real& requiredDt) = 0;
//   };
//
//   // Write-only view of the boundary quantities the surface side consumes
//   // (plume pressure/shear/heat flux sampled on the surface mesh; the
//   // mapping between the fluid mesh and the coupling mesh stays inside the
//   // adapter).
//   struct CouplingSurfaceView
//   {
//       const BoundaryRuntime* boundary;
//       const std::vector<PetscInt>* surfaceFaces;  // faces on the patch
//   };

#endif

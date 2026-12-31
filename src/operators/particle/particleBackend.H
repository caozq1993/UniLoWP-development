#ifndef UNILOWP_PARTICLE_BACKEND_H
#define UNILOWP_PARTICLE_BACKEND_H

#include <petsc.h>

#include <cstdint>
#include <vector>

#include "config/caseConfig.H"
#include "config/gasModel.H"
#include "core/mesh.H"
#include "operators/particle/particleWorkspace.H"
#include "state/particlePopulation.H"
#include "step/stepFrame.H"
#include "operators/particle/particleApi.H"

namespace unilowp
{

//- Counters of one completed particle pass, reported by StepResult.
struct ParticlePassResult
{
    PetscInt relaxationSink = 0;
    PetscInt symmetryHits   = 0;
    PetscInt parcelCount    = 0;
};

//- C++ adapter between the existing solver data structures (Mesh, StepFrame,
//- ParticleWorkspace) and the Rust `unilowp-particles` C ABI.
//-
//- The Rust library owns the persistent particle population and the step
//- ledger/moment arrays; C++ borrows read-only flux views into ParticleWorkspace.
//- `advance()` performs:
//-   build capi::StepView -> begin_step -> MPI migration loop
//-   -> end_step -> publish counters (flux views stay bound from construction).
class ParticleBackend
{
public:

    ParticleBackend
    (
        Mesh&                       meshIn,
        const CaseConfig&                propsIn,
        const GasModel&             gasIn,
        ParticlePopulation&         particlePopulationIn,
        ParticleWorkspace&          particleWorkspaceIn
    );

    ~ParticleBackend();

    ParticleBackend(const ParticleBackend&) = delete;
    ParticleBackend& operator=(const ParticleBackend&) = delete;

    //- One full particle pass through the Rust backend; the Rust mesh kernel
    //- carries the per-cell remote rank via the initial mesh descriptor.
    ParticlePassResult advance
    (
        const Real        dt,
        const PetscInt    step,
        const StepFrame&  stepFrame
    );

    PetscErrorCode particleMoments(std::vector<ConservedState>& wp);

    PetscErrorCode particleHeatFlux
    (
        const std::vector<ConservedState>& total,
        std::vector<Vec3>&                 q,
        std::vector<SymTensor>*            pi = nullptr
    );

    void skipInitialSample();

    //- Restart/output bridge: copy the C++ ParticlePopulation to/from Rust.
    PetscErrorCode importPopulation();
    PetscErrorCode exportPopulation();

    PetscInt particleCount() const;

    //- Cumulative source-guard trigger counts since run start (all ranks sum
    //- after reduction); purely diagnostic, never feeds back into evolution.
    std::int64_t sourceQCapBatches() const { return qCapBatchesTotal; }
    std::int64_t sourceWgtZeroed() const { return wgtZeroedTotal; }
    std::int64_t sourceInflowCapped() const { return inflowCappedTotal; }

private:

    PetscErrorCode createSystem();
    PetscErrorCode bindFluxViews();
    PetscErrorCode checkStatus(capi::Status status, const char* where) const;

    Mesh&                       mesh;
    const CaseConfig&                props;
    const GasModel&             gas;
    ParticlePopulation&         pop;
    ParticleWorkspace&          workspace;

    capi::ParticleSystem*          sys = nullptr;
    PetscErrorCode              initStatus = PETSC_SUCCESS;
    std::int64_t                qCapBatchesTotal = 0;
    std::int64_t                wgtZeroedTotal = 0;
    std::int64_t                inflowCappedTotal = 0;

    //- Per-step ABI mirror of RelaxTarget (C++ RelaxTarget embeds GasModel).
    std::vector<capi::RelaxTarget> targetAbi;

    //- Persistent per-rank MPI migration scratch (mirrors particle exchange).
    std::vector<int>            migrationNeighbors;
    std::vector<std::int64_t>   migrationSendBytes;
    std::vector<std::int64_t>   migrationReceiveBytes;
    std::vector<std::size_t>    migrationSendOffsets;
    std::vector<std::size_t>    migrationReceiveOffsets;
    std::vector<char>           migrationRecv;

    void fillStepView
    (
        const Real        dt,
        const PetscInt    step,
        const StepFrame&  stepFrame,
        capi::StepView&      view
    );

    void buildMigrationNeighbors();
    PetscErrorCode migrateParticles(const PetscInt step);
};

}

#endif

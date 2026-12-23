#ifndef WPD_PARTICLE_BACKEND_H
#define WPD_PARTICLE_BACKEND_H

#include <petsc.h>

#include <cstdint>
#include <vector>

#include "config/caseConfig.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "operators/particle/particleWorkspace.H"
#include "state/particlePopulation.H"
#include "step/stepFrame.H"
#include "wpd_particles_api.h"

namespace wpd
{

//- Counters of one completed particle pass, reported by StepResult.
struct ParticlePassResult
{
    PetscInt relaxationSink = 0;
    PetscInt symmetryHits   = 0;
    PetscInt parcelCount    = 0;
};

//- C++ adapter between the existing solver data structures (Mesh, StepFrame,
//- ParticleWorkspace) and the Rust `wpd-particles` C ABI.
//-
//- The Rust library owns the persistent particle population; C++ owns mesh,
//- wave state and particle-workspace output buffers.  `advance()` performs:
//-   build WpdStepView / WpdStepBuffers -> begin_step -> MPI migration loop
//-   -> end_step -> publish counters/moments into ParticleWorkspace.
class ParticleBackend
{
public:

    ParticleBackend
    (
        Mesh&                       meshIn,
        const Props&                propsIn,
        const GasModel&             gasIn,
        ParticlePopulation&         particlePopulationIn,
        ParticleWorkspace&          particleWorkspaceIn
    );

    ~ParticleBackend();

    ParticleBackend(const ParticleBackend&) = delete;
    ParticleBackend& operator=(const ParticleBackend&) = delete;

    //- One full particle pass through the Rust backend. `processorRankIn` is
    //- kept for call-site compatibility; the Rust mesh kernel already carries
    //- the per-cell remote rank via the initial mesh descriptor.
    ParticlePassResult advance
    (
        const Real                   dt,
        const PetscInt               step,
        const std::vector<PetscInt>& processorRankIn,
        const StepFrame&             stepFrame
    );

    PetscErrorCode particleMoments(std::vector<ConservedState>& wp);

    PetscErrorCode refreshLiveMass();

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

    const std::vector<Real>& sampleEffective() const
    {
        return workspace.sampleEff;
    }

    PetscBool initialized() const
    {
        return static_cast<PetscBool>(sys != nullptr && initStatus == PETSC_SUCCESS);
    }

private:

    PetscErrorCode createSystem();
    PetscErrorCode checkStatus(WpdStatus status, const char* where) const;

    Mesh&                       mesh;
    const Props&                props;
    const GasModel&             gas;
    ParticlePopulation&         pop;
    ParticleWorkspace&          workspace;

    WpdParticleSystem*          sys = nullptr;
    PetscErrorCode              initStatus = PETSC_SUCCESS;

    //- Per-step ABI mirror of RelaxTarget (C++ RelaxTarget embeds GasModel).
    std::vector<WpdRelaxTarget> targetAbi;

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
        WpdStepView&      view,
        WpdStepBuffers&   buffers
    );

    void buildMigrationNeighbors();
    PetscErrorCode migrateParticles(const PetscInt step);
};

}

#endif

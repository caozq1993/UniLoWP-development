#ifndef WPD_PARTICLE_CLOUD_H
#define WPD_PARTICLE_CLOUD_H

#include <petsc.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "physics/boundary.H"
#include "mesh/mesh.H"
#include "config/properties.H"
#include "core/meshTools.H"
#include "physics/relaxTarget.H"

// WPD Part I particle component (arXiv:2606.26915 Sec. 2-3)
namespace wpd
{

class ConservedState;

struct SymTensor
{
    Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
};

class ParticleCloud                               // structure-of-arrays parcel pool
{
public:

    Mesh* mesh;                             // mesh
    const Props* props;                           // case configuration
    GasModel gas;                                 // single source of R/nDOF/Pr
    BcSet* bcs = nullptr;

    std::vector<Real> x, y, z;                    // position
    std::vector<Real> vx, vy, vz;                 // velocity
    std::vector<Real> ei;                         // internal energy
    std::vector<Real> mass;                       // parcel mass m_p
    std::vector<PetscInt> cell;                   // host cell
    std::vector<PetscInt> RNGKey;                 // RNG stream key
    std::vector<unsigned char> alive;             // alive flag

    PetscInt nAlive;                              // live parcel count

    std::vector<Real> crossedMass;                // per-face crossed mass
    std::vector<Real> crossedEnergy;              // per-face crossed energy
    std::vector<Vec3> crossedMomentum;            // per-face crossed momentum

    //- Per-cell live parcel mass, refreshed by moments() every step.  The
    //- reconcile only reads it (O(nCells)); the surplus scaling is deferred
    //- to the existing per-parcel loop in evolve() through massScale.
    std::vector<Real> cellMass;
    std::vector<Real> massScale;
    PetscInt nScale = 0;

    //- Bad-cell audit (auditBadCells): cumulative source-sampling mass per
    //- cell.  dM converts W->P representation only and never changes U; it
    //- is recorded to separate the representation refill from the flux
    //- channels in the Solver's bad-cell report.
    std::vector<Real> auditSourceMass;

    //- Per-cell moments cached by reweight() while it builds its linked
    //- list, so applyIncrement() copies the result instead of sweeping the
    //- population a second time.  Invalidated at the start of every advance.
    std::vector<Cons> momentsCache;
    bool momentsValid = false;

    //- Persisted linked-list buffers for reweight() (no per-step alloc).
    std::vector<PetscInt> reweightHead;
    std::vector<PetscInt> reweightNext;

    void invalidateMoments() { momentsValid = false; }


    PetscInt nAbsorbed;                           // relaxation sink count
    PetscInt nSymHits, nDiffuseHits, nVacuumEscape;   // boundary counts
    Real pSymImpulse;                                      // symmetry-wall impulse

    struct Migrant                                // parcel crossing a rank boundary
    {
        Real x, y, z, vx, vy, vz, ei, mass, rem;  // state + remaining flight time
        PetscInt RNGKey;                          // RNG key
        std::uint64_t faceId;                     // crossed face identity
        PetscInt destRank;                        // destination rank
    };

    std::vector<Migrant> outbox;                  // outgoing migrants
    std::vector<PetscInt> procRank;               // rank per cell
    std::unordered_map<std::uint64_t, PetscInt> procFaceById;
    bool procFaceMapReady = false;
    PetscInt nMigratedOut, nMigratedIn;           // counts

    void setProcRank(const std::vector<PetscInt>& r) { procRank = r; }

    ParticleCloud();
    ~ParticleCloud();

    PetscErrorCode init
    (
        Mesh&           meshIn,
        const Props&    propsIn,
        const GasModel& gasIn
    );

    PetscErrorCode addParticle
    (
        const PetscInt  cell,
        const Vec3&     pos,
        const Vec3&     v,
        const Real      eint,
        const Real      massIn,
        const PetscInt  key
    );

    //- WPD Part I Eq.(73): full-dt free transport and face-flux bookkeeping.
    PetscErrorCode evolve
    (
        const Real dt,
        const PetscInt step
    );

    //- WPD Part I Eq.(74): survival sampling in the terminal owned cell,
    //- r_i = exp(-dt nu_i) with the frozen collision rate of that cell.
    PetscErrorCode applySurvival
    (
        const Real dt,
        const PetscInt step,
        const std::vector<Real>& nu
    );

    PetscErrorCode sampleWPD
    (
        const Real   dt,
        const PetscInt step,
        const std::vector<Real>& betaCell,     // particle share exp(-eta_cell)
        const std::vector<Real>& horizonTime,  // cell horizon T_c [s]
        const std::vector<Real>& nu,
        const std::vector<Real>& alpha,
        const std::vector<Real>& horizonTimeRate,          // Eq.(66) d_t T_i per cell
        const std::vector<Vec3>& horizonTimeGrad,   // Eq.(66) grad T_i per cell
        const std::vector<Cons>& tot,
        const std::vector<RelaxTarget>& target,
        const std::vector<CellGrad>&    grad,
        const std::vector<Real>& mParcel,   // per-cell reference parcel mass
        const bool   initial
    );

    //- Enforce only the admissible bound P_mass <= rho V: above it the parcel
    //- masses are scaled down (the excess stays in W = U - P).  The e^{-eta}
    //- source target is anchored separately in sampleWPD against the live
    //- parcel mass.  U is never modified, so the update stays conservative.
    PetscErrorCode reconcileParticleMass
    (
        const std::vector<Real>& massCap
    );


    PetscErrorCode exchangeParticles(const PetscInt step); // rank-boundary exchange

    PetscErrorCode injectInflow             // inlet/reservoir/outlet parcel inflow
    (
        const Real dt,
        const PetscInt step,
        const std::vector<Cons>& tot,
        const std::vector<Real>& betaCell,   // WPD particle share e^{-eta}
        const std::vector<Real>& mParcel
    );

    PetscErrorCode reweight
    (
        const std::vector<Real>& countTarget,
        const PetscInt step
    );

    PetscErrorCode moments(std::vector<Cons>& wp);

    //- Recompute cellMass alone, for the step-1 refresh after the initial
    //- particle seeding (moments() has only seen the empty cloud by then).
    PetscErrorCode refreshLiveMass();

    PetscErrorCode heatFlux
    (
        const std::vector<Cons>& tot,
        std::vector<Vec3>&       q,
        std::vector<SymTensor>*  pi = nullptr
    ) const;

    PetscErrorCode compact();

    //- Compact only once enough dead slots have accumulated; this keeps the
    //- O(N) array move off the per-step hot path.
    PetscBool needsCompact(const Real frac = 0.2) const
    {
        const std::size_t n = alive.size();
        if (n == 0) return PETSC_FALSE;
        return static_cast<PetscBool>
        (
            (n - static_cast<std::size_t>(nAlive))
            > static_cast<std::size_t>(frac*static_cast<Real>(n))
        );
    }

    PetscInt count() const { return nAlive; }

    void resetLedger();

private:

    PetscErrorCode fly
    (
        PetscInt&          ip,
        const Real         travel,
        const std::uint64_t streamBase
    );

    PetscErrorCode collideWall(PetscInt ip, Rng& rng, const PetscInt face);
};

}
#endif

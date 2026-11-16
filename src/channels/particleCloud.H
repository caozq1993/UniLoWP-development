#ifndef WPD_PARTICLE_CLOUD_H
#define WPD_PARTICLE_CLOUD_H

#include <petsc.h>

#include <vector>

#include "physics/boundary.H"
#include "mesh/mesh.H"
#include "config/properties.H"
#include "core/meshTools.H"
#include "physics/relaxTarget.H"

// WPD Part I particle component (arXiv:2606.26915 Sec. 2-3)
namespace wpd
{

//- Symmetric second-moment tensor of the particle component.  Its isotropic
//- part is the particle pressure; the deviatoric part is the kinetic stress
//- that a Maxwellian wave channel cannot carry.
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
    //- Boundary conditions (owned by Solver).  The parcel channel must
    //- read the same objects as the analytic channel, otherwise the two
    //- halves of a boundary drift apart.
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

    //- Per-cell source mass that the random count rounding could not deliver
    //- in this step.  It is carried to the next step instead of being dropped
    //- (Ns == 0 would otherwise lose the whole dM of a low-density cell).
    std::vector<Real> sourceCarry;


    PetscInt nAbsorbed;                           // relaxation sink count
    PetscInt nSymHits, nVacuumEscape;             // boundary counts
    Real pSymImpulse;                                      // symmetry-wall impulse

    struct Migrant                                // parcel crossing a rank boundary
    {
        //- The crossing face is identified by its CENTROID: the two ranks
        //- compute the same geometric point, and the receiver matches the
        //- nearest local processor face.  (DMPlex point ids are renumbered
        //- per rank after distribution, so they cannot be used here.)
        Vec3 fc;
        Real x, y, z, vx, vy, vz, ei, mass, rem;  // state + remaining flight time
        PetscInt RNGKey;                          // RNG key
    };

    std::vector<Migrant> outbox;                  // outgoing migrants
    std::vector<PetscInt> procRank;               // rank per cell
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

    //- WPD Part I MC source, Eq.(66)-(67) and Eq.(75):
    //-   P_src,i,k = G_i,k exp(-Phi_i,k(T_i)) alpha_i,k ,
    //-   alpha_i,k = max(0, 1 - D_t T_i(xi_k)),
    //-   dM        = (1-e^{-dt nu_i}) e^{-eta_i} alpha_i rho_i V_i .
    //- Second order: G is the relaxation target of relaxTarget.H, and the
    //- in-cell field rho(x), U(x), T(x) is its limited linear reconstruction
    //- (CellGrad).  Positions are uniform in the cell, the parcel mass is
    //- rho(x_k) weighted, and the velocity of parcel k is drawn from
    //- N(U(x_k), T(x_k)).  Eq.(75) then projects the WHOLE batch onto the
    //- cell-mean moments of G -- mass, momentum, total energy, rotational
    //- energy and the heat flux q -- so A0 + e^{-eta} = 1 still holds
    //- exactly.  Initial seed P^0 = e^{-eta} G (alpha = 1).

    PetscErrorCode sampleWPD
    (
        const Real   dt,
        const PetscInt step,
        const std::vector<Real>& eta,
        const std::vector<Real>& nu,
        const std::vector<Real>& alpha,
        const std::vector<Real>& dHdt,          // Eq.(66) d_t T_i per cell
        const std::vector<Vec3>& horizonGrad,   // Eq.(66) grad T_i per cell
        const std::vector<Cons>& tot,
        const std::vector<RelaxTarget>& target,
        const std::vector<CellGrad>&    grad,
        const std::vector<Real>& mParcel,   // per-cell reference parcel mass
        const std::vector<Cons>& wave,      // U_W = U - U_P (EMPTY source)
        const Real   vacRho,                // fixed EMPTY/GAS threshold
        const bool   initial
    );


    PetscErrorCode exchangeParticles(const PetscInt step); // rank-boundary exchange

    PetscErrorCode injectInflow             // inlet/reservoir/outlet parcel inflow
    (
        const Real dt,
        const PetscInt step,
        const std::vector<Cons>& tot,
        const std::vector<Real>& eta,   // WPD particle share e^{-eta}
        const std::vector<Real>& mParcel
    );

    //- Keep the live count of every cell inside [countTarget/2, 2*countTarget]
    //- by splitting or merging parcels.  Both operations conserve mass,
    //- momentum and total energy exactly, so the particle book never moves;
    //- only the statistical resolution changes.
    PetscErrorCode reweight
    (
        const std::vector<Real>& countTarget,
        const PetscInt step
    );

    PetscErrorCode moments(std::vector<Cons>& wp) const;

    //- WPD particle heat flux, Eq.(6):
    //-   q_P = (1/V) sum_p m_p 1/2 |xi_p - U_c|^2 (xi_p - U_c).
    //- Used to split the relaxation target heat flux as q = A1 q_NS + q_P.
    //- Optional output pi is the particle pressure tensor
    //- Pi_ij = (1/V) sum_p m_p c_i c_j, so the wall-flux correction can form
    //- the kinetic residual tau_ij = Pi_ij - p delta_ij in the same sweep.
    PetscErrorCode heatFlux
    (
        const std::vector<Cons>& tot,
        std::vector<Vec3>&       q,
        std::vector<SymTensor>*  pi = nullptr
    ) const;

    //- Live parcels per local cell.  The cell target is
    //- e^{-eta_i} N_r, which reweight() maintains.
    PetscErrorCode countPerCell(std::vector<PetscInt>& n) const;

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
        PetscInt&   ip,
        const Real  travel,
        const PetscInt step
    );

    PetscErrorCode collideWall(PetscInt ip, Rng& rng, const PetscInt face);
};

}
#endif

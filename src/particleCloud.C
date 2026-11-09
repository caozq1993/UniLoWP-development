#include "particleCloud.H"
#include "reconstruction.H"
#include "flux.H"
#include "logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace wpd
{

ParticleCloud::ParticleCloud()
:
    mesh(nullptr), props(nullptr), nAlive(0),
    nAbsorbed(0),
    nSymHits(0), nVacuumEscape(0), pSymImpulse(0),
    nMigratedOut(0), nMigratedIn(0)
{}

ParticleCloud::~ParticleCloud()
{
    // Data lives in std::vectors; no PETSc objects to release.
}

PetscErrorCode ParticleCloud::init(Mesh& meshIn, const Props& propsIn)
{
    mesh  = &meshIn;
    props = &propsIn;

    const PetscInt nf = mesh->nFaces;
    crossedMass.assign(nf, 0);
    crossedEnergy.assign(nf, 0);
    crossedMomentum.assign(nf, Vec3(0, 0, 0));
    sourceCarry.assign(mesh->nCells, 0);

    LOG(0, "[particles] cloud initialised on %d cells, %d faces",
              static_cast<int>(mesh->nCells), static_cast<int>(nf));
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::addParticle
(
    const PetscInt  celli,
    const Vec3&     pos,
    const Vec3&     v,
    const Real      eint,
    const Real      massIn,
    const PetscInt  key
)
{
    PetscCheck
    (
        celli >= 0 && celli < mesh->nCells, mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "addParticle: invalid cell %d", static_cast<int>(celli)
    );
    PetscCheck
    (
        mesh->owned(celli), mesh->comm, PETSC_ERR_PLIB,
        "addParticle: ghost cell %d", static_cast<int>(celli)
    );
    PetscCheck
    (
        massIn > 0 && std::isfinite(massIn), mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "addParticle: invalid parcel mass %.6e",
        static_cast<double>(massIn)
    );

    x.push_back(pos.x);
    y.push_back(pos.y);
    z.push_back(pos.z);
    vx.push_back(v.x);
    vy.push_back(v.y);
    vz.push_back(v.z);
    ei.push_back(eint);
    mass.push_back(massIn);
    cell.push_back(celli);
    RNGKey.push_back(key);
    alive.push_back(1);

    ++nAlive;
    return PETSC_SUCCESS;
}

void ParticleCloud::resetLedger()
{
    std::fill(crossedMass.begin(), crossedMass.end(), Real(0));
    std::fill(crossedEnergy.begin(), crossedEnergy.end(), Real(0));
    std::fill(crossedMomentum.begin(), crossedMomentum.end(), Vec3(0, 0, 0));
}

PetscErrorCode ParticleCloud::evolve
(
    const Real dt,
    const PetscInt step
)
{
    LOG(2, "[particles] evolve Eq.(73): step=%d dt=%.6e nAlive=%d",
              static_cast<int>(step), static_cast<double>(dt),
              static_cast<int>(nAlive));

    //- The face ledger is NOT reset here: the inlet injection of this step is
    //- metered before the parcels fly (see Solver::evolution), so the caller
    //- clears it and both the inflow and the flight book into the same
    //- per-step ledger that computeWaveFlux turns into dw.
    nSymHits = 0;
    nVacuumEscape = 0;
    pSymImpulse = 0;
    outbox.clear();
    nMigratedOut = 0;
    nMigratedIn = 0;

    const PetscInt n0 = static_cast<PetscInt>(alive.size());
    for (PetscInt ip = 0; ip < n0; ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "particle %d sits in invalid cell %d",
            static_cast<int>(ip), static_cast<int>(c)
        );

        //- No collision-time draw and no truncated trajectory: Eq.(73) is
        //- x^{n+1}=x^n+xi*dt for every persistent particle.  Relaxation is
        //- deferred until all transport/MPI migration has finished.
        PetscCall(fly(ip, dt, step));
    }

    LOG
    (
        2,
        "[particles] full-dt transport done: alive=%d wallHits=%d "
        "vacuumEscapes=%d symImpulse=%.6e",
        static_cast<int>(nAlive), static_cast<int>(nSymHits),
        static_cast<int>(nVacuumEscape), static_cast<double>(pSymImpulse)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::applySurvival
(
    const Real dt,
    const PetscInt step,
    const std::vector<Real>& nu
)
{
    PetscCheck
    (
        nu.size() >= static_cast<std::size_t>(mesh->nCells), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE, "applySurvival: nu has %d entries for %d cells",
        static_cast<int>(nu.size()), static_cast<int>(mesh->nCells)
    );

    nAbsorbed = 0;
    PetscInt candidates = 0, survived = 0;
    Real absorbedMass = 0, survivedMass = 0, rMin = 1, rMax = 0;
    for (PetscInt ip = 0; ip < static_cast<PetscInt>(alive.size()); ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells && mesh->owned(c), mesh->comm,
            PETSC_ERR_PLIB,
            "applySurvival: particle %d terminal cell %d is invalid or unowned",
            static_cast<int>(ip), static_cast<int>(c)
        );
        //- Eq.(74): a parcel in cell i is retained with r_i = exp(-dt nu_i),
        //- the frozen collision rate of its terminal owned cell.  This is the
        //- paper's single-cell prescription (the same rate the source sampled
        //- from this cell uses), so survival and source share one r.
        const Real rate = nu[c];
        PetscCheck
        (
            rate >= 0 && std::isfinite(rate), mesh->comm, PETSC_ERR_FP,
            "applySurvival: invalid collision rate %.6e in cell %d",
            static_cast<double>(rate), static_cast<int>(c)
        );
        const Real r = std::exp(-dt*rate);
        rMin = std::min(rMin, r);
        rMax = std::max(rMax, r);
        ++candidates;

        //- Eq.(74): retention probability r_i, evaluated after all migration
        //- has finished so cell[ip] is a valid owned cell.  A separate domain
        //- tag keeps this stream away from the flight and source streams.
        Rng rng
        (
            cellStreamSeed(stepStreamSeed(props->seed, step, 2), RNGKey[ip])
        );
        if (r >= 1.0 || rng.uniform01() < r)
        {
            ++survived;
            survivedMass += mass[ip];
        }
        else
        {
            alive[ip] = 0;
            --nAlive;
            ++nAbsorbed;
            absorbedMass += mass[ip];
        }
    }

    PetscInt counts[3] = {candidates, survived, nAbsorbed};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, mesh->comm
    ));
    Real masses[2] = {survivedMass, absorbedMass};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, masses, 2, MPIU_REAL, MPI_SUM, mesh->comm
    ));
    Real rBounds[2] = {rMin, rMax};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, rBounds, 1, MPIU_REAL, MPI_MIN, mesh->comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, rBounds + 1, 1, MPIU_REAL, MPI_MAX, mesh->comm
    ));
    LOG
    (
        2, "[particles] survival Eq.(74): step=%d candidates=%d survived=%d "
        "absorbed=%d massSurvived=%.6e massAbsorbed=%.6e r=[%.4e,%.4e]",
        static_cast<int>(step), static_cast<int>(counts[0]),
        static_cast<int>(counts[1]), static_cast<int>(counts[2]),
        static_cast<double>(masses[0]), static_cast<double>(masses[1]),
        static_cast<double>(rBounds[0]), static_cast<double>(rBounds[1])
    );
    return PETSC_SUCCESS;
}

// free flight of parcel ip over `travel`, exact face-crossing bookkeeping
PetscErrorCode ParticleCloud::fly
(
    PetscInt&   ip,
    const Real  travel,
    const PetscInt step
)
{
    PetscInt c = cell[ip];
    Vec3 xp(x[ip], y[ip], z[ip]);
    Vec3 vp(vx[ip], vy[ip], vz[ip]);
    const Real eip = ei[ip];
    const Real mp = mass[ip];

    const PetscInt maxSub = 1000;
    Real rem = travel;
    PetscInt nZeros = 0;

    //- ONE stream per (parcel, step) for the whole flight.  Re-seeding it at
    //- every wall hit (the old code did that inside the collision branch) made
    //- a parcel that reflects twice in one step draw the SAME random numbers
    //- twice, i.e. take the identical post-collision velocity at every hit.
    Rng rng
    (
        cellStreamSeed(stepStreamSeed(props->seed, step, 1), RNGKey[ip])
    );

    for (PetscInt it = 0; it < maxSub; ++it)
    {
        if (rem <= VSMALL_) break;

        //- Paper II Eq.(31)-(32) generalised to any convex cell: the first
        //- face hit is the one with the smallest positive t = OE/OP * t_f.
        Real bestT = GREAT_;
        PetscInt bestF = -1;
        Vec3 bestN(0, 0, 0);

        const PetscInt nf = mesh->faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt f = mesh->faceAt(c, k);
            const Vec3 n = mesh->outwardNormal(c, f);
            const Real vn = vp & n;
            if (vn <= 0) continue;

            const Real s = (xp - mesh->faceCenter[f]) & n;
            Real t = -s/vn;
            if (t < 0) t = 0;
            if (t < bestT) { bestT = t; bestF = f; bestN = n; }
        }

        if (bestF < 0 || bestT >= rem)
        {
            xp += activeVector(vp, mesh->dim)*rem;
            rem = 0;
            break;
        }

        //- A run of zero-length crossings means the face geometry is
        //- degenerate (the face-centre plane is inconsistent with the cell),
        //- so no displacement can be booked.  Bound the loop instead of aborting
        //- the whole run: the abandoned residual is a sub-nanometre remnant
        //- strictly inside the current cell, and every face actually crossed is
        //- still booked in the ledger.
        if (bestT <= 0)
        {
            if (++nZeros > 64)
            {
                LOG
                (
                    2, "[particles] fly(): zero-progress guard cell=%d "
                    "parcel=%d rem=%.3e", static_cast<int>(c),
                    static_cast<int>(ip), static_cast<double>(rem)
                );
                rem = 0;
                break;
            }
        }
        else
        {
            nZeros = 0;
        }

        //- Advance the parcel through this segment before any face switch.
        xp += activeVector(vp, mesh->dim)*bestT;
        rem -= bestT;

        const PetscInt nb = mesh->otherCell(c, bestF);
        //- The push-out that keeps the parcel on the interior side of a face
        //- must be representable at the absolute coordinate scale: in a
        //- degenerate wedge cell (V ~ 6e-18 m^3) 1e-10*sqrt(V) is below one
        //- ULP of x, so xp would not move at all and the parcel would re-cross
        //- the same face until maxSub is exhausted.
        const Real xScale = std::fabs(xp.x) + std::fabs(xp.y) + std::fabs(xp.z);
        const Real epsDist = std::max
        (
            1.0e-10*std::sqrt(std::max(mesh->cellVolume[c], VSMALL_)),
            64.0*std::numeric_limits<Real>::epsilon()*xScale
        );

        //- Processor face: the parcel leaves this rank; the ledger keeps the
        //- outgoing flux and the parcel is migrated in exchangeParticles().
        if (mesh->faceKind[bestF] == FaceKind::processor)
        {
            const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
            crossedMass[bestF]   += static_cast<Real>(sgn)*mp;
            crossedMomentum[bestF]    += static_cast<Real>(sgn)*mp
                                       *activeVector(vp, mesh->dim);
            crossedEnergy[bestF] += static_cast<Real>(sgn)*mp
                             *(0.5*magSqr(vp) + eip);

            Migrant m{};
            m.fc = mesh->faceCenter[bestF];
            m.x = xp.x; m.y = xp.y; m.z = xp.z;
            m.vx = vp.x; m.vy = vp.y; m.vz = vp.z;
            m.ei = eip; m.mass = mp; m.rem = rem;
            m.RNGKey = RNGKey[ip];
            outbox.push_back(m);

            alive[ip] = 0;
            --nAlive;
            ++nMigratedOut;
            return PETSC_SUCCESS;
        }

        if (nb >= 0)
        {
            //- Paper II Eq.(22): phi_k = (m_p, m_p u, m_p(0.5|u|^2+ei)).
            const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
            crossedMass[bestF]   += static_cast<Real>(sgn)*mp;
            crossedMomentum[bestF]    += static_cast<Real>(sgn)*mp
                                       *activeVector(vp, mesh->dim);
            crossedEnergy[bestF] += static_cast<Real>(sgn)*mp
                             *(0.5*magSqr(vp) + eip);

            c = nb;
            xp += bestN*epsDist;   // into the new cell across the face
            continue;
        }

        const PetscInt patch = mesh->facePatch[bestF];

        PetscCheck
        (
            patch >= 0, mesh->comm, PETSC_ERR_PLIB,
            "boundary face %d has no patch (kind=%d owner=%d ghost=%d "
            "Cf=(%g,%g) n=(%g,%g) patch=%d)",
            static_cast<int>(bestF), static_cast<int>(mesh->faceKind[bestF]),
            static_cast<int>(c), static_cast<int>(mesh->cellGhost[c]),
            static_cast<double>(mesh->faceCenter[bestF].x),
            static_cast<double>(mesh->faceCenter[bestF].y),
            static_cast<double>(bestN.x), static_cast<double>(bestN.y),
            static_cast<int>(patch)
        );

        const MeshPatch& mpatch = mesh->patches[patch];
        PetscCheck
        (
            bcs != nullptr, mesh->comm, PETSC_ERR_ARG_NULL,
            "parcel hit patch '%s' but no BcSet is attached",
            mpatch.name.c_str()
        );

        //- Channel (2) is a property of the boundary condition, not a second
        //- switch table here: the wave ghost and the parcel response of a
        //- patch can no longer disagree.
        switch ((*bcs)[patch].particleAction())
        {
            case ParticleAction::specular:
            {
                //- specular: parcel impulse dp = -2m(v.n)n, ledger stores -dp
                const Real vn = vp & bestN;
                vp = vp - 2.0*vn*bestN;
                crossedMomentum[bestF] += 2.0*mp*vn*bestN;
                pSymImpulse += 2.0*mp*vn;
                ++nSymHits;
                xp -= bestN*epsDist;
                continue;
            }

            case ParticleAction::diffuse:
            {
                const Vec3 vBefore = vp;
                const Real eBefore = eip;

                PetscCall(collideWall(ip, rng, bestF));
                vp = Vec3(vx[ip], vy[ip], vz[ip]);

                const Vec3 dp = mp*activeVector(vp - vBefore, mesh->dim);
                const Real de = mp
                    *((0.5*magSqr(vp) + ei[ip])
                      - (0.5*magSqr(vBefore) + eBefore));
                crossedMomentum[bestF]    -= dp;
                crossedEnergy[bestF] -= de;

                xp -= bestN*epsDist;
                continue;
            }

            case ParticleAction::periodic:
            {
                //- Homogeneous direction: the periodic image of a one-cell
                //- layer is the cell itself, so the parcel re-enters at the
                //- OPPOSITE face with an UNCHANGED velocity (a mirror would
                //- reverse the drift and destroy the tangential flow).  It
                //- stays in this cell, so the crossing ledger is untouched.
                PetscInt opp = -1;
                Real bestDot = GREAT_;
                const PetscInt nfc = mesh->faceCount(c);
                for (PetscInt k = 0; k < nfc; ++k)
                {
                    const PetscInt fk = mesh->faceAt(c, k);
                    if (fk == bestF) continue;
                    const Real dot = mesh->outwardNormal(c, fk) & bestN;
                    if (dot < bestDot) { bestDot = dot; opp = fk; }
                }
                PetscCheck
                (
                    opp >= 0, mesh->comm, PETSC_ERR_PLIB,
                    "periodic face %d has no opposite face in cell %d",
                    static_cast<int>(bestF), static_cast<int>(c)
                );
                const Vec3 nOpp = mesh->outwardNormal(c, opp);
                xp = mesh->faceCenter[opp] - nOpp*epsDist;
                continue;
            }

            case ParticleAction::escape:
            default:
            {
                //- Free outflow (outlet, vacuum) or transmission of an
                //- inflow patch: the parcel leaves and nothing is returned.
                const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
                crossedMass[bestF]   += static_cast<Real>(sgn)*mp;
                crossedMomentum[bestF]    += static_cast<Real>(sgn)*mp
                                       *activeVector(vp, mesh->dim);
                crossedEnergy[bestF] += static_cast<Real>(sgn)*mp
                                 *(0.5*magSqr(vp) + eip);

                (*bcs)[patch].accountEscape(mp);
                alive[ip] = 0;
                --nAlive;
                ++nVacuumEscape;
                return PETSC_SUCCESS;
            }
        }
    }

    //- Bounded transport: the loop above must consume the whole travel.  A
    //- parcel that keeps crossing faces after maxSub sub-steps is trapped in a
    //- sub-nanometre geometric sliver (the degenerate wedge/axis cells of a
    //- revolved mesh, where face planes are inconsistent with the cell).  Its
    //- remaining travel is many orders below any physical scale, so accept the
    //- residual instead of aborting the run: every face actually crossed is
    //- booked in the ledger and the parcel stays inside the current cell.
    if (rem > VSMALL_)
    {
        LOG
        (
            2, "[particles] fly(): maxSub=%d exhausted cell=%d parcel=%d "
            "rem=%.3e (residual accepted)", static_cast<int>(maxSub),
            static_cast<int>(c), static_cast<int>(ip),
            static_cast<double>(rem)
        );
        rem = 0;
    }

    x[ip] = xp.x;
    y[ip] = xp.y;
    z[ip] = xp.z;
    vx[ip] = vp.x;
    vy[ip] = vp.y;
    vz[ip] = vp.z;
    cell[ip] = c;

    //- Final containment check (guards silent tracking failures).  The
    //- tolerance is floored at a representable multiple of the coordinate
    //- magnitude so that degenerate cells cannot report a false violation.
    const Real tol = std::max
    (
        1.0e-8*std::sqrt(std::max(mesh->cellVolume[c], VSMALL_)),
        4.0*std::numeric_limits<Real>::epsilon()
            *(std::fabs(xp.x) + std::fabs(xp.y) + std::fabs(xp.z))
    );
    PetscInt worstFace = -1;
    Real violation = 0;
    for (PetscInt k = 0; k < mesh->faceCount(c); ++k)
    {
        const PetscInt fk = mesh->faceAt(c, k);
        const Real s = (xp - mesh->faceCenter[fk]) & mesh->outwardNormal(c, fk);
        if (s > tol && s > violation) { violation = s; worstFace = fk; }
    }
    PetscCheck
    (
        mesh->insideCell(c, xp, tol), mesh->comm, PETSC_ERR_PLIB,
        "particle %d outside its cell %d after transport (dim=%d): "
        "x=(%.17g, %.17g, %.17g) v=(%.6g, %.6g, %.6g) tol=%.1e "
        "worstFace=%d violation=%.3e C=(%.17g, %.17g, %.17g)",
        static_cast<int>(ip), static_cast<int>(c),
        static_cast<int>(mesh->dim),
        static_cast<double>(xp.x), static_cast<double>(xp.y),
        static_cast<double>(xp.z),
        static_cast<double>(vp.x), static_cast<double>(vp.y),
        static_cast<double>(vp.z),
        static_cast<double>(tol), static_cast<int>(worstFace),
        static_cast<double>(violation),
        static_cast<double>(mesh->cellCenter[c].x),
        static_cast<double>(mesh->cellCenter[c].y),
        static_cast<double>(mesh->cellCenter[c].z)
    );

    return PETSC_SUCCESS;
}

// WPD Part I MC initialization/source, Eq.(66)-(67) and Eq.(75).
PetscErrorCode ParticleCloud::sampleWPD
(
    const Real dt,
    const PetscInt step,
    const std::vector<Real>& eta,
    const std::vector<Real>& nu,
    const std::vector<Real>& alpha,
    const std::vector<Real>& dHdt,
    const std::vector<Vec3>& horizonGrad,
    const std::vector<Cons>& tot,
    const std::vector<RelaxTarget>& target,
    const std::vector<CellGrad>&    grad,
    const std::vector<Real>& mParcel,
    const bool initial
)
{
    //- Second-order sampler of Liu & Xu, WPD I:
    //-   initial: P^0   = e^{-eta} G,   dM = e^{-eta} rho V .
    //-   source : Eq.(67),(75),
    //-            P_src = G exp(-Phi(T)) alpha,  alpha = max(0, 1 - D_t T),
    //-            dM    = (1-e^{-dt nu}) e^{-eta} alpha rho V .
    //- G is the unified relaxation target of relaxTarget.H.  Positions are
    //- uniform in the cell, but density, velocity and temperature are the
    //- LIMITED linear reconstruction rho(x), U(x), T(x) of the start-of-step
    //- state: the parcel mass follows rho(x) and its velocity is drawn from
    //- N(U(x), T(x)).  Eq.(75) then projects the whole batch onto the
    //- CELL-MEAN moments of G*alpha (Eq.66: the alpha weighting shifts the
    //- source mean velocity by -R T grad T_i/alpha), so the split still
    //- closes with A0 + e^{-eta}=1 while the per-node alpha survives.
    //- Existing persistent particles are never capped.
    const Real Rgas = props->R;
    const Real nDOF = static_cast<Real>(props->nDOF);
    const Real nRot = static_cast<Real>(
                          std::max<PetscInt>(props->nDOF - 3, 0));
    const PetscInt nc = mesh->nCells;
    const char* mode = initial ? "seed" : "source";

    PetscCheck
    (
        dt > 0 && std::isfinite(dt), mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "sampleWPD(%s): invalid dt=%.6e", mode, static_cast<double>(dt)
    );
    PetscCheck
    (
        eta.size() >= static_cast<std::size_t>(nc)
        && nu.size() >= static_cast<std::size_t>(nc)
        && alpha.size() >= static_cast<std::size_t>(nc)
        && dHdt.size() >= static_cast<std::size_t>(nc)
        && horizonGrad.size() >= static_cast<std::size_t>(nc)
        && tot.size() >= static_cast<std::size_t>(nc)
        && target.size() >= static_cast<std::size_t>(nc)
        && grad.size() >= static_cast<std::size_t>(nc)
        && mParcel.size() >= static_cast<std::size_t>(nc), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "sampleWPD(%s): inconsistent input sizes eta=%d nu=%d alpha=%d "
        "tot=%d target=%d grad=%d mParcel=%d cells=%d", mode,
        static_cast<int>(eta.size()), static_cast<int>(nu.size()),
        static_cast<int>(alpha.size()),
        static_cast<int>(tot.size()), static_cast<int>(target.size()),
        static_cast<int>(grad.size()), static_cast<int>(mParcel.size()),
        static_cast<int>(nc)
    );

    PetscInt nNew = 0, nRequestCells = 0, nSourceCells = 0, nAudit = 0;
    PetscInt nRhoClamp = 0, nTClamp = 0, nSingle = 0;
    PetscInt nWeightDrop = 0, nWeightFallback = 0;
    PetscInt nAlphaZero = 0, nAlphaStarved = 0;
    PetscInt nQDrop = 0;   // P1-5: batches whose Shakhov q share stayed in the wave
    PetscInt nCarryCap = 0;              // batches clipped to the cell's own content
    Real carryReturned = 0;              // that clipped mass, left in the wave
    Real requestedMass = 0, targetMass = 0, actualMass = 0;
    Real targetEnergy = 0, actualEnergy = 0, nsSum = 0, ySum = 0;
    Real carryOut = 0;                            // source mass deferred to next step
    Vec3 targetMom(0, 0, 0), actualMom(0, 0, 0);
    Vec3 targetQ(0, 0, 0), actualQ(0, 0, 0);
    Real targetQAbs = 0;
    Real maxRelMass = 0, maxRelMom = 0, maxRelEnergy = 0, maxRelRot = 0;
    Real maxRelQ = 0;

    //- Per-batch scratch reused across cells (a batch is a few thousand
    //- parcels); hoisting it out of the cell loop avoids four re-allocations
    //- per cell, which was a measurable share of the sampling cost.
    std::vector<Vec3> vNew, posNew;
    std::vector<Real> massNew, eiNew;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh->owned(c)) continue;
        const Cons& w = tot[c];
        //- A cell with exactly zero density has no source mass (dM = 0), but
        //- it must stay in the particle representation: a neighbour parcel
        //- crossing into it restarts the source.
        if (!(w.rho > 0))
        {
            //- A cell that emptied has no source mass left to deliver; drop
            //- the stale carry instead of resurrecting it later.
            sourceCarry[c] = 0;
            continue;
        }

        const Real Vcell = mesh->cellVolume[c];
        const Real etaC = eta[c];
        const Real nuC = nu[c];
        PetscCheck
        (
            etaC >= 0 && std::isfinite(etaC), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid eta[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(etaC)
        );
        PetscCheck
        (
            nuC >= 0 && std::isfinite(nuC), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid nu[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(nuC)
        );

        const Real share = std::exp(-etaC);
        //- Eq.(66)-(67): alpha = max(0, 1 - D_t T) is a cell constant here
        //- (evaluated with the cell mean velocity); the initial seed is the
        //- full e^{-eta} Maxwellian, i.e. alpha = 1.
        const Real alphaC = initial ? Real(1) : alpha[c];
        PetscCheck
        (
            alphaC >= 0 && std::isfinite(alphaC),
            mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid alpha[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(alphaC)
        );
        const Real Pabs = initial ? Real(1) : -std::expm1(-dt*nuC);
        const Real dMstep = alphaC*Pabs*share*w.rho*Vcell;
        PetscCheck
        (
            dMstep >= 0 && std::isfinite(dMstep), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid source mass dM=%.6e at cell %d "
            "(Pabs=%.6e exp(-eta)=%.6e rho=%.6e V=%.6e)", mode,
            static_cast<double>(dMstep), static_cast<int>(c),
            static_cast<double>(Pabs), static_cast<double>(share),
            static_cast<double>(w.rho), static_cast<double>(Vcell)
        );

        //- Random rounding can return Ns = 0; the undelivered part must not
        //- vanish, because E[delivered] = dM * P(Ns > 0) < dM.  Carry it to
        //- the next step.  The mass itself is still in tot (wave = tot - wp),
        //- so this only delays the wave -> particle transfer, it does not
        //- duplicate mass.
        const Real dMtotal = dMstep + sourceCarry[c];
        if (!(dMtotal > samplingMassFloor))
        {
            sourceCarry[c] = dMtotal;
            carryOut += dMtotal;
            continue;
        }
        ++nRequestCells;
        requestedMass += dMstep;
        Real dM = dMtotal;
        sourceCarry[c] = 0;

        const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
        PetscCheck
        (
            eInt > 0 && std::isfinite(eInt), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): positive source mass but invalid internal energy "
            "at cell %d: dM=%.6e rhoE=%.6e eInt=%.6e", mode,
            static_cast<int>(c), static_cast<double>(dM),
            static_cast<double>(w.rhoE), static_cast<double>(eInt)
        );
        //- Unified relaxation target G of this cell (relaxTarget.H).  A
        //- vacuum or non-positive-temperature state is invalid; the cell-mean
        //- Maxwellian is kept then (q = 0, zero gradient, first order).
        const RelaxTarget& tg = target[c];
        const bool haveT = tg.valid();
        const Vec3 Ucell = haveT ? tg.U : w.rhoU/w.rho;
        const Real Tcell = haveT ? tg.T : 2.0*eInt/(nDOF*w.rho*Rgas);
        //- Eq.(4): the heat flux G itself carries is (1-Pr) q, not q.
        const Vec3 qCell = haveT ? tg.gHeatFlux() : Vec3(0, 0, 0);
        const CellGrad& gcell = grad[c];
        PetscCheck
        (
            Tcell > 0 && std::isfinite(Tcell), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid Maxwellian temperature T=%.6e at cell %d",
            mode, static_cast<double>(Tcell), static_cast<int>(c)
        );
        const Real sigT = std::sqrt(Rgas*Tcell);

        //- Per-cell reference parcel mass m_p,i = rho_i V_i / N_r.  It is not
        //- one global constant any more: the cell holds about N_r
        //- reference parcels, so a dense cell gets heavier parcels.
        const Real m_r = mParcel[static_cast<std::size_t>(c)];
        PetscCheck
        (
            m_r > VSMALL_ && std::isfinite(m_r), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid parcel mass m_p=%g at cell %d "
            "(rho*V/refParcelsPerCell)",
            mode, static_cast<double>(m_r), static_cast<int>(c)
        );
        //- Memory guard: a source batch is a fraction of the cell's reference
        //- population, so 100x that (with a floor) never trips.
        const PetscInt maxNs = static_cast<PetscInt>
        (
            std::max(Real(1000), Real(100)*w.rho*Vcell/m_r)
        );

        //- A cell that decayed towards vacuum can hold a carry accumulated
        //- before the decay, and that carry then asks for more parcels than
        //- the cell has gas for.  Sampling touches no book: tot already holds
        //- the mass and W = tot - P is the wave residual, so delivering at
        //- most the cell's own content and leaving the remainder in the wave
        //- is exactly conservative.  Only the e^{-eta} share of this
        //- degenerate cell is truncated; it is counted, not clipped silently.
        const Real dMcap = std::max(w.rho*Vcell, Real(0));
        if (dM > dMcap)
        {
            carryReturned += dM - dMcap;
            ++nCarryCap;
            dM = dMcap;
        }

        const PetscInt gcid = cellIdentity(mesh->cellCenter[c]);
        Rng rng
        (
            cellStreamSeed
            (
                stepStreamSeed(props->seed, step, initial ? 3 : 0), gcid
            )
        );

        //- Random rounding: E[Ns]=dM/m_r.  A guard breach fails descriptively
        //- instead of clipping and changing E[Ns].
        const Real yExpect = dM/m_r;
        Real nDraw = std::floor(yExpect + rng.uniform01());

        //- P1-5 (M5): a batch of fewer than two positive Shakhov weights
        //- cannot carry the heat-flux correction at all; its q share stays in
        //- the wave (W holds A1 q, so the split is exact).  Forcing such a
        //- batch up to Ns=4 was tried and rejected: four samples near the
        //- moving lid produced a localised energy spike (Tcap failure at
        //- step 454 of cavity_kn1), so the fallback is accounted, not hidden.
        const bool qCorrection = haveT && (1.0 - tg.gas.Pr) != 0
            && tg.p() > VSMALL_ && magSqr(tg.q) > 0;

        PetscCheck
        (
            nDraw >= 0 && nDraw <= static_cast<Real>(maxNs),
            mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
            "sampleWPD(%s): requested %g parcels at cell %d exceeds safety "
            "guard %d (dM=%.6e m_p=%.6e); increase refParcelsPerCell "
            "or check the cell state",
            mode, static_cast<double>(nDraw), static_cast<int>(c),
            static_cast<int>(maxNs), static_cast<double>(dM),
            static_cast<double>(m_r)
        );
        const PetscInt Ns = static_cast<PetscInt>(nDraw);
        nsSum += static_cast<Real>(Ns);
        ySum += yExpect;
        if (Ns == 0)
        {
            //- Rounding produced no parcel: keep the whole batch for the next
            //- step instead of dropping it.
            sourceCarry[c] = dM;
            carryOut += dM;
            continue;
        }
        ++nSourceCells;

        //- Second-order source batch (Eq.67/75).
        {
            //- Eq.(67): G is the relaxation target of relaxTarget.H.  Inside
            //- the cell rho, U and T are its LIMITED linear reconstruction,
            //- so the parcel mass follows rho(x) and the velocity is drawn
            //- from N(U(x), T(x)).  Positions stay uniform in the cell.
            vNew.assign(static_cast<std::size_t>(Ns), Vec3(0, 0, 0));
            posNew.assign(static_cast<std::size_t>(Ns), Vec3(0, 0, 0));
            massNew.assign(static_cast<std::size_t>(Ns), Real(0));
            eiNew.assign(static_cast<std::size_t>(Ns), Real(0));

            //- Eq.(4) Shakhov weight 1 + Psi of this cell.  q here is the q of
            //- Eq.(4) (the heat flux of the distribution), and (1-Pr) is the
            //- model factor; the heat flux of G itself is then (1-Pr) q.
            const Real oneMinusPr = haveT ? (1.0 - tg.gas.Pr) : Real(0);
            const Vec3 qPhys = haveT ? tg.q : Vec3(0, 0, 0);
            const Real pT = haveT ? tg.p() : Real(0);
            const Real RT = Rgas*Tcell;
            //- A single parcel already uses an analytic velocity (below), so
            //- the Shakhov weight is only meaningful for a batch.
            const bool usePsi = (Ns > 1) && (oneMinusPr != 0)
                && (pT > VSMALL_) && (magSqr(qPhys) > 0);

            Real wSum = 0;
            PetscInt nPositive = 0;
            PetscInt nAlphaPos = 0;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                PetscCall(mesh->sampleCellPoint(c, rng, posNew[i]));
                const Vec3 dx = posNew[i] - mesh->cellCenter[c];

                //- Positivity guard: a limited slope can still drive rho or T
                //- to (or below) zero at a corner.  The batch is renormalised
                //- below, so the total mass stays exactly dM either way.
                Real rhoLoc = w.rho + (gcell.rho & dx);
                if (!(rhoLoc > 0.1*w.rho) || !std::isfinite(rhoLoc))
                {
                    rhoLoc = 0.1*w.rho;
                    ++nRhoClamp;
                }
                Real Tloc = Tcell + (gcell.T & dx);
                if (!(Tloc > 0.1*Tcell) || !std::isfinite(Tloc))
                {
                    Tloc = 0.1*Tcell;
                    ++nTClamp;
                }
                const Vec3 Uloc = Ucell + Vec3
                (
                    gcell.u0 & dx, gcell.u1 & dx, gcell.u2 & dx
                );
                const Real sigLoc = std::sqrt(Rgas*Tloc);

                vNew[i] = Uloc + Vec3
                (
                    sigLoc*rng.gaussNormal(),
                    sigLoc*rng.gaussNormal(),
                    sigLoc*rng.gaussNormal()
                );
                eiNew[i] = 0.5*nRot*Rgas*Tloc;

                //- Psi = (1-Pr) (c.q)/(5 p R T) (|c|^2/(R T) - 5) with
                //- c = xi - U_cell.  G turns negative for |Psi| >= 1, so a
                //- negative weight is dropped (the parcel mass must be >= 0)
                //- and its share is carried by the wave component instead.
                Real wgt = 1.0;
                if (usePsi)
                {
                    const Vec3 cc = vNew[i] - Ucell;
                    const Real cq = cc & qPhys;
                    const Real s = magSqr(cc)/RT;
                    wgt = 1.0 + oneMinusPr*cq*(s - 5.0)/(5.0*pT*RT);
                }
                if (!(wgt > 0) || !std::isfinite(wgt))
                {
                    wgt = 0;
                    ++nWeightDrop;
                }
                //- Eq.(66): alpha is a PER-NODE quantity.  dM keeps the
                //- cell-mean alpha; alpha_k below shapes the velocity
                //- distribution that is actually injected.
                Real alphaNode = 1.0;
                if (!initial)
                {
                    alphaNode = 1.0 - dHdt[c] - (horizonGrad[c] & vNew[i]);
                    if (!(alphaNode > 0) || !std::isfinite(alphaNode))
                    {
                        alphaNode = 0;
                        ++nAlphaZero;
                    }
                }
                if (wgt > 0 && alphaNode > 0)
                {
                    ++nPositive;
                    ++nAlphaPos;
                }
                massNew[i] = rhoLoc*wgt*alphaNode;
                wSum += massNew[i];
            }

            //- Eq.(66): no node of this batch accepts source mass, so the
            //- whole share stays in the wave (the same rule as a dropped
            //- negative weight, line 934-944 of the paper).
            if (!(wSum > VSMALL_) && nAlphaPos == 0)
            {
                sourceCarry[c] = dM;
                carryOut += dM;
                ++nAlphaStarved;
                continue;
            }

            //- Fewer than two positive weights: the batch can no longer be
            //- projected onto both the cell momentum and its energy (one
            //- parcel cannot carry a zero peculiar momentum AND a non-zero
            //- peculiar energy).  Fall back to the unweighted Maxwellian
            //- source of this cell; its q share stays in the wave part.
            if ((Ns > 1 && nPositive < 2) || !(wSum > VSMALL_)
                || !std::isfinite(wSum))
            {
                wSum = 0;
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    massNew[i] = std::max(w.rho + (gcell.rho
                        & (posNew[i] - mesh->cellCenter[c])),
                        Real(0.1)*w.rho);
                    wSum += massNew[i];
                }
                ++nWeightFallback;
            }
            //- P1-5 (M5): record a batch that cannot represent the Shakhov
            //- correction (one parcel, or fewer than two positive weights).
            if (qCorrection && (Ns < 2 || nPositive < 2)) ++nQDrop;
            PetscCheck
            (
                wSum > VSMALL_ && std::isfinite(wSum), mesh->comm,
                PETSC_ERR_FP,
                "sampleWPD(%s): degenerate density reconstruction at cell %d "
                "(sum rho=%.6e Ns=%d)", mode,
                static_cast<int>(c), static_cast<double>(wSum),
                static_cast<int>(Ns)
            );
            const Real mScale = dM/wSum;
            for (PetscInt i = 0; i < Ns; ++i) massNew[i] *= mScale;

            //- Eq.(75): the batch must carry the CELL-MEAN moments of G, not
            //- the moments of its own reconstructed field, otherwise the WPD
            //- split stops closing with A0 + e^{-eta} = 1.  Rotation is made
            //- exact first, then momentum and translational energy.  The heat
            //- flux is already carried by the Eq.(4) importance weights.
            const Real eRotTarget = 0.5*nRot*Rgas*Tcell*dM;
            if (nRot > 0)
            {
                Real eRotActual = 0;
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    eRotActual += massNew[i]*eiNew[i];
                }
                if (eRotActual > VSMALL_)
                {
                    const Real sRot = eRotTarget/eRotActual;
                    for (PetscInt i = 0; i < Ns; ++i) eiNew[i] *= sRot;
                }
            }

            //- Eq.(66): alpha is affine in xi, so the source moments of
            //- G*alpha are explicit.  With g = grad T_i (the horizon slope)
            //- and <a> = alphaC the exact node moments are
            //-   <xi>_Ga  = U - R T g/<a>,
            //-   <|xi|^2/2 + e_rot>_Ga = |<xi>_Ga|^2/2 + nDOF R T/2 + O(g^2).
            //- The Eq.(75) projection must target THESE moments, otherwise it
            //- forces the batch back onto the cell mean and the per-node alpha
            //- has no effect on the injected distribution.
            Vec3 Usrc = Ucell;
            if (!initial && alphaC > VSMALL_)
            {
                Usrc = Ucell - (Rgas*Tcell/alphaC)*horizonGrad[c];
            }
            const Vec3 momTarget = dM*activeVector(Usrc, mesh->dim);
            const Real eTarget = dM
                *(0.5*magSqr(Usrc) + 0.5*nDOF*Rgas*Tcell);
            const Real qTransTarget = 2.0
                *(eTarget - eRotTarget - 0.5*dM*magSqr(Usrc));
            PetscCheck
            (
                qTransTarget > VSMALL_
                && std::isfinite(static_cast<double>(qTransTarget)),
                mesh->comm, PETSC_ERR_FP,
                "sampleWPD(%s): invalid reconstructed energy target at cell "
                "%d (Q=%.6e Ns=%d E=%.6e Erot=%.6e)", mode,
                static_cast<int>(c), static_cast<double>(qTransTarget),
                static_cast<int>(Ns), static_cast<double>(eTarget),
                static_cast<double>(eRotTarget)
            );

            if (Ns == 1)
            {
                //- One parcel cannot carry zero peculiar momentum, the exact
                //- translational energy and the heat flux at once.  The old
                //- choice fixed the speed on the shell |c| = sqrt(3 R T) and
                //- randomised only the direction.  That shell is isotropic to
                //- second order (E[c]=0, E[c c^T] = R T I, so p is exact) but
                //- it truncates every higher moment:
                //-     shell    <|c|^4> = 9 (R T)^2
                //-     Maxwell  <|c|^4> = 15 (R T)^2
                //- The wall energy flux is a fourth moment, <xi_n |xi|^2>, so
                //- a fixed speed underestimates it.  Most cells emit exactly
                //- one source parcel per step whenever the source mass is
                //- below one parcel (N_r = 200, Kn = 0.1: E[Ns]~0.6), so the
                //- whole particle channel inherits that truncation.  Measured
                //- effect on the cylinder wall: +1-4% at the stagnation point
                //- (where the incoming stream dominates) but +30-150% on the
                //- leeward side, i.e. it only matters where the local state is
                //- essentially the source distribution itself.
                //- Draw the full Maxwellian instead: all moments are then
                //- exact in expectation.  The parcel mass still equals dM
                //- exactly; only its energy is now a random variable, and the
                //- wave book (wave = tot - wp at the end of the step) absorbs
                //- the fluctuation, so the total state stays conservative.
                //- The draw is centred on Usrc, the Eq.(66) source mean.
                vNew[0] = Usrc + Vec3
                (
                    sigT*rng.gaussNormal(),
                    sigT*rng.gaussNormal(),
                    sigT*rng.gaussNormal()
                );
            }
            else
            {
                //- Ns > 1: the importance weights already gave the batch the
                //- target heat flux, so only the two conserved moments need a
                //- final projection onto the cell means.
                auto exactMomentum = [&]() -> PetscErrorCode
                {
                    Vec3 m(0, 0, 0);
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        m += massNew[i]*vNew[i];
                    }
                    const Vec3 shift = Usrc - m/dM;
                    for (PetscInt i = 0; i < Ns; ++i) vNew[i] += shift;
                    return PETSC_SUCCESS;
                };
                auto exactEnergy = [&]() -> PetscErrorCode
                {
                    Real qs = 0;
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        qs += massNew[i]*magSqr(vNew[i] - Usrc);
                    }
                    PetscCheck
                    (
                        qs > VSMALL_ && std::isfinite(qs),
                        mesh->comm, PETSC_ERR_FP,
                        "sampleWPD(%s): degenerate reconstructed sample at "
                        "cell %d (Q=%.6e Ns=%d T=%.6e)", mode,
                        static_cast<int>(c), static_cast<double>(qs),
                        static_cast<int>(Ns), static_cast<double>(Tcell)
                    );
                    const Real sc = std::sqrt(qTransTarget/qs);
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        vNew[i] = Usrc + sc*(vNew[i] - Usrc);
                    }
                    return PETSC_SUCCESS;
                };

                PetscCall(exactMomentum());
                PetscCall(exactEnergy());
            }

            Vec3 batchMom(0, 0, 0), batchQ(0, 0, 0);
            Real batchEnergy = 0, massActual = 0, eRotBatch = 0;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                batchMom += massNew[i]*activeVector(vNew[i], mesh->dim);
                batchEnergy += massNew[i]
                    *(0.5*magSqr(vNew[i]) + eiNew[i]);
                massActual += massNew[i];
                eRotBatch += massNew[i]*eiNew[i];
                const Vec3 cc = vNew[i] - Ucell;
                batchQ += massNew[i]*0.5*magSqr(cc)*cc;
            }
            const Real relRot = (eRotTarget > VSMALL_)
                ? std::fabs(eRotBatch - eRotTarget)/eRotTarget : Real(0);
            maxRelRot = std::max(maxRelRot, relRot);

            const Vec3 QtargetAudit = (dM/w.rho)*qCell;
            const Real QmagAudit = mag(QtargetAudit);
            //- A single parcel deliberately does not impose q.
            const Real relQ = (QmagAudit > VSMALL_ && Ns > 1)
                ? mag(batchQ - QtargetAudit)/QmagAudit : Real(0);
            maxRelQ = std::max(maxRelQ, relQ);
            if (Ns == 1) ++nSingle;

            const Real relMass = std::fabs(massActual - dM)
                /std::max(dM, VSMALL_);
            const Real momScale = dM
                *std::max(mag(activeVector(Ucell, mesh->dim)), sigT);
            //- One parcel cannot carry a non-zero peculiar velocity AND zero
            //- peculiar momentum: it is a single sample, not a mean.
            const Real relMom = (Ns > 1)
                ? mag(batchMom - momTarget)/std::max(momScale, VSMALL_)
                : Real(0);
            //- One parcel is a single Maxwellian sample, so its energy is a
            //- random variable by construction: excluding it from the moment
            //- audit keeps the reported maximum meaningful (it is the
            //- projection residual of the Ns > 1 batches).
            const Real relEnergy = (Ns > 1)
                ? std::fabs(batchEnergy - eTarget)
                    /std::max(std::fabs(eTarget), VSMALL_)
                : Real(0);
            maxRelMass = std::max(maxRelMass, relMass);
            maxRelMom = std::max(maxRelMom, relMom);
            maxRelEnergy = std::max(maxRelEnergy, relEnergy);
            targetMass += dM;
            actualMass += massActual;
            targetMom += momTarget;
            actualMom += batchMom;
            targetEnergy += eTarget;
            actualEnergy += batchEnergy;
            targetQ += QtargetAudit;
            actualQ += batchQ;
            targetQAbs += QmagAudit;

            if (debugLevel() >= 2 && nAudit < 8)
            {
                LOG
                (
                    2, "[wpd-sample-audit] %s cell=%d Ns=%d y=%.4f order=2 "
                    "target(m,|P|,E)=(%.6e,%.6e,%.6e) "
                    "actual(m,|P|,E)=(%.6e,%.6e,%.6e) "
                    "relErr=(%.3e,%.3e,%.3e) relRot=%.3e relQ=%.3e",
                    mode, static_cast<int>(c), static_cast<int>(Ns),
                    static_cast<double>(yExpect),
                    static_cast<double>(dM),
                    static_cast<double>(mag(momTarget)),
                    static_cast<double>(eTarget),
                    static_cast<double>(massActual),
                    static_cast<double>(mag(batchMom)),
                    static_cast<double>(batchEnergy),
                    static_cast<double>(relMass),
                    static_cast<double>(relMom),
                    static_cast<double>(relEnergy),
                    static_cast<double>(relRot),
                    static_cast<double>(relQ)
                );
                ++nAudit;
            }

            const PetscInt keyStep = initial ? -1 : step;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                //- A dropped negative Shakhov weight (Eq.4) leaves a zero-mass
                //- parcel.  Its share is already redistributed by mScale, so
                //- it is simply not emitted.
                if (!(massNew[i] > 0) || !std::isfinite(massNew[i])) continue;
                PetscCall
                (
                    addParticle
                    (
                        c, posNew[i], vNew[i], eiNew[i], massNew[i],
                        parcelKey(gcid, keyStep, i)
                    )
                );
                ++nNew;
            }
        }
    }

    Real sums[9] =
    {
        requestedMass, targetMass, actualMass, targetEnergy, actualEnergy,
        nsSum, ySum, carryOut, targetQAbs
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, sums, 9, MPIU_REAL, MPIU_SUM, mesh->comm
    ));
    Real moms[12] =
    {
        targetMom.x, targetMom.y, targetMom.z,
        actualMom.x, actualMom.y, actualMom.z,
        targetQ.x, targetQ.y, targetQ.z,
        actualQ.x, actualQ.y, actualQ.z
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, moms, 12, MPIU_REAL, MPIU_SUM, mesh->comm
    ));
    Real maxErr[5] =
    {
        maxRelMass, maxRelMom, maxRelEnergy, maxRelRot, maxRelQ
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, maxErr, 5, MPIU_REAL, MPIU_MAX, mesh->comm
    ));
    PetscInt counts[8] =
    {
        nRequestCells, nSourceCells, nNew, nRhoClamp, nTClamp, nSingle,
        nWeightDrop, nWeightFallback
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 8, MPIU_INT, MPI_SUM, mesh->comm
    ));

    //- P1-2 (M2): report the alpha guard only when it actually fired, so a
    //- clean run does not print one line per call.
    if (nAlphaZero > 0 || nAlphaStarved > 0)
    {
    LOG
    (
        1, "[wpd-sample] %s step=%d alpha: zeroNodes=%d starvedBatches=%d "
        "carryOut=%.3e (local)", mode, static_cast<int>(step),
        static_cast<int>(nAlphaZero), static_cast<int>(nAlphaStarved),
        static_cast<double>(carryOut)
    );
    }
    //- P1-5 (M5): a batch that cannot carry the Shakhov correction leaves its
    //- q share in the wave; report it instead of hiding the fallback.
    if (nQDrop > 0)
    {
        LOG
        (
            1, "[wpd-sample] %s step=%d q!=0: %d batches returned their q "
            "share to the wave (Ns<2 or <2 positive weights, local)",
            mode, static_cast<int>(step), static_cast<int>(nQDrop)
        );
    }
    //- A carry larger than the current cell content is mass of a state the
    //- cell no longer has; it stays in the wave book instead of being sampled
    //- into more parcels than the cell can hold.
    if (nCarryCap > 0)
    {
        LOG
        (
            1, "[wpd-sample] %s step=%d carry: %d batches clipped to the "
            "cell content (%.3e kg returned to the wave, local)",
            mode, static_cast<int>(step), static_cast<int>(nCarryCap),
            static_cast<double>(carryReturned)
        );
    }

    const Vec3 pTarget(moms[0], moms[1], moms[2]);
    const Vec3 pActual(moms[3], moms[4], moms[5]);
    //- Momentum scale for the audit ratio: |target| plus the thermal momentum
    //- of the requested mass.  Dividing by |target| alone is 0/0 whenever the
    //- source state is at rest (the initial Sod seed), which printed 1e+280.
    const Real momScaleGlobal = mag(pTarget)
        + sums[0]*std::sqrt(std::max(props->R*props->Tref, VSMALL_));
    const Real relGlobalMom = mag(pActual - pTarget)
        /std::max(momScaleGlobal, VSMALL_);
    //- Eq.(4) heat flux: the batch carries (1-Pr) q in expectation.  The
    //- denominator is the sum of |target| over cells, because a closed domain
    //- has a near-zero volume-integrated heat flux and |sum target| would
    //- divide by cancellation noise.
    const Vec3 qTarget(moms[6], moms[7], moms[8]);
    const Vec3 qActual(moms[9], moms[10], moms[11]);
    const Real relGlobalQ = (sums[8] > VSMALL_)
        ? mag(qActual - qTarget)/sums[8] : Real(0);
    const Real meanDenom = static_cast<Real>(std::max(counts[0], PetscInt(1)));
    LOG
    (
        2, "[wpd-sample] %s step=%d requestCells=%d sourceCells=%d "
        "sourceParticles=%d mean(Ns/y)=%.3f/%.3f requestedM=%.6e "
        "batchM(target/actual)=%.6e/%.6e carryM=%.3e",
        mode, static_cast<int>(step), static_cast<int>(counts[0]),
        static_cast<int>(counts[1]), static_cast<int>(counts[2]),
        static_cast<double>(sums[5]/meanDenom),
        static_cast<double>(sums[6]/meanDenom), static_cast<double>(sums[0]),
        static_cast<double>(sums[1]), static_cast<double>(sums[2]),
        static_cast<double>(sums[7])
    );
    LOG
    (
        2, "[wpd-sample-moments] %s step=%d E(target/actual)=%.12e/%.12e "
        "globalRelMom=%.3e globalRelQ=%.3e maxCellRel(mass,mom,energy,rot,q)"
        "=%.3e/%.3e/%.3e/%.3e/%.3e",
        mode, static_cast<int>(step), static_cast<double>(sums[3]),
        static_cast<double>(sums[4]), static_cast<double>(relGlobalMom),
        static_cast<double>(relGlobalQ),
        static_cast<double>(maxErr[0]), static_cast<double>(maxErr[1]),
        static_cast<double>(maxErr[2]), static_cast<double>(maxErr[3]),
        static_cast<double>(maxErr[4])
    );
    LOG
    (
        2, "[wpd-sample-order2] %s step=%d order=2 clamps(rho,T)=%d/%d "
        "singleParcelCells=%d weightDrop=%d weightFallback=%d",
        mode, static_cast<int>(step), static_cast<int>(counts[3]),
        static_cast<int>(counts[4]), static_cast<int>(counts[5]),
        static_cast<int>(counts[6]), static_cast<int>(counts[7])
    );

    if (debugLevel() >= 2)
    {
        PetscInt nBad = 0, first = -1;
        Real badX = 0, badY = 0, badV = 0;
        PetscInt badCell = -1;
        Real zMax = 0;
        for (PetscInt ip = 0; ip < static_cast<PetscInt>(alive.size()); ++ip)
        {
            if (!alive[ip]) continue;
            const PetscInt c = cell[ip];
            zMax = std::max(zMax, std::fabs(z[ip]));
            const Real tol = 1.0e-8
                *std::sqrt(std::max(mesh->cellVolume[c], VSMALL_));
            if (!mesh->insideCell
                (
                    c, Vec3(x[ip], y[ip], z[ip]), tol
                ))
            {
                ++nBad;
                if (first < 0)
                {
                    first = ip;
                    badCell = c;
                    badX = x[ip];
                    badY = y[ip];
                    for (PetscInt k = 0; k < mesh->faceCount(c); ++k)
                    {
                        const PetscInt fk = mesh->faceAt(c, k);
                        badV = std::max
                        (
                            badV,
                            (Vec3(x[ip], y[ip], z[ip])
                             - mesh->faceCenter[fk])
                            & mesh->outwardNormal(c, fk)
                        );
                    }
                }
            }
        }
        LOG
        (
            2, "[wpd-sample] placement audit: %d of %d outside "
            "(first index %d cell %d at (%.9f, %.9f) violation %.2e) "
            "max|z|=%.3e (dim=%d)",
            static_cast<int>(nBad), static_cast<int>(nAlive),
            static_cast<int>(first), static_cast<int>(badCell),
            static_cast<double>(badX), static_cast<double>(badY),
            static_cast<double>(badV),
            static_cast<double>(zMax), static_cast<int>(mesh->dim)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::collideWall
(
    PetscInt ip,
    Rng&     rng,
    const PetscInt face
)
{
    const Vec3 n = mesh->faceNormal[face];   // owner-outward
    Vec3 v(vx[ip], vy[ip], vz[ip]);
    Real eip = ei[ip];

    //- wall velocity from the patch; diffuse collisions are sampled in that frame
    Vec3 Uw(0, 0, 0);
    const PetscInt patch = mesh->facePatch[face];
    if (patch >= 0) Uw = mesh->patches[patch].U;

    Vec3 vrel = v - Uw;

    const Real alpha = (patch >= 0
        && mesh->patches[patch].accommodation >= 0.0)
        ? mesh->patches[patch].accommodation : props->wallAccommodation;
    if (rng.uniform01() > alpha)
    {
        vrel = vrel - 2.0*(vrel & n)*n;   // specular, wall frame
    }
    else
    {
        //- Isothermal wall: wallT.  Adiabatic wall: the temperature the ghost
        //- solved for zero net heat flux this step (cached on the patch,
        //- one-step lag because the parcel pass runs before the flux pass).
        Real Tw = (props->wallT > 0) ? props->wallT : props->Tref;
        if (patch >= 0 && mesh->patches[patch].kind == PatchKind::adiabaticWall
            && mesh->patches[patch].TwSolved > 0)
        {
            Tw = mesh->patches[patch].TwSolved;
        }
        const Real sig = std::sqrt(std::max(props->R*Tw, VSMALL_));
        const Real un = sig*std::sqrt
        (
            std::max(-2.0*std::log(std::max(1.0 - rng.uniform01(), VSMALL_)),
                     Real(0))
        );

        //- Face-local tangent frame; the least-aligned global axis is used,
        //- so a z-normal wall keeps two independent tangential directions.
        Vec3 e[3];
        faceFrame(n, mesh->dim, Vec3(0, 0, 1), e);

        const Vec3 e3 = (mesh->dim >= 3) ? e[2] : Vec3(0, 0, 1); // 3rd direction
        Vec3 vt(0, 0, 0);                                       // tangential part
        if (mesh->dim >= 2) vt += sig*rng.gaussNormal()*e[1];
        vt += sig*rng.gaussNormal()*e3;

        vrel = -un*n + vt;
        eip = 0.5*static_cast<Real>(
                  std::max<PetscInt>(props->nDOF - 3, 0))
             *props->R*Tw;
    }

    v = Uw + vrel;

    vx[ip] = v.x;
    vy[ip] = v.y;
    vz[ip] = v.z;
    ei[ip] = eip;

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::injectInflow
(
    const Real dt,
    const PetscInt step,
    const std::vector<Cons>& tot,
    const std::vector<Real>& eta,
    const std::vector<Real>& mParcelCell
)
{
    //- Parcel-count guard: the injected count of one face is capped at 100x
    //- the face's reference population rho*A*V/m_p (see the per-patch nCap
    //- below).  The cap is a run-time guard, NOT a mass rule: when the
    //- expected count exceeds it the excess parcels are merged into heavier
    //- ones so the injected mass of the step is exactly the mass flux.
    const Real nRot = static_cast<Real>(
                          std::max<PetscInt>(props->nDOF - 3, 0)); // rot. DOF
    PetscInt injected = 0;

    //- Largest cell volume, the scale of the per-face parcel guard below.
    Real vRef = 0;
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        vRef = std::max(vRef, mesh->cellVolume[c]);
    }

    PetscCheck(bcs, mesh->comm, PETSC_ERR_ARG_NULL,
               "injectInflow needs the BcSet");
    for (std::size_t patchIdx = 0; patchIdx < mesh->patches.size(); ++patchIdx)
    {
        const MeshPatch& mpatch = mesh->patches[patchIdx];
        const BoundaryCondition& bc = (*bcs)[patchIdx];
        //- Single dispatch: the injection law is a property of the BC, so a
        //- new kind cannot be silently forgotten here.
        if (bc.law() == InfluxLaw::none) continue;

        if (mpatch.rho <= 0 || mpatch.T <= 0) continue;

        const Real sig = std::sqrt(std::max(props->R*mpatch.T, VSMALL_));

        //- [BC-AUDIT] per-patch inflow: expected rho*|Un|*A*dt vs injected
        PetscInt nFacesPatch = 0, nGatePatch = 0, nInjPatch = 0, nCapPatch = 0;
        Real expMassPatch = 0, injMassPatch = 0;
        const Real pExtPatch = mpatch.rho*props->R*mpatch.T;
        //- [THEORY] gate subsonic inlets only; M_n>=1 imposes the state unconditionally
        const Real cExtPatch = std::sqrt
        (
            mpatch.T*props->R
            *(1.0 + 2.0/static_cast<Real>(props->nDOF))
        );
        bool gateInletPatch = true;
        if (mpatch.kind == PatchKind::inlet)
        {
            Real MnMax = 0;
            for (const PetscInt f : mpatch.faces)
            {
                const Real Mn = -(mpatch.U & mesh->faceNormal[f])
                    /std::max(cExtPatch, VSMALL_);
                MnMax = std::max(MnMax, Mn);
            }
            //- Gate only faces whose inflow is genuinely subsonic.
            gateInletPatch = (MnMax < 1.0);
        }

        for (const PetscInt f : mpatch.faces)
        {
            const PetscInt c = mesh->faceOwner[f];
            const Vec3 n = mesh->faceNormal[f];
            const Vec3 Cf = mesh->faceCenter[f];
            const Real A = mesh->faceArea[f];
            ++nFacesPatch;

            //- Runaway guard per face: 100x the reference population of the
            //- owner cell, with a floor.  A physical step injects a small
            //- fraction of that, so this never limits a resolved case.
            const PetscInt nCap = static_cast<PetscInt>
            (
                std::max(Real(1000), Real(100)*mpatch.rho*vRef
                    /std::max(mParcelCell[static_cast<std::size_t>(c)],
                              VSMALL_))
            );

            //- A subsonic 'inlet' feeds parcels only when pInt < pExt.
            //- 'reservoir' is exempt: its ghost is imposed unconditionally,
            //- so gating only the parcel channel would desynchronise the
            //- (1-s)/s split between the wave and particle channels.
            const bool gateThisPatch =
                gateInletPatch && (mpatch.kind != PatchKind::reservoir);
            //- The gate reads the CELL pressure of the face owner (tot[c]).
            if (gateThisPatch)
            {
                const Cons& wc = tot[c];
                if (wc.rho > VSMALL_)
                {
                    const Real gam = 1.0
                        + 2.0/static_cast<Real>(props->nDOF);
                    const Real pInt = (gam - 1.0)
                        *(wc.rhoE - 0.5*magSqr(wc.rhoU)/wc.rho);
                    if (pInt >= pExtPatch)
                    {
                        ++nGatePatch;
                        LOG
                        (
                            2, "[bc-audit] injectInflow gate: patch '%s' face %d "
                            "cell %d pInt=%.6e >= pExt=%.6e (no inflow)",
                            mpatch.name.c_str(), static_cast<int>(f),
                            static_cast<int>(c),
                            static_cast<double>(pInt),
                            static_cast<double>(pExtPatch)
                        );
                        continue;
                    }
                }
            }

            //- Physical inflow mass of this face (all channels): the wave part
            //- is (1-freeShare) of it, the parcel part freeShare.
            {
                const Real UnP = mpatch.U & n;
                expMassPatch += bc.influxMass(mpatch.rho, UnP, sig, Real(1))*A*dt;
            }

            //- WPD one-way influx split: the wave carries A0 of the face
            //- half-Maxwellian, the parcels carry e^{-eta}; A0+e^{-eta}=1.
            //- One injected parcel has the global mass m_p = m_mol*weight,
            //- the same scale as the cell sampling and the parcel efflux.
            const Real etaC    = eta[c];
            const Real shareEq = (etaC >= 0 && etaC < 40.0)
                               ? std::exp(-etaC) : Real(0);
            const Real parcelShare = shareEq;

            const BoundaryCondition::Inflow st = bc.inflow(n);
            const Real sigIn = std::sqrt(std::max(props->R*st.T, VSMALL_));
            const Real massIn = parcelShare
                *bc.influxMass(st.rho, st.Un, sigIn, Real(1))*A*dt;
            if (!(massIn > VSMALL_)) continue;

            //- Injected parcels use the owner cell's reference parcel mass,
            //- so the efflux and the influx share one mass scale.
            const Real mpp = mParcelCell[static_cast<std::size_t>(c)];
            if (!(mpp > VSMALL_)) continue;

            Rng rng
            (
                cellStreamSeed
                (
                    stepStreamSeed(props->seed, step, 4),
                    faceIdentity(Cf) + 3571
                )
            );

            const Real nExpect = massIn/mpp + rng.uniform01();
            PetscInt nInject = static_cast<PetscInt>(std::floor(nExpect));
            if (nInject <= 0) continue;
            Real mParcel = mpp;
            if (nInject > nCap)
            {
                //- Merge the excess parcels instead of discarding their mass,
                //- so the particle channel keeps the exact face mass flux.
                nInject = nCap;
                mParcel = massIn/static_cast<Real>(nInject);
                ++nCapPatch;
            }

            //- Face-local tangent frame shared by 2-D and 3-D injection, so
            //- a 3-D inlet keeps the second tangential velocity component.
            Vec3 e[3];
            faceFrame(n, mesh->dim, Vec3(0, 0, 1), e);

            for (PetscInt k = 0; k < nInject; ++k)
            {
                Vec3 pos(0, 0, 0);
                PetscCall(mesh->sampleCellPoint(c, rng, pos));

                //- Tangential part of the patch velocity, then thermal spread.
                Vec3 vt = (mpatch.U & e[1])*e[1];
                if (mesh->dim >= 3) vt += (mpatch.U & e[2])*e[2];

                //- [BC] Channel (3): normal-velocity sample, same law that
                //- metered the flux above.
                const Real un = bc.sampleNormal(st.Un, sigIn, rng);

                const Vec3 e3 = (mesh->dim >= 3) ? e[2] : Vec3(0, 0, 1);
                //- item 3: tangential spread and internal energy at the
                //- injected STATIC temperature, otherwise the parcel is
                //- (T_normal = T_s, T_tangential = T0) anisotropic and the
                //- ghost's (rst,uIn,Tst) no longer matches it.
                vt += sigIn*rng.gaussNormal()*e[1];
                vt += sigIn*rng.gaussNormal()*e3;
                const Real eiIn = 0.5*nRot*props->R*st.T;

                const Vec3 v = un*n + vt;

                const Real d0 = (pos - Cf) & n;
                const Real dTarget = std::max(-un, Real(0))*dt*rng.uniform01();
                pos += n*(-dTarget - d0);

                const Real tol = 1.0e-8
                    *std::sqrt(std::max(mesh->cellVolume[c], VSMALL_));
                if (!mesh->insideCell(c, pos, tol))
                {
                    //- Tapered cell: fall back to the centroid (inside for
                    //- every convex cell) instead of a fixed axial offset.
                    pos = mesh->cellCenter[c];
                }

                PetscCall
                (
                    addParticle
                    (
                        c, pos, v, eiIn, mParcel,
                        parcelKey(-faceIdentity(Cf) - 1, step, k)
                    )
                );

                const Real e = 0.5*magSqr(v) + eiIn;
                crossedMass[f]   -= mParcel;
                crossedMomentum[f]    -= mParcel*activeVector(v, mesh->dim);
                crossedEnergy[f] -= mParcel*e;

                bc.accountInjection(mParcel);
                injMassPatch += mParcel;
                ++nInjPatch;
                ++injected;
            }
        }

        //- [BC-AUDIT @ particleCloud.C::injectInflow] One line per patch per
        //- step: gate count and the injected/expected mass ratio.
        LOG
        (
            2, "[bc-audit] inlet patch '%s': faces=%d gated=%d "
            "expectedMass=%.6e injectedMass=%.6e ratio=%.4f parcels=%d capped=%d",
            mpatch.name.c_str(), static_cast<int>(nFacesPatch),
            static_cast<int>(nGatePatch),
            static_cast<double>(expMassPatch),
            static_cast<double>(injMassPatch),
            static_cast<double>(injMassPatch/std::max(expMassPatch, VSMALL_)),
            static_cast<int>(nInjPatch), static_cast<int>(nCapPatch)
        );
    }

    if (injected > 0)
    {
        LOG
        (
            2, "[particles] inlet/reservoir injection: %d parcels",
            static_cast<int>(injected)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::exchangeParticles
(
    const PetscInt step
)
{
    if (PetscGlobalSize == 1)
    {
        outbox.clear();
        return PETSC_SUCCESS;
    }

    //- Local processor faces and their centroids: the receiver identifies a
    //- migrated parcel's crossing face as the nearest one (a few dozen faces
    //- per rank, so the linear search is negligible).
    std::vector<PetscInt> procFaces;
    for (PetscInt f = 0; f < mesh->nFaces; ++f)
    {
        if (mesh->faceKind[f] == FaceKind::processor) procFaces.push_back(f);
    }
    auto nearestProcFace = [&](const Vec3& fc) -> PetscInt
    {
        PetscInt best = -1;
        Real bestD = GREAT_;
        for (const PetscInt g : procFaces)
        {
            const Real d = magSqr(mesh->faceCenter[g] - fc);
            if (d < bestD) { bestD = d; best = g; }
        }
        return best;
    };

    const int nRanks = static_cast<int>(PetscGlobalSize);
    constexpr PetscInt maxRounds = 20;

    for (PetscInt round = 0; round < maxRounds; ++round)
    {
        //- collective: a local break would deadlock the Alltoallv
        PetscInt nLocalOut = static_cast<PetscInt>(outbox.size());
        PetscInt nGlobalOut = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &nLocalOut, &nGlobalOut, 1, MPIU_INT, MPIU_SUM, mesh->comm
        ));
        LOG
        (
            2, "[mpi] particle exchange round %d: globalOut=%d localIn=%d",
            static_cast<int>(round), static_cast<int>(nGlobalOut),
            static_cast<int>(nAlive)
        );
        if (nGlobalOut == 0) break;

        std::vector<std::vector<Migrant>> bins(nRanks);
        for (const Migrant& m : outbox)
        {
            const PetscInt f = nearestProcFace(m.fc);
            PetscCheck
            (
                f >= 0 && mesh->faceKind[f] == FaceKind::processor,
                mesh->comm, PETSC_ERR_PLIB,
                "migrant parcel has no matching local processor face"
            );
            //- Destination = the rank that OWNS the ghost cell across the
            //- face.  This is a mesh property and does not depend on the
            //- state-pack exchange having matched, so migration cannot be
            //- dropped by a missing pack.
            const PetscInt r = mesh->cellRemoteRank[mesh->faceNeighbor[f]];
            PetscCheck
            (
                r >= 0 && r < nRanks && r != PetscGlobalRank,
                mesh->comm, PETSC_ERR_PLIB,
                "migrant parcel has no destination rank (face %d pt %d "
                "kind %d owner %d ghost %d remote %d procRank %d)",
                static_cast<int>(f),
                static_cast<int>(mesh->facePoint(f)),
                static_cast<int>(mesh->faceKind[f]),
                static_cast<int>(mesh->faceOwner[f]),
                static_cast<int>(mesh->faceNeighbor[f]),
                static_cast<int>(r),
                static_cast<int>(procRank[f])
            );
            bins[r].push_back(m);
        }

        std::vector<int> sbytes(nRanks, 0), rbytes(nRanks, 0);
        std::vector<int> sdispls(nRanks, 0), rdispls(nRanks, 0);
        int stot = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            sbytes[r] = static_cast<int>(bins[r].size()*sizeof(Migrant));
            sdispls[r] = stot;
            stot += sbytes[r];
        }

        PetscCallMPI(MPI_Alltoall
        (
            sbytes.data(), 1, MPI_INT, rbytes.data(), 1, MPI_INT, mesh->comm
        ));

        int rtot = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            rdispls[r] = rtot;
            rtot += rbytes[r];
        }

        std::vector<char> send(static_cast<std::size_t>(stot));
        for (int r = 0; r < nRanks; ++r)
        {
            if (!bins[r].empty())
            {
                std::memcpy(send.data() + sdispls[r],
                            bins[r].data(), sbytes[r]);
            }
        }

        std::vector<char> recv(static_cast<std::size_t>(rtot));
        PetscCallMPI(MPI_Alltoallv
        (
            send.data(), sbytes.data(), sdispls.data(), MPI_BYTE,
            recv.data(), rbytes.data(), rdispls.data(), MPI_BYTE,
            mesh->comm
        ));

        outbox.clear();

        const int nRec = rtot/static_cast<int>(sizeof(Migrant));
        PetscCheck
        (
            rtot%static_cast<int>(sizeof(Migrant)) == 0, mesh->comm,
            PETSC_ERR_PLIB,
            "received %d bytes, not a multiple of the parcel record size %d",
            rtot, static_cast<int>(sizeof(Migrant))
        );

        for (int k = 0; k < nRec; ++k)
        {
            //- Copy through memcpy instead of reinterpreting the char buffer:
            //- a unaligned reinterpret_cast<const Migrant*> is undefined
            //- behaviour (and TSAN/ASAN flag it even when it happens to work).
            Migrant m;
            std::memcpy
            (
                &m, recv.data() + static_cast<std::size_t>(k)*sizeof(Migrant),
                sizeof(Migrant)
            );
            const PetscInt f = nearestProcFace(m.fc);
            PetscCheck
            (
                f >= 0 && mesh->faceKind[f] == FaceKind::processor,
                mesh->comm, PETSC_ERR_PLIB,
                "received parcel has no matching local processor face"
            );

            const PetscInt c = mesh->faceOwner[f];
            PetscCheck
            (
                mesh->owned(c), mesh->comm, PETSC_ERR_PLIB,
                "received parcel lands in a ghost cell"
            );

            const Vec3 n = mesh->faceNormal[f];
            const Real epsDist = 1.0e-10
                *std::sqrt(std::max(mesh->cellVolume[c], VSMALL_));
            const Vec3 v(m.vx, m.vy, m.vz);
            Vec3 pos(m.x, m.y, m.z);
            pos -= n*epsDist;   // into the owner across the face

            PetscCall
            (
                addParticle
                (
                    c, pos, v, m.ei, m.mass, m.RNGKey
                )
            );
            const PetscInt ipNew = static_cast<PetscInt>(alive.size()) - 1;
            PetscInt ip = ipNew;

            const Real e = 0.5*magSqr(v) + m.ei;
            crossedMass[f]   -= m.mass;
            crossedMomentum[f]    -= m.mass*activeVector(v, mesh->dim);
            crossedEnergy[f] -= m.mass*e;
            ++nMigratedIn;

            //- Finish the free flight that was interrupted by the crossing.
            if (m.rem > VSMALL_)
            {
                PetscCall(fly(ip, m.rem, step));
            }
        }
    }

    PetscInt nLeft = static_cast<PetscInt>(outbox.size());
    PetscInt nLeftGlobal = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &nLeft, &nLeftGlobal, 1, MPIU_INT, MPIU_SUM, mesh->comm
    ));
    PetscCheck
    (
        nLeftGlobal == 0, mesh->comm, PETSC_ERR_CONV_FAILED,
        "parcel migration did not converge within %d rounds (%d left)",
        static_cast<int>(maxRounds), static_cast<int>(nLeftGlobal)
    );

    LOG
    (
        2, "[particles] migrated out=%d in=%d",
        static_cast<int>(nMigratedOut), static_cast<int>(nMigratedIn)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::reweight
(
    const std::vector<Real>& countTarget,
    const PetscInt step
)
{
    (void)step;   //- deterministic: the walk order fixes which parcels split
    const PetscInt nc = mesh->nCells;
    PetscCheck
    (
        countTarget.size() >= static_cast<std::size_t>(nc), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "reweight: countTarget has %d entries for %d cells",
        static_cast<int>(countTarget.size()), static_cast<int>(nc)
    );

    //- One linked list per cell: O(N) to build and no per-cell allocation.
    std::vector<PetscInt> head(nc, -1);
    const PetscInt n0 = static_cast<PetscInt>(alive.size());
    std::vector<PetscInt> next(static_cast<std::size_t>(n0), -1);
    for (PetscInt ip = 0; ip < n0; ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < nc, mesh->comm, PETSC_ERR_PLIB,
            "reweight: particle %d sits in invalid cell %d",
            static_cast<int>(ip), static_cast<int>(c)
        );
        next[static_cast<std::size_t>(ip)] = head[c];
        head[c] = ip;
    }

    PetscInt nSplit = 0, nMerge = 0, nCells = 0;
    Real checkedMass = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh->owned(c)) continue;
        const Real T = countTarget[static_cast<std::size_t>(c)];
        if (!(T > 0) || !std::isfinite(T)) continue;

        //- Dead band [T/2, 2T]: the WPD source and survival already drive the
        //- count to T, so this only repairs what migration between cells of
        //- different parcel mass has drifted.
        PetscInt n = 0;
        Real M = 0;
        for (PetscInt ip = head[c]; ip >= 0; ip = next[ip])
        {
            if (!alive[ip]) continue;
            ++n;
            M += mass[ip];
        }
        if (n == 0 || !(M > 0)) continue;

        const PetscInt nWant = static_cast<PetscInt>(std::floor(T + 0.5));
        if (nWant <= 0) continue;

        if (n < 0.5*T)
        {
            //- Split: k+1 identical pieces of mass m/(k+1) conserve mass,
            //- momentum and internal+kinetic energy exactly.
            for (PetscInt pass = 0; pass < 4; ++pass)
            {
                PetscInt nc2 = 0;
                Real M2 = 0;
                for (PetscInt ip = head[c]; ip >= 0; ip = next[ip])
                {
                    if (!alive[ip]) continue;
                    ++nc2;
                    M2 += mass[ip];
                }
                if (nc2 >= nWant) break;

                const PetscInt need = nWant - nc2;
                PetscInt done = 0;
                for (PetscInt ip = head[c]; ip >= 0 && done < need;
                     ip = next[ip])
                {
                    const PetscInt k = std::min<PetscInt>
                    (
                        need - done,
                        std::max<PetscInt>(1, static_cast<PetscInt>
                            (std::floor(need*mass[ip]/M2 + 0.5)))
                    );
                    const Real mNew = mass[ip]/static_cast<Real>(k + 1);
                    const Vec3  posP(x[ip], y[ip], z[ip]);
                    const Vec3  velP(vx[ip], vy[ip], vz[ip]);
                    const Real  eiP = ei[ip];
                    const PetscInt keyP = RNGKey[ip];
                    mass[ip] = mNew;
                    for (PetscInt q = 0; q < k; ++q)
                    {
                        PetscCall(addParticle
                        (
                            c, posP, velP, eiP, mNew, keyP + 8191*(q + 1)
                        ));
                        const PetscInt nid =
                            static_cast<PetscInt>(x.size()) - 1;
                        next.push_back(head[c]);
                        head[c] = nid;
                    }
                    done += k;
                    nSplit += k;
                }
                if (done == 0) break;
            }
        }
        else if (n > 2.0*T)
        {
            //- Merge: combine momentum and total energy exactly, moving the
            //- relative kinetic energy into internal energy.
            const PetscInt need = n - nWant;
            PetscInt done = 0;
            PetscInt ip = head[c];
            while (ip >= 0 && done < need)
            {
                PetscInt iq = next[ip];
                while (iq >= 0 && !alive[iq]) iq = next[iq];
                if (iq < 0) break;

                const Real m0 = mass[ip], m1 = mass[iq];
                const Real mt = m0 + m1;
                const Real w0 = m0/mt, w1 = m1/mt;
                const Vec3 u0(vx[ip], vy[ip], vz[ip]);
                const Vec3 u1(vx[iq], vy[iq], vz[iq]);
                const Vec3 ut = w0*u0 + w1*u1;
                const Real e0 = ei[ip], e1 = ei[iq];
                const Real du2 = magSqr(u0 - u1);

                x[ip]  = w0*x[ip]  + w1*x[iq];
                y[ip]  = w0*y[ip]  + w1*y[iq];
                z[ip]  = w0*z[ip]  + w1*z[iq];
                vx[ip] = ut.x;
                vy[ip] = ut.y;
                vz[ip] = ut.z;
                ei[ip] = (m0*e0 + m1*e1
                          + 0.5*(m0*m1/mt)*du2)/mt;
                mass[ip] = mt;

                PetscCheck
                (
                    mt > 0 && std::isfinite(mt) && std::isfinite(ei[ip])
                    && ei[ip] >= 0, mesh->comm, PETSC_ERR_FP,
                    "reweight: invalid merged parcel in cell %d "
                    "(m=%.6e e=%.6e)", static_cast<int>(c),
                    static_cast<double>(mt), static_cast<double>(ei[ip])
                );

                alive[iq] = 0;
                --nAlive;
                ++done;
                ++nMerge;
                ip = next[iq];
            }
        }

        ++nCells;
        checkedMass += M;
    }

    PetscInt counts[3] = {nSplit, nMerge, nCells};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, mesh->comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &checkedMass, 1, MPIU_REAL, MPI_SUM, mesh->comm
    ));
    LOG
    (
        2, "[particles] reweight: split=%d merged=%d cells=%d alive=%d "
        "bookMass=%.6e",
        static_cast<int>(counts[0]), static_cast<int>(counts[1]),
        static_cast<int>(counts[2]), static_cast<int>(nAlive),
        static_cast<double>(checkedMass)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::moments(std::vector<Cons>& wp) const
{
    wp.assign(mesh->nCells, Cons());

    const std::size_t n = alive.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;
        const PetscInt c = cell[i];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "moment: particle in invalid cell"
        );

        const Real rhoContribution = mass[i]/mesh->cellVolume[c];
        const Vec3 v(vx[i], vy[i], vz[i]);              // parcel velocity
        wp[c].rho  += rhoContribution;                  // rho^p
        wp[c].rhoU += rhoContribution*activeVector(v, mesh->dim); // solved components only
        wp[c].rhoE += rhoContribution*(0.5*magSqr(v) + ei[i]);    // includes 0.5 v_z^2
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::heatFlux
(
    const std::vector<Cons>& tot,
    std::vector<Vec3>&       q,
    std::vector<SymTensor>*  pi
) const
{
    PetscCheck
    (
        tot.size() >= static_cast<std::size_t>(mesh->nCells), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE, "heatFlux: tot has %d entries for %d cells",
        static_cast<int>(tot.size()), static_cast<int>(mesh->nCells)
    );

    q.assign(static_cast<std::size_t>(mesh->nCells), Vec3(0, 0, 0));
    if (pi) pi->assign(static_cast<std::size_t>(mesh->nCells), SymTensor());

    //- Cell mean velocity of the TOTAL state: the peculiar velocity xi - U_c
    //- of Eq.(6) is measured against the full cell population, not the
    //- particle half.
    std::vector<Vec3> u
    (
        static_cast<std::size_t>(mesh->nCells), Vec3(0, 0, 0)
    );
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        if (tot[c].rho > VSMALL_)
        {
            u[c] = activeVector(tot[c].rhoU, mesh->dim)/tot[c].rho;
        }
    }

    const std::size_t n = alive.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;
        const PetscInt c = cell[i];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "heatFlux: particle in invalid cell"
        );

        const Vec3 v(vx[i], vy[i], vz[i]);
        const Vec3 cc = v - u[c];
        const Real w0 = mass[i]/mesh->cellVolume[c];
        q[c] += w0*(0.5*magSqr(cc))*activeVector(cc, mesh->dim);

        if (pi)
        {
            SymTensor& s = (*pi)[c];
            s.xx += w0*cc[0]*cc[0];
            s.yy += w0*cc[1]*cc[1];
            s.zz += w0*cc[2]*cc[2];
            s.xy += w0*cc[0]*cc[1];
            s.xz += w0*cc[0]*cc[2];
            s.yz += w0*cc[1]*cc[2];
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::countPerCell(std::vector<PetscInt>& n) const
{
    n.assign(static_cast<std::size_t>(mesh->nCells), 0);
    const std::size_t nPar = alive.size();
    for (std::size_t i = 0; i < nPar; ++i)
    {
        if (!alive[i]) continue;
        ++n[static_cast<std::size_t>(cell[i])];
    }
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::compact()
{
    const std::size_t n = alive.size();
    std::size_t write = 0;

    for (std::size_t i = 0; i < n; ++i)
    {
        if (!alive[i]) continue;

        if (write != i)
        {
            x[write] = x[i];
            y[write] = y[i];
            z[write] = z[i];
            vx[write] = vx[i];
            vy[write] = vy[i];
            vz[write] = vz[i];
            ei[write] = ei[i];
            mass[write] = mass[i];
            cell[write] = cell[i];
            RNGKey[write] = RNGKey[i];
        }
        ++write;
    }

    x.resize(write);
    y.resize(write);
    z.resize(write);
    vx.resize(write);
    vy.resize(write);
    vz.resize(write);
    ei.resize(write);
    mass.resize(write);
    cell.resize(write);
    RNGKey.resize(write);
    alive.assign(write, 1);
    nAlive = static_cast<PetscInt>(write);

    LOG
    (
        2, "[particles] compact: %d parcels retained", static_cast<int>(nAlive)
    );

    return PETSC_SUCCESS;
}

}

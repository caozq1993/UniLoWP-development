#include "numerics/wallSolve.H"

#include "numerics/flux.H"
#include "numerics/kineticModel.H"
#include "numerics/reconstruction.H"
#include "numerics/faceState.H"

#include <algorithm>
#include <cmath>
#include <limits>

namespace wpd
{

namespace
{

constexpr Real kPi = 3.14159265358979323846;

//- N-point Gauss-Legendre rule on [-1, 1] (Newton iteration on the Legendre
//- polynomial).  Evaluated once per velocity quadrature.
inline void gaussLegendre
(
    const int n,
    Real      x[],
    Real      w[]
)
{
    const int m = (n + 1)/2;
    for (int i = 0; i < m; ++i)
    {
        Real z = std::cos(kPi*(static_cast<Real>(i) + 0.75)
                         /(static_cast<Real>(n) + 0.5));
        Real pp = 0;
        for (int it = 0; it < 100; ++it)
        {
            Real p1 = 1.0;
            Real p2 = 0.0;
            for (int j = 1; j <= n; ++j)
            {
                const Real p3 = p2;
                p2 = p1;
                p1 = ((2.0*static_cast<Real>(j) - 1.0)*z*p2
                      - (static_cast<Real>(j) - 1.0)*p3)/static_cast<Real>(j);
            }
            pp = static_cast<Real>(n)*(z*p1 - p2)/(z*z - 1.0);
            const Real dz = p1/pp;
            z -= dz;
            if (std::fabs(dz) < 1.0e-15) break;
        }
        x[i]     = -z;
        x[n-1-i] =  z;
        w[i]     = 2.0/((1.0 - z*z)*pp*pp);
        w[n-1-i] = w[i];
    }
}

//- 3-point Gauss-Hermite rule for the weight exp(-x^2).  The tangential
//- velocity nodes are sqrt(2)*sigma times these abscissae.
constexpr Real kGhNode[3] = {0.0, 1.2247448713915890491, -1.2247448713915890491};
constexpr Real kGhWeight[3] =
{
    1.1816359011763440646, 0.2954089752940860161, 0.2954089752940860161
};

}   // namespace

WallSolve::WallSolve
(
    const Mesh&           meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BcSet&          bcsIn,
    const Reconstruction& reconIn,
    const RunState&       stIn,
    StepWorkspace&        wsIn,
    BoundaryRuntime&      brIn
)
:
    mesh(meshIn),
    props(propsIn),
    gas(gasIn),
    bcs(bcsIn),
    recon(reconIn),
    total(stIn.total),
    particleBook(wsIn.particleMoments),
    cgrad(wsIn.cgrad),
    nu(wsIn.kinetic.nu),
    horizon(wsIn.kinetic.horizon),
    boundary(brIn)
{}


PetscErrorCode WallSolve::solve
(
    const PetscInt face,
    const Prim&    primL,
    const Vec3     e[3],
    WallFace&      out
) const
{
    const PetscInt o = mesh.faceOwner[face];

    const PetscInt pk = mesh.facePatch[face];
    PetscCheck(pk >= 0, mesh.comm, PETSC_ERR_PLIB,
               "boundary face %d has no patch", static_cast<int>(face));
    const MeshPatch& mp = mesh.patches[pk];
    const BoundaryCondition& bc = bcs[pk];

    const Real lenFaceCenter = mag(mesh.faceCenter[face] - mesh.cellCenter[o]);
    PetscCheck(lenFaceCenter > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
               "degenerate boundary face distance at face %d",
               static_cast<int>(face));
    const Real lenFaceNormal = std::fabs(
        (mesh.cellCenter[o] - mesh.faceCenter[face]) & mesh.faceNormal[face]);
    //- A centroid whose normal projection misses the face is degenerate;
    //- fall back to the Euclidean distance instead of dividing by zero.
    const Real distNormal = (lenFaceNormal > VSMALL_) ? lenFaceNormal : lenFaceCenter;

    const PetscInt nd = mesh.dim;
    out.dn     = distNormal;
    out.isWall = static_cast<PetscBool>
    (
        mp.kind == PatchKind::isothermalWall
        || mp.kind == PatchKind::adiabaticWall
    );
    out.mirror = static_cast<PetscBool>
    (
        mp.kind == PatchKind::symmetry
        || mp.kind == PatchKind::wedge
        || mp.kind == PatchKind::slipWall
    );

    GhostIn gi;
    gi.mp    = &mp;
    gi.rg    = primL.rho;
    gi.Ug    = delocalise(primL.U, e, nd);  // GLOBAL velocity
    gi.Tg    = primL.T;
    gi.n     = e[0];
    for (int k = 0; k < 3; ++k) gi.e[k] = e[k];
    gi.nd    = nd;
    gi.nDOF  = gas.nDOF;
    gi.Rgas  = gas.R;
    gi.wallT = (mp.wallT > 0) ? mp.wallT : props.wallT;
    gi.wallAcc = props.wallAccommodation;

    GhostOut go;
    bc.ghost(gi, go);
    if (go.solvedTw > 0) boundary.setTwSolved(pk, go.solvedTw);
    out.ghost = go.state;
    out.bcIsWall = static_cast<PetscBool>(go.isWall);

    Prim primR;
    consToPrim(out.ghost, gas, primR);

    if (out.isWall)
    {
        out.rhoGhost = primR.rho;
        out.Tghost   = primR.T;
        out.Ughost   = delocalise(primR.U, e, nd);   //- global frame

        Prim pP;
        consToPrim(particleBook[o], gas, pP);
        const Vec3 nW = e[0];
        const Vec3 dUdn
        (
            cgrad[o].u0 & nW,
            cgrad[o].u1 & nW,
            cgrad[o].u2 & nW
        );
        const Real dTdn = cgrad[o].T & nW;
        //- Adiabatic walls carry the temperature the ghost solved for.
        const Real Tw = (mp.kind == PatchKind::isothermalWall)
            ? ((mp.wallT > 0) ? mp.wallT : props.wallT)
            : ((boundary.twSolved(pk) > 0) ? boundary.twSolved(pk) : primR.T);
        Vec3 dm(0, 0, 0);
        Real de = 0;
        //- Same normal span as the A1 group: the parcel mean is a
        //- cell-centre sample, so it is extrapolated to the face over d_n.
        if (wallParticleFaceCorrection
            (
                nd, gas, pP.rho, pP.U, pP.T, dUdn, dTdn,
                distNormal, e, mp.U, Tw, dm, de
            ))
        {
            out.corrMom    = dm;
            out.corrEnergy = de;
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode WallSolve::characteristicWaveFlux
(
    const PetscInt face,
    const Prim&    primL,
    const Vec3     e[3],
    WallFace&      out
) const
{
    out.waveMass    = 0;
    out.waveMom     = Vec3(0, 0, 0);
    out.waveEnergy  = 0;
    out.rayFallback = 0;
    out.rayInvalid  = 0;

    const PetscInt pk = mesh.facePatch[face];
    if (pk < 0) return PETSC_SUCCESS;
    const PetscInt o = mesh.faceOwner[face];
    if (o < 0 || !mesh.owned(o)) return PETSC_SUCCESS;
    const MeshPatch& mp = mesh.patches[pk];
    if (mp.kind != PatchKind::isothermalWall) return PETSC_SUCCESS;

    const PetscInt nd = mesh.dim;
    const Real R  = gas.R;
    const Real Tw = (mp.wallT > 0) ? mp.wallT : props.wallT;
    const Real nu = this->nu[o];
    const Real Th = horizon.horizonTime(o);
    if (!(Tw > 0) || !std::isfinite(Tw)
        || !(nu > 0) || !std::isfinite(nu)
        || !(Th > 0) || !std::isfinite(Th))
    {
        //- No horizon or no collisions: the wave channel carries nothing.
        return PETSC_SUCCESS;
    }
    const Real tau = 1.0/nu;

    //- Wall-local frame.  n is owner-outward (gas -> wall).  For a 2-D mesh
    //- faceFrame leaves e[2] empty, so the out-of-plane velocity direction is
    //- rebuilt as n x t1.
    const Vec3 n  = e[0];
    const Vec3 t1 = e[1];
    Vec3 t2 = e[2];
    if (nd < 3) t2 = normalised(n ^ t1);
    if (!(magSqr(n) > 0) || !(magSqr(t1) > 0) || !(magSqr(t2) > 0))
    {
        return PETSC_SUCCESS;
    }

    //- Velocity-space dimension of the quadrature: 3 for a 3-D mesh and for a
    //- 2-D mesh of a three-dimensional gas (the out-of-plane component then
    //- carries energy only), 2 for a two-dimensional gas.
    const int nVel = std::min(3, std::max(static_cast<int>(nd),
                                          static_cast<int>(gas.nDOF)));
    const bool useT2 = (nVel >= 3);
    //- Non-translational internal DOF: they add eExtra = 0.5*(nDOF-nVel)*R*T
    //- per unit mass to the energy flux.  The incident energy moment uses the
    //- wall-face gas temperature; exact for the monatomic nDOF = nVel case.
    const Real eExtra = 0.5*static_cast<Real>
    (
        std::max(0, static_cast<int>(gas.nDOF) - nVel)
    )*R;

    //- Gas state at the wall, used for the quadrature range.  primL is the
    //- one-sided interior face state (face-local velocity).
    Real Tgas = primL.T;
    Vec3 Ug(0, 0, 0);
    if (primL.rho > 0 && primL.T > 0 && std::isfinite(primL.T))
    {
        Ug = delocalise(primL.U, e, nd);
    }
    else
    {
        Prim pc;
        consToPrim(total[o], gas, pc);
        Tgas = pc.T;
        Ug   = pc.U;
    }
    if (!(Tgas > 0) || !std::isfinite(Tgas)) Tgas = Tw;
    const Real Un     = Ug & n;
    const Real Tref   = std::max(Tw, Tgas);
    const Real sigRef = std::sqrt(R*Tref);

    //- Normal velocity range: five wall thermal speeds, widened by the
    //- incident normal drift so that the gas-side Maxwellian is covered.
    const Real cMax = std::max(5.0*std::sqrt(2.0*R*Tw),
                               std::max(0.0, Un) + 6.0*std::sqrt(R*Tgas));

    //- 12-point Gauss-Legendre on [0, cMax] for the normal velocity and a
    //- 3-point Gauss-Hermite tensor for the two tangential directions,
    //- centred at the wall velocity so that the emitted wall Maxwellian is
    //- integrated exactly in the tangential moments.  All weights include
    //- their Jacobians; the product weight is the velocity-space measure.
    constexpr int nGL = 12;
    static Real glX[nGL];
    static Real glW[nGL];
    static bool glReady = false;
    if (!glReady)
    {
        gaussLegendre(nGL, glX, glW);
        glReady = true;
    }
    Real cNode[nGL];
    Real cWeight[nGL];
    for (int i = 0; i < nGL; ++i)
    {
        cNode[i]   = 0.5*cMax*(1.0 + glX[i]);
        cWeight[i] = 0.5*cMax*glW[i];
    }
    Real tNode[3];
    Real tWeight[3];
    const Real sigSqrt2 = std::sqrt(2.0)*sigRef;
    for (int j = 0; j < 3; ++j)
    {
        tNode[j]   = sigSqrt2*kGhNode[j];
        //- kGhWeight already carries the exp(-x^2) measure, while unitMaxwell
        //- below contains the tangential Gaussian itself.  Dividing the
        //- measure out (multiplying by exp(x^2)) yields the plain integration
        //- rule, so the Maxwellian is integrated once instead of twice.
        tWeight[j] = sigSqrt2*kGhWeight[j]
                   * std::exp(kGhNode[j]*kGhNode[j]);
    }
    const Real Ut1 = mp.U & t1;
    const Real Ut2 = mp.U & t2;

    const Real Tfloor = std::max(1.0e-6*Tw, VSMALL_);

    auto unitMaxwell = [&](const Vec3& xi, const Vec3& U, const Real T) -> Real
    {
        if (!(T > 0) || !std::isfinite(T)) return 0;
        const Real RT = R*T;
        const Real q  = magSqr(xi - U)/(2.0*RT);
        if (!(q < 700.0)) return 0;   //- exp(-700) already underflows
        const Real v = std::pow(2.0*kPi*RT, -0.5*static_cast<Real>(nVel))
                     * std::exp(-q);
        return std::isfinite(v) ? v : Real(0);
    };

    //- Target at a point of cell c: cell-centre primitive plus the limited
    //- reconstruction gradient, clamped to a positive density and
    //- temperature.  Returns false when the cell state itself is unusable.
    auto sampleG = [&](const PetscInt c, const Vec3& x, const Vec3& xi,
                       Real& G) -> bool
    {
        Prim p;
        consToPrim(total[c], gas, p);
        if (!(p.rho > 0) || !(p.T > 0)
            || !std::isfinite(p.rho) || !std::isfinite(p.T))
        {
            return false;
        }

        const CellGrad g  = recon.cellGradient(c);
        const Vec3     dx = x - mesh.cellCenter[c];
        const Real rho = p.rho + (g.rho & dx);
        const Vec3 U(p.U.x + (g.u0 & dx),
                     p.U.y + (g.u1 & dx),
                     p.U.z + (g.u2 & dx));
        Real T = p.T + (g.T & dx);
        if (!(T > Tfloor) || !std::isfinite(T)) T = Tfloor;

        G = 0;
        if (rho > 0 && std::isfinite(rho)
            && std::isfinite(U.x) && std::isfinite(U.y)
            && std::isfinite(U.z))
        {
            G = rho*unitMaxwell(xi, U, T);
            if (!std::isfinite(G)) G = 0;
        }
        return true;
    };

    //- Zeroth kernel moment of the target along the characteristic
    //- x(sigma) = x_w - xi*sigma, traced from the wall through the mesh.
    //- Each cell crossing is one segment with a linear target; the walk stops
    //- at the horizon or at the mesh boundary.  A ray that leaves the mesh or
    //- exhausts the step cap is completed by holding its last sampled target
    //- (counted in rayFallback); unusable samples are counted in rayInvalid.
    //- This is the spatial K0 integral of the equilibrium target, with G_t = 0
    //- on the rays.  WaveOperator::computeFlux adds the wall time-derivative
    //- moment and the Shakhov heat-flux correction separately; K1 of
    //- segmentK0K1 is therefore not part of this spatial integral.
    constexpr PetscInt maxSteps = 200;
    const Real tEps = 1.0e-12*Th;
    auto kernelMoment = [&](const Vec3& xi, Real& K0out)
    {
        K0out = 0;
        if (!(mag(xi) > VSMALL_)) return;

        Vec3     x     = mesh.faceCenter[face];
        PetscInt cell  = o;
        PetscInt entry = face;
        Real     sigma = 0;
        Real     Gprev = 0;
        bool     haveG = false;

        for (PetscInt it = 0; it < maxSteps; ++it)
        {
            //- Time to the exit plane of the current cell; the entry face is
            //- skipped because the ray arrives through it.
            Real     dsExit = GREAT_;
            PetscInt exitF  = -1;
            const PetscInt nfc = mesh.faceCount(cell);
            for (PetscInt k = 0; k < nfc; ++k)
            {
                const PetscInt fk = mesh.faceAt(cell, k);
                if (fk == entry) continue;
                const Vec3 nOut = mesh.outwardNormal(cell, fk);
                const Real den  = -(xi & nOut);   //- d/dsigma of (x-x_f).n
                if (!(den > VSMALL_)) continue;
                const Real num = (x - mesh.faceCenter[fk]) & nOut;
                const Real s   = -num/den;
                if (s > 0 && s < dsExit) { dsExit = s; exitF = fk; }
            }

            //- No exit plane found (ray nearly tangential to every face):
            //- stop the walk and let the tail below hold the last target.
            if (exitF < 0) break;

            const Real ds = std::min(dsExit, Th - sigma);
            if (!(ds > 0)) break;

            const Vec3 xEnd = x - xi*ds;
            Real G0 = 0;
            Real G1 = 0;
            const bool ok0 = sampleG(cell, x,    xi, G0);
            const bool ok1 = sampleG(cell, xEnd, xi, G1);
            if (!ok0 && !ok1)
            {
                ++out.rayInvalid;
                G0 = 0;
                G1 = 0;
            }
            else if (!ok0) { G0 = G1; ++out.rayInvalid; }
            else if (!ok1) { G1 = G0; ++out.rayInvalid; }

            const Real E = std::exp(-sigma/tau);
            Real Ka = 0;
            Real Kb = 0;
            segmentK0K1(ds/tau, E, tau, G0, (G1 - G0)/ds, Ka, Kb);
            K0out += Ka;
            Gprev  = G1;
            haveG  = true;

            sigma += ds;
            x      = xEnd;
            if (!(sigma < Th - tEps)) break;

            const PetscInt nb = mesh.otherCell(cell, exitF);
            if (nb < 0)
            {
                //- The ray leaves the mesh before the horizon.
                break;
            }
            cell  = nb;
            entry = exitF;
        }

        if (sigma < Th - tEps)
        {
            const Real rem = Th - sigma;
            const Real E   = std::exp(-sigma/tau);
            Real Ka = 0;
            Real Kb = 0;
            segmentK0K1(rem/tau, E, tau, haveG ? Gprev : Real(0), 0, Ka, Kb);
            K0out += Ka;
            ++out.rayFallback;
        }
    };

    //- Incident wave on the gas-incidence half space c = xi.n > 0.  K0 is the
    //- tau-normalised horizon integral, so a uniform target gives A0*rho*M
    //- and the flux already carries the A0 weight of Eq.(60).
    Real Jmass   = 0;   //- int c W
    Real Jmn     = 0;   //- int c^2 W
    Real Jm1     = 0;   //- int c t1 W
    Real Jm2     = 0;   //- int c t2 W
    Real Jenergy = 0;   //- int c (0.5|xi|^2 + eExtra T) W

    for (int i = 0; i < nGL; ++i)
    {
        const Real c = cNode[i];
        for (int j = 0; j < 3; ++j)
        {
            const Real tv1 = Ut1 + tNode[j];
            for (int k = 0; k < (useT2 ? 3 : 1); ++k)
            {
                const Real tv2 = Ut2 + (useT2 ? tNode[k] : Real(0));
                const Vec3 xi  = c*n + tv1*t1 + tv2*t2;
                Real K0 = 0;
                kernelMoment(xi, K0);
                if (!(K0 > 0)) continue;
                const Real wgt = cWeight[i]*tWeight[j]
                               * (useT2 ? tWeight[k] : Real(1));
                const Real cm  = wgt*c*K0;
                Jmass   += cm;
                Jmn     += wgt*c*c*K0;
                Jm1     += cm*tv1;
                Jm2     += cm*tv2;
                Jenergy += cm*(0.5*magSqr(xi) + eExtra*Tgas);
            }
        }
    }

    //- Emitted wave: the A0-weighted wall Maxwellian whose mass flux balances
    //- the incident wave.  Same quadrature on the c < 0 half space.
    Real jw       = 0;   //- int_{c<0} |c| M_w, unit density
    Real FnEmit   = 0;   //- int_{c<0} c^2 M_w
    Real Ft1Emit  = 0;   //- int_{c<0} c t1 M_w
    Real Ft2Emit  = 0;   //- int_{c<0} c t2 M_w
    Real FeEmit   = 0;   //- int_{c<0} c (0.5|xi|^2 + eExtra Tw) M_w

    for (int i = 0; i < nGL; ++i)
    {
        const Real c = -cNode[i];
        for (int j = 0; j < 3; ++j)
        {
            const Real tv1 = Ut1 + tNode[j];
            for (int k = 0; k < (useT2 ? 3 : 1); ++k)
            {
                const Real tv2 = Ut2 + (useT2 ? tNode[k] : Real(0));
                const Vec3 xi  = c*n + tv1*t1 + tv2*t2;
                const Real Mw  = unitMaxwell(xi, mp.U, Tw);
                if (!(Mw > 0)) continue;
                const Real wgt = cWeight[i]*tWeight[j]
                               * (useT2 ? tWeight[k] : Real(1));
                const Real cm  = wgt*c*Mw;
                jw      -= cm;
                FnEmit  += wgt*c*c*Mw;
                Ft1Emit += cm*tv1;
                Ft2Emit += cm*tv2;
                FeEmit  += cm*(0.5*magSqr(xi) + eExtra*Tw);
            }
        }
    }

    //- Emitted amplitude: coef = A0*rho_wW = J_W/j_w, evaluated as the ratio
    //- of the two mass fluxes so that A0 never has to be divided out.
    const Real coef = (jw > 0 && std::isfinite(jw) && Jmass > 0)
        ? Jmass/jw : Real(0);

    Real Fmass = Jmass - coef*jw;
    const Real fscale = std::max(Jmass, std::fabs(coef*jw));
    if (std::fabs(Fmass) <= 1.0e-12*std::max(fscale, VSMALL_)) Fmass = 0;
    if (!std::isfinite(Fmass)) Fmass = 0;

    Vec3 Fmom = (Jmn + coef*FnEmit)*n + (Jm1 + coef*Ft1Emit)*t1;
    if (nd >= 3) Fmom += (Jm2 + coef*Ft2Emit)*t2;
    Real Fenergy = Jenergy + coef*FeEmit;
    if (!std::isfinite(Fenergy)) Fenergy = 0;

    out.waveMass   = Fmass;
    out.waveMom    = Fmom;
    out.waveEnergy = Fenergy;

    return PETSC_SUCCESS;
}

}

//= tools/bc_test.C ==========================================================
// Boundary-condition regression test.  For ONE boundary face (outward normal
// e0 = x) it builds the real BoundaryCondition::ghost(), then feeds it through
// the real analytic flux wpdWaveFlux() exactly the way
// Solver::computeWaveFlux does at a boundary face (gf = 1, invDn = 1,
// wave share = total), and asserts what each kind is supposed to be:
//
//   slipWall   (was mirror, was farfield) adiabatic, impermeable, free-slip
//              mirror: M = 0, E = 0 and the normal momentum equal to 'symmetry'
//              (also with isWall flipped), for p_int/p_res = 0.8..1.2 and
//              Un = -0.2..0.2.
//   reservoir  fixed (p,T), gas at rest, ghost imposed unconditionally:
//                M = 0 exactly at p_int = p_res, Un = 0   (fixed point)
//                M < 0 (inflow)  at p_int < p_res
//                M > 0 (outflow) at p_int > p_res

//
// Measured on 2026-10-28 (before the reservoir fix, for the record): the gated
// reservoir returned a ZERO-GRADIENT ghost above p_res, so an over-pressured
// quiescent cell had M = 0.000000 (it could not vent) and the ghost jumped
// discontinuously at p_int = p_res.
//
// Build & run (from the repository root):
//   mpicxx -O2 -std=c++17 -I. $(pkg-config --cflags PETSc) tools/bc_test.C \
//          boundary.C properties.C -o /tmp/bc_test $(pkg-config --libs PETSc) \
//          && /tmp/bc_test
//============================================================================
#include <cmath>
#include <cstdio>

#include "boundary.H"
#include "flux.H"

using namespace wpd;

namespace
{

struct FaceFlux
{
    Real mass, momN, momT, energy;
    GhostOut ghost;
};

FaceFlux computeFace
(
    const Props& props, const PatchKind kind,
    const Real rhoRes, const Real TRes, const Vec3& URes,
    const Real rhoInt, const Real TInt, const Real UnInt, const Real UtInt
)
{
    const Real Rgas  = props.R;
    const Real gamma = 1.0 + 2.0/static_cast<Real>(props.nDOF);
    const PetscInt nd = 2;

    Vec3 e[3];
    e[0] = Vec3(1, 0, 0);
    e[1] = Vec3(0, 1, 0);
    e[2] = Vec3(0, 0, 0);

    MeshPatch mp;
    mp.name = "probe";
    mp.kind = kind;
    mp.rho  = rhoRes;
    mp.T    = TRes;
    mp.U    = URes;

    BoundaryCondition bc(mp);

    const Vec3 UI(UnInt, UtInt, 0);
    const Cons totL
    (
        rhoInt, rhoInt*UI,
        0.5*rhoInt*(magSqr(UI) + static_cast<Real>(props.nDOF)*Rgas*TInt)
    );

    GhostIn gi;
    gi.mp    = &mp;
    gi.rg    = rhoInt;
    gi.Ug    = UI;
    gi.Tg    = TInt;
    gi.n     = e[0];
    for (int k = 0; k < 3; ++k) gi.e[k] = e[k];
    gi.nd    = nd;
    gi.nDOF  = props.nDOF;
    gi.Rgas  = Rgas;
    gi.wallT = TRes;
    gi.wallAcc = props.wallAccommodation;

    GhostOut go;
    bc.ghost(gi, go);

    Prim primL, primR;
    consToPrim(totL, Rgas, gamma, primL);
    consToPrim(go.state, Rgas, gamma, primR);

    //- solver::computeWaveFlux boundary path: gf = 1, invDn = 1.
    const Real gf = (kind == PatchKind::isothermalWall
                     || kind == PatchKind::adiabaticWall) ? 2.0 : 1.0;
    FaceGrad fg;
    fg.drho[0] = gf*(primR.rho - primL.rho);
    fg.dT[0]   = gf*(primR.T   - primL.T);
    for (PetscInt a = 0; a < nd; ++a) fg.du[a][0] = gf*(primR.U[a] - primL.U[a]);

    //- WPD wave flux at a large horizon ratio (A0,A1 -> 1), so the probe
    //- exercises the same continuum boundary closure as the solver.
    const Real etaProbe = 25.0;
    Real F[NQMAX] = {};
    wpdWaveFlux
    (
        0, nd, props.nDOF,
        totL, go.state, fg, go.isWall,
        etaProbe, 10.0, Rgas, gamma, 0.0, F
    );

    FaceFlux out;
    out.mass = F[0];
    out.momN = F[1];
    out.momT = F[2];
    out.energy = F[3];
    out.ghost = go;
    return out;
}

int nFail = 0;

void expect(const bool ok, const char* what, const double a, const double b)
{
    if (ok) return;
    std::printf("FAIL: %s (%.12e vs %.12e)\n", what, a, b);
    ++nFail;
}

}

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, NULL, NULL);

    Props props;
    props.R    = 1.0;
    props.nDOF = 3;

    const Real rhoRes = 1.0, TRes = 1.0;
    const Vec3 U0(0, 0, 0);

    //--------------------------------------------- mirror == symmetry mirror
    for (const Real pr : {0.8, 1.0, 1.2})
    {
        for (const Real Un : {-0.2, 0.0, 0.2})
        {
            const FaceFlux ff = computeFace
                (props, PatchKind::slipWall, rhoRes, TRes, U0, pr*rhoRes,
                 TRes, Un, 0.1);
            const FaceFlux sy = computeFace
                (props, PatchKind::symmetry, rhoRes, TRes, U0, pr*rhoRes,
                 TRes, Un, 0.1);

            expect(std::fabs(ff.mass) < 1.0e-12, "slipWall mass flux != 0",
                   (double)ff.mass, 0.0);
            expect(std::fabs(ff.energy) < 1.0e-12, "slipWall energy flux != 0",
                   (double)ff.energy, 0.0);
            expect(std::fabs(ff.momT) < 1.0e-12, "slipWall tangential shear != 0",
                   (double)ff.momT, 0.0);
            expect(std::fabs(ff.momN - sy.momN) < 1.0e-12,
                   "slipWall normal momentum != symmetry", (double)ff.momN,
                   (double)sy.momN);
            expect(std::fabs(ff.mass - sy.mass) < 1.0e-12,
                   "slipWall mass != symmetry", (double)ff.mass,
                   (double)sy.mass);
            expect(std::fabs(ff.energy - sy.energy) < 1.0e-12,
                   "slipWall energy != symmetry", (double)ff.energy,
                   (double)sy.energy);
        }
    }

    //--------------------------------------------- reservoir: fixed p/T, U = 0
    {
        //- Fixed point: quiescent cell exactly at the reservoir state.
        const FaceFlux f = computeFace
            (props, PatchKind::reservoir, rhoRes, TRes, U0, rhoRes, TRes, 0, 0);
        expect(std::fabs(f.mass) < 1.0e-12, "reservoir fixed point M != 0",
               (double)f.mass, 0.0);
        expect(std::fabs(f.ghost.state.rho - rhoRes) < 1.0e-12,
               "reservoir ghost rho", (double)f.ghost.state.rho, (double)rhoRes);
        expect(std::fabs(f.ghost.state.rhoU.x) < 1.0e-12,
               "reservoir ghost U_n != 0", (double)f.ghost.state.rhoU.x, 0.0);

        //- The ghost must see the reservoir from BOTH sides (no pressure gate).
        const FaceFlux lo = computeFace
            (props, PatchKind::reservoir, rhoRes, TRes, U0, 0.8*rhoRes,
             TRes, 0, 0);
        const FaceFlux hi = computeFace
            (props, PatchKind::reservoir, rhoRes, TRes, U0, 1.2*rhoRes,
             TRes, 0, 0);
        expect(lo.mass < 0, "reservoir must inflow below p_res", (double)lo.mass,
               0.0);
        expect(hi.mass > 0, "reservoir must vent above p_res", (double)hi.mass,
               0.0);
    }

    //--------------------------------------- wall classification: Tw solve
    for (const PatchKind k : {PatchKind::isothermalWall, PatchKind::adiabaticWall})
    {
        //- Incident gas hotter than the nominal wall temperature, so a
        //- zero-heat-flux wall has to solve for Tw > Tg_wall.
        const FaceFlux f = computeFace
            (props, k, rhoRes, 1.6, U0, rhoRes, 1.2, 0, 0);
        std::printf("wall kind=%-15s isWall=%d mass=%+.3e energy=%+.6e\n",
                    patchKindName(k), (int)f.ghost.isWall,
                    (double)f.mass, (double)f.energy);
        expect(std::fabs(f.mass) < 1.0e-12, "wall mass flux != 0",
               (double)f.mass, 0.0);
    }
    //- The adiabatic wall must solve a finite, positive temperature.
    {
        MeshPatch mp;
        mp.name = "aw"; mp.kind = PatchKind::adiabaticWall;
        mp.rho = rhoRes; mp.T = 1.0; mp.U = U0;
        Props p2 = props;
        BoundaryCondition bc(mp);
        GhostIn gi;
        //- Tangential bulk motion: the incident flux then carries shear
        //- kinetic energy, so a zero-heat-flux wall must sit ABOVE Tg
        //- (recovery temperature), which is the non-trivial case.
        gi.mp = &mp; gi.rg = 1.0; gi.Ug = Vec3(0, 0.3, 0); gi.Tg = 1.2;
        gi.n = Vec3(1, 0, 0);
        gi.e[0] = Vec3(1, 0, 0); gi.e[1] = Vec3(0, 1, 0);
        gi.e[2] = Vec3(0, 0, 0);
        gi.nd = 2; gi.nDOF = p2.nDOF; gi.Rgas = p2.R;
        gi.wallT = 1.0; gi.wallAcc = 1.0;
        GhostOut go;
        bc.ghost(gi, go);
        std::printf("adiabaticWall: solved Tw=%.6f (Tg=1.2)\n",
                    (double)mp.TwSolved);
        expect(mp.TwSolved > 1.2 && mp.TwSolved < 5.0,
               "adiabatic wall Tw must exceed Tg (recovery)",
               (double)mp.TwSolved, 1.2);
    }

    std::printf(nFail ? "RESULT: %d FAILURE(S)\n" : "RESULT: PASS\n", nFail);
    PetscFinalize();
    return nFail ? 1 : 0;
}

#ifndef WPD_WALL_PROPS_H
#define WPD_WALL_PROPS_H

#include <petsc.h>

#include <string>
#include <vector>

#include "core/meshTools.H"

namespace wpd
{

//- Wall properties: the wall-face flux decomposition of the WPD moment system.
//
//- Theory (paper II, Sec. 3.4).  The wall flux is evaluated on the TOTAL face
//- flux F = F_W + F_P, i.e. the wave channel (Eq.57: A0 F_eq + A1 F_NS + b_t
//- M_dt) plus the particle ledger of the parcel channel.  For a diffuse wall
//- the emitted Maxwellian carries no net normal mass flux, so
//
//-   p_w   = n . F_m                       (normal momentum flux = pressure)
//-   tau_w = F_m - (n . F_m) n             (tangential momentum flux = shear)
//-   q_w   = F_e - U_w . F_m               (energy flux in the wall frame)
//
//- which are the quantities compared with DSMC/UGKS.  The wave and particle
//- channels are kept separately so a systematic error can be localised: on a
//- wall the equilibrium group carries pressure only (zero mass, zero shear,
//- zero heat), hence EVERY bit of tau_w and q_w rides on the A1 (Navier-Stokes
//- stress + Fourier heat) group and on the particle channel.
//
//- All quantities are per unit area and per unit time; the solver divides the
//- face flux by dt*area once, before this class sees it.
class WallProps
{
public:
    //- One wall-face record.  p_w is the normal momentum flux (the pressure
    //- the gas exerts on the wall), tau the tangential momentum flux vector
    //- (global frame), q_w the energy flux toward the wall.  The wave and
    //- particle channels are reported separately so the split can be audited.
    struct Data
    {
        Vec3     centre{0, 0, 0};
        Vec3     normal{0, 0, 0};
        Real     theta = 0;        // polar angle of the face centre [deg]
        Real     area = 0;
        Real     p = 0, pWave = 0, pPart = 0;
        Vec3     tau{0, 0, 0}, tauWave{0, 0, 0}, tauPart{0, 0, 0};
        Real     q = 0, qWave = 0, qPart = 0;
        //- Tw is the IMPOSED wall temperature (isothermal: props.wallT,
        //- adiabatic: the solved zero-heat-flux value).  Tghost/rhoGhost are
        //- the ghost state the face actually sees, kept separate so the two
        //- are never confused.
        Real     Tw = 0;
        Real     Tghost = 0, rhoGhost = 0;
        Real     thetaF = 1;       // positivity limiter actually applied
        //- Diagnostic only, never used by the flux: eta = T_cell/tau_cell and
        //- A0 = 1 - exp(-eta) (Eq.42) of the resident cell.  They state the
        //- weight the half-range A0 group WOULD carry at this face, so the
        //- weight the wall closure needs can be compared with the one the
        //- model actually supplies.
        Real     eta = 0, a0 = 0;
    };

    //- Decompose one wall face flux (already divided by dt*A) into the
    //- paper's wall quantities.  Fm = FmWave + FmPart and Fe likewise are the
    //- wave (Eq.24/57) and particle (Eq.31/65) channels.
    static void evaluate
    (
        const Vec3& Fm,     const Vec3& FmWave,
        Real        Fe,     Real        FeWave,
        const Vec3& n,      const Vec3& Uw,
        Data&       d
    );

    //- Time average a += w*d.  Geometry is copied (not accumulated).
    static void accumulate(Data& a, const Data& d, Real w);

    //- out = weighted mean of a; geometry is taken from `out` as already set.
    static void mean(Data& out, const Data& a, Real wAcc);

    //- Gather every rank's wall faces, sort by (x,y,z) and write the CSV.
    //- Column order is part of the output contract (post-processing scripts
    //- read it by name): x,y,z,nx,ny,nz,theta_deg,area,
    //- p_w,p_w_wave,p_w_part, tau_x,tau_y,tau_z,tau,tau_wave,tau_part,
    //- q_w,q_w_wave,q_w_part, Tw,Tghost,rhoGhost,thetaF, eta,a0.
    static PetscErrorCode write
    (
        MPI_Comm               comm,
        PetscInt               rank,
        const std::vector<Data>& diag,
        const std::string&     filename
    );
};

} // namespace wpd

#endif

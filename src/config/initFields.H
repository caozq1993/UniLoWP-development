#ifndef WPD_INIT_FIELDS_H
#define WPD_INIT_FIELDS_H

#include <petsc.h>

#include <string>
#include <vector>

#include "core/meshTools.H"

namespace wpd
{

//- Region shapes supported by the P1 region-based initial field.
enum class RegionShape
{
    box,
    sphere,
    cylinder
};

//- One "region NAME { ... }" block of the initFields file.  The solver has no
//- base state, so every region must set rho and T; U is optional and defaults
//- to zero.  Regions are applied in file order and must together cover the
//- whole domain.
struct InitRegion
{
    std::string name;
    RegionShape shape = RegionShape::box;

    //- box bounds; omitted components stay at the far default so a box can
    //- describe a half-space (e.g. "max 0").
    Vec3 min = Vec3(-1.0e30, -1.0e30, -1.0e30);
    Vec3 max = Vec3( 1.0e30,  1.0e30,  1.0e30);

    //- sphere / cylinder placement.
    Vec3 center = Vec3(0, 0, 0);
    Vec3 axis   = Vec3(1, 0, 0);
    Real radius = 0.0;
    Real halfLength = 0.0;

    //- Primitive overrides; has* distinguishes "not given" from a physical 0.
    PetscBool hasRho = PETSC_FALSE;
    PetscBool hasT   = PETSC_FALSE;
    PetscBool hasU   = PETSC_FALSE;
    Real rho = 0.0;
    Real T   = 0.0;
    Vec3 U   = Vec3(0, 0, 0);
};

//- Parse the required region file.  All ranks read it independently.
PetscErrorCode readInitFields
(
    MPI_Comm                comm,
    const std::string&      file,
    std::vector<InitRegion>& regions
);

//- Point-in-region test using the first `dim` Cartesian components.
bool regionContains
(
    const InitRegion& region,
    const Vec3&       x,
    const PetscInt    dim
);

const char* regionShapeName(const RegionShape shape);

} // namespace wpd

#endif

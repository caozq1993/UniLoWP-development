#ifndef UNILOWP_INIT_FIELDS_H
#define UNILOWP_INIT_FIELDS_H

#include <petsc.h>

#include <string>
#include <vector>

#include "core/meshTools.H"

namespace unilowp
{

//- Region shapes supported by the P1 region-based initial field.
enum class RegionShape
{
    box,
    sphere,
    cylinder
};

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

    //- Optional start-up smoothing: blend this region into the state left by
    //- the regions listed before it, using a tanh transition of width `blend`
    //- metres along `blendDir` (0 = x, 1 = y, 2 = z).  blend = 0 keeps the
    //- original hard assignment.
    Real blend = 0.0;
    PetscInt blendDir = 0;
};

//- Parse the required region file.  All ranks read it independently.
PetscErrorCode readInitFields
(
    MPI_Comm                comm,
    const std::string&      file,
    std::vector<InitRegion>& regions
);

//- One cell's primitive state, read from an h5 snapshot (hot start).
struct H5SnapshotCell
{
    Vec3 center;                       // /Cells/Centers row (float64 exact)
    Real rho = 0.0;                    // /Fields/rho
    Vec3 U   = Vec3(0, 0, 0);          // /Fields/u, v, w
    Real T   = 0.0;                    // /Fields/T
};

//- Read the cell centroids and primitive fields of an h5 snapshot written by
//- HdfWriter (Fields/rho, u, v, w, T).  Every rank reads the file
//- independently; the dataset is small (a few MB).
PetscErrorCode readInitFieldsH5
(
    MPI_Comm                  comm,
    const std::string&        file,
    std::vector<H5SnapshotCell>& cells
);

//- Point-in-region test using the first `dim` Cartesian components.
bool regionContains
(
    const InitRegion& region,
    const Vec3&       x,
    const PetscInt    dim
);

//- Signed distance to the region boundary along the blending direction
//- (positive inside).  Only valid when blend > 0; blend = 0 keeps the
//- inclusive containment test of regionContains().
Real regionBlendDistance
(
    const InitRegion& region,
    const Vec3&       x,
    const PetscInt    dim
);

const char* regionShapeName(const RegionShape shape);

} // namespace unilowp

#endif

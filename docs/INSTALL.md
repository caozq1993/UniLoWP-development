# Installation and Usage Guide

`unilowp` is a rarefied-gas kinetic solver built on **wave-particle decomposition (WPD-I) plus
Monte Carlo sampling**. The continuum part is carried by the moment equations of the Boltzmann
equation (Navier–Stokes order), while the non-equilibrium part is carried by sampled particles
that collide with a Shakhov/BGK model. The spatial discretisation is a finite-volume method on
PETSc/DMPlex, supporting two- and three-dimensional unstructured meshes (quad/tri/hex/tet).

---

## 1. Requirements

| Component | Version | Notes |
|---|---|---|
| C++ compiler | C++17 (GCC ≥ 9 / Clang ≥ 10) | invoked through `mpicxx` |
| MPI | OpenMPI 4.x or MPICH 3.x | provides `mpicxx` and `mpirun` |
| PETSc | ≥ 3.19, **real scalar type**, double precision | needs `petsc.pc` / `petsc_3.19.pc` for `pkg-config` |
| GNU make | any | build script is `Makefile` |
| Python 3 (optional) | 3.8+, `numpy`, `matplotlib`, `scipy`, `h5py` | post-processing only |

Ubuntu / Debian reference commands:

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev make pkg-config
sudo apt install libpetsc-real3.19-dev        # ships the pkg-config name `petsc`
# optional: post-processing
sudo apt install python3-numpy python3-matplotlib
```

Check that PETSc is visible:

```bash
pkg-config --modversion petsc        # expect 3.19.x
pkg-config --libs petsc
```

For a self-built PETSc, configure with `--with-scalar-type=real --with-precision=double`
and add its `lib/pkgconfig` directory to `PKG_CONFIG_PATH`.

---

## 2. Build

From the repository root:

```bash
make -j$(nproc)
```

Products:

- `build/**.o`, `build/**.d` — object files and header dependencies (safe to delete; `make clean` removes them)
- `./unilowp` — the executable, placed in the repository root

Default build parameters (see the top of the `Makefile`):

```make
CXX         := mpicxx
PETSC_PC    ?= petsc
PETSC_RPATH ?= /usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real/lib
```

If your PETSc uses a different pkg-config name or library path, override them:

```bash
make -j$(nproc) PETSC_PC=petsc_3.19
make -j$(nproc) PETSC_RPATH=/opt/petsc/3.19/lib
```

Other targets:

```bash
make asan        # AddressSanitizer + UBSan debug build, produces ./unilowp_asan
make clean       # removes build/, unilowp and unilowp_asan
```

---

## 3. Running a case

Every case is a self-contained directory under `examples/<case>/`; enter it and start from
`input.conf`:

```bash
cd examples/sodKn1e-5
mpirun -np 4 ../../unilowp input.conf
```

- The first command-line argument is the configuration file (default `wpd.conf`, also settable
  with `-config <file>`).
- All relative paths inside a configuration file (mesh, initial-field file, output path) are
  resolved against the **directory of that configuration file**, so the working directory of the
  launch does not change the meaning of a case.
- Boolean switches (`adjustTimeStep`, `steadyCheck`, `onlineAverage`, `output.precision.double`,
  `restart.write`, `debug`) take `on` or `off`; numeric `0/1` and `true/false` are rejected.
  Integer and real-valued parameters remain numeric. With `debug on`, the optional integer
  `debug.level` selects verbosity: `1` (default) for diagnostics and `2` for detailed
  per-cell/per-face output. `debug off` suppresses both levels.
- `-np` only changes the parallel decomposition, not the physics or the discretisation; cases are
  strongly scalable and the rank count can follow the machine size.

Common launch issues:

```bash
# 1) a conda / custom environment injects LD_LIBRARY_PATH that shadows MPI or PETSc
env -u LD_LIBRARY_PATH mpirun -np 4 ../../unilowp input.conf

# 2) running OpenMPI as root
mpirun --allow-run-as-root -np 4 ../../unilowp input.conf

# 3) fewer cores than ranks
mpirun --oversubscribe -np 4 ../../unilowp input.conf
```

Output:

- `output/*.h5` — field snapshots (parallel HDF5, one file per snapshot). Each holds the
  mesh, the cell centroids, the six fields and the wall-face diagnostics. The matching
  `<stem>.xdmf` is a temporal collection that ParaView opens directly; snapshots carrying
  a step suffix (`<stem>_001000.h5`) are the intermediate frames.
- With `onlineAverage on`, required `averageStartTime` and `averageEndTime` define one absolute
  physical-time window in seconds. The solver applies the same overlap-weighted window to cell
  conserved states and wall diagnostics and writes `<stem>_mean.h5` / `<stem>_mean.xdmf` once.
  Without it, only instantaneous snapshots are written, with wall diagnostics under `/Wall`.
  `steadyCheck` is an independent optional stop criterion and does not control averaging.
- Python post-processing reads either form through `tools/wpd_io.py`
  (`load_fields`, `load_wall`, `latest`); VTK/CSV output has been removed.
- Restart: `restart.write on` writes `*.rst`, which is resumed with `restart.file <path>`.

---

## 4. Post-installation check

Use the smallest Sod case to confirm that the build, the parallel launch and the post-processing
chain all work:

```bash
cd examples/sodKn1e-5
mpirun -np 4 ../../unilowp input.conf
ls output/                                # sod_Kn1e-5*.h5 / *.xdmf should appear
python3 postprocessing/plot_density.py    # compare against the reference in REF/
```

The installation is good if the run finishes and the density, velocity, temperature
and pressure profiles in `figures/` agree with the reference data in `REF/`.

---

## 5. Case directory layout

```
examples/<case>/
├── input.conf              # main configuration (no built-in defaults for case data)
├── initFields.conf         # initial-field regions (`region` blocks)
├── *.msh                   # Gmsh 2.2 text mesh
├── REF/                    # reference data from the literature / benchmarks
├── plot_*.py               # comparison plots against REF/ (Sod cases: postprocessing/)
├── figures/                # generated result figures
├── output/                 # run output (regenerable)
└── log.*                   # run log
```

---

## 6. Frequently used configuration keys

| Key | Meaning |
|---|---|
| `mesh.file` | mesh file (Gmsh 2.2 `.msh`) |
| `dim` | spatial dimension, 2 or 3 |
| `gmsh.<patch> <type>` | maps a mesh physical group to a boundary type: `reservoir`, `inlet`, `outlet`, `isothermalWall`, `adiabaticSpecularWall`, `symmetry`, `wedge`, `vacuum`, `periodic` |
| `gmsh.<patch>.rho/U/T` | reservoir / inlet state on that patch |
| `wallT`, `wallAccommodation` | isothermal wall temperature, Maxwell accommodation coefficient (1.0 = fully diffuse) |
| `nDOF` | total degrees of freedom (3 monatomic, 5 diatomic; range 3–5) |
| `omega`, `dRef`/`Tref` (or `muRef`) | variable-hard-sphere viscosity–temperature relation |
| `moleculeMass`, `Pr` | molecular mass, Prandtl number |
| `collisionModel` | `shakhov` (default) or `bgk` |
| `initFieldsFile` | initial-field regions; there is no base state, so this is mandatory |
| `refParcelsPerCell` | reference parcel count `N_r` (parcels a cell carries in the free-molecular limit); statistical error ≤ 1/√N_r |
| `limiter` | reconstruction limiter: `vanleer` (default) / `minmod` / `mc` / `superbee` / `koren` / `vanalbada` / `none` |
| `endTime`, `adjustTimeStep`, `maxCo` | end time, adaptive time step, CFL number |
| `reportInterval`, `writeEverySteps` | log and snapshot frequency |
| `steadyCheck`, `steadyTol`, `steadyWindow`, `steadyMinSteps` | optional steady-state stop, independent of averaging |
| `onlineAverage`, `averageStartTime`, `averageEndTime` | optional shared cell+wall averaging window in seconds; both times required when enabled |
| `output`, `debug`, `seed` | output file, debug `on/off`, random seed (case identity — must be given in the deck); optional `debug.level` (1 or 2) sets enabled verbosity |

---

## 7. Cases shipped with the repository

| Case | Physics | Dimension | Reference |
|---|---|---|---|
| `sodKn1e-1`, `sodKn1e-3`, `sodKn1e-5` | one-dimensional Sod shock tube, Kn = 0.1 / 1e-3 / 1e-5 | 2D strip (200×2 tri) | UGKS |
| `cavity_kn0.1`, `cavity_kn1` | lid-driven cavity, Kn = 0.1 / 1 | 2D (36×36 quad) | UGKWP |
| `cylinder_M5_Kn0.1`, `cylinder_M5_Kn1` | M = 5 cylinder cross-flow, Kn = 0.1 / 1 | 2D (60×60 quad O-grid) | DUGKS / DSMC |
| `axisymmetric_nozzle` | underexpanded argon micro-nozzle (Bykov 2023) | axisymmetric 5° wedge prisms | DSMC (Bykov 2023) |

Inside `examples/`, `REF/` holds read-only reference data, while `output/` and `figures/`
are regenerable products.

---

## 8. License

MIT, see [LICENSE](../LICENSE).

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
| Python 3 (optional) | 3.8+, `numpy`, `matplotlib` | post-processing only; the mesh scripts write plain-text Gmsh 2.2 and do **not** need the `gmsh` module |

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

> The repository root may contain a pre-built `unilowp` (Linux x86-64, Ubuntu 24.04 + PETSc 3.19.6).
> Always rebuild with `make` on a different machine or against a different PETSc; do not rely on it.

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

- `output/*.csv` — field snapshots. Names carrying a step suffix (`<stem>_001000.csv`) are
  intermediate snapshots; the file without a suffix (`<stem>.csv`) is the state written at
  `endTime`.
- With `steadyAverage` enabled, `<stem>_mean.csv` (time-averaged steady field) and
  `<stem>_wall.csv` (wall-flux diagnostics) are written as well.
- Restart: `restart.write 1` writes `*.rst`, which is resumed with `restart.file <path>`.

---

## 4. Post-installation check

Use the smallest Sod case to confirm that the build, the parallel launch and the post-processing
chain all work:

```bash
cd examples/sodKn1e-5
mpirun -np 4 ../../unilowp input.conf
ls output/                                # sod_Kn1e-5_*.csv should appear
python3 postprocessing/plot_sod_ref.py    # compare against the reference in REF/
```

The installation is good if the run finishes, the csv files are produced and the density,
velocity and temperature profiles agree with the reference data in `REF/`.

---

## 5. Case directory layout

```
examples/<case>/
├── input.conf              # main configuration (no built-in defaults for case data)
├── initFields.conf         # initial-field regions (`region` blocks)
├── *.msh                   # Gmsh 2.2 text mesh
├── make_*_mesh.py          # mesh generator (pure Python, no gmsh dependency)
├── REF/                    # reference data from the literature / benchmarks
├── postprocessing/         # csv readers and comparison plots against REF/
├── figures/                # generated result figures
├── output/                 # run output (regenerable)
└── clean.sh                # removes logs and output/ (--all also removes figures/)
```

---

## 6. Frequently used configuration keys

| Key | Meaning |
|---|---|
| `mesh.file` | mesh file (Gmsh 2.2 `.msh`) |
| `dim` | spatial dimension, 2 or 3 |
| `gmsh.<patch> <type>` | maps a mesh physical group to a boundary type: `reservoir`, `inlet`, `outlet`, `isothermalWall`, `adiabaticWall`, `slipWall`, `symmetry`, `wedge`, `vacuum`, `periodic` |
| `gmsh.<patch>.rho/U/T` | reservoir / inlet state on that patch |
| `wallT`, `wallAccommodation` | isothermal wall temperature, Maxwell accommodation coefficient (1.0 = fully diffuse) |
| `nDOF` | internal degrees of freedom (3 monatomic, 5 diatomic) |
| `omega`, `dRef`/`Tref` (or `muRef`) | variable-hard-sphere viscosity–temperature relation |
| `moleculeMass`, `Pr` | molecular mass, Prandtl number |
| `collisionModel` | `shakhov` (default) or `bgk` |
| `initFieldsFile` | initial-field regions; there is no base state, so this is mandatory |
| `refParcelsPerCell` | reference parcel count `N_r` (parcels a cell carries in the free-molecular limit); statistical error ≤ 1/√N_r |
| `limiter` | reconstruction limiter: `vanleer` (default) / `minmod` / `mc` / `superbee` / `koren` / `vanalbada` / `none` |
| `endTime`, `adjustTimeStep`, `maxCo` | end time, adaptive time step, CFL number |
| `reportInterval`, `writeEverySteps` | log and snapshot frequency |
| `steadyCheck`, `steadyTol`, `steadyWindow` | steady-state criterion |
| `steadyAverage`, `steadyAverageStart/End` | averaging window; writes `<stem>_mean.csv` |
| `strictConservation` | `1` (default): any conservation correction outside Eq.(51) aborts the run; `0`: the correction is only logged (needed by cases with a strong start-up discontinuity) |
| `output`, `debug`, `seed` | output file, log level, random seed (case identity — must be given in the deck) |

---

## 7. Cases shipped with the repository

| Case | Physics | Dimension | Reference |
|---|---|---|---|
| `sodKn1e-1`, `sodKn1e-3`, `sodKn1e-5` | one-dimensional Sod shock tube, Kn = 0.1 / 1e-3 / 1e-5 | 2D strip (200×2 tri) | analytical / reference profiles |
| `cavity_kn0.1`, `cavity_kn1`, `cavity_kn10` | lid-driven cavity, Kn = 0.1 / 1 / 10 | 2D (31×31) | UGKS/DSMC data |
| `cylinder_M5_Kn0.1`, `cylinder_M5_Kn1` | M = 5 cylinder cross-flow, Kn = 0.1 / 1 | 2D O-grid | SPARTA |
| `nozzle_bykov2023_argon` | argon micro-nozzle (Bykov 2023) | 3D 5° wedge prism | published data |
| `nozzle_li2024_internal` | internal micro-nozzle (Li 2024) | 3D 5° wedge prism (18540 hex) | published data |

Inside `examples/`, `REF/` holds read-only reference data, while `output/` and `figures/` are
regenerable products that each case's `clean.sh` can remove. To keep the repository small, every
case ships only its **final** state (`output/`) and only the mesh and deck actually used by
`input.conf`.

---

## 8. License

MIT, see [LICENSE](../LICENSE).

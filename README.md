# UniLoWP

A unified gas-kinetic solver based on **wave-particle decomposition (WPD)** with Monte Carlo
sampling, for flows that span the continuum and the free-molecular regimes in one simulation.

## What the solver does

`unilowp` solves the Boltzmann equation by splitting the distribution function into a **wave**
(continuum) part and a **particle** (stochastic) part. The wave part is advanced with the moment
equations of the Boltzmann equation up to Navier–Stokes order; the particle part is carried by
sampled parcels that collide with a Shakhov or BGK model. The split is controlled by the local
cell Knudsen number through

```
F_W = A0 · F(G0) + A1 · F_NS + b_t · M_Δt
A0 = 1 − e^(−η),   A1 = 1 − (1 + η) e^(−η),   η = Δt / τ
```

so a continuum-resolved cell (η ≫ 1) is almost entirely wave, with a particle share
e^(−η) ≪ 1, while a rarefied (free-molecular) cell with η → 0 has A0 → 0 and is carried
by particles. One code therefore covers Knudsen numbers from the hydrodynamic limit to
free molecular flow without switching between separate solvers.

### Numerical ingredients

- Finite-volume discretisation on PETSc/DMPlex, 2D and 3D unstructured meshes (quad/tri/hex/tet),
  including wedge prisms for axisymmetric geometries.
- Second-order limited reconstruction (Venkatakrishnan by default; van Leer, minmod, MC, superbee,
  Koren, van Albada, or unlimited central slopes), with kinetic upwinding of the flux.
- Shakhov and BGK collision models, variable-hard-sphere viscosity, monatomic and polyatomic gases
  (`nDOF` in `[3, 6]`).
- Maxwell wall scattering (isothermal, adiabatic, slip), reservoir/inlet/subsonicInlet/outlet/
  zeroGradientOutlet, symmetry, wedge, wall, and periodic boundaries.
- Steady-state detection, time-averaging windows (`*_mean.h5`/`*_mean.xdmf`), wall-flux diagnostics
  (inside each snapshot's `/Wall` group), restart files, and MPI domain decomposition.

## Repository layout

```
.
├── src/
│   ├── config/         configuration, gas model, initial fields, envelope
│   ├── core/           logging, common types, mesh, mesh tools, ghost exchange
│   ├── io/             HDF5 snapshots, snapshot writer, restart serialization
│   ├── numerics/       boundary closure, reconstruction, fluxes, wall solve
│   ├── operators/      wave and particle operators, C ABI particleApi.H and ParticleBackend
│   ├── particles/      Rust particle subsystem (Cargo package unilowp-particles) and ffi
│   ├── run/            time loop, output scheduling, reporting, time control
│   ├── state/          conserved/particle/boundary state containers
│   ├── step/           kinetic context, committer and step orchestration
│   └── main.C
├── examples/           self-contained validation cases (Sod, cylinder, axisymmetric
│                       conical/de Laval nozzles, normal shock)
├── tools/              Python reader (wpd_io.py) for the HDF5 output
├── docs/               design and development notes
├── Makefile
└── LICENSE
```

## 1. Requirements

| Component | Version | Notes |
|---|---|---|
| C++ compiler | C++17 (GCC ≥ 9 / Clang ≥ 10) | invoked through `mpicxx` |
| MPI | OpenMPI 4.x or MPICH 3.x | provides `mpicxx` and `mpirun` |
| PETSc | ≥ 3.19, **real scalar type**, double precision | needs `petsc.pc` / `petsc_3.19.pc` for `pkg-config` |
| Parallel HDF5 | OpenMPI build | needs `hdf5-openmpi.pc` for `pkg-config` (`pkg-config --cflags hdf5-openmpi`) |
| Rust toolchain | `cargo` and `rustc` (edition 2021) | zero external crates required; builds offline |
| GNU make, pkg-config | any | build script is `Makefile` |
| Python 3 (optional) | 3.8+, `numpy`, `matplotlib`, `scipy`, `h5py` | post-processing and comparison plots only |

Ubuntu / Debian reference commands:

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev make pkg-config
sudo apt install libpetsc-real3.19-dev libhdf5-openmpi-dev
# optional: post-processing
sudo apt install python3-numpy python3-matplotlib python3-scipy python3-h5py
```

Check that PETSc and parallel HDF5 are visible to `pkg-config`:

```bash
pkg-config --modversion petsc        # expect 3.19.x
pkg-config --libs petsc hdf5-openmpi
```

For a self-built PETSc, configure with `--with-scalar-type=real --with-precision=double` and add its
`lib/pkgconfig` directory (and parallel HDF5's `pkgconfig` directory, if separate) to
`PKG_CONFIG_PATH`. Cargo is found on `PATH` or at `$HOME/.cargo/bin/cargo`.

## 2. Build

From the repository root:

```bash
make -j$(nproc)
```

Products:

- `./unilowp` — the executable, placed in the repository root;
- `src/particles/target/release/libunilowp_particles.a` — Rust particle static library linked into `unilowp`;
- `build/**.o`, `build/**.d` — C++ object files and header dependencies (safe to delete; `make clean` removes them).

Default build parameters (see the top of the `Makefile`):

```make
CXX         := mpicxx
PETSC_PC    ?= petsc
PETSC_RPATH ?= /usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real/lib
```

Cargo is resolved automatically (`command -v cargo` or `$HOME/.cargo/bin/cargo`); override it with
`make CARGO=/path/to/cargo` if needed. If your PETSc uses a different pkg-config name or library path:

```bash
make -j$(nproc) PETSC_PC=petsc_3.19
make -j$(nproc) PETSC_RPATH=/opt/petsc/3.19/lib
```

Other targets:

```bash
make asan        # AddressSanitizer + UBSan debug build, produces ./unilowp_asan
make test        # run the Rust unit tests (no solver case runs)
make clean       # removes build/, ./unilowp and ./unilowp_asan (keeps Rust target cache)
```

## 3. Running a case

Every case is a self-contained directory under `examples/<case>/`; enter it and pass its
configuration file as the first positional argument:

```bash
cd examples/sodKn1e-5
mpirun -np 4 ../../unilowp input.conf
```

- The first command-line argument is the configuration file; when omitted it defaults to `input.conf`
  in the current directory. Extra command-line options (such as `-petscpartitioner_type simple`) are
  passed through to PETSc.
- All relative paths inside a configuration file (mesh, initial-field file, output path) are resolved
  against the **directory of that configuration file**, so the launch working directory does not
  change the meaning of a case.
- Boolean switches (`adjustTimeStep`, `steadyCheck`, `onlineAverage`, `restart.write`, `debug`, etc.)
  accept **`on` or `off`** (case-insensitive). Numeric `0/1` and `true/false` are rejected.
  Integer and real-valued parameters remain numeric.
- With `debug on`, the optional integer `debug.level` selects verbosity: `1` (default) for diagnostics
  and `2` for detailed per-cell/per-face output. `debug off` suppresses both levels.
- `-np` changes the MPI domain decomposition and work distribution, not the governing equations or
  spatial discretisation; different domain decompositions change particle transport streams and hence
  individual Monte Carlo realizations.

Common launch issues:

```bash
# 1) a conda / custom environment injects LD_LIBRARY_PATH that shadows MPI or PETSc
env -u LD_LIBRARY_PATH mpirun -np 4 ../../unilowp input.conf

# 2) running OpenMPI as root
mpirun --allow-run-as-root -np 4 ../../unilowp input.conf

# 3) fewer cores than ranks
mpirun --oversubscribe -np 4 ../../unilowp input.conf
```

### Output and post-processing

- Snapshots are parallel HDF5 files under the directory named by `output` (the trailing stem/extension
  in `output` is used as the file stem), with a matching temporal `.xdmf` collection for ParaView.
  Snapshots carrying a step suffix (`*_001000.h5`) are intermediate frames. Each snapshot contains
  `Cells/Centers`, the six cell fields `Fields/{rho, u, v, w, T, p}`, and wall-face diagnostics under
  `/Wall`.
- With `onlineAverage on`, `averageStartTime` and `averageEndTime` define one absolute physical-time
  window in seconds (both required; specifying either time key requires `onlineAverage on`). The solver
  applies the overlap-weighted window to cell fields and wall diagnostics and writes `*_mean.h5` /
  `*_mean.xdmf` once. Without averaging, instantaneous snapshots are written.
- `steadyCheck` is an independent optional stop criterion and does not control averaging.
- Python post-processing reads snapshots through `tools/wpd_io.py` (`load_fields`, `load_wall`,
  `latest`, `paraview_line`). Each case carries its comparison scripts as `plot_*.py` directly in the
  case directory, which read `REF/` and write PNG figures into `figures/`.

### Initial conditions and restart

Three mutually exclusive ways are available for setting the state at `t = 0`:

- `restart.file <path>` — binary restart file from a previous run (`restartSerializer`). Takes
  precedence over the initial-field path. When `restart.write on` is set and the file does not exist
  yet, a fresh run starts and writes its first restart at the next output/final point. When
  `restart.write off` and the file is missing, the run aborts.
- `initFields.h5 <path>` — HDF5 hot-start field snapshot. Mutually exclusive with `initFieldsFile`.
- `initFieldsFile <file>` — initial-field regions (`region` blocks, typically `initFields.conf`),
  required whenever `initFields.h5` is not given. Initial-field regions define the gas state; `rhoRef`
  and `R` are not input keys (see section 6).

## 4. Post-installation check

The fastest case `sodKn1e-5` takes only a few seconds and confirms the build, parallel launch, and
post-processing chain:

```bash
cd examples/sodKn1e-5
mpirun -np 4 ../../unilowp input.conf
ls output/                                # latest snapshot .h5 and .xdmf appear
python3 plot_density.py                   # writes figures/sod_density_kn1e5.png
```

The installation is good if the run finishes with a passing defect audit and the density profile in
`figures/sod_density_kn1e5.png` agrees with `REF/density_UGKS.txt`.

## 5. Case directory layout

```
examples/<case>/
├── input.conf              # main configuration
├── initFields.conf         # initial-field regions (`region` blocks)
├── *.msh                   # Gmsh 2.2 text mesh
├── REF/                    # reference data from the literature / benchmarks
├── plot_*.py               # comparison plots against REF/ (directly in the case directory)
├── figures/                # generated result figures
└── output/ (or case-specific output stem from `output`)  # run output (regenerable)
```

## 6. Configuration keys

### Required and conditional keys

- Always required in `input.conf` (the parser rejects missing keys): `dim`, `mesh.file`,
  `moleculeMass` (kg, `> 0`, gas constant `R = k_B / moleculeMass` is derived from it), `omega`,
  `nDOF` (`3`–`6`), `refParcelsPerCell` (`> 0`), `seed` (case identity seed), `collisionModel`
  (`shakhov` or `bgk` — must be explicitly specified), `endTime`, and `output`.
- `initFieldsFile` is required unless hot-starting via `initFields.h5` or `restart.file`.
- `wallAccommodation` (in `[0, 1]`) is required whenever an `isothermalWall` patch is present.
- `averageStartTime` and `averageEndTime` are both required when `onlineAverage on` is set.
- Unrecognised keys are rejected by a whitelist check to catch typos; retired keys `rhoRef`, `R`,
  `Lref`, `maxSteps`, `maxDeltaT`, and `strictConservation` are also explicitly rejected
  with explanatory errors.

### Key reference

| Key | Meaning |
|---|---|
| `mesh.file` | required external Gmsh 2.2 `.msh` mesh path |
| `dim` | spatial dimension, `2` or `3` (required) |
| `gmsh.<patch> <type>` | maps a mesh physical group to a boundary type: `symmetry`, `wedge`, `adiabaticSpecularWall`, `isothermalWall`, `inlet`, `subsonicInlet`, `reservoir`, `outlet`, `zeroGradientOutlet`, `periodic` |
| `gmsh.<patch>.{rho,T,U,accommodation,wallT}` | optional per-patch parameters (`rho`, `T`, `U`, `accommodation`, `wallT`); requires matching `gmsh.<patch>` entry |
| `wallT`, `wallAccommodation` | wall temperature; Maxwell accommodation in `[0, 1]` (1 = fully diffuse; required for `isothermalWall`) |
| `moleculeMass` | molecular mass in kg (`R` derived as `k_B / moleculeMass`); `R` key itself is rejected |
| `nDOF` | total degrees of freedom (`3` monatomic, `5` diatomic, `6` polyatomic; range `3`–`6`) |
| `omega`, `alpha` | variable-hard-sphere viscosity–temperature exponent `omega` and auxiliary collision parameter `alpha` |
| `Tref`, `dRef` / `muRef` | reference temperature and reference diameter / viscosity for VHS viscosity–temperature scaling |
| `gamma` | optional specific-heat ratio override |
| `Pr` | Prandtl number |
| `collisionModel` | `shakhov` or `bgk` (required key in `input.conf`) |
| `shakhovQMax` | optional non-paper Shakhov source scaled heat-flux cap (default `0.2`, finite `> 0`) |
| `refParcelsPerCell` | required reference parcel count `N_r` per cell (`> 0`); free-molecular statistical error scales as `1/sqrt(N_r)` |
| `parcelCapFactor` | optional inflow parcel cap multiplier (default `100.0`, finite `> 0`) |
| `limiter` | reconstruction limiter: `venkatakrishnan` (default, alias `venkat`) / `vanleer` / `minmod` / `mc` / `superbee` / `koren` / `vanalbada` / `none` |
| `reconstruction` | legacy compatibility key: omit (defaults to `vanleer`) or set only to `vanleer`; other values rejected |
| `endTime` | end physical time (required; the only termination time — `maxSteps` is not supported) |
| `deltaT`, `adjustTimeStep`, `maxCo` | fixed step `deltaT`, or `adjustTimeStep on` (default) adaptive step limited by `maxCo` (default `0.4`) |
| `CFL_l` | local-horizon CFL number (default `1.0`, must be `> 0`) |
| `reportInterval` | step modulo for console progress reports (`> 0`) |
| `writeInterval`, `writeEverySteps` | snapshot output time interval (`>= 0`) and step interval (`> 0`) |
| `output`, `output.compression`, `output.precision.double` | output prefix/path, HDF5 compression level (`0`–`9`), and double-precision output switch |
| `onlineAverage`, `averageStartTime`, `averageEndTime` | shared cell+wall averaging window in seconds; both times required with `onlineAverage on` |
| `steadyCheck`, `steadyTol`, `steadyWindow`, `steadyMinSteps`, `steadyConsecutive` | optional steady-state stop criteria, independent of averaging |
| `maxMigrationRounds` | optional max cross-rank migration rounds per step (`0` = auto `max(50, MPI ranks)`) |
| `restart.write`, `restart.file` | write restart files; hot-start from a binary restart file (takes precedence over initial-field path) |
| `initFieldsFile`, `initFields.h5` | region-based initial fields vs HDF5 hot-start snapshot (mutually exclusive) |
| `defectTol` | tolerance used for mass/energy defect audit (`> 0`) |
| `quietBackground`, `debug`, `debug.level`, `seed` | quiet-background option, debug `on/off` and verbosity level (1 or 2), random seed (required) |

## 7. Examples shipped with the repository

| Case | Physics | Dimension | Reference |
|---|---|---|---|
| `sodKn1e-1`, `sodKn1e-3`, `sodKn1e-5` | Sod shock tube, Kn = 0.1 / 1e-3 / 1e-5 | 2D strip | UGKS (`REF/`) |
| `normal_shock_M8_dimless`, `normal_shock_M10_dimless` | dimensionless normal shock, M = 8 / 10 | 2D strip | reference profiles (`REF/`) |
| `cylinder_M5_Kn0.1`, `cylinder_M5_Kn1` | M = 5 cylinder cross-flow, Kn = 0.1 / 1 | 2D quad O-grid | DSMC / DUGKS (`REF/`) |
| `nozzle_conical` | underexpanded argon micro-nozzle (Bykov 2023) | axisymmetric wedge | DSMC (`REF/Ma.txt`, `T-T0.txt`, `n-n0.txt`) |
| `nozzle_de_laval` | Groll & Frieler 2023 Rothe B=590 nozzle | axisymmetric wedge | DSMC / NS / experiment (`REF/`) |

Inside `examples/`, `REF/` holds read-only reference data, while `output*/` and `figures/` hold
regenerable products. Design and development background notes are in `docs/`.

## License

MIT, see [LICENSE](LICENSE).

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
by particles. One code therefore
covers Knudsen numbers from the hydrodynamic limit to free molecular flow without switching
between separate solvers.

### Numerical ingredients

- Finite-volume discretisation on PETSc/DMPlex, 2D and 3D unstructured meshes (quad/tri/hex/tet),
  including 5° wedge prisms for axisymmetric geometries.
- Second-order limited reconstruction (van Leer by default; minmod, MC, superbee, Koren,
  van Albada, or unlimited central slopes), with kinetic upwinding of the flux.
- Shakhov and BGK collision models, variable-hard-sphere viscosity, monatomic and diatomic gases.
- Maxwell wall scattering (isothermal, adiabatic, slip), reservoir/inlet/subsonicInlet/outlet, symmetry, wedge,
  vacuum and periodic boundaries.
- Steady-state detection, time-averaging windows (`*_mean.h5`/`.xdmf`), wall-flux diagnostics
  (inside each snapshot's `/Wall` group), restart files, and MPI domain decomposition.

## Repository layout

```
.
├── src/
│   ├── config/       configuration, gas model, initial fields, envelope
│   ├── core/         logging, common types, mesh tools (header-only)
│   ├── infra/        DMPlex mesh, ghost exchange, HDF5 snapshots, restart I/O
│   ├── numerics/     boundary closure, reconstruction, fluxes, wall solve
│   ├── operators/    wave and particle operators, wall diagnostics
│   ├── run/          time loop, output scheduling, reporting, time control
│   ├── state/        conserved/particle/boundary state containers
│   ├── step/         kinetic context, committer and step orchestration
│   └── main.C
├── examples/         self-contained validation cases (Sod, cylinder, cavity,
│                     axisymmetric nozzle, Groll/Rothe nozzle, normal shock)
├── tools/            Python reader (wpd_io.py) for the HDF5 output
├── docs/             installation and usage guide
├── Makefile
└── LICENSE
```

## Quick start

```bash
make -j$(nproc)

cd examples/sodKn1e-5
mpirun -np 4 ../../unilowp input.conf
```

Full dependencies, build options, launch troubleshooting and the configuration-key reference are
in [docs/INSTALL.md](docs/INSTALL.md).

## Examples

| Case | Problem | Dimension |
|---|---|---|
| `sodKn1e-1`, `sodKn1e-3`, `sodKn1e-5` | Sod shock tube, Kn = 0.1 / 1e-3 / 1e-5 | 2D strip |
| `cavity_kn0.1`, `cavity_kn1` | lid-driven cavity, Kn = 0.1 / 1 | 2D 36×36 quad |
| `cylinder_M5_Kn0.1`, `cylinder_M5_Kn1` | M = 5 cylinder cross-flow, Kn = 0.1 / 1 | 2D quad O-grid |
| `axisymmetric_nozzle` | underexpanded argon micro-nozzle | axisymmetric wedge |
| `nozzle_groll2023` | Groll & Frieler 2023 Rothe B=590 nozzle | axisymmetric 2° wedge |
| `normal_shock_M8_dimless`, `normal_shock_M10_dimless` | dimensionless BGK normal shock, M = 8 / 10 | 2D strip |

Each case carries its final state in `output*/` and reference data in `REF/`;
comparison scripts are the `plot_*.py` files in each case directory.

## License

MIT, see [LICENSE](LICENSE).

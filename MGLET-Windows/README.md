# MGLET on Windows with WSL2

Open PowerShell in this directory. The build uses the existing flow and particle
sources and local parser dependencies under `../../MGLET-sources` by default.
Set `MGLET_SOURCES_DIR` to use a different source location.
The Taylor inputs were prepared with flow commit `ca66631b` in single
precision and MGLET-base's `yoshi/particle-extension` commit `c67646f9` in
double precision. The existing particle checkout has Taylor's `FLOW`
boundary coupling selected.

```powershell
wsl -d Ubuntu -- bash build.sh
wsl -d Ubuntu -- bash run-taylor.sh
```

The Ubuntu tools are CMake, Ninja, GNU C/C++/Fortran, zlib development headers,
Open MPI with Fortran support, and parallel HDF5 with Fortran support.
The Taylor verification also uses Python 3 with h5py, NumPy and SciPy.

The binaries are `build/flow/src/mglet` and `build/particles/src/mglet`.
The reference inputs default to `../../Archive/MGLET-Taylor/runs/`.
Set `MGLET_TAYLOR_CASES_DIR` to use a different location.
Each Taylor run creates a fresh directory under `../results/` named with its
UTC start time, for example `taylor_2026-12-22__10-48-28`. Runs started in the
same second get a numeric suffix.
Set `MGLET_RESULTS_DIR` to use a different output location. The Eulerian solver
writes `field/fields.h5`, then the particle solver reads a copy of that field
with the matching grid. The particle directory contains the solver log,
snapshots, and the sampled velocities from the existing Taylor case checker.

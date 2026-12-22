# MGLET Windows build and particle post-processing

`MGLET-Windows/` contains the WSL2 build and Taylor validation scripts.
The scripts use an external MGLET source tree, local parser dependencies,
and Taylor case inputs. The [Windows setup guide](MGLET-Windows/README.md)
describes the expected layout and path overrides.

`particle_postprocessing/` contains the Python tools for reading MGLET
particle snapshots and computing dispersion statistics. Install NumPy,
h5py, and tqdm in your Python environment, then run from the repository root:

```bash
python -m particle_postprocessing.main \
  --parameters path/to/parameters.json \
  --snapshots path/to/Particle_Snapshots \
  --output path/to/statistics
```

Build products, simulation runs, and MGLET source checkouts live outside
the tracked files in this repository.

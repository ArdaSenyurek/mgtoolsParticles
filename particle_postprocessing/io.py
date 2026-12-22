"""
MGLET particle snapshot I/O.
This module is responsible for reading particle data, validating the HDF5 schema and establishing the time base.
"""

import json
import re

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import h5py
import numpy as np


@dataclass
class Snapshot:
    """Particle data at a single solver time step."""

    step: int
    ids: np.ndarray
    positions: np.ndarray
    unwrapped: Dict[str, np.ndarray]

    def coordinate(
        self,
        axis: str = "x",
        unwrapped: bool = True
    ) -> np.ndarray:
        """Return the requested particle coordinate."""

        if axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid axis: {axis}")

        if unwrapped:
            if axis not in self.unwrapped:
                raise ValueError(
                    f"Unwrapped {axis} coordinate is unavailable."
                )

            return self.unwrapped[axis]

        return self.positions[:, "xyz".index(axis)]


@dataclass(frozen=True)
class TimeBase:
    """Simulation and snapshot time-step information."""

    dt: float
    snapshot_step: int

    @property
    def dt_snapshot(self) -> float:
        return self.dt * self.snapshot_step


def read_time_base(parameter_file) -> TimeBase:
    """Read temporal parameters from MGLET's JSON file."""

    with Path(parameter_file).open("r") as file:
        parameters = json.load(file)

    dt = float(parameters["time"]["dt"])
    snapshot_step = parameters["particles"]["snapshot_step"]

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Simulation dt must be positive and finite.")

    if type(snapshot_step) is not int or snapshot_step <= 0:
        raise ValueError("snapshot_step must be a positive integer.")

    return TimeBase(dt, snapshot_step)


def snapshot_step_number(path) -> int:
    """Extract the solver time-step number from a snapshot filename."""

    name = Path(path).name

    match = re.fullmatch(
        r"psnapshot_(\d+)\.h5",
        name
    )

    if match is None:
        raise ValueError(f"Invalid snapshot filename: {name}")

    return int(match.group(1))


def discover_snapshots(directory):
    """Return snapshot paths ordered by solver time step."""

    directory = Path(directory)

    paths = sorted(
        directory.glob("psnapshot_*.h5"),
        key=snapshot_step_number
    )

    if not paths:
        raise FileNotFoundError(
            f"No particle snapshots found in {directory}"
        )

    steps = [snapshot_step_number(path) for path in paths]

    if len(set(steps)) != len(steps):
        raise ValueError("Duplicate snapshot time steps.")

    return paths


def _read_array(file, name, size=None):
    """Read and validate a one-dimensional HDF5 dataset."""

    if name not in file:
        raise KeyError(f"Missing dataset: {name}")

    values = np.asarray(file[name][:])

    if values.ndim != 1:
        raise ValueError(
            f"Dataset {name} must be one-dimensional."
        )

    if size is not None and len(values) != size:
        raise ValueError(
            f"Inconsistent dataset length: {name}"
        )

    return values


def _read_coordinate(file, name, size):
    """Read a finite floating-point coordinate array."""

    values = _read_array(
        file, name, size
    ).astype(np.float64)

    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite coordinates in {name}")

    return values


def read_snapshot(path) -> Snapshot:
    """Read an HDF5 snapshot and sort all data by particle ID."""

    step = snapshot_step_number(path)

    with h5py.File(path, "r") as file:

        ids = _read_array(file, "ipart")

        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Particle IDs must be integers.")

        n = len(ids)

        if n == 0:
            raise ValueError(f"Empty particle snapshot: {path}")

        positions = np.column_stack([
            _read_coordinate(file, axis, n)
            for axis in ("x", "y", "z")
        ])

        unwrapped = {}

        # Support both MGLET naming conventions.
        for axis in ("x", "y", "z"):

            for name in (f"{axis}_abs", f"{axis}abs"):

                if name in file:
                    unwrapped[axis] = _read_coordinate(
                        file, name, n
                    )
                    break

    order = np.argsort(ids)
    ids = ids[order]

    if np.any(ids[1:] == ids[:-1]):
        raise ValueError(f"Duplicate particle IDs in {path}")

    return Snapshot(
        step=step,
        ids=ids,
        positions=positions[order],
        unwrapped={
            axis: values[order]
            for axis, values in unwrapped.items()
        }
    )


def iter_snapshots(
    directory,
    time_base: TimeBase
) -> Iterable[Tuple[float, Snapshot]]:
    """Yield elapsed time and snapshot, one file at a time.

    Assumes a constant solver time step. Time is measured
    relative to the first available snapshot.
    """

    paths = discover_snapshots(directory)
    first_step = snapshot_step_number(paths[0])

    for path in paths:

        snapshot = read_snapshot(path)

        time = (
            snapshot.step - first_step
        ) * time_base.dt

        yield time, snapshot

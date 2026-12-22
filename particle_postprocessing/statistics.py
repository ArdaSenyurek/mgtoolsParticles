"""
Lagrangian ensemble statistics and dispersion diagnostics.
This module contains the numerical functionality. It does not import h5py, json or os.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class EnsembleStatistics:
    """Time-dependent ensemble displacement statistics."""

    steps: np.ndarray
    time: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    diffusivity: np.ndarray
    final_positions: np.ndarray

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.variance)

    @property
    def msd(self) -> np.ndarray:
        return self.variance + self.mean**2


def displacement(
    current: np.ndarray,
    reference: np.ndarray,
    absolute: bool = False
) -> np.ndarray:
    """Calculate displacement relative to a reference."""

    current = np.asarray(current, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    if current.shape != reference.shape:
        raise ValueError("Coordinate arrays have different shapes.")

    result = current - reference

    if absolute:
        result = np.abs(result)

    return result


def ensemble_moments(values: np.ndarray):
    """Return ensemble mean and population variance."""

    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a non-empty 1D ensemble.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Ensemble contains non-finite values.")

    mean = np.mean(values)
    variance = np.var(values, ddof=0)

    return float(mean), float(variance)


def effective_diffusivity(
    time: np.ndarray,
    variance: np.ndarray
) -> np.ndarray:
    """Calculate half the temporal derivative of variance.

    Uses backward finite differences. The first value is
    undefined and represented by NaN.
    """

    time = np.asarray(time, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)

    if (
        time.ndim != 1
        or variance.ndim != 1
        or time.shape != variance.shape
    ):
        raise ValueError("Expected equally sized 1D arrays.")

    if time.size == 0:
        raise ValueError("Empty time series.")

    if not np.all(np.isfinite(time)):
        raise ValueError("Non-finite time coordinates.")

    if not np.all(np.isfinite(variance)) or np.any(variance < 0):
        raise ValueError("Invalid variance values.")

    dt = np.diff(time)

    if np.any(dt <= 0):
        raise ValueError("Time must be strictly increasing.")

    result = np.full(time.shape, np.nan)

    result[1:] = np.diff(variance) / (2.0 * dt)

    return result


def ensemble_statistics(
    samples,
    axis: str = "x",
    unwrapped: bool = True,
    absolute_distance: bool = False
) -> EnsembleStatistics:
    """Compute displacement statistics from time-stamped snapshots.

    Requires a constant population of uniquely identified particles.
    Input snapshots must be sorted by ID.

    Processes snapshots sequentially to limit memory consumption.
    """

    steps = []
    times = []
    means = []
    variances = []

    initial_ids = None
    initial_positions = None

    for time, snapshot in samples:

        current = snapshot.coordinate(
            axis=axis,
            unwrapped=unwrapped
        )

        if initial_ids is None:

            initial_ids = snapshot.ids.copy()
            initial_positions = current.copy()

        elif not np.array_equal(snapshot.ids, initial_ids):

            raise ValueError(
                f"Particle population changed at step "
                f"{snapshot.step}"
            )

        disp = displacement(
            current,
            initial_positions,
            absolute=absolute_distance
        )

        mean, variance = ensemble_moments(disp)

        steps.append(snapshot.step)
        times.append(time)
        means.append(mean)
        variances.append(variance)

        final_positions = current

    if not steps:
        raise ValueError("No snapshots to process.")

    time = np.asarray(times, dtype=np.float64)
    variance = np.asarray(variances, dtype=np.float64)

    diffusivity = effective_diffusivity(time, variance)

    return EnsembleStatistics(
        steps=np.asarray(steps, dtype=np.int64),
        time=time,
        mean=np.asarray(means, dtype=np.float64),
        variance=variance,
        diffusivity=diffusivity,
        final_positions=final_positions.copy()
    )


def position_histogram(
    positions: np.ndarray,
    bins: int = 50,
    density: bool = False
):
    """Calculate a histogram of particle positions."""

    positions = np.asarray(positions, dtype=np.float64)

    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("Expected non-empty 1D positions.")

    if not np.all(np.isfinite(positions)):
        raise ValueError("Non-finite particle positions.")

    counts, edges = np.histogram(
        positions,
        bins=bins,
        density=density
    )

    centers = 0.5 * (edges[:-1] + edges[1:])

    return centers, counts, edges


def estimate_asymptotic_diffusivity(
    diffusivity: np.ndarray,
    fraction: float = 0.4
):
    """Estimate diffusivity over the final fraction of samples.

    This is a descriptive estimator, not proof of convergence.
    """

    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1].")

    values = np.asarray(diffusivity, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a non-empty 1D series.")

    start = int(len(values) * (1.0 - fraction))

    tail = values[start:]
    tail = tail[np.isfinite(tail)]

    if tail.size == 0:
        return np.nan, np.nan

    return float(np.mean(tail)), float(np.std(tail))

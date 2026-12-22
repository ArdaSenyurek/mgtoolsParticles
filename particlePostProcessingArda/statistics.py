
import numpy as np

from .io import Snapshot, TimeBase


def displacement(
    initial: Snapshot,
    current: Snapshot
) -> np.ndarray:
    """
    Compute particle displacements relative to an initial snapshot.

    Returns
    -------
    np.ndarray
        Particle displacements with shape (Np, 3).
    """

    # Ensure that corresponding rows represent the same particle.
    if not np.array_equal(initial.ids, current.ids):
        raise ValueError("Particle IDs do not match.")

    if current.step < initial.step:
        raise ValueError("Current snapshot precedes initial snapshot.")

    # Compute displacement using wrapped coordinates initially.
    delta = (
        current.positions.astype(float)
        - initial.positions.astype(float)
    )

    # Replace wrapped displacements with unwrapped displacements
    # wherever unwrapped coordinates are available.
    for axis, key in enumerate(("x_abs", "y_abs", "z_abs")):

        has_initial = key in initial.unwrapped
        has_current = key in current.unwrapped

        if has_initial != has_current:
            raise ValueError(f"Inconsistent availability of '{key}'.")

        if has_initial and has_current:
            delta[:, axis] = (
                current.unwrapped[key].astype(float)
                - initial.unwrapped[key].astype(float)
            )

    return delta


def ensemble_moments(
    displacements: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute ensemble mean and variance of particle displacements.

    Returns
    -------
    mean : np.ndarray
        Mean displacement along each coordinate, shape (3,).

    variance : np.ndarray
        Displacement variance along each coordinate, shape (3,).
    """

    if not isinstance(displacements, np.ndarray):
        raise TypeError("displacements must be a numpy ndarray.")

    if displacements.ndim != 2 or displacements.shape[1] != 3:
        raise ValueError("displacements must have shape (Np, 3).")

    if displacements.shape[0] == 0:
        raise ValueError("Particle ensemble cannot be empty.")

    if not np.isfinite(displacements).all():
        raise ValueError("Displacements must contain finite values.")

    mean = np.mean(displacements, axis=0)

    variance = np.var(
        displacements,
        axis=0,
        ddof=0
    )

    return mean, variance


def ensemble_statistics(
    snapshots: list[Snapshot],
    timebase: TimeBase
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the temporal evolution of ensemble statistics.

    Returns
    -------
    times : np.ndarray
        Elapsed physical times, shape (Nt,).

    means : np.ndarray
        Mean displacements, shape (Nt, 3).

    variances : np.ndarray
        Displacement variances, shape (Nt, 3).
    """

    if not snapshots:
        raise ValueError("At least one snapshot is required.")

    n_snapshots = len(snapshots)

    steps = np.array(
        [snapshot.step for snapshot in snapshots],
        dtype=np.int64
    )

    if np.any(np.diff(steps) <= 0):
        raise ValueError("Snapshot steps must be strictly increasing.")

    initial = snapshots[0]

    # Convert solver iteration numbers to elapsed physical time.
    times = (steps - initial.step) * timebase.dt

    means = np.empty((n_snapshots, 3), dtype=float)
    variances = np.empty((n_snapshots, 3), dtype=float)

    for i, snapshot in enumerate(snapshots):

        delta = displacement(initial, snapshot)

        means[i], variances[i] = ensemble_moments(delta)

    return times, means, variances


def effective_diffusivity(
    times: np.ndarray,
    variances: np.ndarray
) -> np.ndarray:
    """
    Compute effective diffusivity from displacement variance.

    D(t) = 0.5 * d(variance)/dt

    Returns
    -------
    np.ndarray
        Effective diffusivities, shape (Nt, 3).
    """

    times = np.asarray(times, dtype=float)
    variances = np.asarray(variances, dtype=float)

    if times.ndim != 1:
        raise ValueError("times must be a 1D array.")

    if times.size < 2:
        raise ValueError("At least two time points are required.")

    if variances.shape != (times.size, 3):
        raise ValueError("variances must have shape (Nt, 3).")

    if not np.isfinite(times).all():
        raise ValueError("Times must contain finite values.")

    if not np.isfinite(variances).all():
        raise ValueError("Variances must contain finite values.")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Times must be strictly increasing.")

    if np.any(variances < 0):
        raise ValueError("Variances cannot be negative.")

    edge_order = 2 if times.size >= 3 else 1

    variance_derivative = np.gradient(
        variances,
        times,
        axis=0,
        edge_order=edge_order
    )

    return 0.5 * variance_derivative


def position_histogram(
    snapshot: Snapshot,
    axis: int,
    bins: int | np.ndarray = 50,
    value_range: tuple[float, float] | None = None,
    density: bool = True,
    use_unwrapped: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a one-dimensional particle position histogram.

    Parameters
    ----------
    axis : int
        Coordinate direction: 0 = x, 1 = y, 2 = z.

    bins : int or np.ndarray
        Number of bins or explicit bin edges.

    density : bool
        If True, normalize the histogram as a probability density.

    use_unwrapped : bool
        If True, use the corresponding unwrapped coordinate.

    Returns
    -------
    histogram : np.ndarray
        Bin counts or probability densities.

    bin_edges : np.ndarray
        Histogram bin boundaries.
    """

    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2.")

    if use_unwrapped:

        key = ("x_abs", "y_abs", "z_abs")[axis]

        if key not in snapshot.unwrapped:
            raise ValueError(f"Unwrapped coordinate '{key}' is unavailable.")

        values = snapshot.unwrapped[key]

    else:
        values = snapshot.positions[:, axis]

    if values.size == 0:
        raise ValueError("Particle ensemble cannot be empty.")

    counts, bin_edges = np.histogram(
        values,
        bins=bins,
        range=value_range,
        density=False
    )

    if density:
        total = counts.sum()

        if total == 0:
            raise ValueError("No particles within histogram range.")

        bin_widths = np.diff(bin_edges)

        if np.any(bin_widths <= 0):
            raise ValueError("Histogram bin widths must be positive.")

        histogram = counts / (total * bin_widths)

    else:
        histogram = counts

    return histogram, bin_edges


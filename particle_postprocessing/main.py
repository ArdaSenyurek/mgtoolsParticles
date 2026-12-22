"""Example: compute longitudinal particle dispersion statistics."""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import (
    read_time_base,
    iter_snapshots,
    ensemble_statistics,
    position_histogram,
    estimate_asymptotic_diffusivity
)


def main():

    parser = argparse.ArgumentParser(
        description="MGLET particle ensemble statistics."
    )

    parser.add_argument(
        "--parameters",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--snapshots",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--axis",
        choices=["x", "y", "z"],
        default="x"
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=50
    )

    parser.add_argument(
        "--wrapped",
        action="store_true"
    )

    parser.add_argument(
        "--absolute-distance",
        action="store_true"
    )

    args = parser.parse_args()

    if args.bins <= 0:
        parser.error("--bins must be positive.")

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Establish the simulation time base.
    time_base = read_time_base(args.parameters)

    # Read one snapshot at a time.
    samples = iter_snapshots(
        args.snapshots,
        time_base
    )

    # Compute ensemble statistics.
    stats = ensemble_statistics(
        tqdm(samples, desc="Processing snapshots"),
        axis=args.axis,
        unwrapped=not args.wrapped,
        absolute_distance=args.absolute_distance
    )

    # Export human-readable time-series statistics.
    table = np.column_stack([
        stats.time,
        stats.mean,
        stats.std,
        stats.variance,
        stats.msd,
        stats.diffusivity
    ])

    text_file = args.output / f"{args.axis}_statistics.txt"

    with text_file.open("w") as file:

        file.write(
            "Step Time Mean Std Variance MSD D_eff\n"
        )

        for step, row in zip(stats.steps, table):
            values = " ".join(f"{v:.12e}" for v in row)
            file.write(f"{step} {values}\n")

    # Export typed numerical arrays for further analysis.
    np.savez(
        args.output / "stats_over_time.npz",
        steps=stats.steps,
        time=stats.time,
        mean=stats.mean,
        std=stats.std,
        variance=stats.variance,
        msd=stats.msd,
        diffusivity=stats.diffusivity
    )

    # Export final particle-position histogram.
    centers, counts, edges = position_histogram(
        stats.final_positions,
        bins=args.bins
    )

    histogram = np.column_stack([
        centers,
        counts
    ])

    np.savetxt(
        args.output / "last_timestep_histogram.csv",
        histogram,
        delimiter=",",
        header="bin_center,count",
        comments=""
    )

    # Descriptive late-time diffusivity estimate.
    D_mean, D_std = estimate_asymptotic_diffusivity(
        stats.diffusivity,
        fraction=0.4
    )

    print(f"\nSnapshots processed: {len(stats.time)}")
    print(f"Nominal snapshot dt: {time_base.dt_snapshot}")
    print(f"Late-time D_eff: {D_mean:.6e} ± {D_std:.6e}")
    print(f"Results written to: {args.output}")


if __name__ == "__main__":
    main()

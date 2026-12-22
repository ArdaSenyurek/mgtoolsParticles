from dataclasses import dataclass
import numpy as np
import h5py as hh
from pathlib import Path
import json
@dataclass
class TimeBase:
	dt: float
	snapshot_step:int

	def __post_init__(self):
		if isinstance(self.dt, bool) or not isinstance(self.dt, (int, float, np.floating, np.integer)):
			raise TypeError("dt must be a number, not a string")

		if not np.isfinite(self.dt):
			raise ValueError("dt must be finite (not NaN or inf)")	

		if self.dt <= 0:
			raise ValueError("dt must be positive")

		if isinstance(self.snapshot_step, bool) or not isinstance(self.snapshot_step, (int, np.integer)):
			raise TypeError("snapshot_step must be a number, not a string")

		if self.snapshot_step <= 0:
			raise ValueError("snapshot_step must be positive")
	@property
	def dt_snapshot(self) -> float:
		return self.dt * self.snapshot_step

@dataclass
class Snapshot:
	step: int
	ids: np.ndarray
	positions: np.ndarray
	unwrapped: dict[str, np.ndarray]

	def __post_init__(self):
			# 1. step check
			if isinstance(self.step, bool) or not isinstance(self.step, (int, np.integer)):
				raise TypeError("step must be an integer")
			if self.step < 0:
				raise ValueError("step must be non-negative")

			# 2. ids checks
			if not isinstance(self.ids, np.ndarray):
				raise TypeError("ids must be a numpy ndarray")

			if self.ids.ndim != 1:
				raise ValueError("ids must be a 1D ndarray.")

			if not np.issubdtype(self.ids.dtype, np.integer):
				raise TypeError("ids must have integer dtype.")

			# 3. positions checks
			if not isinstance(self.positions, np.ndarray):
				raise TypeError("positions must be a numpy ndarray")

			if not (np.issubdtype(self.positions.dtype, np.integer) or np.issubdtype(self.positions.dtype, np.floating)):
				raise TypeError("positions must have real numeric dtype.")

			if self.positions.ndim != 2:
				raise ValueError("positions must be 2D ndarray.")

			if self.positions.shape[1] != 3:
				raise ValueError("positions must have 3 columns.")

			if not np.isfinite(self.positions).all():
				raise ValueError("positions cannot contain NaN or inf.")

			# 4. Length match check (before deduplicating so indices align)
			n_particles = len(self.ids)
			if n_particles != self.positions.shape[0]:
				raise ValueError("Particle ID count must match position count.")

			# 5. unwrapped dict checks (validate against original Np before deduplication)
			if not isinstance(self.unwrapped, dict):
				raise TypeError("unwrapped must be a dictionary.")

			supported_coords = {"x_abs", "y_abs", "z_abs"}  # Update if you use another convention (e.g., {"xu", "yu", "zu"} or {0, 1, 2})

			for coord, arr in self.unwrapped.items():
				if coord not in supported_coords:
					raise ValueError(f"Unsupported coordinate key '{coord}'. Must be one of {supported_coords}.")

				if not isinstance(arr, np.ndarray) or arr.ndim != 1:
					raise ValueError(f"unwrapped['{coord}'] must be a 1D ndarray.")

				if len(arr) != n_particles:
					raise ValueError(f"unwrapped['{coord}'] must have {n_particles} elements, got {len(arr)}.")

				if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
					raise TypeError(f"unwrapped['{coord}'] must have real numeric dtype, got {arr.dtype}.")

				if not np.isfinite(arr).all():
					raise ValueError(f"unwrapped['{coord}'] must contain finite values.")

			if np.unique(self.ids).size != self.ids.size:
				raise ValueError("Duplicate particle IDs detected.")

def get_snapshot_step(path: Path) -> int:
    """Dosya adından (psnapshot_<step>.h5) step bilgisini çeker."""
    step_str = path.stem.split("_")[-1]
    try:
        return int(step_str)
    except ValueError as exc:
        raise ValueError(
            f"Filename '{path.name}' does not end with a valid integer step."
        ) from exc

def read_snapshot(path: Path | str) -> Snapshot:
    path = Path(path)

    # 1. Dosya adındaki step bilgisini doğrula
    snapshot_step = get_snapshot_step(path)

    # 2. HDF5 dosyasını oku
    with hh.File(path, "r") as file_snapshot:
        x = file_snapshot["x"][:]
        y = file_snapshot["y"][:]
        z = file_snapshot["z"][:]
        ids_arr = file_snapshot["ipart"][:]

        unwrapped = {}
        for key in ("x_abs", "y_abs", "z_abs"):
            if key in file_snapshot:
                unwrapped[key] = file_snapshot[key][:]

    # Sorting ÖNCESİ Raw Shape Validation
    raw_datasets = {"ipart": ids_arr, "x": x, "y": y, "z": z}
    for name, arr in raw_datasets.items():
        if arr.ndim != 1:
            raise ValueError(
                f"Dataset '{name}' in '{path.name}' must be 1D, got shape {arr.shape}."
            )

    n_ids = ids_arr.shape[0]
    for name in ("x", "y", "z"):
        if raw_datasets[name].shape[0] != n_ids:
            raise ValueError(
                f"Shape mismatch in '{path.name}': 'ipart' has {n_ids} elements, "
                f"but '{name}' has {raw_datasets[name].shape[0]}."
            )

    for key, arr in unwrapped.items():
        if arr.ndim != 1 or arr.shape[0] != n_ids:
            raise ValueError(
                f"Dataset '{key}' in '{path.name}' must be 1D with {n_ids} elements, "
                f"got shape {arr.shape}."
            )

    # 4. Sorting (Tüm uzunluklar doğrulandıktan sonra güvenle sırala)
    order = np.argsort(ids_arr)
    ids_arr = ids_arr[order]
    positions_arr = np.column_stack((x, y, z))[order]
    unwrapped = {k: v[order] for k, v in unwrapped.items()}

    # 5. Snapshot nesnesini oluştur ve kalan tip/sonluluk kontrollerini çalıştır
    return Snapshot(
        step=snapshot_step,
        ids=ids_arr,
        positions=positions_arr,
        unwrapped=unwrapped,
    )

def discover_snapshots(directory: Path | str) -> list[Path]:
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory '{directory}' does not exist."
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"'{directory}' is not a directory."
        )

    snapshots = sorted(
        (path for path in directory.glob("psnapshot_*.h5")
         if path.is_file()),
        key=get_snapshot_step
    )

    if not snapshots:
        raise ValueError(
            f"No particle snapshots found in '{directory}'."
        )

    steps = [get_snapshot_step(path) for path in snapshots]

    if len(set(steps)) != len(steps):
        raise ValueError("Duplicate snapshot steps detected.")

    return snapshots

def read_timebase(path: Path | str) -> TimeBase:
	with open(path, "r", encoding="utf-8") as f:
		data = json.load(f)
		
	return TimeBase(data["time"]["dt"], data["particles"]["snapshot_step"])

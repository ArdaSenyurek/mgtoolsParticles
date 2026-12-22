from dataclasses import dataclass
import numpy as np
import h5py as hh
from pathlib import Path
@dataclass
class TimeBase:
	dt: float
	snapshot_step:int

	def __post_init__(self):
		if self.dt <= 0:
			raise ValueError("dt must be positive")

		if self.snapshot_step <= 0:
			raise ValueError("snapshot_step must be positive")
	@property
	def dt_snapshot(self):
		return self.dt * self.snapshot_step

@dataclass
class Snapshot:
	step: int
	ids: np.ndarray
	positions: np.ndarray
	unwrapped: dict # belki bazi comp. unwrapped olmayabilir. o yuzden dict

	def __post_init__(self):
		if self.positions.ndim != 2:
			raise ValueError("positions must be 2D ndarray.")

		if self.positions.shape[1] != 3:
			raise ValueError("positions must have 3 columns")

		if len(self.ids) != self.positions.shape[0]:
			raise ValueError("Particle ID count must match position count")




def read_snapshots(path) -> Snapshot:

	with hh.File(path, "r") as file_snapshot:
		x = file_snapshot["x"][:]
		y = file_snapshot["y"][:]
		z = file_snapshot["z"][:]

		idsArr = file_snapshot["ipart"][:]

		order = np.argsort(idsArr)

		idsArr = idsArr[order]


		positionArr = np.column_stack((x,y,z))

		positionsArr = positionsArr[order]
		
		unwrapped = {k:v[order] for k, v in unwrapped.items()}

		if "x_abs" in file_snapshot:
			unwrapped["x_abs"] = file_snapshot["x_abs"][:]

		if "y_abs" in file_snapshot:
			unwrapped["y_abs"] = file_snapshot["y_abs"][:]

		if "z_abs" in file_snapshot:
			unwrapped["z_abs"] = file_snapshot["z_abs"][:]

	# .stem gives "psnapshot_00000000" (strips folders and ".h5")
	filename_no_ext = Path(path).stem

	# Split by "_" and grab the last piece
	num_str = filename_no_ext.split("_")[-1]  # "00000000"
	snapshotStep = int(num_str)

	snapshotObj = Snapshot( 
						snapshotStep, 
						idsArr,
						positionArr,
						unwrapped,
					)

	return snapshotObj


def discover_snapshots(directory):
	
	def get_snapshotstep(path) -> int:
		return int(path.stem.split("_")[-1])

	return sorted(directory.glob("psnapshot_*.h5"), key=get_snapshotstep)


def read_timebase(path) -> TimeBase:
	with open(path, "r", encoding="utf-8") as f:
		data = json.load(f)
		
	return TimeBase(data["time"]["dt"], data["particles"]["snapshot_step"])


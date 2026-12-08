from pathlib import Path

import h5py
import numpy as np


def require_hdf5_1_14_6() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "scale-offset v1 fixture requires HDF5 1.14.6, found "
            + h5py.version.hdf5_version
        )


def generate(destination: Path) -> None:
    require_hdf5_1_14_6()
    values = np.array(
        [-(2**31), 2**31 - 1, -(2**31), 2**31 - 1], dtype="<i4"
    )
    with h5py.File(destination, "w", libver="earliest") as handle:
        handle.create_dataset(
            "v1",
            data=values,
            chunks=(2,),
            fillvalue=7,
            compression="scaleoffset",
            scaleoffset=0,
            track_times=False,
        )
        sparse = handle.create_dataset(
            "v1_sparse",
            shape=(4,),
            dtype="<i4",
            chunks=(2,),
            fillvalue=7,
            compression="scaleoffset",
            scaleoffset=0,
            track_times=False,
        )
        sparse[0:2] = np.array([10, 20], dtype="<i4")
    print(
        f"Generated {destination} with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


if __name__ == "__main__":
    generate(
        Path(__file__).resolve().parents[1]
        / "testdata"
        / "scaleoffset_full_v1.h5"
    )

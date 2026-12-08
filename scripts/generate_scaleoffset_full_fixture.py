from pathlib import Path

import h5py
import numpy as np


def require_hdf5_1_14_6() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "scale-offset full-precision fixture requires HDF5 1.14.6, found "
            + h5py.version.hdf5_version
        )


def generate(destination: Path) -> None:
    require_hdf5_1_14_6()
    cases = [
        (
            "int32_auto_full",
            np.array([-(2**31), 2**31 - 1, -(2**31), 2**31 - 1], dtype="<i4"),
            7,
            {},
        ),
        (
            "int16_be_auto_full",
            np.array([-32768, 32767, -32768, 32767], dtype=">i2"),
            7,
            {},
        ),
        (
            "float32_auto_full",
            np.array([-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype="<f4"),
            -9.5,
            {},
        ),
        (
            "float32_be_auto_full",
            np.array([-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype=">f4"),
            -9.5,
            {},
        ),
        (
            "float64_auto_full",
            np.array([-1.0e20, 1.0e20, -1.0e20, 1.0e20], dtype="<f8"),
            -9.5,
            {},
        ),
        (
            "float32_pipeline_full",
            np.array([-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype="<f4"),
            -9.5,
            {"compression": "gzip", "compression_opts": 6},
        ),
    ]
    with h5py.File(destination, "w", libver="latest") as handle:
        for name, values, fill, additional in cases:
            options = {
                "compression": "scaleoffset",
                "scaleoffset": 0,
                "track_times": False,
            }
            options.update(additional)
            handle.create_dataset(
                name,
                data=values,
                chunks=(2,),
                fillvalue=fill,
                **options,
            )
    print(
        f"Generated {destination} with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


if __name__ == "__main__":
    generate(
        Path(__file__).resolve().parents[1]
        / "testdata"
        / "scaleoffset_full.h5"
    )

"""Verify fixed-array chunk appends and HDF5 continued writes."""

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def create_source(path: Path, width: int, filtered: bool, big_endian: bool) -> None:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, 8)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(
        bytes(path), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl
    )
    dtype = ">i4" if big_endian else "<i4"
    filters = {"compression": "gzip", "shuffle": True} if filtered else {}
    with h5py.File(fid) as handle:
        dataset = handle.create_dataset(
            "resizable",
            shape=(3, 4),
            maxshape=(6, 8),
            chunks=(2, 3),
            dtype=dtype,
            fillvalue=-9,
            **filters,
        )
        dataset[:] = np.arange(12, dtype=dtype).reshape(3, 4)


def append(source: Path, output: Path) -> None:
    subprocess.run(
        [
            "moon",
            "run",
            "src/cmd/free_space_demo",
            "--target",
            "native",
            "--",
            "append-fixed",
            str(source),
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("fixed-array append verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-fixed-append-") as name:
        directory = Path(name)
        for width in (4, 8):
            for filtered in (False, True):
                for big_endian in (False, True):
                    source = directory / f"source-{width}-{filtered}-{big_endian}.h5"
                    output = directory / f"output-{width}-{filtered}-{big_endian}.h5"
                    dtype = ">i4" if big_endian else "<i4"
                    create_source(source, width, filtered, big_endian)
                    append(source, output)
                    expected = np.full((5, 6), -9, dtype=dtype)
                    expected[:3, :4] = np.arange(12, dtype=dtype).reshape(3, 4)
                    expected[3:, 4:] = np.array(
                        [[100, 101], [102, 103]], dtype=dtype
                    )
                    with h5py.File(output, "r+") as handle:
                        dataset = handle["resizable"]
                        assert dataset.shape == (5, 6)
                        assert dataset.maxshape == (6, 8)
                        np.testing.assert_array_equal(dataset[:], expected)
                        dataset.resize((6, 8))
                        dataset[5, 6:] = [7, 8]
                        handle.create_dataset("later", data=np.arange(64))
                    with h5py.File(output, "r") as handle:
                        dataset = handle["resizable"]
                        assert dataset.shape == (6, 8)
                        np.testing.assert_array_equal(
                            dataset[5], [-9, -9, -9, -9, -9, -9, 7, 8]
                        )
                        np.testing.assert_array_equal(
                            handle["later"][:], np.arange(64)
                        )
    print("Verified fixed-array append and HDF5 continued writes with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

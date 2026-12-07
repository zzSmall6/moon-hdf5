"""Verify single-chunk resize and append behavior with HDF5 1.14.6."""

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
            "data",
            shape=(4, 4),
            maxshape=(4, 4),
            chunks=(4, 4),
            dtype=dtype,
            fillvalue=-1,
            **filters,
        )
        dataset[:] = np.arange(16, dtype=dtype).reshape(4, 4)
        dataset.resize((2, 4))


def run_demo(demo: str, *args: str) -> None:
    subprocess.run(
        ["moon", "run", f"src/cmd/{demo}", "--target", "native", "--", *args],
        cwd=ROOT,
        check=True,
    )


def append_single(source: Path, output: Path) -> None:
    run_demo("free_space_demo", "append-single", str(source), str(output))


def resize(source: Path, output: Path, shape: str) -> None:
    run_demo("resize_demo", str(source), str(output), "/data", shape)


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("single-chunk verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-single-") as name:
        directory = Path(name)
        for width in (4, 8):
            for filtered in (False, True):
                for big_endian in (False, True):
                    stem = f"{width}-{filtered}-{big_endian}"
                    source = directory / f"source-{stem}.h5"
                    appended = directory / f"appended-{stem}.h5"
                    partial = directory / f"partial-{stem}.h5"
                    empty = directory / f"empty-{stem}.h5"
                    dtype = ">i4" if big_endian else "<i4"
                    create_source(source, width, filtered, big_endian)
                    append_single(source, appended)
                    expected = np.empty((4, 4), dtype=dtype)
                    expected[:2] = np.arange(8, dtype=dtype).reshape(2, 4)
                    expected[2:] = np.arange(100, 108, dtype=dtype).reshape(2, 4)
                    with h5py.File(appended, "r") as handle:
                        dataset = handle["data"]
                        assert dataset.shape == (4, 4)
                        assert dataset.maxshape == (4, 4)
                        assert dataset.chunks == (4, 4)
                        assert dataset.id.get_num_chunks() == 1
                        np.testing.assert_array_equal(dataset[:], expected)

                    resize(appended, partial, "1,3")
                    with h5py.File(partial, "r+") as handle:
                        dataset = handle["data"]
                        assert dataset.shape == (1, 3)
                        np.testing.assert_array_equal(dataset[:], [[0, 1, 2]])
                        dataset.resize((4, 4))
                        expected = np.full((4, 4), -1, dtype=dtype)
                        expected[0, :3] = [0, 1, 2]
                        np.testing.assert_array_equal(dataset[:], expected)
                        dataset[3, 3] = 42
                        handle.create_dataset("later", data=np.arange(32))
                    with h5py.File(partial, "r") as handle:
                        assert handle["data"][3, 3] == 42
                        np.testing.assert_array_equal(
                            handle["later"][:], np.arange(32)
                        )

                    resize(appended, empty, "0,4")
                    with h5py.File(empty, "r+") as handle:
                        dataset = handle["data"]
                        assert dataset.shape == (0, 4)
                        assert dataset.id.get_num_chunks() == 0
                        dataset.resize((4, 4))
                        np.testing.assert_array_equal(
                            dataset[:], np.full((4, 4), -1, dtype=dtype)
                        )
    print("Verified single-chunk resize, append and zero-extent fills with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

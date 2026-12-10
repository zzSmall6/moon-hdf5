"""Verify implicit chunk-index deletion, relocation, resize and append."""

import ctypes
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from verify_space_reuse import edit, sections


ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> None:
    subprocess.run(
        ["moon", "run", "src/cmd/free_space_demo", "--target", "native", "--", *args],
        cwd=ROOT,
        check=True,
    )


def chunk_index_type(dataset: h5py.Dataset) -> int:
    library = ctypes.CDLL(h5py.h5f.__file__)
    query = library.H5Dget_chunk_index_type
    query.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    value = ctypes.c_int()
    assert query(dataset.id.id, ctypes.byref(value)) >= 0
    return value.value


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("implicit lifecycle verification requires HDF5 1.14.6")
    source = ROOT / "testdata" / "implicit_space.h5"
    with h5py.File(source, "r") as handle:
        dataset = handle["implicit/extendible"]
        assert chunk_index_type(dataset) == 2
        assert dataset.shape == (4, 6) and dataset.maxshape == (8, 12)
        grid = [
            (maximum + width - 1) // width
            for maximum, width in zip(dataset.maxshape, dataset.chunks)
        ]
        span = np.prod(grid) * np.prod(dataset.chunks) * dataset.dtype.itemsize
        assert span == 384
        address = dataset.id.get_chunk_info(0).byte_offset
        header_address = h5py.h5o.get_info(dataset.id).addr
        live = handle["implicit/live"][:]
        keep = handle["keep"][:]
        values = dataset[:]
        assert handle["implicit/empty"].shape == (0, 4)
        free = handle.id.get_freespace()
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-implicit-life-") as directory:
        temporary = Path(directory)
        deleted = temporary / "deleted.h5"
        edit("delete", source, "/implicit/extendible", deleted)
        with h5py.File(deleted, "r") as handle:
            assert "implicit/extendible" not in handle
            assert handle.id.get_freespace() >= free + span
            free_sections = sections(handle)
            assert sum(length for _, length in free_sections) == handle.id.get_freespace()
            assert any(
                start <= header_address < start + length
                for start, length in free_sections
            )
            assert any(
                start <= address and address + span <= start + length
                for start, length in free_sections
            )
            np.testing.assert_array_equal(handle["implicit/live"][:], live)
            np.testing.assert_array_equal(handle["keep"][:], keep)

        moved = temporary / "moved.h5"
        edit("relocate", source, "/implicit/extendible", moved)
        with h5py.File(moved, "r") as handle:
            dataset = handle["implicit/extendible"]
            assert chunk_index_type(dataset) == 2
            assert dataset.id.get_chunk_info(0).byte_offset != address
            assert handle.id.get_freespace() == free
            np.testing.assert_array_equal(dataset[:], values)
            np.testing.assert_array_equal(handle["implicit/live"][:], live)

        shrunk = temporary / "shrunk.h5"
        run("resize", source, "/implicit/extendible", "implicit-small", str(shrunk))
        with h5py.File(shrunk, "r") as handle:
            dataset = handle["implicit/extendible"]
            assert chunk_index_type(dataset) == 2
            assert dataset.shape == (3, 4)
            assert handle.id.get_freespace() >= free
            assert all(
                not (start < address + span and address < start + length)
                for start, length in sections(handle)
            )
            np.testing.assert_array_equal(
                dataset[:], values[:3, :4]
            )

        regrown = temporary / "regrown.h5"
        run("resize", shrunk, "/implicit/extendible", "implicit-full", str(regrown))
        expected_regrown = values.copy()
        expected_regrown[:, 4:] = -4
        expected_regrown[3, :] = -4
        with h5py.File(regrown, "r") as handle:
            dataset = handle["implicit/extendible"]
            assert chunk_index_type(dataset) == 2
            assert dataset.shape == (4, 6)
            assert handle.id.get_freespace() >= free
            assert all(
                not (start < address + span and address < start + length)
                for start, length in sections(handle)
            )
            np.testing.assert_array_equal(dataset[:], expected_regrown)

        zero_grown = temporary / "zero-grown.h5"
        run("resize", source, "/implicit/empty", "implicit-zero-grow", str(zero_grown))
        with h5py.File(zero_grown, "r") as handle:
            dataset = handle["implicit/empty"]
            assert chunk_index_type(dataset) == 2
            assert dataset.shape == (2, 3)
            assert handle.id.get_freespace() >= free
            np.testing.assert_array_equal(
                dataset[:], np.full((2, 3), -4, dtype="<i4")
            )

        appended = temporary / "appended.h5"
        run("append-implicit", source, str(appended))
        expected_appended = np.full((6, 9), -4, dtype="<i4")
        expected_appended[:4, :6] = values
        expected_appended[4:, 6:] = np.arange(100, 106, dtype="<i4").reshape(2, 3)
        with h5py.File(appended, "r+") as handle:
            dataset = handle["implicit/extendible"]
            assert chunk_index_type(dataset) == 2
            assert dataset.shape == (6, 9)
            assert handle.id.get_freespace() >= free
            assert all(
                not (start < address + span and address < start + length)
                for start, length in sections(handle)
            )
            np.testing.assert_array_equal(dataset[:], expected_appended)
            handle.create_dataset("after", data=np.arange(96, dtype="<i4"))
        with h5py.File(appended, "r") as handle:
            np.testing.assert_array_equal(
                handle["after"][:], np.arange(96, dtype="<i4")
            )
            np.testing.assert_array_equal(handle["implicit/live"][:], live)
            np.testing.assert_array_equal(handle["keep"][:], keep)
    print("Verified implicit chunk deletion, relocation, resize and append")


if __name__ == "__main__":
    verify()

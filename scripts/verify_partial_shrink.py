"""Compare partial-chunk resize semantics against HDF5 1.14.6."""

from pathlib import Path
import tempfile
import resource
import subprocess

import h5py
import numpy as np

from verify_shrink_space import ROOT, resize


def bound_memory() -> None:
    limit = 1024 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def sparse_resize(source: Path, output: Path, shape: str) -> None:
    subprocess.run(["moon", "run", "src/cmd/free_space_demo", "--target", "native",
                    "--", "resize", str(source), "/data", shape, str(output)],
                   cwd=ROOT, check=True, preexec_fn=bound_memory, timeout=45)


def verify_sparse(temporary: Path) -> None:
    for modern in (False, True):
        for array in (False, True):
            for filtered in (False, True):
                source = temporary / f"sparse-{modern}-{array}-{filtered}.h5"
                small = source.with_suffix(".small.h5")
                grown = source.with_suffix(".grown.h5")
                with h5py.File(source, "w", libver="latest" if modern else "earliest") as handle:
                    dataset = handle.create_dataset(
                        "data", shape=(1000000000, 4), dtype="<i4", chunks=(2, 2),
                        maxshape=(None, 4) if array else (None, None), fillvalue=-1,
                        **({"compression": "gzip", "shuffle": True, "fletcher32": True} if filtered else {}))
                    dataset[:4, :] = np.arange(16, dtype="<i4").reshape(4, 4)
                    dataset[-2:, :] = np.arange(100, 108, dtype="<i4").reshape(2, 4)
                    original = dataset.id.read_direct_chunk((0, 0))
                    address = dataset.id.get_chunk_info_by_coord((0, 0)).byte_offset
                sparse_resize(source, small, "sparse-partial")
                with h5py.File(small, "r") as handle:
                    dataset = handle["data"]
                    np.testing.assert_array_equal(dataset[:4, :], np.arange(16).reshape(4, 4)[:, :3])
                    np.testing.assert_array_equal(dataset[-1, :], [100, 101, 102])
                    assert dataset.id.read_direct_chunk((0, 0)) == original
                    assert dataset.id.get_chunk_info_by_coord((0, 0)).byte_offset == address
                sparse_resize(small, grown, "sparse-large")
                with h5py.File(grown, "r+") as handle:
                    expected = np.arange(16).reshape(4, 4)
                    expected[:, 3] = -1
                    np.testing.assert_array_equal(handle["data"][:4, :], expected)
                    np.testing.assert_array_equal(handle["data"][-2:, :], [[100, 101, 102, -1], [-1] * 4])
                    assert handle["data"][500000000, 0] == -1
                    handle["data"][-1, :] = 42
                with h5py.File(grown, "r") as handle:
                    np.testing.assert_array_equal(handle["data"][-1, :], [42] * 4)
                assert grown.stat().st_size < source.stat().st_size + 1024 * 1024


def verify_numeric_filters(temporary: Path) -> None:
    for dtype in ("<i4", ">i4", "<f4", ">f8"):
        for scaled in (False, True):
            source = temporary / f"numeric-{dtype[0] == '>'}-{dtype[1:]}-{scaled}.h5"
            small = source.with_suffix(".small.h5")
            grown = source.with_suffix(".grown.h5")
            values = np.arange(16).reshape(4, 4).astype(dtype)
            if "f" in dtype:
                values /= 2
            with h5py.File(source, "w", libver="latest") as handle:
                handle.create_dataset(
                    "data", data=values, chunks=(2, 2), maxshape=(None, None), fillvalue=-1,
                    **({"scaleoffset": 0 if "i" in dtype else 2} if scaled else {"compression": "gzip"}))
            with h5py.File(source, "r") as handle:
                values = handle["data"][:]
                original = handle["data"].id.read_direct_chunk((0, 0))
            resize(source, small, "partial")
            with h5py.File(small, "r") as handle:
                np.testing.assert_array_equal(handle["data"][:], values[:3, :3])
                assert handle["data"].id.read_direct_chunk((0, 0)) == original
            resize(small, grown, "large")
            expected = np.full((4, 4), -1, dtype=dtype)
            expected[:3, :3] = values[:3, :3]
            with h5py.File(grown, "r+") as handle:
                np.testing.assert_array_equal(handle["data"][:], expected)
                handle["data"][3, :] = 42
            with h5py.File(grown, "r") as handle:
                np.testing.assert_array_equal(handle["data"][3, :], [42] * 4)

    source = temporary / "raw-bits.h5"
    small = source.with_suffix(".small.h5")
    grown = source.with_suffix(".grown.h5")
    bits = np.array([0x7FF8000000000042, 0x8000000000000000,
                     0x3FF0000000000001, 0xFFF0000000000000] * 4,
                    dtype=">u8").reshape(4, 4)
    with h5py.File(source, "w", libver="latest") as handle:
        handle.create_dataset("data", data=bits.view(">f8"), chunks=(2, 2),
                              maxshape=(None, None), fillvalue=-1, compression="gzip")
    resize(source, small, "partial")
    resize(small, grown, "large")
    expected = np.full((4, 4), 0xBFF0000000000000, dtype=">u8")
    expected[:3, :3] = bits[:3, :3]
    with h5py.File(grown, "r") as handle:
        np.testing.assert_array_equal(handle["data"][:].view(">u8"), expected)


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("partial shrink verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-partial-") as directory:
        temporary = Path(directory)
        for modern in (False, True):
            for array in (False, True):
                for reserve in (False, True):
                    for filtered in (False, True):
                        source = temporary / f"{modern}-{array}-{reserve}-{filtered}.h5"
                        small = source.with_suffix(".small.h5")
                        grown = source.with_suffix(".grown.h5")
                        with h5py.File(source, "w", libver="latest" if modern else "earliest",
                                       **({"fs_strategy": "fsm", "fs_persist": True} if reserve else {})) as handle:
                            handle.create_group("edits")
                            values = np.arange(16, dtype="<i4").reshape(4, 4)
                            handle.create_dataset("data", data=values, chunks=(2, 2),
                                                  maxshape=(None, 4) if array else (None, None),
                                                  fillvalue=-1,
                                                  **({"compression": "gzip", "shuffle": True, "fletcher32": True} if filtered else {}))
                            handle.create_dataset("keep", data=np.arange(64))
                        resize(source, small, "partial")
                        with h5py.File(small, "r") as handle:
                            np.testing.assert_array_equal(handle["data"][:], values[:3, :3])
                        resize(small, grown, "large")
                        expected = np.full((4, 4), -1, dtype="<i4")
                        expected[:3, :3] = values[:3, :3]
                        with h5py.File(grown, "r+") as handle:
                            np.testing.assert_array_equal(handle["data"][:], expected)
                            handle["data"][:] = values
                            handle["edits"].create_dataset("new", data=np.arange(128))
                        with h5py.File(grown, "r") as handle:
                            np.testing.assert_array_equal(handle["data"][:], values)
                            np.testing.assert_array_equal(handle["keep"][:], np.arange(64))
                        if not array:
                            resize(source, small, "mixed")
                            expected = np.full((3, 6), -1, dtype="<i4")
                            expected[:, :4] = values[:3]
                            with h5py.File(small, "r") as handle:
                                np.testing.assert_array_equal(handle["data"][:], expected)
        verify_sparse(temporary)
        verify_numeric_filters(temporary)
    print("Verified partial shrink, numeric encodings and sparse 16 GB extents under a 1 GB process limit")


if __name__ == "__main__":
    verify()

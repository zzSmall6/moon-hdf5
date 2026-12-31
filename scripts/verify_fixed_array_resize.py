"""Verify fixed-array chunk resize and heap ownership with HDF5 1.14.6."""

from pathlib import Path
import tempfile

import h5py
import numpy as np

from verify_shrink_space import resize


def create_file(path: Path, width: int) -> h5py.File:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(width, 8)
    fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(
        bytes(path), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl
    )
    return h5py.File(fid)


def check_numeric(directory: Path, width: int, filtered: bool, big_endian: bool) -> None:
    source = directory / f"numeric-{width}-{filtered}-{big_endian}.h5"
    small = source.with_suffix(".small.h5")
    grown = source.with_suffix(".grown.h5")
    empty = source.with_suffix(".empty.h5")
    lifted = source.with_suffix(".lifted.h5")
    dtype = ">i4" if big_endian else "<i4"
    values = np.arange(16, dtype=dtype).reshape(4, 4)
    filters = {"compression": "gzip", "shuffle": True} if filtered else {}
    with create_file(source, width) as handle:
        dataset = handle.create_dataset(
            "data",
            shape=(4, 4),
            maxshape=(4, 4),
            chunks=(2, 2),
            dtype=dtype,
            fillvalue=-1,
            **filters,
        )
        dataset[:] = values

    resize(source, small, "small")
    with h5py.File(small, "r") as handle:
        dataset = handle["data"]
        assert dataset.shape == (2, 4)
        assert dataset.id.get_num_chunks() == 2
        np.testing.assert_array_equal(dataset[:], values[:2])

    resize(small, grown, "large")
    expected = np.full((4, 4), -1, dtype=dtype)
    expected[:2] = values[:2]
    with h5py.File(grown, "r+") as handle:
        dataset = handle["data"]
        assert dataset.shape == (4, 4)
        np.testing.assert_array_equal(dataset[:], expected)
        dataset[3, :] = 42
        handle.create_dataset("later", data=np.arange(64))
    with h5py.File(grown, "r") as handle:
        np.testing.assert_array_equal(handle["data"][3, :], [42] * 4)
        np.testing.assert_array_equal(handle["later"][:], np.arange(64))
        grown_free = handle.id.get_freespace()
        remaining = sum(
            handle["data"].id.get_chunk_info(index).size
            for index in range(handle["data"].id.get_num_chunks())
        )
    resize(grown, empty, "empty")
    with h5py.File(empty, "r") as handle:
        assert handle["data"].shape == (0, 4)
        assert handle["data"].id.get_num_chunks() == 0
        assert handle.id.get_freespace() > grown_free + remaining
    resize(empty, lifted, "large")
    with h5py.File(lifted, "r+") as handle:
        np.testing.assert_array_equal(
            handle["data"][:], np.full((4, 4), -1, dtype=dtype)
        )
        handle["data"][1, 1] = 99
    with h5py.File(lifted, "r") as handle:
        expected_empty = np.full((4, 4), -1, dtype=dtype)
        expected_empty[1, 1] = 99
        np.testing.assert_array_equal(handle["data"][:], expected_empty)


def nested_text(value) -> list[str]:
    return [
        item.decode("utf-8") if isinstance(item, bytes) else item
        for item in value
    ]


def check_nested_vlen(directory: Path, width: int) -> None:
    source = directory / f"nested-{width}.h5"
    small = source.with_suffix(".small.h5")
    grown = source.with_suffix(".grown.h5")
    expected = [
        [[] if (row + column) % 3 == 0 else [f"v-{row}-{column}", ""]
         for column in range(4)]
        for row in range(4)
    ]
    nested_type = h5py.vlen_dtype(h5py.string_dtype("utf-8"))
    with create_file(source, width) as handle:
        dataset = handle.create_dataset(
            "data",
            shape=(4, 4),
            maxshape=(4, 4),
            chunks=(2, 2),
            dtype=nested_type,
            compression="gzip",
            shuffle=True,
        )
        for row in range(4):
            for column in range(4):
                dataset[row, column] = np.array(
                    expected[row][column], dtype=object
                )

    resize(source, small, "partial")
    with h5py.File(small, "r") as handle:
        dataset = handle["data"]
        assert dataset.shape == (3, 3)
        for row in range(3):
            for column in range(3):
                assert nested_text(dataset[row, column]) == expected[row][column]

    resize(small, grown, "large")
    with h5py.File(grown, "r+") as handle:
        dataset = handle["data"]
        assert dataset.shape == (4, 4)
        for row in range(4):
            for column in range(4):
                actual = nested_text(dataset[row, column])
                assert actual == (expected[row][column] if row < 3 and column < 3 else [])
        dataset[1, 1] = np.array(["after", "数据"], dtype=object)
        handle.create_dataset("later", data=np.arange(32))
    with h5py.File(grown, "r+") as handle:
        assert nested_text(handle["data"][1, 1]) == ["after", "数据"]
        np.testing.assert_array_equal(handle["later"][:], np.arange(32))
        handle["data"].resize((1, 1))
    with h5py.File(grown, "r") as handle:
        assert nested_text(handle["data"][0, 0]) == expected[0][0]


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("fixed-array resize verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-fixed-array-") as name:
        directory = Path(name)
        for width in (4, 8):
            for filtered in (False, True):
                for big_endian in (False, True):
                    check_numeric(directory, width, filtered, big_endian)
            check_nested_vlen(directory, width)
    print("Verified fixed-array resize, fills and nested heap ownership with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

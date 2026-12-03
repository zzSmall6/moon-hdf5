"""Verify fixed-base variable-length sequence shrink and HDF5 heap ownership."""

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from verify_shrink_space import ROOT, resize


def read_values(dataset) -> list:
    return [[np.asarray(dataset[row, column]).tolist() for column in range(dataset.shape[1])]
            for row in range(dataset.shape[0])]


def check_resize(source: Path, directory: Path, fill: list, array: bool) -> None:
    small = directory / "small.h5"
    grown = directory / "grown.h5"
    with h5py.File(source, "r+") as handle:
        original = read_values(handle["data"])
    cases = [("partial", (3, 3)), ("small", (2, 4)), ("empty", (0, 4))]
    if not array:
        cases.append(("mixed", (3, 6)))
    for mode, shape in cases:
        resize(source, small, mode)
        expected = [[original[row][column] if row < 4 and column < 4 else fill
                     for column in range(shape[1])] for row in range(shape[0])]
        with h5py.File(small, "r+") as handle:
            assert read_values(handle["data"]) == expected, (source, mode, "small")
        resize(small, grown, "large")
        expected = [[original[row][column] if row < shape[0] and column < shape[1] else fill
                     for column in range(4)] for row in range(4)]
        with h5py.File(grown, "r+") as handle:
            dataset = handle["data"]
            assert read_values(dataset) == expected, (source, mode, "grown")
            base = h5py.check_vlen_dtype(dataset.dtype)
            for row, column in ((2, 3), (3, 2), (3, 3), (2, 2), (2, 0), (0, 2)):
                value = [row * 10 + column, -99]
                dataset[row, column] = np.asarray(value, dtype=base.newbyteorder("="))
                expected[row][column] = value
                assert read_values(dataset) == expected, (source, mode, row, column)
            handle.create_dataset("later", data=np.arange(64))
        with h5py.File(grown, "r+") as handle:
            dataset = handle["data"]
            assert read_values(dataset) == expected
            dataset.resize((5, 4))
            assert read_values(dataset)[4] == [fill] * 4
            dataset[4, 0] = np.asarray([42], dtype=base.newbyteorder("="))
        with h5py.File(grown, "r+") as handle:
            assert read_values(handle["data"]) == expected + [[[42], fill, fill, fill]]
            if "keep" in handle:
                assert handle["keep"][0].tolist() == [99, 100]
        subprocess.run(["moon", "run", "src/cmd/main", "--target", "native", "--",
                        "stats", str(grown), "/data"], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        with h5py.File(grown, "r+") as handle:
            handle["data"].resize((1, 1))
            assert read_values(handle["data"]) == [[expected[0][0]]]
        with h5py.File(grown, "r+") as handle:
            assert read_values(handle["data"]) == [[expected[0][0]]]
            if "keep" in handle:
                assert handle["keep"][0].tolist() == [99, 100]


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("sequence shrink verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-sequence-shrink-") as name:
        directory = Path(name)
        for modern in (False, True):
            for width in (4, 8):
                for array in (False, True):
                    for filtered in (False, True):
                        source = directory / "source.h5"
                        fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
                        fcpl.set_sizes(width, 8)
                        fcpl.set_userblock(512)
                        if filtered:
                            fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
                        fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
                        if modern:
                            fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
                        fid = h5py.h5f.create(bytes(source), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
                        with h5py.File(fid) as handle:
                            dataset = handle.create_dataset(
                                "data", shape=(4, 4), dtype=h5py.vlen_dtype(np.dtype("<i4")),
                                chunks=(2, 2), maxshape=(None, 4) if array else (None, None),
                                **({"compression": "gzip", "shuffle": True} if filtered else {}))
                            for index in range(16):
                                dataset[index // 4, index % 4] = np.asarray(
                                    [] if index % 3 == 0 else [index, -1], dtype="<i4")
                        check_resize(source, directory, [], array)
        for mode in ("plain", "reserve", "duplicates"):
            source = directory / "writer.h5"
            subprocess.run(["moon", "run", "src/cmd/free_space_demo", "--target", "native",
                            "--", "create-sequences", mode, str(source)], cwd=ROOT, check=True)
            check_resize(source, directory, [99, 100], False)
        for base in ("<f4", "<f8"):
            source = directory / "numeric.h5"
            with h5py.File(source, "w", libver="latest") as handle:
                dataset = handle.create_dataset(
                    "data", shape=(4, 4), maxshape=(None, None), chunks=(2, 2),
                    dtype=h5py.vlen_dtype(np.dtype(base)), compression="gzip")
                for index in range(16):
                    dataset[index // 4, index % 4] = np.asarray([index, -1], dtype=base)
            check_resize(source, directory, [], False)
        for base in (">f8", ">i4"):
            source = directory / "big-endian.h5"
            with h5py.File(source, "w", libver="latest") as handle:
                dataset = handle.create_dataset(
                    "data", shape=(4, 4), maxshape=(None, None), chunks=(2, 2),
                    dtype=h5py.vlen_dtype(np.dtype(base)), compression="gzip")
                for index in range(16):
                    dataset[index // 4, index % 4] = np.asarray([index, -1], dtype=base)
                original = read_values(dataset)
            small, grown = directory / "endian-small.h5", directory / "endian-grown.h5"
            resize(source, small, "partial")
            resize(small, grown, "large")
            with h5py.File(grown, "r+") as handle:
                expected = [[original[row][column] if row < 3 and column < 3 else []
                             for column in range(4)] for row in range(4)]
                assert read_values(handle["data"]) == expected
        source = directory / "raw-bits.h5"
        bits = np.array([0x7FF8000000000042, 0x8000000000000000,
                         0x3FF0000000000001, 0xFFF0000000000000], dtype="<u8")
        with h5py.File(source, "w", libver="latest") as handle:
            dataset = handle.create_dataset(
                "data", shape=(4, 4), maxshape=(None, None), chunks=(2, 2),
                dtype=h5py.vlen_dtype(np.dtype("<f8")), compression="gzip")
            for row in range(4):
                for column in range(4):
                    dataset[row, column] = bits.view("<f8")
        small, grown = directory / "bits-small.h5", directory / "bits-grown.h5"
        resize(source, small, "partial")
        resize(small, grown, "large")
        with h5py.File(grown, "r+") as handle:
            for row in range(4):
                for column in range(4):
                    value = handle["data"][row, column]
                    if row < 3 and column < 3:
                        np.testing.assert_array_equal(value.view("<u8"), bits)
                    else:
                        assert len(value) == 0
    print("Verified fixed-base sequence shrink, custom fills, independent heaps and continued HDF5 writes")


if __name__ == "__main__":
    verify()

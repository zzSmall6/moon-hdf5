"""Verify variable-length string shrinking and subsequent HDF5 writes."""

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from verify_shrink_space import ROOT, resize


def check_resize(source: Path, directory: Path, fill: str) -> None:
    small = directory / "small.h5"
    grown = directory / "grown.h5"
    with h5py.File(source, "r+") as handle:
        values = handle["data"].asstr()[:]
        stored = handle["data"].id.read_direct_chunk((0, 0))
        address = handle["data"].id.get_chunk_info_by_coord((0, 0)).byte_offset
    resize(source, small, "partial")
    with h5py.File(small, "r+") as handle:
        dataset = handle["data"]
        np.testing.assert_array_equal(dataset.asstr()[:], values[:3, :3])
        assert dataset.id.read_direct_chunk((0, 0)) == stored
        assert dataset.id.get_chunk_info_by_coord((0, 0)).byte_offset == address
    resize(small, grown, "large")
    expected = np.full((4, 4), fill, dtype=object)
    expected[:3, :3] = values[:3, :3]
    with h5py.File(grown, "r+") as handle:
        dataset = handle["data"]
        np.testing.assert_array_equal(dataset.asstr()[:], expected)
        for row in range(4):
            for column in range(4):
                if row >= 3 or column >= 3:
                    value = f"重写-{row}-{column}"
                    dataset[row, column] = value
                    expected[row, column] = value
                    np.testing.assert_array_equal(dataset.asstr()[:], expected)
        for row, column in ((2, 0), (0, 2), (2, 2)):
            dataset[row, column] = f"保留-{row}-{column}"
            expected[row, column] = f"保留-{row}-{column}"
            np.testing.assert_array_equal(dataset.asstr()[:], expected)
        handle.create_dataset("later", data=np.arange(128))
    with h5py.File(grown, "r+") as handle:
        np.testing.assert_array_equal(handle["data"].asstr()[:], expected)
        assert handle["data"].fillvalue.decode("utf-8") == fill
        handle["data"].resize((5, 4))
        np.testing.assert_array_equal(handle["data"].asstr()[4], [fill] * 4)
        handle["data"][4, 0] = "新增"
    with h5py.File(grown, "r+") as handle:
        np.testing.assert_array_equal(handle["data"].asstr()[:4], expected)
        np.testing.assert_array_equal(handle["data"].asstr()[4], ["新增", fill, fill, fill])
    subprocess.run(["moon", "run", "src/cmd/main", "--target", "native", "--",
                    "stats", str(grown), "/data"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    with h5py.File(grown, "r+") as handle:
        handle["data"].resize((1, 1))
        np.testing.assert_array_equal(handle["data"].asstr()[:], expected[:1, :1])
    with h5py.File(grown, "r+") as handle:
        np.testing.assert_array_equal(handle["data"].asstr()[:], expected[:1, :1])


def check_other_extents(source: Path, directory: Path, fill: str, array: bool) -> None:
    small = directory / "other-small.h5"
    grown = directory / "other-grown.h5"
    with h5py.File(source, "r+") as handle:
        values = handle["data"].asstr()[:]
    cases = [("small", (2, 4)), ("empty", (0, 4))]
    if not array:
        cases.append(("mixed", (3, 6)))
    for name, shape in cases:
        resize(source, small, name)
        expected = np.full(shape, fill, dtype=object)
        rows, columns = min(4, shape[0]), min(4, shape[1])
        expected[:rows, :columns] = values[:rows, :columns]
        with h5py.File(small, "r+") as handle:
            np.testing.assert_array_equal(handle["data"].asstr()[:], expected)
        resize(small, grown, "large")
        expected = np.full((4, 4), fill, dtype=object)
        expected[:rows, :columns] = values[:rows, :columns]
        with h5py.File(grown, "r+") as handle:
            np.testing.assert_array_equal(handle["data"].asstr()[:], expected)
            handle["data"][3, 3] = "after-regrow"
            expected[3, 3] = "after-regrow"
        with h5py.File(grown, "r+") as handle:
            np.testing.assert_array_equal(handle["data"].asstr()[:], expected)


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("string shrink verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-string-shrink-") as name:
        directory = Path(name)
        values = np.array(["" if index % 3 == 0 else f"值-{index}" for index in range(16)],
                          dtype=object).reshape(4, 4)
        for modern in (False, True):
            for width in (4, 8):
                for array in (False, True):
                    for filtered in (False, True):
                        for fill in ("", "缺省"):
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
                                handle.create_dataset(
                                    "data", data=values, dtype=h5py.string_dtype("utf-8"),
                                    chunks=(2, 2), maxshape=(None, 4) if array else (None, None),
                                    fillvalue=fill,
                                    **({"compression": "gzip", "shuffle": True} if filtered else {}))
                            check_resize(source, directory, fill)
                            if width == 8 and fill:
                                check_other_extents(source, directory, fill, array)
        for mode in ("plain", "reserve", "duplicates"):
            source = directory / "writer.h5"
            subprocess.run(["moon", "run", "src/cmd/free_space_demo", "--target", "native",
                            "--", "create-strings", mode, str(source)],
                           cwd=ROOT, check=True)
            check_resize(source, directory, "缺省")
        source = directory / "ascii.h5"
        with h5py.File(source, "w", libver="latest") as handle:
            handle.create_dataset(
                "data", data=np.array([f"value-{index}" for index in range(16)], dtype=object).reshape(4, 4),
                dtype=h5py.string_dtype("ascii"), chunks=(2, 2), maxshape=(None, None),
                fillvalue="missing", compression="gzip")
        check_other_extents(source, directory, "missing", False)
    print("Verified string shrinking, independent heap slots, custom fills and continued HDF5 writes")


if __name__ == "__main__":
    verify()

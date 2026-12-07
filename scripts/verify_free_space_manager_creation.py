"""Verify that raw free-space managers are created when a file has none."""

from pathlib import Path
import ctypes
import subprocess
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class Section(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint64), ("size", ctypes.c_uint64)]


def free_sections(handle: h5py.File, section_type: int) -> list[tuple[int, int]]:
    library = ctypes.CDLL(h5py.h5f.__file__)
    get_sections = library.H5Fget_free_sections
    get_sections.argtypes = [
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.POINTER(Section),
    ]
    get_sections.restype = ctypes.c_ssize_t
    count = get_sections(handle.id.id, section_type, 0, None)
    assert count >= 0
    sections = (Section * max(count, 1))()
    assert get_sections(handle.id.id, section_type, max(count, 1), sections) == count
    return sorted((item.addr, item.size) for item in sections[:count])


def create_source(
    path: Path, offset_size: int, length_size: int, filtered: bool
) -> tuple[int, int, int]:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(offset_size, length_size)
    fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    fid = h5py.h5f.create(bytes(path), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    filters = {"compression": "gzip", "shuffle": True} if filtered else {}
    with h5py.File(fid) as handle:
        data = handle.create_dataset(
            "data",
            shape=(4, 4),
            maxshape=(4, 4),
            chunks=(4, 4),
            dtype="<i4",
            fillvalue=-1,
            track_times=False,
            **filters,
        )
        data[:] = np.arange(16, dtype="<i4").reshape(4, 4)
        handle.create_dataset("keep", data=np.arange(8, dtype="<i4"))
    with h5py.File(path, "r") as handle:
        chunk = handle["data"].id.get_chunk_info(0)
        assert free_sections(handle, 3) == []
        assert all(item[0] != chunk.byte_offset for item in free_sections(handle, 0))
        return handle.id.get_freespace(), chunk.byte_offset, chunk.size


def run_demo(demo: str, *args: str) -> None:
    subprocess.run(
        ["moon", "run", f"src/cmd/{demo}", "--target", "native", "--", *args],
        cwd=ROOT,
        check=True,
    )


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("free-space manager verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-fsm-") as name:
        directory = Path(name)
        for offset_size, length_size in ((4, 8), (8, 8)):
            for filtered in (False, True):
                stem = f"{offset_size}-{length_size}-{filtered}"
                source = directory / f"source-{stem}.h5"
                shrunk = directory / f"shrunk-{stem}.h5"
                deleted = directory / f"deleted-{stem}.h5"
                before, chunk_address, chunk_size = create_source(
                    source, offset_size, length_size, filtered
                )

                run_demo("resize_demo", str(source), str(shrunk), "/data", "0,4")
                with h5py.File(shrunk, "r+") as handle:
                    data = handle["data"]
                    assert data.shape == (0, 4)
                    assert data.id.get_num_chunks() == 0
                    draw = free_sections(handle, 3)
                    assert draw == [(chunk_address, chunk_size)]
                    assert free_sections(handle, 0) == sorted(
                        [(chunk_address, chunk_size)]
                        + [item for item in free_sections(handle, 1)]
                    )
                    assert handle.id.get_freespace() == before + chunk_size
                    data.resize((4, 4))
                    np.testing.assert_array_equal(
                        data[:], np.full((4, 4), -1, dtype="<i4")
                    )
                    data[3, 3] = 42
                with h5py.File(shrunk, "r") as handle:
                    assert handle["data"][3, 3] == 42

                run_demo(
                    "free_space_demo",
                    "delete",
                    str(source),
                    "/data",
                    str(deleted),
                )
                with h5py.File(deleted, "r") as handle:
                    assert "data" not in handle
                    assert free_sections(handle, 3) == [
                        (chunk_address, chunk_size)
                    ]
                    assert handle.id.get_freespace() == before + chunk_size
    print("Verified raw free-space manager creation with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

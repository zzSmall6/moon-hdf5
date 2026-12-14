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
    path: Path,
    offset_size: int,
    length_size: int,
    filtered: bool,
    userblock: int,
) -> tuple[int, int, int, int, int]:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(offset_size, length_size)
    fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
    if userblock:
        fcpl.set_userblock(userblock)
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
        keep = handle["keep"]
        chunk_address = chunk.byte_offset - userblock
        keep_offset = keep.id.get_offset()
        keep_size = keep.nbytes
        assert free_sections(handle, 3) == []
        assert all(item[0] != chunk_address for item in free_sections(handle, 0))
        return (
            handle.id.get_freespace(),
            chunk_address,
            chunk.size,
            keep_offset - userblock,
            keep_size,
        )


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
        for offset_size, length_size, filtered, userblock in (
            (4, 8, False, 0),
            (4, 8, True, 0),
            (8, 8, False, 0),
            (8, 8, True, 0),
            (8, 8, False, 512),
            (8, 8, True, 512),
        ):
            stem = f"{offset_size}-{length_size}-{filtered}-{userblock}"
            source = directory / f"source-{stem}.h5"
            shrunk = directory / f"shrunk-{stem}.h5"
            deleted = directory / f"deleted-{stem}.h5"
            chunk_relocated = directory / f"chunk-relocated-{stem}.h5"
            contiguous_relocated = directory / f"contiguous-relocated-{stem}.h5"
            before, chunk_address, chunk_size, keep_address, keep_size = create_source(
                source, offset_size, length_size, filtered, userblock
            )
            with h5py.File(source, "r") as handle:
                target_header = h5py.h5o.get_info(handle["data"].id).addr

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
                current_free = handle.id.get_freespace()
                assert chunk_size <= current_free <= before + chunk_size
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
                assert free_sections(handle, 3) == [(chunk_address, chunk_size)]
                assert handle.id.get_freespace() >= before + chunk_size
                assert any(
                    start <= target_header < start + length
                    for start, length in free_sections(handle, 0)
                )

            run_demo(
                "free_space_demo",
                "relocate",
                str(source),
                "/data",
                str(chunk_relocated),
            )
            with h5py.File(chunk_relocated, "r+") as handle:
                data = handle["data"]
                assert data.id.get_chunk_info(0).byte_offset - userblock != chunk_address
                assert free_sections(handle, 3) == [(chunk_address, chunk_size)]
                current_free = handle.id.get_freespace()
                assert chunk_size <= current_free <= before + chunk_size
                np.testing.assert_array_equal(
                    data[:], np.arange(16, dtype="<i4").reshape(4, 4)
                )
                handle.create_dataset("continued", data=np.arange(32, dtype="<i4"))
            with h5py.File(chunk_relocated, "r") as handle:
                np.testing.assert_array_equal(
                    handle["data"][:], np.arange(16, dtype="<i4").reshape(4, 4)
                )
                np.testing.assert_array_equal(handle["continued"][:], np.arange(32))

            run_demo(
                "free_space_demo",
                "relocate",
                str(source),
                "/keep",
                str(contiguous_relocated),
            )
            with h5py.File(contiguous_relocated, "r+") as handle:
                keep = handle["keep"]
                assert keep.id.get_offset() - userblock != keep_address
                assert free_sections(handle, 3) == [(keep_address, keep_size)]
                current_free = handle.id.get_freespace()
                assert keep_size <= current_free <= before + keep_size
                np.testing.assert_array_equal(keep[:], np.arange(8))
                handle.create_dataset("continued", data=np.arange(24, dtype="<i4"))
            with h5py.File(contiguous_relocated, "r") as handle:
                np.testing.assert_array_equal(handle["keep"][:], np.arange(8))
                np.testing.assert_array_equal(handle["continued"][:], np.arange(24))
    print("Verified raw free-space manager creation with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

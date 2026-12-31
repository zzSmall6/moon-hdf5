"""Verify extensible-array shrink slots, paging and regrowth with HDF5."""

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from verify_shrink_space import resize
from verify_space_reuse import sections


def assert_raw_sections_free(handle: h5py.File, removed: list) -> None:
    userblock = handle.userblock_size
    regions = sections(handle)
    for item in removed:
        address = item.byte_offset - userblock
        assert any(
            start <= address and address + item.size <= start + size
            for start, size in regions
        ), f"removed chunk {address}+{item.size} is not in free sections {regions}"


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("array shrink verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-array-shrink-") as directory:
        temporary = Path(directory)
        for width in (4, 8):
            for filtered in (False, True):
                for swizzled in (False, True):
                    source = temporary / f"{width}-{filtered}-{swizzled}.h5"
                    small = source.with_suffix(".small.h5")
                    grown = source.with_suffix(".grown.h5")
                    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
                    fcpl.set_sizes(width, 8)
                    fcpl.set_userblock(512)
                    fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
                    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
                    fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
                    fid = h5py.h5f.create(bytes(source), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
                    values = np.arange(16, dtype="<i4").reshape(4, 4)
                    with h5py.File(fid) as handle:
                        handle.create_group("edits")
                        handle.create_dataset("hole", data=np.arange(16384))
                        target = handle.create_dataset("data", data=values, chunks=(2, 2),
                                                       maxshape=(4, None) if swizzled else (None, 4), fillvalue=-1,
                                                       **({"compression": "gzip", "shuffle": True} if filtered else {}))
                        handle["alias"] = target
                        target.attrs["unit"] = "items"
                        handle.create_dataset("keep", data=np.arange(16))
                        del handle["hole"]
                    axis = 1 if swizzled else 0
                    with h5py.File(source, "r") as handle:
                        free = handle.id.get_freespace()
                        target = handle["data"]
                        removed = [
                            target.id.get_chunk_info(index)
                            for index in range(target.id.get_num_chunks())
                            if (index >= 2 if swizzled else
                                target.id.get_chunk_info(index).chunk_offset[axis] >= 2)
                        ]
                        released = sum(item.size for item in removed)
                    resize(source, small, "swizzled-small" if swizzled else "small")
                    with h5py.File(small, "r") as handle:
                        current_free = handle.id.get_freespace()
                        assert released <= current_free
                        assert sum(size for _, size in sections(handle)) == current_free
                        assert_raw_sections_free(handle, removed)
                        assert handle["data"].id.get_num_chunks() == 2
                        np.testing.assert_array_equal(handle["data"][:], values[:, :2] if swizzled else values[:2])
                    resize(small, grown, "large")
                    expected = values.copy()
                    if swizzled:
                        expected[:, 2:] = -1
                    else:
                        expected[2:] = -1
                    with h5py.File(grown, "r+") as handle:
                        np.testing.assert_array_equal(handle["data"][:], expected)
                        assert handle["data"].attrs["unit"] == "items"
                        handle["data"][:] = values
                        handle["edits"].create_dataset("new", data=np.arange(128))
                    with h5py.File(grown, "r") as handle:
                        np.testing.assert_array_equal(handle["alias"][:], values)
                    if not swizzled:
                        with h5py.File(source, "r") as handle:
                            all_chunks = [
                                handle["data"].id.get_chunk_info(index)
                                for index in range(handle["data"].id.get_num_chunks())
                            ]
                        released_all = sum(item.size for item in all_chunks)
                        resize(source, small, "empty")
                        with h5py.File(small, "r") as handle:
                            current_free = handle.id.get_freespace()
                            assert released_all <= current_free
                            assert sum(size for _, size in sections(handle)) == current_free
                            assert_raw_sections_free(handle, all_chunks)
                        resize(small, grown, "large")
                        with h5py.File(grown, "r+") as handle:
                            np.testing.assert_array_equal(handle["data"][:], np.full((4, 4), -1))
                            handle["data"][:] = values
        source = temporary / "paged.h5"
        small = temporary / "paged-small.h5"
        grown = temporary / "paged-grown.h5"
        with h5py.File(source, "w", libver="latest", fs_strategy="fsm", fs_persist=True) as handle:
            handle.create_dataset("hole", data=np.arange(16384))
            target = handle.create_dataset("data", (200000,), maxshape=(None,),
                                           chunks=(1,), dtype="<i4", fillvalue=-1,
                                           compression="gzip")
            for index in (0, 3, 499, 65524, 131060, 131071, 131072, 133108, 199999):
                target[index] = index
            handle.create_dataset("keep", data=np.arange(16))
            del handle["hole"]
        with h5py.File(source, "r") as handle:
            free = handle.id.get_freespace()
            target = handle["data"]
            removed = [
                target.id.get_chunk_info(index)
                for index in range(target.id.get_num_chunks())
                if target.id.get_chunk_info(index).chunk_offset[0] >= 131072
            ]
            released = sum(item.size for item in removed)
        resize(source, small, "paged-small")
        with h5py.File(small, "r") as handle:
            current_free = handle.id.get_freespace()
            assert released <= current_free
            assert sum(size for _, size in sections(handle)) == current_free
            assert_raw_sections_free(handle, removed)
            assert handle["data"].id.get_num_chunks() == 6
        resize(small, grown, "paged-large")
        with h5py.File(grown, "r+") as handle:
            assert handle["data"][131071] == 131071
            np.testing.assert_array_equal(handle["data"][131072:], np.full(68928, -1))
            handle["data"][199999] = 42
        with h5py.File(grown, "r") as handle:
            assert handle["data"][199999] == 42
    print("Verified extensible-array shrink, sparse pages and regrowth with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

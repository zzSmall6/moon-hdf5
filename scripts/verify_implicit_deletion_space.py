"""Verify implicit chunk-index deletion reclamation with HDF5 1.14.6."""

from pathlib import Path
import math
import tempfile

import h5py
import numpy as np

from verify_space_reuse import edit, sections


ROOT = Path(__file__).resolve().parents[1]


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("implicit deletion verification requires HDF5 1.14.6")
    source = ROOT / "testdata" / "implicit_space.h5"
    with h5py.File(source, "r") as handle:
        target = handle["implicit/deleted"]
        assert target.chunks is not None and target.maxshape is not None
        grid = [
            (maximum + width - 1) // width
            for maximum, width in zip(target.maxshape, target.chunks)
        ]
        chunk_size = math.prod(target.chunks) * target.dtype.itemsize
        storage_size = math.prod(grid) * chunk_size
        assert storage_size == 216
        assert target.id.get_num_chunks() == math.prod(grid)
        first = target.id.get_chunk_info(0)
        assert first.size == chunk_size
        address = first.byte_offset
        header_address = h5py.h5o.get_info(target.id).addr
        free_before = handle.id.get_freespace()
        live = handle["implicit/live"][:]
        keep = handle["keep"][:]
        for start, length in sections(handle):
            assert not (start < address + storage_size and address < start + length)
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-implicit-delete-") as directory:
        output = Path(directory) / "deleted.h5"
        edit("delete", source, "/implicit/deleted", output)
        with h5py.File(output, "r") as handle:
            assert "implicit/deleted" not in handle
            assert handle.id.get_freespace() >= free_before + storage_size
            free_sections = sections(handle)
            assert sum(length for _, length in free_sections) == handle.id.get_freespace()
            assert any(
                start <= header_address < start + length
                for start, length in free_sections
            )
            assert any(
                start <= address and address + storage_size <= start + length
                for start, length in free_sections
            )
            np.testing.assert_array_equal(handle["implicit/live"][:], live)
            np.testing.assert_array_equal(handle["keep"][:], keep)
        with h5py.File(output, "r+") as handle:
            created = handle.create_dataset(
                "after", data=np.arange(storage_size // 4, dtype="<i4")
            )
            assert created.id.get_storage_size() == storage_size
        with h5py.File(output, "r") as handle:
            np.testing.assert_array_equal(
                handle["after"][:], np.arange(storage_size // 4, dtype="<i4")
            )
            np.testing.assert_array_equal(handle["implicit/live"][:], live)
            np.testing.assert_array_equal(handle["keep"][:], keep)
    print("Verified implicit chunk-array deletion and HDF5 1.14.6 continued writes")


if __name__ == "__main__":
    verify()

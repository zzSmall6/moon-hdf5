"""Verify semantic HDF5 file compaction with HDF5 1.14.6 and h5py."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np


LAYOUT_COMPACT = 0
LAYOUT_CONTIGUOUS = 1
LAYOUT_CHUNKED = 2


def verify_contents(path: Path) -> None:
    expected_szip = (np.arange(144, dtype="<i4") * 3 - 20).reshape(12, 12)
    with h5py.File(path, "r") as handle:
        assert handle.userblock_size == 512
        assert "/discard" not in handle
        np.testing.assert_array_equal(
            handle["/keep/values"][:], np.arange(1, 9, dtype="<i8")
        )
        np.testing.assert_array_equal(
            handle["/keep/compact"][:], np.array([11, 12, 13], dtype="<i4")
        )
        np.testing.assert_array_equal(handle["/keep/compressed"][:], expected_szip)
        assert [value.decode("utf-8") for value in handle["/keep/names"][:]] == [
            "alpha",
            "beta",
            "gamma",
        ]

        references = handle["/keep/refs"][:]
        assert bool(references[0]) and bool(references[1])
        assert not bool(references[2])
        assert handle[references[0]].name == "/keep/values"
        assert handle[references[1]].name == "/keep/names"

        assert isinstance(handle.get("/values_alias", getlink=True), h5py.HardLink)
        assert handle["/values_alias"].id == handle["/keep/values"].id
        soft = handle.get("/soft_names", getlink=True)
        assert isinstance(soft, h5py.SoftLink)
        assert soft.path == "/keep/names"
        np.testing.assert_array_equal(
            handle["/soft_names"][:], handle["/keep/names"][:]
        )
        assert handle["/keep/values"].attrs["unit"].decode("utf-8") == "count"

        compact = handle["/keep/compact"].id.get_create_plist()
        contiguous = handle["/keep/values"].id.get_create_plist()
        compressed = handle["/keep/compressed"]
        chunked = compressed.id.get_create_plist()
        assert compact.get_layout() == LAYOUT_COMPACT
        assert contiguous.get_layout() == LAYOUT_CONTIGUOUS
        assert chunked.get_layout() == LAYOUT_CHUNKED
        assert compressed.chunks == (4, 12)
        assert compressed.compression == "szip"
        assert compressed.compression_opts == ("nn", 8)

        file_plist = handle.id.get_create_plist()
        strategy = file_plist.get_file_space_strategy()
        assert strategy[0] == h5py.h5f.FSPACE_STRATEGY_PAGE
        assert strategy[1] == 1
        assert file_plist.get_file_space_page_size() == 4096
        assert handle.id.get_freespace() == 8192


def verify_continued_write(path: Path) -> None:
    continued = np.arange(32, dtype="<i4").reshape(4, 8)
    with h5py.File(path, "r+") as handle:
        group = handle.create_group("/continued")
        group.attrs["created_by"] = "h5py"
        group.create_dataset("data", data=continued)

    with h5py.File(path, "r") as handle:
        np.testing.assert_array_equal(handle["/continued/data"][:], continued)
        created_by = handle["/continued"].attrs["created_by"]
        if isinstance(created_by, bytes):
            created_by = created_by.decode("utf-8")
        assert created_by == "h5py"
        np.testing.assert_array_equal(
            handle["/keep/compressed"][:],
            (np.arange(144, dtype="<i4") * 3 - 20).reshape(12, 12),
        )
        assert handle.id.get_create_plist().get_file_space_strategy()[0] == (
            h5py.h5f.FSPACE_STRATEGY_PAGE
        )


def main(
    fragmented_path: Path,
    compacted_path: Path,
    streamed_path: Path,
) -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            f"expected HDF5 1.14.6, found {h5py.version.hdf5_version}"
        )
    assert h5py.version.hdf5_version == "1.14.6"
    fragmented = fragmented_path.read_bytes()
    compacted = compacted_path.read_bytes()
    streamed = streamed_path.read_bytes()
    assert len(compacted) * 4 < len(fragmented), (
        len(compacted),
        len(fragmented),
    )
    assert streamed == compacted
    expected_user_block = b"moon-hdf5 compaction demo" + bytes(512 - 25)
    assert compacted[:512] == fragmented[:512] == expected_user_block

    for path in (compacted_path, streamed_path):
        verify_contents(path)
    verify_continued_write(compacted_path)
    verify_continued_write(streamed_path)
    print(f"Verified compacted {compacted_path} with h5py {h5py.__version__}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: verify_compaction_output.py "
            "<fragmented.h5> <compacted.h5> <streamed.h5>"
        )
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

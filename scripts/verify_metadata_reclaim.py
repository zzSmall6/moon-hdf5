"""Verify in-place metadata reclamation against HDF5 1.14.6."""

import ctypes
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from verify_free_space import Section


ROOT = Path(__file__).resolve().parents[1]


def sections(handle: h5py.File, memory_type: int = 0) -> list[tuple[int, int]]:
    library = ctypes.CDLL(h5py.h5f.__file__)
    query = library.H5Fget_free_sections
    query.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_size_t,
                      ctypes.POINTER(Section)]
    query.restype = ctypes.c_ssize_t
    count = query(handle.id.id, memory_type, 0, None)
    assert count >= 0
    output = (Section * max(count, 1))()
    assert query(handle.id.id, memory_type, max(count, 1), output) == count
    return [(item.addr, item.size) for item in output[:count]]


def edit(source: Path, dataset: str, destination: Path) -> None:
    subprocess.run(
        ["moon", "run", "src/cmd/free_space_demo", "--target", "native", "--",
         "delete", str(source), dataset, str(destination)],
        cwd=ROOT,
        check=True,
    )


def create_persistent(
    path: Path,
    low: int = h5py.h5f.LIBVER_LATEST,
    high: int = h5py.h5f.LIBVER_LATEST,
) -> h5py.File:
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(low, high)
    fid = h5py.h5f.create(bytes(path), h5py.h5f.ACC_TRUNC,
                          fcpl=fcpl, fapl=fapl)
    return h5py.File(fid)


def assert_covered(address: int, free: list[tuple[int, int]]) -> None:
    assert any(start <= address < start + length for start, length in free)


def verify_dense_group(directory: Path) -> None:
    source = directory / "dense-source.h5"
    output = directory / "dense-output.h5"
    with create_persistent(source) as handle:
        target = handle.create_group("target")
        for index in range(12):
            target.create_dataset(f"value_{index}",
                                  data=np.arange(4, dtype="<i4") + index)
            target.attrs[f"attr_{index}"] = np.arange(3, dtype="<i4") + index
        target.create_dataset("names", data=["alpha", "月亮", ""],
                              dtype=h5py.string_dtype())
        handle.create_dataset("keep", data=np.arange(16, dtype="<i4"))
        handle.create_dataset("hole", data=np.arange(16384, dtype="<i4"))
        del handle["hole"]
    with h5py.File(source, "r") as handle:
        target_address = h5py.h5o.get_info(handle["target"].id).addr
        child_address = h5py.h5o.get_info(handle["target/value_0"].id).addr
        before = handle.id.get_freespace()
    edit(source, "/target", output)
    with h5py.File(output, "r") as handle:
        assert "target" not in handle
        np.testing.assert_array_equal(handle["keep"][:], np.arange(16))
        free = sections(handle)
        assert_covered(target_address, free)
        assert_covered(child_address, free)
        assert sum(size for _, size in free) == handle.id.get_freespace()
        after_delete = handle.id.get_freespace()
        assert after_delete > before
    with h5py.File(output, "r+") as handle:
        handle.create_group("reused")
        handle["reused/value"] = np.arange(32, dtype="<i4")
    with h5py.File(output, "r") as handle:
        np.testing.assert_array_equal(handle["reused/value"][:], np.arange(32))
        assert handle.id.get_freespace() < after_delete


def verify_v1_chunk_index(directory: Path) -> None:
    source = directory / "v1-source.h5"
    output = directory / "v1-output.h5"
    with create_persistent(source, h5py.h5f.LIBVER_EARLIEST,
                           h5py.h5f.LIBVER_V110) as handle:
        handle.create_dataset("target",
                              data=np.arange(4096, dtype="<i4").reshape(64, 64),
                              chunks=(8, 8))
        handle.create_dataset("keep", data=np.arange(16, dtype="<i4"))
        handle.create_dataset("hole", data=np.arange(8192, dtype="<i4"))
        del handle["hole"]
    with h5py.File(source, "r") as handle:
        target_address = h5py.h5o.get_info(handle["target"].id).addr
        chunks = [
            (handle["target"].id.get_chunk_info(index).byte_offset,
             handle["target"].id.get_chunk_info(index).size)
            for index in range(handle["target"].id.get_num_chunks())
        ]
    edit(source, "/target", output)
    with h5py.File(output, "r") as handle:
        assert "target" not in handle
        np.testing.assert_array_equal(handle["keep"][:], np.arange(16))
        free = sections(handle)
        assert_covered(target_address, free)
        assert all(any(start <= address < start + length
                       for start, length in free)
                   for address, _ in chunks)
    with h5py.File(output, "r+") as handle:
        handle.create_dataset("replacement", data=np.arange(64, dtype="<i4"))
    with h5py.File(output, "r") as handle:
        np.testing.assert_array_equal(handle["replacement"][:], np.arange(64))


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("metadata reclamation verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-metadata-") as directory:
        temporary = Path(directory)
        verify_dense_group(temporary)
        verify_v1_chunk_index(temporary)
    print("Verified in-place metadata reclamation with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

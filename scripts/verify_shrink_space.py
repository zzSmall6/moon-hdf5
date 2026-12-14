"""Verify aligned B-tree shrinking, reclamation and regrowth with HDF5."""

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from verify_space_reuse import sections


ROOT = Path(__file__).resolve().parents[1]


def resize(source: Path, output: Path, shape: str) -> None:
    subprocess.run(["moon", "run", "src/cmd/free_space_demo", "--target", "native",
                    "--", "resize", str(source), "/data", shape, str(output)],
                   cwd=ROOT, check=True)


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("shrink verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-shrink-") as directory:
        temporary = Path(directory)
        for modern in (False, True):
            for width in (4, 8):
                for filtered in (False, True):
                    source = temporary / f"{modern}-{width}-{filtered}.h5"
                    shrunk = source.with_suffix(".small.h5")
                    grown = source.with_suffix(".grown.h5")
                    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
                    fcpl.set_sizes(width, 8)
                    fcpl.set_userblock(512)
                    fcpl.set_file_space_strategy(h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1)
                    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
                    if modern:
                        fapl.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
                    fid = h5py.h5f.create(bytes(source), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
                    values = np.arange(16, dtype="<i4").reshape(4, 4)
                    with h5py.File(fid) as handle:
                        handle.create_group("edits")
                        handle.create_dataset("hole", data=np.arange(16384, dtype="<i4"))
                        dataset = handle.create_dataset("data", data=values, chunks=(2, 2),
                                                        maxshape=(None, None), fillvalue=-1,
                                                        **({"compression": "gzip"} if filtered else {}))
                        handle["alias"] = dataset
                        dataset.attrs["unit"] = "items"
                        handle.create_dataset("keep", data=np.arange(16))
                        del handle["hole"]
                    with h5py.File(source, "r") as handle:
                        free = handle.id.get_freespace()
                        dataset = handle["data"]
                        removed = [dataset.id.get_chunk_info(index)
                                   for index in range(dataset.id.get_num_chunks())
                                   if dataset.id.get_chunk_info(index).chunk_offset[0] >= 2]
                    resize(source, shrunk, "small")
                    with h5py.File(shrunk, "r") as handle:
                        np.testing.assert_array_equal(handle["data"][:], values[:2], err_msg=source.name)
                        assert handle["alias"].shape == (2, 4)
                        assert handle["data"].attrs["unit"] == "items"
                        assert handle["data"].id.get_num_chunks() == 2
                        reclaimed = sum(item.size for item in removed)
                        current_free = handle.id.get_freespace()
                        # Rebuilt B-tree metadata may also be returned, so the
                        # aggregate counter is not bounded above by the removed
                        # chunks alone. The removed regions must still appear in
                        # the free-space section list below.
                        assert reclaimed <= current_free
                        regions = sections(handle)
                        assert all(any(start <= item.byte_offset - 512 and
                                       item.byte_offset - 512 + item.size <= start + size
                                       for start, size in regions) for item in removed)
                    resize(shrunk, grown, "large")
                    expected = np.full((4, 4), -1, dtype="<i4")
                    expected[:2] = values[:2]
                    with h5py.File(grown, "r+") as handle:
                        np.testing.assert_array_equal(handle["data"][:], expected)
                        handle["data"][2:] = 42
                        handle["edits"].create_dataset("new", data=np.arange(256))
                    with h5py.File(grown, "r") as handle:
                        np.testing.assert_array_equal(handle["data"][2:], np.full((2, 4), 42))
                        np.testing.assert_array_equal(handle["keep"][:], np.arange(16))
                    resize(source, shrunk, "empty")
                    with h5py.File(shrunk, "r") as handle:
                        assert handle["data"].shape == (0, 4)
                        assert handle["data"].id.get_num_chunks() == 0
                    resize(shrunk, grown, "large")
                    with h5py.File(grown, "r+") as handle:
                        np.testing.assert_array_equal(handle["data"][:], np.full((4, 4), -1))
                        handle["data"][:] = values
    print("Verified aligned v1/v2 B-tree shrink reclamation and regrowth with HDF5 1.14.6")


if __name__ == "__main__":
    verify()

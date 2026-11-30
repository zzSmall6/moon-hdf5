"""Compare partial-chunk resize semantics against HDF5 1.14.6."""

from pathlib import Path
import tempfile

import h5py
import numpy as np

from verify_shrink_space import resize


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("partial shrink verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-partial-") as directory:
        temporary = Path(directory)
        for modern in (False, True):
            for array in (False, True):
                for reserve in (False, True):
                    for filtered in (False, True):
                        source = temporary / f"{modern}-{array}-{reserve}-{filtered}.h5"
                        small = source.with_suffix(".small.h5")
                        grown = source.with_suffix(".grown.h5")
                        with h5py.File(source, "w", libver="latest" if modern else "earliest",
                                       **({"fs_strategy": "fsm", "fs_persist": True} if reserve else {})) as handle:
                            handle.create_group("edits")
                            values = np.arange(16, dtype="<i4").reshape(4, 4)
                            handle.create_dataset("data", data=values, chunks=(2, 2),
                                                  maxshape=(None, 4) if array else (None, None),
                                                  fillvalue=-1,
                                                  **({"compression": "gzip", "shuffle": True, "fletcher32": True} if filtered else {}))
                            handle.create_dataset("keep", data=np.arange(64))
                        resize(source, small, "partial")
                        with h5py.File(small, "r") as handle:
                            np.testing.assert_array_equal(handle["data"][:], values[:3, :3])
                        resize(small, grown, "large")
                        expected = np.full((4, 4), -1, dtype="<i4")
                        expected[:3, :3] = values[:3, :3]
                        with h5py.File(grown, "r+") as handle:
                            np.testing.assert_array_equal(handle["data"][:], expected)
                            handle["data"][:] = values
                            handle["edits"].create_dataset("new", data=np.arange(128))
                        with h5py.File(grown, "r") as handle:
                            np.testing.assert_array_equal(handle["data"][:], values)
                            np.testing.assert_array_equal(handle["keep"][:], np.arange(64))
                        if not array:
                            resize(source, small, "mixed")
                            expected = np.full((3, 6), -1, dtype="<i4")
                            expected[:, :4] = values[:3]
                            with h5py.File(small, "r") as handle:
                                np.testing.assert_array_equal(handle["data"][:], expected)
    print("Verified partial-chunk shrink and mixed resize against HDF5 1.14.6")


if __name__ == "__main__":
    verify()

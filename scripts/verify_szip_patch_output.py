"""Verify SZIP chunk patches and shrink with HDF5 1.14.6."""

from pathlib import Path
import sys

import h5py
import numpy as np


def main(path: Path) -> None:
    assert h5py.version.hdf5_version == "1.14.6"
    with h5py.File(path, "r") as handle:
        patched = handle["shuffle_szip"]
        assert patched.shape == (3, 9)
        np.testing.assert_array_equal(
            patched[:], np.arange(1000, 1027, dtype="<i4").reshape(3, 9)
        )
        np.testing.assert_array_equal(
            handle["i64_nn"][:],
            np.arange(5000, 5020, dtype="<i8").reshape(4, 5),
        )
        np.testing.assert_array_equal(
            handle["i32_be_ec"][:],
            np.array(
                [
                    (index * 17 % 200) - 100
                    for index in range(5 * 12)
                ],
                dtype=">i4",
            ).reshape(5, 12),
        )
        for name in ("shuffle_szip", "i64_nn", "i32_be_ec"):
            plist = handle[name].id.get_create_plist()
            filters = [
                plist.get_filter(index) for index in range(plist.get_nfilters())
            ]
            assert any(item[0] == h5py.h5z.FILTER_SZIP for item in filters)

    with h5py.File(path, "r+") as handle:
        handle["shuffle_szip"][...] = np.arange(27, dtype="<i4").reshape(3, 9)
        handle.create_dataset("continued", data=np.arange(64, dtype="<i8"))
    with h5py.File(path, "r") as handle:
        np.testing.assert_array_equal(
            handle["shuffle_szip"][:], np.arange(27, dtype="<i4").reshape(3, 9)
        )
        np.testing.assert_array_equal(
            handle["continued"][:], np.arange(64, dtype="<i8")
        )
    print(f"Verified {path} with h5py {h5py.__version__}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

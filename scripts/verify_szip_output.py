"""Verify SZIP writer output with HDF5 1.14.6 and h5py."""

from pathlib import Path
import sys

import h5py
import numpy as np


def values(count: int, scale: int, modulus: int) -> np.ndarray:
    return np.array(
        [(index * scale % modulus) - modulus // 2 for index in range(count)],
        dtype="<i8",
    )


def main(path: Path) -> None:
    assert h5py.version.hdf5_version == "1.14.6"
    expected = {
        "u8": np.array([(index * 13) & 255 for index in range(55)], dtype="u1"),
        "i16": values(78, 17, 200).astype("<i2"),
        "i32": values(68, 19, 300).astype("<i4"),
        "i64": values(80, 23, 500),
    }
    with h5py.File(path, "r") as handle:
        for name, data in expected.items():
            dataset = handle[name]
            np.testing.assert_array_equal(dataset[:], data.reshape(dataset.shape))
            plist = dataset.id.get_create_plist()
            filters = [
                plist.get_filter(index) for index in range(plist.get_nfilters())
            ]
            szip = [item for item in filters if item[0] == h5py.h5z.FILTER_SZIP]
            assert len(szip) == 1, (name, filters)
            parameters = szip[0][2]
            assert len(parameters) == 4
            assert parameters[1] in (4, 8)
            assert parameters[2] == dataset.dtype.itemsize * 8
            assert 0 < parameters[3] <= 4096

    with h5py.File(path, "r+") as handle:
        replacement = np.arange(68, dtype="<i4").reshape(4, 17) + 1000
        handle["i32"][...] = replacement
        handle.create_dataset("continued", data=np.arange(128, dtype="<i4"))
        handle["u8"][0, 0] = 200
    with h5py.File(path, "r") as handle:
        np.testing.assert_array_equal(
            handle["i32"][:], np.arange(68, dtype="<i4").reshape(4, 17) + 1000
        )
        np.testing.assert_array_equal(
            handle["continued"][:], np.arange(128, dtype="<i4")
        )
        assert handle["u8"][0, 0] == 200
    print(f"Verified {path} with h5py {h5py.__version__}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

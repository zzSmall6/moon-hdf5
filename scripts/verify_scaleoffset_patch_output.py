#!/usr/bin/env python3
"""Verify patched full-precision scale-offset chunks with HDF5 1.14.6."""

from pathlib import Path
import sys

import h5py
import numpy as np


def require_hdf5_1_14_6() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "scale-offset patch verification requires HDF5 1.14.6, found "
            + h5py.version.hdf5_version
        )


FULL_CASES = {
    "int32_auto_full": np.array(
        [-(2**31), 2**31 - 1, -(2**31), 2**31 - 1], dtype="<i4"
    ),
    "int16_be_auto_full": np.array(
        [-32768, 32767, -32768, 32767], dtype=">i2"
    ),
    "float32_auto_full": np.array(
        [-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype="<f4"
    ),
    "float32_be_auto_full": np.array(
        [-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype=">f4"
    ),
    "float64_auto_full": np.array(
        [-1.0e20, 1.0e20, -1.0e20, 1.0e20], dtype="<f8"
    ),
    "float32_pipeline_full": np.array(
        [-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype="<f4"
    ),
}

NARROW_CASES = {
    "int32_auto_full": np.array([10, 20, 30, 40], dtype="<i4"),
    "int16_be_auto_full": np.array([100, 200, 300, 400], dtype=">i2"),
    "float32_auto_full": np.array([1, 2, 3, 4], dtype="<f4"),
    "float32_be_auto_full": np.array([1, 2, 3, 4], dtype=">f4"),
    "float64_auto_full": np.array([1, 2, 3, 4], dtype="<f8"),
    "float32_pipeline_full": np.array([1, 2, 3, 4], dtype="<f4"),
}


def verify_dataset(dataset, expected: np.ndarray, mask: int) -> None:
    np.testing.assert_array_equal(dataset[:], expected)
    assert dataset.dtype == expected.dtype
    assert dataset.id.get_num_chunks() == 2
    for index in range(dataset.id.get_num_chunks()):
        assert dataset.id.get_chunk_info(index).filter_mask == mask
    filters = [
        dataset.id.get_create_plist().get_filter(index)
        for index in range(dataset.id.get_create_plist().get_nfilters())
    ]
    assert filters[0][0] == 6 and filters[0][3] == b"scaleoffset"
    assert len(filters) == (2 if dataset.name.endswith("pipeline_full") else 1)


def verify(full: Path, narrow: Path, v1_full: Path, v1_narrow: Path) -> None:
    require_hdf5_1_14_6()
    with h5py.File(full, "r") as handle:
        assert set(handle.keys()) == set(FULL_CASES)
        for name, expected in FULL_CASES.items():
            verify_dataset(handle[name], expected, 1)
    with h5py.File(narrow, "r") as handle:
        assert set(handle.keys()) == set(NARROW_CASES)
        for name, expected in NARROW_CASES.items():
            verify_dataset(handle[name], expected, 0)

    v1_values = np.array(
        [-(2**31), 2**31 - 1, -(2**31), 2**31 - 1], dtype="<i4"
    )
    with h5py.File(v1_full, "r") as handle:
        assert set(handle.keys()) == {"v1", "v1_sparse"}
        verify_dataset(handle["v1"], v1_values, 1)
        verify_dataset(handle["v1_sparse"], v1_values, 1)
    with h5py.File(v1_narrow, "r") as handle:
        assert set(handle.keys()) == {"v1", "v1_sparse"}
        narrow_values = np.array([10, 20, 30, 40], dtype="<i4")
        verify_dataset(handle["v1"], narrow_values, 0)
        verify_dataset(handle["v1_sparse"], narrow_values, 0)
    print(
        f"Verified scale-offset patch outputs with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: verify_scaleoffset_patch_output.py "
            "<full.h5> <narrow.h5> <v1-full.h5> <v1-narrow.h5>"
        )
    verify(*(Path(argument) for argument in sys.argv[1:]))

"""Verify writer-produced HDF5 null dataspaces with HDF5."""

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def verify() -> None:
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-null-") as directory:
        path = Path(directory) / "null.h5"
        subprocess.run(
            [
                "moon",
                "run",
                "src/cmd/null_dataset_demo",
                "--target",
                "native",
                "--",
                str(path),
            ],
            cwd=ROOT,
            check=True,
        )
        with h5py.File(path, "r+") as handle:
            for name in (
                "empty_i32",
                "empty_vlen",
                "empty_compound",
                "edited_empty",
            ):
                dataset = handle[name]
                assert dataset.shape is None
                assert dataset.maxshape is None
                assert dataset.id.get_storage_size() == 0
                assert dataset.id.get_offset() is None
            assert handle["empty_i32"].dtype == np.dtype("<i4")
            assert h5py.check_dtype(vlen=handle["empty_vlen"].dtype) is str
            assert handle["empty_compound"].dtype.names == ("id", "label")
            assert handle["edited_empty"].dtype.names == ("id", "label")
            attributes = handle["empty_i32"].attrs
            for name in ("null_i32", "null_vlen", "null_compound", "edited_meta"):
                assert isinstance(attributes[name], h5py.Empty)
                assert attributes[name].shape is None
            assert attributes["null_i32"].dtype == np.dtype("<i4")
            assert h5py.check_dtype(vlen=attributes["null_vlen"].dtype) is str
            assert attributes["null_compound"].dtype.names == ("id", "label")
            assert attributes["edited_meta"].dtype == np.dtype("S4")
            assert attributes["unit"] == b"items"
            assert attributes["scalar_note"].shape == ()
            assert int(attributes["scalar_note"][()]) == 7
            assert attributes["empty_simple_note"].shape == (0, 3)
            assert isinstance(handle.attrs["root_meta"], h5py.Empty)
            assert handle["empty_simple"].shape == (0, 3)
            assert handle["scalar"].shape == ()
            assert handle["scalar"][()] == 42
            handle.create_dataset("continued", data=np.arange(5, dtype="<i4"))
        with h5py.File(path, "r") as handle:
            np.testing.assert_array_equal(handle["continued"][:], np.arange(5))
            assert handle["empty_vlen"].shape is None
            assert isinstance(handle["empty_i32"].attrs["edited_meta"], h5py.Empty)
            assert isinstance(handle.attrs["root_meta"], h5py.Empty)
        subprocess.run(
            [
                "moon",
                "run",
                "src/cmd/main",
                "--target",
                "native",
                "--",
                "stats",
                str(path),
                "/continued",
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print("Verified writer/editor null dataspaces and continued HDF5 writes")


if __name__ == "__main__":
    verify()

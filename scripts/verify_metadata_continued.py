"""Exercise HDF5 metadata mutations on writer-produced shared/dense files."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("metadata verification requires HDF5 1.14.6")
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-metadata-") as directory:
        temporary = Path(directory)
        source = temporary / "writer.h5"
        subprocess.run(["moon", "run", "src/cmd/write_demo", "--target", "native",
                        "--", str(source)], cwd=ROOT, check=True)
        edited = temporary / "edited.h5"
        shutil.copyfile(source, edited)
        with h5py.File(edited, "r+") as handle:
            for index in range(32):
                handle.create_dataset(f"new_{index}", data=np.arange(8), fillvalue=-1)
                handle["experiment"].create_dataset(f"new_{index}", data=np.arange(8))
            for path in ("experiment", "metadata/dense", "experiment/counts"):
                obj = handle[path]
                for name in list(obj.attrs):
                    del obj.attrs[name]
                for index in range(24):
                    obj.attrs[f"replacement_{index}"] = np.int32(index)
            handle["experiment"].move("new_31", "renamed")
            del handle["experiment/new_30"]
            handle["experiment/counts"][:] = np.arange(6).reshape(2, 3)
        with h5py.File(edited, "r") as handle:
            for index in range(32):
                np.testing.assert_array_equal(handle[f"new_{index}"][:], np.arange(8))
            assert "new_30" not in handle["experiment"]
            np.testing.assert_array_equal(handle["experiment/renamed"][:], np.arange(8))
            for path in ("experiment", "metadata/dense", "experiment/counts"):
                assert len(handle[path].attrs) == 24
                for index in range(24):
                    assert handle[path].attrs[f"replacement_{index}"] == index
            np.testing.assert_array_equal(handle["experiment/counts"][:], np.arange(6).reshape(2, 3))
            np.testing.assert_array_equal(handle["experiment/metrics"][:], [1.5, -2.25])
        with h5py.File(edited, "r+") as handle:
            for index in range(32):
                del handle[f"new_{index}"]
            handle.create_group("after_reopen")
        with h5py.File(edited, "r") as handle:
            assert "after_reopen" in handle
            assert "new_0" not in handle
            assert handle["experiment"].attrs["replacement_23"] == 23
        subprocess.run(["moon", "run", "src/cmd/main", "--target", "native",
                        "--", "stats", str(edited), "/experiment/counts"], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
    print("Verified dense groups, existing shared indexes and continued HDF5 metadata writes")


if __name__ == "__main__":
    verify()

"""Verify writer-produced HDF5 hard links with HDF5."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def object_address(handle: h5py.File | h5py.Group | h5py.Dataset) -> int:
    return h5py.h5o.get_info(handle.id).addr


def verify() -> None:
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-hard-link-") as directory:
        path = Path(directory) / "hard_links.h5"
        subprocess.run(
            [
                "moon",
                "run",
                "src/cmd/hard_link_demo",
                "--target",
                "native",
                "--",
                str(path),
            ],
            cwd=ROOT,
            check=True,
        )
        with h5py.File(path, "r+") as handle:
            assert object_address(handle["/source"]) == object_address(
                handle["/source_alias"]
            )
            assert object_address(handle["/source/data"]) == object_address(
                handle["/source/data_alias"]
            )
            assert object_address(handle["/types/i32"]) == object_address(
                handle["/type_alias"]
            )
            assert object_address(handle["/source/created"]) == object_address(
                handle["/source_alias/created"]
            )
            assert object_address(handle["/source/created"]) == object_address(
                handle["/created_alias"]
            )
            assert isinstance(handle["/source/nested"], h5py.Group)
            assert isinstance(handle["/source/latest"], h5py.Dataset)
            assert handle["/source/created"].attrs["unit"] == b"count"
            np.testing.assert_array_equal(handle["/source/created"][:], [7, 8])
            resolved_names = [
                handle[reference].name for reference in handle["/aliased_references"][:]
            ]
            assert resolved_names == [
                "/source/data",
                "/source/data",
                "/source/created",
            ]
            np.testing.assert_array_equal(handle["/source_alias/data"][:], [4, 5, 6])
            np.testing.assert_array_equal(handle["/source/data_alias"][:], [4, 5, 6])
            assert sorted(handle["/links"]) == [f"alias_{index}" for index in range(10)]
            assert object_address(handle["/alias_of_alias"]) == object_address(
                handle["/source/data"]
            )
            target = object_address(handle["/source/data"])
            for name in handle["/links"]:
                assert object_address(handle["/links"][name]) == target
            h5py.h5o.link(
                handle["/source/data"].id,
                handle["/links"].id,
                b"continued_alias",
            )
            assert "continued_alias" in handle["/links"]
            handle["/source_alias"].create_dataset(
                "continued_from_alias", data=np.array([13, 14], dtype="<i4")
            )
            assert "continued_from_alias" in handle["/source"]
        with h5py.File(path, "r") as handle:
            verify_address = object_address(handle["/source/data"])
            assert object_address(handle["/links/continued_alias"]) == verify_address
            np.testing.assert_array_equal(handle["/links/continued_alias"][:], [4, 5, 6])
            assert object_address(handle["/source/continued_from_alias"]) == object_address(
                handle["/source_alias/continued_from_alias"]
            )
            np.testing.assert_array_equal(
                handle["/source_alias/continued_from_alias"][:], [13, 14]
            )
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
                "/links/continued_alias",
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print("Verified writer hard links and continued HDF5 writes")


if __name__ == "__main__":
    verify()

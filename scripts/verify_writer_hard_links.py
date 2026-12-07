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
        with h5py.File(path, "r") as handle:
            verify_address = object_address(handle["/source/data"])
            assert object_address(handle["/links/continued_alias"]) == verify_address
            np.testing.assert_array_equal(handle["/links/continued_alias"][:], [4, 5, 6])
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

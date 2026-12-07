"""Verify writer-produced paged file-space settings with HDF5."""

from pathlib import Path
import ctypes
import subprocess
import tempfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class Section(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint64), ("size", ctypes.c_uint64)]


def free_sections(handle: h5py.File, memory_type: int) -> list[tuple[int, int]]:
    library = ctypes.CDLL(h5py.h5f.__file__)
    get_sections = library.H5Fget_free_sections
    get_sections.argtypes = [
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.POINTER(Section),
    ]
    get_sections.restype = ctypes.c_ssize_t
    count = get_sections(handle.id.id, memory_type, 0, None)
    if count <= 0:
        return []
    sections = (Section * count)()
    assert get_sections(handle.id.id, memory_type, count, sections) == count
    return [(section.addr, section.size) for section in sections]


def all_free_sections(handle: h5py.File) -> set[tuple[int, int]]:
    sections: set[tuple[int, int]] = set()
    for memory_type in range(7):
        sections.update(free_sections(handle, memory_type))
    return sections


def run_demo(mode: str, output: Path) -> None:
    subprocess.run(
        [
            "moon",
            "run",
            "src/cmd/free_space_demo",
            "--target",
            "native",
            "--",
            "create-file-space",
            mode,
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )


def verify() -> None:
    cases = {
        "paged-draw": (65536, 8192, 0),
        "paged-large": (4096, 16384, 0),
        "paged-settings": (8192, 0, 0),
        "paged-userblock": (4096, 8192, 512),
    }
    with tempfile.TemporaryDirectory(prefix="moon-hdf5-page-") as directory:
        temporary = Path(directory)
        for mode, (page_size, reserve, userblock) in cases.items():
            path = temporary / f"{mode}.h5"
            run_demo(mode, path)
            image = path.read_bytes()
            with h5py.File(path, "r+") as handle:
                plist = handle.id.get_create_plist()
                assert plist.get_file_space_strategy() == (1, 1, 1)
                assert plist.get_file_space_page_size() == page_size
                assert plist.get_userblock() == userblock
                np.testing.assert_array_equal(
                    handle["values"][:], [10, 11, 12, 13, 14, 15, 16, 17]
                )
                np.testing.assert_array_equal(handle["chunks"][:], [1, 2, 3, 4])
                sections = all_free_sections(handle)
                if reserve == 0:
                    assert handle.id.get_freespace() == 0
                    assert sections == set()
                else:
                    assert handle.id.get_freespace() == reserve
                    matching = [
                        address
                        for address, size in sections
                        if size == reserve and address % page_size == 0
                    ]
                    assert len(matching) == 1, (mode, sections)
                    absolute = userblock + matching[0]
                    assert image[absolute : absolute + reserve] == bytes(reserve)
                handle.create_dataset("continued", data=np.arange(12, dtype="<i4"))
            with h5py.File(path, "r") as handle:
                np.testing.assert_array_equal(handle["continued"][:], np.arange(12))
                np.testing.assert_array_equal(
                    handle["values"][:], [10, 11, 12, 13, 14, 15, 16, 17]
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
                    "/continued",
                ],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )
    print("Verified writer paged file-space settings and continued HDF5 writes")


if __name__ == "__main__":
    verify()

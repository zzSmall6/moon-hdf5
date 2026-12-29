"""Generate a 1.14.6 fixture for SOHM and internally shared attributes."""

from __future__ import annotations

import ctypes
from pathlib import Path

import h5py
import numpy as np


def load_hdf5() -> ctypes.CDLL:
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split()
        if len(fields) >= 6 and "libhdf5" in fields[-1] and ".so" in fields[-1]:
            library = ctypes.CDLL(fields[-1])
            library.H5Pset_shared_mesg_nindexes.argtypes = [
                ctypes.c_long,
                ctypes.c_uint,
            ]
            library.H5Pset_shared_mesg_nindexes.restype = ctypes.c_int
            library.H5Pset_shared_mesg_index.argtypes = [
                ctypes.c_long,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            library.H5Pset_shared_mesg_index.restype = ctypes.c_int
            library.H5Pset_shared_mesg_phase_change.argtypes = [
                ctypes.c_long,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            library.H5Pset_shared_mesg_phase_change.restype = ctypes.c_int
            return library
    raise RuntimeError("unable to locate the bundled HDF5 library")


def check(status: int, operation: str) -> None:
    if status < 0:
        raise RuntimeError(f"unable to {operation}")


def create_file(destination: Path, persist: bool = False) -> None:
    library = load_hdf5()
    creation = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    if persist:
        creation.set_file_space_strategy(
            h5py.h5f.FSPACE_STRATEGY_FSM_AGGR, True, 1
        )
    check(library.H5Pset_shared_mesg_nindexes(creation.id, 5), "set indexes")
    check(
        library.H5Pset_shared_mesg_index(creation.id, 0, 0x000A, 0),
        "share datatype and dataspace messages",
    )
    # Small attributes stay inline so their datatype and dataspace fields can
    # be shared independently. Larger attributes also share the whole message.
    check(
        library.H5Pset_shared_mesg_index(creation.id, 1, 0x1000, 50),
        "share attribute messages",
    )
    check(
        library.H5Pset_shared_mesg_index(creation.id, 2, 0x0020, 0),
        "share fill-value messages",
    )
    check(
        library.H5Pset_shared_mesg_index(creation.id, 3, 0x0800, 0),
        "share filter-pipeline messages",
    )
    check(
        library.H5Pset_shared_mesg_index(creation.id, 4, 0x0001, 0),
        "reserve an unused shared-message index",
    )
    check(
        library.H5Pset_shared_mesg_phase_change(creation.id, 4, 2),
        "set shared-message phase change",
    )
    file_id = h5py.h5f.create(
        str(destination).encode(), h5py.h5f.ACC_TRUNC, fcpl=creation
    )
    file_id.close()


def add_cases(destination: Path) -> None:
    small = np.array([7, 42], dtype="<i4")
    large = np.arange(16, dtype="<i4")
    dense_common = large + 7
    with h5py.File(destination, "a") as handle:
        handle.attrs["rootattr"] = small
        values = np.arange(4, dtype="<i4")
        for index in range(12):
            dataset = handle.create_dataset(
                f"d{index}", data=values, track_times=False
            )
            dataset.attrs["common"] = small

        for index in range(12):
            dataset = handle.create_dataset(
                f"large{index}", data=values, track_times=False
            )
            dataset.attrs["large_common"] = large

        for index in range(4):
            handle.create_dataset(
                f"fill{index}",
                shape=(4,),
                dtype="<i4",
                fillvalue=-7,
                track_times=False,
            )

        for index in range(6):
            group = handle.create_group(f"component{index}")
            group.attrs.create(f"unique{index}", small)

        for name in ("dense0", "dense1"):
            group = handle.create_group(name)
            group.attrs.create("common", dense_common)
            for index in range(12):
                group.attrs.create(
                    f"{name}_unique{index:02d}", large + index
                )

        datatype = h5py.h5t.py_create(np.dtype("<i4"), logical=True)
        datatype.commit(handle.id, b"named_i4")
        group = handle.create_group("committed")
        attribute = h5py.h5a.create(
            group.id,
            b"named",
            datatype,
            h5py.h5s.create_simple((2,)),
        )
        attribute.write(small)
        dataset = h5py.h5d.create(
            handle.id,
            b"committed_value",
            datatype,
            h5py.h5s.create_simple((3,)),
        )
        dataset.write(
            h5py.h5s.ALL,
            h5py.h5s.ALL,
            np.array([4, 5, 6], dtype="<i4"),
        )

        handle.create_dataset(
            "chunked",
            data=np.arange(20, dtype="<i4").reshape(4, 5),
            chunks=(2, 3),
            track_times=False,
        )
        for index in range(3):
            handle.create_dataset(
                f"filtered{index}",
                data=np.arange(20, dtype="<i4").reshape(4, 5),
                chunks=(2, 3),
                compression="gzip",
                shuffle=True,
                track_times=False,
            )


def verify(destination: Path) -> None:
    small = np.array([7, 42], dtype="<i4")
    large = np.arange(16, dtype="<i4")
    dense_common = large + 7
    with h5py.File(destination, "r") as handle:
        np.testing.assert_array_equal(handle.attrs["rootattr"], small)
        for index in range(12):
            np.testing.assert_array_equal(handle[f"d{index}"][:], [0, 1, 2, 3])
            np.testing.assert_array_equal(handle[f"d{index}"].attrs["common"], small)
            np.testing.assert_array_equal(
                handle[f"large{index}"].attrs["large_common"], large
            )
        for index in range(4):
            np.testing.assert_array_equal(handle[f"fill{index}"][:], [-7] * 4)
        for index in range(6):
            np.testing.assert_array_equal(
                handle[f"component{index}"].attrs[f"unique{index}"], small
            )
        for name in ("dense0", "dense1"):
            np.testing.assert_array_equal(
                handle[name].attrs["common"], dense_common
            )
            for index in range(12):
                np.testing.assert_array_equal(
                    handle[name].attrs[f"{name}_unique{index:02d}"], large + index
                )
        np.testing.assert_array_equal(handle["committed"].attrs["named"], small)
        np.testing.assert_array_equal(handle["committed_value"][:], [4, 5, 6])
        np.testing.assert_array_equal(
            handle["chunked"][:], np.arange(20).reshape(4, 5)
        )
        for index in range(3):
            np.testing.assert_array_equal(
                handle[f"filtered{index}"][:], np.arange(20).reshape(4, 5)
            )
    data = destination.read_bytes()
    if b"SMTB" not in data or data.count(b"FRHP") < 3:
        raise RuntimeError("fixture does not contain the expected SOHM structures")


def persistent_dead_values(index: int) -> np.ndarray:
    return np.arange(64, dtype="<i4") + index * 100


def persistent_dense_values(index: int) -> np.ndarray:
    return np.arange(32, dtype="<i4") + index * 10


def add_persistent_cases(destination: Path) -> None:
    values = np.arange(8, dtype="<i4")
    with h5py.File(destination, "a") as handle:
        dead = handle.create_group("dead")
        for index in range(8):
            dead.create_dataset(
                f"d{index}",
                data=values,
                chunks=(4,),
                compression="gzip",
                shuffle=True,
                fillvalue=-7,
                track_times=False,
            )
        for index in range(6):
            payload = persistent_dead_values(index)
            for copy in range(2):
                dataset = dead.create_dataset(
                    f"a{index}_{copy}",
                    data=np.arange(4, dtype="<i4"),
                    track_times=False,
                )
                dataset.attrs[f"large{index}"] = payload

        for name in ("dense_a", "dense_b"):
            group = handle.create_group(name)
            for index in range(10):
                group.attrs[f"dense{index}"] = persistent_dense_values(index)

        keep = handle.create_group("keep")
        keep.create_dataset("value", data=values, track_times=False)


def verify_persistent(destination: Path) -> None:
    values = np.arange(8, dtype="<i4")
    with h5py.File(destination, "r") as handle:
        dead = handle["dead"]
        for index in range(8):
            np.testing.assert_array_equal(dead[f"d{index}"][:], values)
            assert dead[f"d{index}"].fillvalue == -7
            assert dead[f"d{index}"].compression == "gzip"
            assert dead[f"d{index}"].shuffle
        for index in range(6):
            payload = persistent_dead_values(index)
            for copy in range(2):
                np.testing.assert_array_equal(
                    dead[f"a{index}_{copy}"].attrs[f"large{index}"], payload
                )
        for name in ("dense_a", "dense_b"):
            for index in range(10):
                np.testing.assert_array_equal(
                    handle[name].attrs[f"dense{index}"],
                    persistent_dense_values(index),
                )
        np.testing.assert_array_equal(handle["keep/value"][:], values)
    data = destination.read_bytes()
    if data.count(b"SMTB") != 1 or data.count(b"FRHP") < 4:
        raise RuntimeError("persistent fixture is missing SOHM structures")


def edge_dead_value() -> str:
    return "dead-" + "x" * 120


def edge_live_value() -> str:
    return "live-" + "y" * 120


def add_edge_cases(destination: Path) -> None:
    with h5py.File(destination, "a") as handle:
        dead = handle.create_group("dead")
        for index in range(2):
            dataset = dead.create_dataset(
                f"v{index}",
                data=np.arange(4, dtype="<i4"),
                track_times=False,
            )
            dataset.attrs["a_dead"] = edge_dead_value()
        # A distinct datatype and dataspace keep location-1 index records whose
        # target object header must survive while the datatype index is live.
        handle.create_dataset(
            "unique",
            shape=(5,),
            dtype="<f4",
            track_times=False,
        )

    # A separate write session allocates a separate global heap collection for
    # the surviving variable-length attribute values.
    with h5py.File(destination, "a") as handle:
        keep = handle.create_group("keep")
        for index in range(2):
            dataset = keep.create_dataset(
                f"v{index}",
                data=np.arange(4, dtype="<i4"),
                track_times=False,
            )
            dataset.attrs["a_live"] = edge_live_value()
        for index in range(2):
            handle.create_dataset(
                f"common{index}",
                data=np.arange(3, dtype="<i8"),
                track_times=False,
            )


def verify_edges(destination: Path) -> None:
    with h5py.File(destination, "r") as handle:
        for index in range(2):
            np.testing.assert_array_equal(
                handle[f"dead/v{index}"][:], np.arange(4, dtype="<i4")
            )
            assert handle[f"dead/v{index}"].attrs["a_dead"] == edge_dead_value()
            np.testing.assert_array_equal(
                handle[f"keep/v{index}"][:], np.arange(4, dtype="<i4")
            )
            assert handle[f"keep/v{index}"].attrs["a_live"] == edge_live_value()
            np.testing.assert_array_equal(
                handle[f"common{index}"][:], np.arange(3, dtype="<i8")
            )
        assert handle["unique"].shape == (5,)
        assert handle["unique"].dtype == np.dtype("<f4")
    data = destination.read_bytes()
    if (
        data.count(b"SMTB") != 1
        or data.count(b"GCOL") < 2
        or data.count(b"FRHP") < 3
    ):
        raise RuntimeError("edge fixture is missing SOHM or global heap structures")


def generate(destination: Path) -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "this fixture is pinned to HDF5 1.14.6; found "
            + h5py.version.hdf5_version
        )
    destination.unlink(missing_ok=True)
    create_file(destination)
    add_cases(destination)
    verify(destination)
    print(
        f"Verified {destination} with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


def generate_persistent(destination: Path) -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "this fixture is pinned to HDF5 1.14.6; found "
            + h5py.version.hdf5_version
        )
    destination.unlink(missing_ok=True)
    create_file(destination, persist=True)
    add_persistent_cases(destination)
    verify_persistent(destination)
    print(
        f"Verified {destination} with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


def generate_edges(destination: Path) -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "this fixture is pinned to HDF5 1.14.6; found "
            + h5py.version.hdf5_version
        )
    destination.unlink(missing_ok=True)
    create_file(destination, persist=True)
    add_edge_cases(destination)
    verify_edges(destination)
    print(
        f"Verified {destination} with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1] / "testdata"
    generate(directory / "shared_messages.h5")
    generate_persistent(directory / "shared_messages_persist.h5")
    generate_edges(directory / "shared_messages_edges.h5")

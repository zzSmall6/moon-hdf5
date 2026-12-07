"""Generate implicit chunk-index datasets with persisted free space."""

from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "testdata" / "implicit_space.h5"


def add_implicit(
    group: h5py.Group,
    name: str,
    shape: tuple[int, ...],
    maximum: tuple[int, ...],
    chunks: tuple[int, ...],
    fill: int,
) -> None:
    properties = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    properties.set_chunk(chunks)
    properties.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    properties.set_fill_value(np.array(fill, dtype="<i4"))
    space = h5py.h5s.create_simple(shape, maximum)
    identifier = h5py.h5d.create(
        group.id,
        name.encode(),
        h5py.h5t.STD_I32LE,
        space,
        dcpl=properties,
    )
    dataset = h5py.Dataset(identifier)
    dataset[:] = np.arange(np.prod(shape), dtype="<i4").reshape(shape)


def generate() -> None:
    with h5py.File(
        DESTINATION,
        "w",
        libver="latest",
        fs_strategy="fsm",
        fs_persist=True,
        fs_threshold=1,
    ) as handle:
        handle.create_dataset("filler", data=np.arange(2048, dtype="<i4"))
        implicit = handle.create_group("implicit")
        add_implicit(
            implicit,
            "deleted",
            (5, 7),
            (5, 7),
            (2, 3),
            -9,
        )
        add_implicit(
            implicit,
            "live",
            (4, 6),
            (4, 6),
            (2, 2),
            -4,
        )
        add_implicit(
            implicit,
            "extendible",
            (4, 6),
            (8, 12),
            (2, 3),
            -4,
        )
        add_implicit(
            implicit,
            "empty",
            (0, 4),
            (8, 12),
            (2, 3),
            -4,
        )
        handle.create_dataset("keep", data=np.arange(16, dtype="<i4"))
        del handle["filler"]
    with h5py.File(DESTINATION, "r") as handle:
        assert handle.id.get_freespace() > 0
        np.testing.assert_array_equal(
            handle["implicit/deleted"][:],
            np.arange(35, dtype="<i4").reshape(5, 7),
        )
        np.testing.assert_array_equal(
            handle["implicit/live"][:],
            np.arange(24, dtype="<i4").reshape(4, 6),
        )
        np.testing.assert_array_equal(
            handle["implicit/extendible"][:],
            np.arange(24, dtype="<i4").reshape(4, 6),
        )
        assert handle["implicit/empty"].shape == (0, 4)
        np.testing.assert_array_equal(handle["keep"][:], np.arange(16))
    print(f"Generated {DESTINATION}")


if __name__ == "__main__":
    generate()

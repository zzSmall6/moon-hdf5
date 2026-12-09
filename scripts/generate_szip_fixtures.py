from pathlib import Path

import h5py
import numpy as np


def values(shape: tuple[int, ...], scale: int = 17, modulus: int = 200) -> np.ndarray:
    base = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    return (base * scale) % modulus - modulus // 2


def main() -> None:
    destination = Path(__file__).resolve().parents[1] / "testdata" / "szip_filters.h5"
    expected = {}
    with h5py.File(destination, "w", libver=("earliest", "v108")) as handle:
        cases = (
            ("u8_nn", (5, 11), (3, 8), "u1", ("nn", 8), {}),
            ("i16_ec", (6, 13), (4, 8), "<i2", ("ec", 8), {}),
            ("i16_be_nn", (6, 13), (3, 8), ">i2", ("nn", 8), {}),
            ("i32_nn", (4, 17), (3, 9), "<i4", ("nn", 4), {}),
            ("i32_be_ec", (5, 12), (3, 8), ">i4", ("ec", 8), {}),
            ("i64_nn", (4, 5), (2, 5), "<i8", ("nn", 8), {}),
            ("i64_be_ec", (4, 9), (2, 9), ">i8", ("ec", 8), {}),
            ("shuffle_szip", (4, 9), (2, 9), "<i4", ("nn", 8), {"shuffle": True}),
            ("szip_fletcher", (4, 9), (2, 9), "<i4", ("ec", 8), {"fletcher32": True}),
            (
                "shuffle_szip_fletcher",
                (4, 9),
                (2, 9),
                "<i4",
                ("nn", 8),
                {"shuffle": True, "fletcher32": True},
            ),
            ("zero_blocks", (4, 32), (2, 32), "<i4", ("nn", 8), {}),
        )
        for name, shape, chunks, dtype, options, extras in cases:
            dtype_object = np.dtype(dtype)
            if dtype_object.kind == "u":
                data = ((values(shape) + 100) * 3 % 256).astype(dtype_object)
            elif dtype_object.kind == "f":
                data = (values(shape) / 4.0).astype(dtype_object)
            else:
                data = values(shape).astype(dtype_object)
            if name == "zero_blocks":
                data = np.zeros(shape, dtype=dtype_object)
                data[:, ::5] = values(shape)[:, ::5] + 40
            handle.create_dataset(
                name,
                data=data,
                chunks=chunks,
                compression="szip",
                compression_opts=options,
                track_times=False,
                **extras,
            )
            expected[name] = data

        partial = values((7,), scale=11, modulus=90)
        handle.create_dataset(
            "partial",
            data=partial,
            chunks=(4,),
            compression="szip",
            compression_opts=("ec", 4),
            track_times=False,
        )
        expected["partial"] = partial

        missing = handle.create_dataset(
            "missing",
            shape=(8,),
            chunks=(4,),
            dtype="<i4",
            fillvalue=-9,
            compression="szip",
            compression_opts=("nn", 4),
            track_times=False,
        )
        missing[:2] = values((2,), scale=7, modulus=30)
        expected["missing"] = np.array(
            [*values((2,), scale=7, modulus=30), -9, -9, -9, -9, -9, -9],
            dtype="<i4",
        )

    with h5py.File(destination, "r") as handle:
        for name, data in expected.items():
            np.testing.assert_array_equal(handle[name][:], data)
            plist = handle[name].id.get_create_plist()
            filters = [
                plist.get_filter(index) for index in range(plist.get_nfilters())
            ]
            szip = next(
                item for item in filters if item[0] == h5py.h5z.FILTER_SZIP
            )
            parameters = szip[2]
            assert len(parameters) == 4, (name, parameters)
            assert 0 < parameters[3] <= 4096, (name, parameters)
    print(f"Verified {destination} with h5py {h5py.__version__}")


if __name__ == "__main__":
    main()

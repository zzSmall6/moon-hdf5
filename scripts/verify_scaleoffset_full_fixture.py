from pathlib import Path
import struct
import sys
import zlib

import h5py
import numpy as np


def require_hdf5_1_14_6() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise RuntimeError(
            "scale-offset full-precision fixture verification requires "
            "HDF5 1.14.6, found "
            + h5py.version.hdf5_version
        )


def verify(path: Path) -> None:
    require_hdf5_1_14_6()
    cases = {
        "int32_auto_full": (
            np.array([-(2**31), 2**31 - 1, -(2**31), 2**31 - 1], dtype="<i4"),
            7,
        ),
        "int16_be_auto_full": (
            np.array([-32768, 32767, -32768, 32767], dtype=">i2"),
            7,
        ),
        "float32_auto_full": (
            np.array([-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype="<f4"),
            -9.5,
        ),
        "float32_be_auto_full": (
            np.array([-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype=">f4"),
            -9.5,
        ),
        "float64_auto_full": (
            np.array([-1.0e20, 1.0e20, -1.0e20, 1.0e20], dtype="<f8"),
            -9.5,
        ),
        "float32_pipeline_full": (
            np.array([-1.0e10, 1.0e10, -1.0e10, 1.0e10], dtype="<f4"),
            -9.5,
        ),
    }
    raw_file = path.read_bytes()
    with h5py.File(path, "r") as handle:
        assert set(handle.keys()) == set(cases)
        for name, (values, fill) in cases.items():
            dataset = handle[name]
            assert dataset.fillvalue == fill
            filters = [
                dataset.id.get_create_plist().get_filter(index)
                for index in range(
                    dataset.id.get_create_plist().get_nfilters()
                )
            ]
            assert filters[0][0] == 6 and filters[0][1] == 1
            assert filters[0][3] == b"scaleoffset"
            assert filters[0][2][0] == (2 if dataset.dtype.kind in "iu" else 0)
            assert filters[0][2][1] == 0
            assert filters[0][2][3] == (
                0 if dataset.dtype.kind in "iu" else 1
            )
            assert filters[0][2][4] == dataset.dtype.itemsize
            assert filters[0][2][6] == (
                0 if dataset.id.get_type().get_order() == h5py.h5t.ORDER_LE else 1
            )
            expected_filters = 2 if name == "float32_pipeline_full" else 1
            assert len(filters) == expected_filters
            if expected_filters == 2:
                assert filters[1][0] == 1

            native_dtype = dataset.dtype.newbyteorder("<")
            for index in range(dataset.id.get_num_chunks()):
                info = dataset.id.get_chunk_info(index)
                chunk = raw_file[
                    info.byte_offset : info.byte_offset + info.size
                ]
                assert info.filter_mask == 0
                if len(filters) == 2:
                    chunk = zlib.decompress(chunk)
                assert len(chunk) >= 21
                assert struct.unpack_from("<I", chunk)[0] == (
                    dataset.dtype.itemsize * 8
                )
                assert chunk[4] == 8
                expected = values[
                    tuple(
                        slice(start, start + width)
                        for start, width in zip(
                            info.chunk_offset, dataset.chunks
                        )
                    )
                ]
                payload = np.asarray(
                    expected, dtype=dataset.dtype
                ).astype(native_dtype, copy=False).tobytes()
                assert chunk[21:] == payload
    print(
        f"Verified {path.name} with h5py {h5py.__version__} "
        f"and HDF5 {h5py.version.hdf5_version}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: verify_scaleoffset_full_fixture.py <file.h5>"
        )
    verify(Path(sys.argv[1]))

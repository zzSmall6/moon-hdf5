# Ecosystem check and references

Registry searches were checked 2026-11-04; GitHub repository and authenticated
code searches were checked 2026-10-19. Mooncakes now lists one narrow MoonBit
HDF5 module, `JSJ222/moonh5@0.1.0`. No published, mature MoonBit package
covering this project's v1.0 delivery profile was found. This does not prove
that no related work exists.

```sh
moon search hdf5 --limit 50
moon search hdf --limit 50
moon search moonh5 --limit 20
```

The HDF5 queries return only `JSJ222/moonh5@0.1.0`. GitHub repository queries
`hdf5 moonbit` and `hdf5 language:moonbit` found only this repository after
publication. Authenticated code search also found related implementations:

| Project | Relationship |
| --- | --- |
| [cf_ocean](https://github.com/hrwqe/moonbit-cf-ocean) | NetCDF Classic/CDF-2; excludes NetCDF-4/HDF5 |
| [zarr](https://github.com/zlhahaha/zarr) | Zarr v2/v3, a different storage format |
| [MoonMatBridge](https://github.com/WeiR-h/moonmatbridge) | MAT Level 5; excludes HDF5 MAT v7.3 |
| [BioSeqs rhdf5](https://github.com/paipai-Studio/BioSeqs/blob/main/src/rhdf5.mbt) | Inspected module models data in memory, without HDF5 binary parsing |
| [JSJ222/moonh5](https://github.com/JSJ222/MoonH5) | Narrower 0.1.0 array-interchange implementation published after this project began: fixed-width arrays, compact/contiguous/v1-B-tree chunked storage, inline attributes and gzip/shuffle/Fletcher32. It documents dense groups, shared types, vlen/compound/enums/references, advanced chunk indexes and chunked/filtered writing as unsupported. |

Research followed the package-lookup workflow in
[osc2026-guide](https://github.com/Milky2018/osc2026-guide/blob/main/SKILL.md).
This project independently covers broader HDF5 container parsing and new-file
writing, including dense and shared metadata, structured and variable-length
values, advanced chunk indexes, references and multi-dimension unlimited
output.

## Implementation sources

- [HDF5 specification](https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t3.html): on-disk format.
- [pyfive](https://github.com/NCAS-CMS/pyfive), BSD-3-Clause: layout cross-checks.
- [hdf5-rust](https://github.com/aldanor/hdf5-rust), MIT/Apache-2.0: API and scope reference.
- [HDF5 fill decoder](https://github.com/HDFGroup/hdf5/blob/develop/src/H5Ofill.c): fill-message flags and versions.
- [HDF5 fixed arrays](https://github.com/HDFGroup/hdf5/blob/develop/src/H5FAcache.c): page layout; `H5FA.c` and `H5VMprivate.h` were consulted for page offsets and bitmap bit order.
- [HDF5 extensible arrays](https://github.com/HDFGroup/hdf5/blob/develop/src/H5EAcache.c): block layout; `H5EAhdr.c`, `H5EA.c`, `H5EApkg.h`, `H5Dearray.c` and `H5Olayout.c` were consulted for block sizing, offsets, dimension ordering and creation parameters.
- [HDF5 v2 B-trees](https://github.com/HDFGroup/hdf5/blob/develop/src/H5B2cache.c): node layout; `H5B2hdr.c`, `H5B2pkg.h` and `H5Dbtree2.c` were consulted for pointer widths, capacities and chunk record encoding.
- [HDF5 free-space metadata](https://github.com/HDFGroup/hdf5/blob/hdf5_1.14.6/src/H5FScache.c): FSHD/FSSE layout; `H5Ofsinfo.c`, `H5FSsection.c`, `H5MFsection.c` and private headers were consulted for strategy versions, section widths, memory types and client classes.
- [HDF5 shared-message indexes](https://github.com/HDFGroup/hdf5/blob/hdf5_1.14.6/src/H5SMcache.c): SOHM list records, checksums and capacities; `H5SMmessage.c`, `H5SMpkg.h` and `H5SM.c` were consulted for seeded hashes, reference counts and sharing thresholds. `H5Gobj.c` was consulted for group-info and next link creation order.
- [HDF5 dataspaces](https://github.com/HDFGroup/hdf5/blob/hdf5_1.14.6/src/H5Osdspace.c): rank, scalar/null and maximum-extent decoding checks; legacy permutation fields were never implemented by HDF5.
- [HDF5 layouts](https://github.com/HDFGroup/hdf5/blob/hdf5_1.14.6/src/H5Olayout.c): v1–v4 dimensionality and positive chunk dimensions.

MoonBit code is original, with AI assistance; reference source code was not copied.
Fixtures are generated h5py data; see [provenance and regeneration](../testdata/README.md).

## Runtime compression dependency

`moonbitstack/moonzip@0.4.0` provides zlib/DEFLATE decoding with checksum and
output-limit options; its transitive dependency is `moonbitstack/moonbase@0.5.0`.
Both use Apache-2.0. They are package dependencies, not copied source.
The SZIP codec follows the algorithms in
[libaec](https://github.com/MathisRosenhauer/libaec), BSD-2-Clause. Its
copyright and license text are reproduced in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md); the MoonBit implementation
is an independent port, not a linked libaec dependency.
Fletcher32 layout and checksum byte order were cross-checked against HDF5's
`H5Zfletcher32.c` and `H5checksum.c`; our implementation is verified with h5py
fixtures, including odd byte counts and deliberately corrupted chunks.

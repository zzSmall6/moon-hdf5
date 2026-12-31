# Changelog

Notable changes to `moon-hdf5` are recorded here. The 0.5.1 release targets the
documented HDF5 1.14.6 common-file profile in
[docs/compatibility.md](docs/compatibility.md), not complete libhdf5 equivalence.

## 0.5.1 - 2026-12-31

Patch release on the 0.5 line for the documented common-file profile.

### Highlights

- **Read and write:** superblocks v0-v3, 2/4/8-byte address and length widths,
  compact/dense groups, hard/soft/external links, committed datatypes, compact,
  contiguous, chunked, external-raw and virtual datasets, documented chunk
  indexes, shared/dense metadata, nested variable-length and reference values,
  and strict/typed conversion APIs.
- **Filters and fills:** shuffle, deflate, Fletcher32, SZIP, N-bit and
  integer/f32/f64 scale-offset, custom filters, per-chunk masks and custom fills.
- **Edit and reclaim:** value patching, resize/append/shrink, link and attribute
  editing, object creation/deletion, persistent file-space managers, metadata and
  raw-space reuse, unreferenced SOHM/fractal-heap/global-heap reclamation,
  fixed/extensible-array structure-page reclamation and reference-aware
  protection.
- **Bounded streaming:** compact/contiguous/chunked values and directly
  addressable same-file virtual mappings are scanned in bounded blocks for
  reference and variable-length reachability; compaction writes contiguous
  values in bytes-bounded blocks and chunked values one decoded chunk at a time.
- **Compaction:** `compact()` and `compact_to()` rebuild only reachable objects
  and omit stale headers, heaps, index pages, replaced chunks and holes.

### Migration from 0.5.0

- **Source compatibility:** the generated public interface in
  `src/pkg.generated.mbti` is unchanged from the 0.5.0 baseline. Existing callers
  should compile without public signature changes.
- **Dependency update:** update the dependency to
  `Zz04321/moon-hdf5@0.5.1` and run `moon update`. MoonBit 0.10.19 or newer is
  still required; native builds still need a C compiler.
- **Byte output may change:** 0.5.1 reclaims additional superseded metadata,
  SOHM/fractal-heap storage, fixed/extensible-array structure pages, chunk
  indexes and global heaps, and streams reachability scans in bounded blocks.
  Logical values, links and references remain the contract; do not compare raw
  image bytes with 0.5.x output.
- **Conservative fallback remains intentional:** external raw storage and virtual
  mappings that require another file, a resolver, non-direct selections or
  unsupported conversions retain the conservative fallback rather than risking
  incorrect reclamation.
- **Validation is stricter:** malformed metadata, free-space overlaps, invalid
  filters and unsupported forms are rejected instead of being accepted
  best-effort.
- **Scope is unchanged:** SWMR, MPI/parallel HDF5, non-seekable output, arbitrary
  background garbage collection and complete libhdf5 equivalence remain outside
  the 0.5.1 common-file profile.

### Verification

The 0.5.1 release gate is `scripts/release_check.sh` with h5py 3.13.0 and HDF5
1.14.6. At release time it runs 669 tests on wasm and native, writer/editor
demos, package and documentation checks, and independent interoperability
verification.

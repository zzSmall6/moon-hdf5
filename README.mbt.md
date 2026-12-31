# moon-hdf5

Pure MoonBit reader and writer for a documented subset of HDF5 1.14.6.
Runs on wasm and native without a native HDF5 dependency.

## Install

```sh
moon add Zz04321/moon-hdf5@0.5.1
moon update
```

Requires MoonBit 0.10.19 or newer; native builds also need a C compiler.
The default target is `wasm`.

## Read and Write

```moonbit nocheck
///|
let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes("data.h5"))
let dataset = file.read_dataset("/matrix")
let slice = file.read_dataset_selection(
  "/matrix",
  @lib.Hyperslab([0UL, 0UL], [2UL, 2UL], [1UL, 2UL]),
)
let floats = file.read_dataset_as("/matrix", @lib.Datatype::write_float(8))
let compacted = file.compact()
@fs.write_bytes_to_file("compacted.h5", compacted)

let writer = @lib.Hdf5Writer::new()
writer.add_dataset("/ids", [3UL], @lib.Int64Values([10L, 20L, 30L]))
writer.add_attribute("/ids", "unit", [], @lib.FixedStringValues(["items"], 8))
@fs.write_bytes_to_file("output.h5", writer.encode())
```

- **Read:** compact, contiguous, chunked, external and virtual datasets;
  attributes, links, committed datatypes, nested vlen values and legacy/version-4
  references. `Hdf5Resolver` accesses caller-registered external files.
- **Write:** groups, scalar/simple/null datasets and attributes, hard/soft/external
  links, chunked/resizable storage and committed types; built-in and custom
  filters including SZIP; fills; packed or explicit compound layouts; x87 and
  IEEE binary128; alias-resolved references; compact/dense/shared metadata.
- **Convert:** `*_as`, `convert_to` and typed APIs use strict conversion by
  default; lossy and no-conversion policies are explicit.
- **Stream:** `parse_source`, chunk/selection iterators, `Hdf5Sink`, `copy_to`,
  `Hdf5ChunkSource` and `Hdf5ValueSource` bound value buffers. Source callbacks
  must be repeatable.
- **Edit:** patch values, resize/append/shrink, add/rename/delete attributes and
  links, and create/delete objects. Each edit returns a new byte image.
- **Reuse and reclaim:** inspect persisted free-space managers, reuse raw space,
  relocate contiguous/chunked storage, and reclaim superseded metadata, replaced
  B-tree indexes, dead fixed-array data blocks, unreferenced extensible-array
  data/super/index pages, unreferenced SOHM indexes/heaps and variable-length
  global heaps. Group deletion reclaims eligible descendant payloads, preserves
  live location-one shared-message targets and returns fractal-heap internal
  free-space managers with their owning heaps. Same-file references protect
  only their targets. In-place edits never shorten the file.
- **Compact:** `Hdf5File::compact()` rebuilds only the reachable hierarchy and
  omits obsolete headers, heaps, index pages, replaced chunks and holes.
  `compact_to(sink)` supports source-backed input, streaming contiguous values
  in bounded blocks and chunked values one chunk at a time. Optional page-size,
  reserve and user-block settings remain available for continued HDF5 writes.

See the [API](src/pkg.generated.mbti), [compatibility matrix](docs/compatibility.md),
[design](docs/design.md), [audit](docs/audit.md) and
[0.5.1 release and migration notes](CHANGELOG.md) for contracts and evidence.

## Boundaries

This is a common-file subset, not a complete libhdf5 replacement. SWMR, parallel
HDF5 and non-seekable output are outside the current implementation. In-place
edits reuse released metadata when it fits and otherwise append; partially live
SOHM records and alignment fragments can remain, so call `compact()` when a
fresh image is required. Compaction requires the supported
value/filter/reference subset.

Single dataset/selection results and ordinary writer inputs remain resident;
iterators and source callbacks bound value buffers. Chunk-patch index bookkeeping
scales with stored or updated chunks, while patched payloads and logical-grid
traversal still follow the dataset shape. Variable-length/reference reachability
scans stream compact/contiguous values in bounded blocks, chunked values one
chunk at a time and directly addressable same-file virtual mappings in bounded
blocks for bytes- and source-backed files; external raw and non-streamable
virtual mappings keep the conservative fallback. Variable-length streaming
still plans global heaps. External files and custom filters require caller
registration.
Exact format, conversion and memory limits are in the compatibility matrix;
malformed-input detection is not exhaustive.

## CLI and Development

```sh
moon run src/cmd/main -- inspect testdata/basic_v0.h5
moon run src/cmd/main -- metadata testdata/basic_v0.h5 /matrix
moon run src/cmd/main -- read testdata/basic_v0.h5 /matrix --points "1,2;0,1"
moon info && moon fmt
H5PY_PYTHON=/path/to/python ./scripts/release_check.sh
```

The release gate checks interfaces, formatting, documentation, package contents,
669 tests on each target and h5py 3.13.0/HDF5 1.14.6 interoperability. CI pins
MoonBit `0.10.19+bee578715`. [Fixture regeneration](testdata/README.md).
The [1.0 readiness record](docs/1.0-readiness.md) documents the intended 1.0 contract.

## License

Apache-2.0. Zlib decompression uses
[MoonZip](https://github.com/moonbitstack/moonzip), also Apache-2.0. The SZIP
codec follows [libaec](https://github.com/MathisRosenhauer/libaec) algorithms;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

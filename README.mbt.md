# moon-hdf5

Pure MoonBit reader and writer for a documented subset of HDF5 1.14.6.
Runs on wasm and native without a native HDF5 dependency.

## Install

```sh
moon add Zz04321/moon-hdf5@0.4.4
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
  attributes, links, committed types, variable-length values and references.
  `Hdf5Resolver` accesses caller-registered external files.
- **Write:** groups, datasets and attributes with scalar/simple/null
  dataspaces, hard/soft/external links and alias-prefix object creation;
  resizable chunked storage,
  built-in/custom filters (including SZIP), fills, packed or explicitly laid-out compound
  records with zero-filled padding, IEEE binary128 values, alias-resolved
  references and dense/shared metadata.
- **Convert:** `*_as`, `convert_to` and `*_typed` APIs use strict conversion by
  default. Lossy and no-conversion policies are explicit options.
- **Stream:** `parse_source`, chunk/selection iterators, `Hdf5Sink`, `copy_to`,
  `Hdf5ChunkSource` and `Hdf5ValueSource` avoid complete dataset/output buffers.
  Source callbacks must be repeatable; typed source APIs convert each block.
- **Edit:** patch values, resize/append datasets, add/rename/delete attributes
  and links, and create/delete objects. Each edit returns a new byte image.
  `Hdf5File::compact()` rebuilds only the reachable hierarchy, so obsolete
  object headers, heaps, index pages, abandoned chunks and interior holes are
  not copied. Optional page size/reserve settings keep later HDF5 writes
  efficient, and the original user block is retained by default.
  `Hdf5File::compact_to(sink)` accepts source-backed files and streams
  contiguous data in bounded blocks and chunked data one chunk at a time,
  without materializing the complete output image.
- **Inspect/reuse space:** `file_space_info` and `free_space_managers` inspect
  persisted sections. Contiguous allocation and `relocate_dataset_storage`
  reuse persistent aggregate raw-data space; relocation supports contiguous
  data, explicit chunk indexes and implicit maximum-grid spans, preserving
  stored bytes.
  Paged files route sub-page raw storage through the DRAW manager and pages or
  larger requests through the generic large manager, promoting completed pages.
  When no raw-data manager exists, relocation appends aligned payloads and
  installs a manager for the previous storage.
  Chunk patches reuse free regions and return replaced bytes or shrink tails.
  Object deletion reclaims eligible dataset payloads, including variable-length
  data and unfiltered implicit maximum-grid spans; surviving same-file
  references protect only the objects they target. Implicit datasets also
  relocate, resize and append within their bounded maximum extents.
  Shrinking clears removed values, prunes chunk indexes and can return removed
  payloads, processing partial boundary chunks individually;
  standalone variable-length strings, sequences and all documented reference
  datatypes also support shrinking. Heap-backed descriptors are cloned
  recursively, so nested variable-length values and reference sequences keep
  independent ownership after partial or aligned shrinking.
  `set_file_space_reserve(bytes)` creates a new persistent raw manager with a
  zero-filled reserve. `set_file_space_page_size(bytes)` selects the persistent
  paged strategy and routes reserves below one page to DRAW and page-or-larger
  reserves to the large manager; shared-message output must be disabled with
  either option.

See the [API](src/pkg.generated.mbti), [compatibility matrix](docs/compatibility.md),
[design](docs/design.md) and [audit](docs/audit.md) for contracts and evidence.

## Boundaries

This is a common-file subset, not a complete libhdf5 replacement. SWMR,
parallel HDF5 and non-seekable output are outside the current implementation.
In-place edits reuse released metadata when it fits and otherwise append
storage; superseded metadata is returned to a persistent metadata free-space
manager, and vlen/reference global heaps are released when no surviving object
still references them. Files are not shrunk. Group deletion reclaims eligible
descendant dataset payloads, including variable-length storage; same-file
references protect only their targets. External and virtual layouts contribute
no reclaimable local payload, while unknown traversal and unreadable live
references retain the conservative fallback. Rebuilt v1/v2 chunk-B-tree
metadata is reused or freed, while
fixed/extensible-array structural pages can remain, so call `compact()` when a
fresh image is required. Compaction requires the supported
value/filter/reference subset. `compact_to` supports bytes- or source-backed
inputs and a caller-provided sink; `compact()` remains the in-memory convenience
form.

Single dataset/selection results and ordinary writer inputs remain resident;
iterators and source callbacks bound value buffers. Variable-length streaming
still plans global heaps. External files and custom filters require caller
registration. Exact format and conversion limits are in the compatibility matrix.
Malformed-input detection is not exhaustive.

## CLI and Development

```sh
moon run src/cmd/main -- inspect testdata/basic_v0.h5
moon run src/cmd/main -- metadata testdata/basic_v0.h5 /matrix
moon run src/cmd/main -- read testdata/basic_v0.h5 /matrix --points "1,2;0,1"
moon info && moon fmt
H5PY_PYTHON=/path/to/python ./scripts/release_check.sh
```

The release gate checks interfaces, formatting, documentation, package contents,
653 tests on each target and h5py 3.13.0/HDF5 1.14.6 interoperability. CI pins
MoonBit `0.10.19+bee578715`. [Fixture regeneration](testdata/README.md).
The GitHub [1.0 candidate gates](docs/1.0-readiness.md) do not change the registry version.

## License

Apache-2.0. Zlib decompression uses
[MoonZip](https://github.com/moonbitstack/moonzip), also Apache-2.0. The SZIP
codec follows [libaec](https://github.com/MathisRosenhauer/libaec) algorithms;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# Code audit — 1.0.0

This document records the 1.0.0 audit of the documented HDF5 1.14.6
common-file subset. [compatibility.md](compatibility.md) defines the delivery
boundary; [1.0-readiness.md](1.0-readiness.md) records the 1.0 release gates and
[CHANGELOG.md](../CHANGELOG.md) records release and migration notes.

## Baseline

- Targets: wasm and native.
- Interoperability baseline: h5py 3.13.0 with HDF5 1.14.6.
- Release gate: `scripts/release_check.sh`.
- Verification baseline: 669 tests per target, writer/editor demos and
  independent h5py checks.

## Verified safety controls

- **Input bounds and framing.** `Reader` bounds every primitive read. File
  addresses reject the undefined sentinel and values outside the declared
  widths; byte- and source-backed metadata reads check the superblock extent.
  Metadata checksums are verified before structural fields are trusted.
- **Free-space integrity.** FSHD/FSSE parsing checks checksums, owners, counts,
  totals, ranges, class values and cross-manager overlaps. Fractal-heap client
  managers (client 0) are additionally checked against the heap managed offset
  space, including serialized first-row section payloads and internal manager
  ownership. Allocation and release reject live/free overlaps and integer
  overflow. HDF5's 63-bit FSHD address field and 8-byte FSSE section addresses
  are preserved for 4-byte offset files, matching HDF5 1.14.6 output
  (`testdata/free_space_width4.h5`).
- **Edit transactions.** Chunk patches allocate before releasing replaced
  payloads and commit manager changes once. Metadata rebuilds reuse released
  extents or append, then return remaining extents. Errors leave the input image
  unchanged; a caller-provided sink may be partially written after an I/O or
  encoding failure.
- **Reference and heap liveness.** Same-file references protect only their
  resolved targets, including fill values and attributes. Global heap
  collections are retained while any reachable object, attribute, fill or live
  SOHM index still references them. SOHM liveness scans reachable object
  headers, dense shared records and live location-one targets to a fixed point;
  an index is reclaimed only after its last live shared message disappears, and
  retained location-one targets keep their object header, continuations, dense
  storage, chunk indexes and metadata heap collections. Reference and heap
  liveness scans stream compact/contiguous values in bounded blocks, chunked
  values one chunk at a time and directly addressable same-file virtual mappings
  in bounded blocks for bytes- and source-backed files. Unknown traversal,
  external raw storage and non-streamable virtual mappings use the documented
  conservative fallback.
- **Filters and values.** Deflate output is size-limited, SZIP geometry and
  padding are bounded, per-chunk filter masks are validated, and datatype
  widths, offsets and element counts are checked before arithmetic or
  allocation. Raw values do not pass through `Double` during lossless filter or
  shrink paths.
- **Streaming boundaries.** `compact_to` emits contiguous values in bounded
  blocks and chunked values one chunk at a time; `copy_to` copies in 1 MiB
  blocks. Source callbacks must return exactly the requested bytes or raise.

## Findings

### Fixed during this audit

- `global_heap_collection_section` previously used an unchecked byte view for
  the GCOL header. A malformed in-range file carrying an out-of-range heap
  address could therefore abort on `unwrap` instead of returning an error. The
  helper now validates the file extent and reads through the metadata source,
  raising `InvalidField` for out-of-range or truncated collections. A regression
  covers both bytes- and source-backed files.
- SOHM reclamation planning errors previously fell back to releasing ordinary
  unreachable metadata, which could free a location-one target object header
  still referenced by a surviving SOHM index. Planning and commit errors now
  propagate atomically, candidate targets already retained by live metadata are
  preserved instead of conflicting, and a regression corrupts an SOHM list index
  to verify that object deletion fails without returning a partial image.
- Fractal-heap ownership previously omitted the heap's internal free-space
  manager header and serialized section allocation, so dense-heap and SOHM-heap
  reclamation could leak those extents. Those client-0 FSHD/FSSE extents are now
  validated and reclaimed with the owning fractal heap.

### Known boundaries and residual risks

- **Chunk-grid traversal memory.** Chunk-patch index bookkeeping is sparse and
  scales with stored or updated chunk records, but the logical payload and
  chunk-grid traversal remain proportional to dataset shape. A high-rank dataset
  with many missing chunks still needs payload-sized memory and grid-sized time.
- **Reference reachability fallback.** Compact datasets are scanned inline,
  contiguous datasets in 1 MiB element blocks, chunked datasets one decoded
  chunk at a time and directly addressable same-file virtual mappings in bounded
  blocks, for both bytes- and source-backed files. External raw storage and
  virtual mappings that require another file, a resolver, non-direct selections
  or unsupported conversions retain the conservative fallback.
- **Structural retention.** In-place edits reclaim replaced v1/v2 chunk-B-tree
  metadata, dead fixed-array data blocks, unreferenced extensible-array data,
  super and index blocks, document-owned continuations/dense storage,
  unreferenced SOHM indexes/heaps and unreferenced global heap collections.
  Partially live fixed/extensible pages, partially live SOHM index records and
  unusable alignment fragments can remain. The file is never shortened.
- **Allocator scope.** Persistent aggregate and paged DRAW/large manager paths
  are implemented for the documented operations; this is not an arbitrary
  background garbage collector or a complete general-purpose page allocator.
- **Malformed-input coverage.** Detection is broad for documented structures
  but not exhaustive. Recorded free sections are not a liveness proof for
  arbitrarily corrupt files; callers must not treat successful parsing as
  validation of unknown extensions.

## Evidence

- `scripts/release_check.sh` runs interface/format checks, 669 tests on wasm and
  native, documentation/package checks, demos and independent h5py verification.
- Space and reclamation: `verify_free_space.py`,
  `verify_free_space_manager_creation.py`, `verify_space_reuse.py`,
  `verify_chunk_relocation.py`, `verify_chunk_space_patch.py`,
  `verify_deletion_space.py`, `verify_metadata_reclaim.py`,
  `verify_shared_message_reclaim.py`,
  `verify_implicit_deletion_space.py`, `verify_implicit_lifecycle.py`,
  `verify_writer_file_space.py`, and `verify_compaction_output.py`.
- Resize and shrink: `verify_resize_append_output.py`,
  `verify_partial_shrink.py`, `verify_shrink_space.py`,
  `verify_fixed_array_resize.py`, `verify_fixed_array_append.py`,
  `verify_single_chunk_resize.py`, `verify_string_shrink.py`,
  `verify_sequence_shrink.py`, and `verify_shrink_array.py`.
- Values, filters and metadata: `verify_writer_output.py`,
  `verify_metadata_continued.py`, `verify_szip_output.py`,
  `verify_szip_patch_output.py`, `verify_scaleoffset_full_fixture.py`,
  `verify_scaleoffset_patch_output.py`, `verify_extended_float_output.py`,
  `verify_conversion_interop.py`, `verify_reference_fixture.py`,
  `verify_virtual_dataset_write.py`, and `verify_dense_link_output.py`.

The resize matrix covers 4-/8-byte addresses, user blocks, v1/v2 B-trees,
single-chunk, fixed-array and extensible-array indexes, filters, sparse/zero
extents, persisted managers and continued HDF5 writes. Sparse 16 GB logical
extents are checked under a 1 GB process address-space limit. SZIP, explicit
compound layouts, IEEE binary128, scale-offset full-width chunks, references,
external/virtual data and dense/shared metadata are independently read and
rewritten through h5py 3.13.0/HDF5 1.14.6.

## Release posture

The package release is 1.0.0. Passing this audit establishes readiness for
the documented common-file profile, not complete libhdf5 equivalence. Registry
publication, tags and MoonCakes release remain separate actions requiring
explicit approval.

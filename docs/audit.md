# Code audit — 0.4.4

This document records the current audit of the documented HDF5 1.14.6
common-file subset. [compatibility.md](compatibility.md) defines the delivery
boundary; [1.0-readiness.md](1.0-readiness.md) defines the separate 1.0 gates.

## Baseline

- Targets: wasm and native.
- Interoperability baseline: h5py 3.13.0 with HDF5 1.14.6.
- Release gate: `scripts/release_check.sh`.
- Verification baseline: 654 tests per target, writer/editor demos and
  independent h5py checks.

## Verified safety controls

- **Input bounds and framing.** `Reader` bounds every primitive read. File
  addresses reject the undefined sentinel and values outside the declared
  widths; byte- and source-backed metadata reads check the superblock extent.
  Metadata checksums are verified before structural fields are trusted.
- **Free-space integrity.** FSHD/FSSE parsing checks checksums, owners, counts,
  totals, ranges, class values and cross-manager overlaps. Allocation and
  release reject live/free overlaps and integer overflow. HDF5's 63-bit FSHD
  address field and 8-byte FSSE section addresses are preserved for 4-byte
  offset files, matching HDF5 1.14.6 output (`testdata/free_space_width4.h5`).
- **Edit transactions.** Chunk patches allocate before releasing replaced
  payloads and commit manager changes once. Metadata rebuilds reuse released
  extents or append, then return remaining extents. Errors leave the input image
  unchanged; a caller-provided sink may be partially written after an I/O or
  encoding failure.
- **Reference and heap liveness.** Same-file references protect only their
  resolved targets, including fill values and attributes. Global heap
  collections are retained while any reachable object, attribute or fill still
  references them. Unknown traversal and unreadable live references use the
  documented conservative fallback.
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

### Known boundaries and residual risks

- **Chunk-grid scratch memory.** `patch_chunked_dataset_data_impl` builds dense
  per-chunk tables (`record`, present, address, size and mask arrays) sized by
  the logical chunk count. The count is capped at `0x7FFFFFFF`, but a sparse
  high-rank grid with few stored chunks can still request large memory.
  Replacing these tables with sparse maps is a future optimization, not a
  correctness requirement for the verified fixtures.
- **Reference reachability scans.** `reachable_global_heap_refs` and
  `reachable_reference_targets` walk every reachable object and call
  `read_dataset_payload` for variable-length or reference-bearing datasets.
  These scans can materialize one whole dataset payload at a time, which is
  required by the current descriptor walk and is more memory-intensive than
  ordinary iterator or compaction reads.
- **Structural retention.** In-place edits reclaim replaced v1/v2 chunk-B-tree
  metadata and document-owned continuations/dense storage, but
  fixed/extensible-array structural pages, shared heap collections and
  unusable alignment fragments can remain. The file is never shortened.
- **Allocator scope.** Persistent aggregate and paged DRAW/large manager paths
  are implemented for the documented operations; this is not an arbitrary
  background garbage collector or a complete general-purpose page allocator.
- **Malformed-input coverage.** Detection is broad for documented structures
  but not exhaustive. Recorded free sections are not a liveness proof for
  arbitrarily corrupt files; callers must not treat successful parsing as
  validation of unknown extensions.

## Evidence

- `scripts/release_check.sh` runs interface/format checks, 654 tests on wasm and
  native, documentation/package checks, demos and independent h5py verification.
- Space and reclamation: `verify_free_space.py`,
  `verify_free_space_manager_creation.py`, `verify_space_reuse.py`,
  `verify_chunk_relocation.py`, `verify_chunk_space_patch.py`,
  `verify_deletion_space.py`, `verify_metadata_reclaim.py`,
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

The package release remains 0.4.4. Passing this audit establishes readiness for
the documented subset, not complete libhdf5 equivalence. Registry version
changes, tags and MoonCakes publication remain separate release actions and
require an explicit release request.

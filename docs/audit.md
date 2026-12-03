# Release audit — 0.4.4

The [compatibility matrix](compatibility.md) defines the HDF5 1.14.6 subset.
This release audits the changes since 0.4.3: persistent raw-space reserves,
chunk relocation/reuse and conservative deletion/shrink reclamation, partial
resize semantics and dense/shared metadata continued writes.
[Readiness](1.0-readiness.md) records the separate 1.0 gates.

## Data and editing safety

- Free-space inspection validates checksums, serialized sections and overlaps
  with metadata across managers. Reuse requires a persistent aggregate raw
  manager; ambiguous live/free or shared payload overlaps are rejected.
- Chunk patches allocate before releasing replaced payloads and compressed
  tails. Dataset deletion removes hard aliases before committing conservative
  fixed-width payload reclamation. Reachable references, vlen data and uncertain
  traversal disable reclamation; metadata and old heaps remain allocated.
- Shrinking removes fully excluded index entries even without a manager.
  Partial chunks receive exact fill bytes before resize, preserving surviving
  raw values. Regrowth cannot resurrect discarded values; mixed resize keeps
  the old/new extent intersection. Nested vlen/reference shrinking fails
  explicitly. Partial sanitization visits only allocated boundary chunks;
  interior storage and sparse holes remain unchanged.
- Editor APIs return a new image; errors do not modify the input bytes.
  Sink output can be partially written after callback/I/O failure; source
  callbacks must be repeatable. Unsupported structures and conversion errors
  remain explicit rather than silently dropping values.

## Continued HDF5 writes

Writer-produced groups now include group-info metadata and the next unused
link creation order. SOHM output includes real checksummed list indexes with
seeded hashes, heap IDs and reference counts. Existing shared messages remain
maintainable; newly created HDF5 messages are local, using a maximum sharing
threshold. Shared-message output and new-file space reserves remain mutually
exclusive.

`verify_metadata_continued.py` creates links in dense groups, replaces shared
and dense attributes, renames/deletes links and rewrites values, then closes
and reopens twice with HDF5 and reads the modified dataset with MoonBit.
This checks the documented operations, not arbitrary libhdf5 mutation.

## Reproducible evidence

`H5PY_PYTHON=/path/to/python scripts/release_check.sh` runs interface generation,
format/compiler/doc/package checks, 575 tests on each of wasm/native, demos and
independent h5py checks. The baseline is h5py 3.13.0/HDF5 1.14.6; CI pins
MoonBit `0.10.19+bee578715`, with `moonbitlang/x@0.5.7` and
`moonbitstack/moonzip@0.4.0`.

Interoperability scripts cover datatypes/conversion, filters, references,
external/virtual data, dense/shared metadata and continued writes. Space tests
compare persisted sections with `H5Fget_free_sections`, verify exact accounting,
allocate again with HDF5 and reopen. Resize checks cover v1/v2 B-trees and
extensible arrays, 4-/8-byte addresses, user blocks, compression, sparse/zero
extents, partial chunks and manager/no-manager files.
Sparse 16 GB logical extents are resized with a 1 GB process address-space
limit, checking untouched stored bytes, discarded-value fills and HDF5 rewrites.
Filter-probe regressions check boundary-only decoding, v2 size-field widening
and input/free-space preservation after a mid-operation encoder failure.
Numeric checks cover little-/big-endian integers/floats, scale-offset and exact
NaN payload/signed-zero bits through lossless filtered shrink/regrow.

## Post-release dataspace validation

GitHub adds checks for the HDF5 rank limit, scalar/null rank consistency,
reserved flags and maximum extents smaller than current dimensions. Legacy
permutation flags are explicitly unsupported. Resize encoding checks ranks
and integer widths before serialization, preventing silent extent truncation.
Three bounded regressions cover truncated messages, 2-/4-/8-byte lengths,
checksummed mutations, bytes/source reads, selections and failed edits.
The package version remains 0.4.4; no additional publication accompanies this work.

Chunk-layout validation now checks v1–v4 ranks, positive dimensions and chunk
byte-size bounds during parsing. Dataset metadata checks chunk rank against
the dataspace and element size against the datatype, before resize modulo or
value allocation. Three more regressions cover all layout versions, truncation,
overflow and checksummed corruption through bytes/source reads and edits.

## Post-release variable-length string shrinking

Standalone strings now support partial/aligned/zero and mixed shrinking with
default or custom fills. Populated sanitized boundary slots own distinct heap
objects, preserving fills and other values during subsequent HDF5 overwrites.
Old heaps remain allocated; collections split at the 16-bit object-index limit
and reject length-width overflow. Partial string filters are limited to
shuffle/deflate; nested vlen and references still fail explicitly.

Seven regressions cover resize intersections, sparse fills, independent slots,
collection splitting, malformed descriptors and failure atomicity.
`verify_string_shrink.py` checks HDF5-generated v1/v2 B-tree and extensible-array
files with 4-/8-byte addresses, user blocks, compression and persistent managers,
plus writer-produced files. Unicode, empty strings, custom fills, individual
overwrites, repeated reopen and further HDF5 resizing are checked independently.
Version stays 0.4.4; this work does not publish another package.

## Post-release fixed-base sequence shrinking

Standalone sequences with fixed-width, non-reference bases now support
partial/aligned/zero and mixed shrinking. Every allocated retained chunk gets
independent heap objects, preventing HDF5 overwrite from deleting objects shared
with other slots, fills or datasets. Old heaps remain allocated. Element-count
multiplication and heap payload lengths are checked before copying. Empty
sequences, custom fills, fixed compound/array bases, byte order, skipped filter
masks and 65,535-object heap splitting have regressions; nested heaps/references
remain explicitly unsupported.

Eight tests extend the suite to 575 per target. `verify_sequence_shrink.py`
checks HDF5-generated old/new indexes, 4-/8-byte addresses, user blocks, managers
and compression, plus writer-produced shared sequences/custom fills. It checks
individual overwrites, repeated reopen, further HDF5 resizing and other datasets.
Numeric payload checks preserve NaN payloads and signed zero. Big-endian cases
compare source readbacks: h5py 3.13.0's vlen assignment is not a byte-order
conversion oracle. Sequence fills are verified through actual dataset reads and
regrowth; the h5py `fillvalue` accessor returned invalid values/double-free on
an original writer image and is not used by this verifier. The registry remains
at 0.4.4; no publication accompanies this work.

## Migration and retained boundaries

Shrinking now discards removed fixed-width values permanently; callers must
not expect shrink/regrow to recover old chunk contents. Standalone vlen-string
and fixed-base sequence shrinking is supported; nested vlen/reference shrinking raises
`UnsupportedFeature`. New writer files keep subsequent HDF5 messages
local even when initial output uses sharing. Existing API signatures are
preserved; `set_file_space_reserve` is an additive writer option.

SWMR, MPI/parallel output, non-seekable sinks, paged allocation, whole-file
compaction and general heap/index garbage collection remain outside this
subset. Malformed-input detection is not exhaustive, and recorded free sections
are not a liveness proof for arbitrary corrupt files. Memory, datatype and
mapping limits are stated in the compatibility matrix and design document.

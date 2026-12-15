# Release audit — 0.4.4

The [compatibility matrix](compatibility.md) defines the HDF5 1.14.6 subset.
This release audits the changes since 0.4.3: persistent raw-space reserves,
paged small/large manager routing, chunk relocation/reuse and conservative
deletion/shrink reclamation, partial resize semantics and dense/shared metadata
continued writes.
[Readiness](1.0-readiness.md) records the separate 1.0 gates.

## Data and editing safety

- Free-space inspection validates checksums, serialized sections and overlaps
  with metadata across managers. Reuse requires a persistent aggregate raw
  manager; ambiguous live/free or shared payload overlaps are rejected.
- Chunk patches allocate before releasing replaced payloads and compressed
  tails. Dataset deletion removes hard aliases before committing raw-payload
  reclamation, including variable-length data. Surviving same-file references
  protect only the objects they target; external references do not protect
  local storage. Unknown traversal and unreadable live references disable
  raw-payload reclamation. Subtree deletion applies the same rule to newly
  unreachable descendant datasets.
  Metadata rebuilds reuse released continuations and dense heap/index extents in
  the same edit transaction, append only when no extent fits, and return
  unshared global heaps. Explicit whole-file compaction rebuilds only reachable
  objects.
- Shrinking removes fully excluded index entries even without a manager.
  Partial chunks receive exact fill bytes before resize, preserving surviving
  raw values. Regrowth cannot resurrect discarded values; mixed resize keeps
  the old/new extent intersection. Nested variable-length and reference
  shrinking clone every heap-backed descriptor recursively. Partial
  sanitization visits only allocated boundary chunks; interior storage and
  sparse holes remain unchanged.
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
format/compiler/doc/package checks, 653 tests on each of wasm/native, demos and
independent h5py checks. The baseline is h5py 3.13.0/HDF5 1.14.6; CI pins
MoonBit `0.10.19+bee578715`, with `moonbitlang/x@0.5.7` and
`moonbitstack/moonzip@0.4.0`.

Interoperability scripts cover datatypes/conversion, filters, references,
hard links, external/virtual data, dense/shared metadata and continued writes. Space tests
compare persisted sections with `H5Fget_free_sections`, verify exact accounting,
allocate again with HDF5 and reopen. Resize checks cover v1/v2 B-trees,
single-chunk, fixed-array and extensible-array indexes, 4-/8-byte addresses,
user blocks, compression, sparse/zero extents, partial chunks and
manager/no-manager files. Append checks cover fixed-array and single-chunk
trailing-corner growth with 4-/8-byte addresses, filters, endian variants and
continued HDF5 writes. Raw-space checks also create a missing DRAW manager for
shrink, deletion and relocation, verify its checksummed sections through
`H5Fget_free_sections`, and reopen the result with HDF5.
Sparse 16 GB logical extents are resized with a 1 GB process address-space
limit, checking untouched stored bytes, discarded-value fills and HDF5 rewrites.
Filter-probe regressions check boundary-only decoding, v2 size-field widening
and input/free-space preservation after a mid-operation encoder failure.
Numeric checks cover little-/big-endian integers/floats, scale-offset headers
and full-precision raw payloads, and exact NaN payload/signed-zero bits through
lossless filtered shrink/regrow. IEEE binary128 checks cover both byte orders,
datasets and attributes, patch/re-patch lifecycle, strict/lossy conversion and
HDF5-generated fixture input. The release gate additionally writes binary128
datasets through `extended_float_demo` and verifies their type fields, byte
order and values with HDF5 1.14.6.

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
shuffle/deflate; nested paths are covered by the later recursive-heap audit.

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
are covered by the later recursive-heap audit.

Eight tests extended the suite to 575 per target at that stage.
`verify_sequence_shrink.py`
checks HDF5-generated old/new indexes, 4-/8-byte addresses, user blocks, managers
and compression, plus writer-produced shared sequences/custom fills. It checks
individual overwrites, repeated reopen, further HDF5 resizing and other datasets.
Numeric payload checks preserve NaN payloads and signed zero. Big-endian cases
compare source readbacks: h5py 3.13.0's vlen assignment is not a byte-order
conversion oracle. Sequence fills are verified through actual dataset reads and
regrowth; the h5py `fillvalue` accessor returned invalid values/double-free on
an original writer image and is not used by this verifier. The registry remains
at 0.4.4; no publication accompanies this work.

## Post-release recursive heap shrinking

Heap-backed shrinking now traverses compound members, fixed arrays, nested
variable-length sequences and all documented reference forms. Each populated
descriptor receives an independent heap object, so later HDF5 overwrites cannot
delete data still used by another slot, a custom fill or another dataset.
Version-4 same-file object references stay inline; external object references
and version-4 region/attribute references clone their indirect payloads.
Legacy region references clone their descriptor payloads as well. Heap
collections still split at 65,535 objects, and old heaps remain when a surviving
descriptor still references them.

Writer variable-length sequence datatypes now accept bases that contain nested
variable-length fields. Four new tests cover direct nested vlen output and
shrinking, nested descriptors, legacy/version-4 reference datasets, reference
sequences and compound string/reference values. The suite was then 579 tests
per target. The registry remains at 0.4.4; no publication accompanies this work.

## Post-release index resize and append

Chunked datasets using the fixed-array index now support shrink, mixed resize
and regrowth within their declared maximum extent. Fully removed entries have
their address, stored size and filter mask cleared in place, with every affected
page or block checksum repaired. Partial boundary chunks use the same fill and
recursive heap-cloning path as the other indexes, so nested variable-length and
reference values retain independent ownership. Allocated pages remain reserved
for later regrowth, matching HDF5 behavior.

Fixed-array datasets can also append a block at the old trailing corner while
remaining within the declared maximum shape. New elements use the fill value
unless covered by the appended block. Existing pages are patched in place and
missing pages are allocated inside the existing data block.

Single-chunk datasets left in that index form after an HDF5 shrink are now read
with their fixed chunk shape. Partial shrinking fills discarded cells in the
sole chunk. A zero extent clears its address, stored size and mask, and append
or regrowth up to the maximum reads fill outside newly written blocks.

`verify_fixed_array_resize.py` independently checks 4-/8-byte addresses,
filtered and unfiltered big-/little-endian data, fills, continued HDF5 writes,
and nested vlen heap ownership. `verify_fixed_array_append.py` checks appends
over the same address, filter and endian matrix, plus HDF5 growth to the
maximum. `verify_single_chunk_resize.py` checks single-chunk append, partial and
zero-extent shrinking, regrowth and continued HDF5 writes. Persistent
file-space handling now resolves the `DRAW` manager slot instead of assuming
that any persisted manager owns chunk data. When that slot is undefined,
shrink, deletion and relocation append a standard `FSHD`/`FSSE` DRAW manager,
update the superblock-extension address and allocation boundary, and repair both
checksums. Relocation appends the selected payload or chunks at an aligned tail
when no manager exists, then registers the previous storage.
`verify_free_space_manager_creation.py` covers 4-/8-byte addresses, filtered and
unfiltered chunks, user blocks, shrink, deletion, relocation, regrowth and HDF5
continued writes. Persistent raw-space handling also resolves the paged DRAW
manager at slot 2 and the generic large manager at slot 6. Sub-page requests
prefer DRAW, carve aligned pages from the large manager, and promote completed
released pages back. Tests cover HDF5-generated contiguous and chunked paged
files, raw byte/mask preservation, repeated relocation, patch growth/shrink,
conservative deletion, total-free-space preservation and HDF5 continued writes.
The suite was then 589 tests per target. The registry remains at 0.4.4; no
publication accompanies this work.

## Post-release paged file-space output

New writer files can select a persistent paged file-space strategy with
`set_file_space_page_size`. Page sizes are zero or powers of two from 512 bytes
through 1 GiB. With a reserve, pages or larger allocations use the generic
large manager and smaller reserves use DRAW; both reserve starts are page
aligned and their stored bytes remain zero-filled. A page-size setting without
a reserve emits the superblock-extension strategy and page size but installs
no manager, allowing subsequent HDF5 writes to create one. Page settings and
reserves remain incompatible with shared-message output and are rejected before
the sink is changed.

Two save/reopen and manager-routing regressions plus one shared-message failure
regression extended the suite to 592 tests per target at that stage.
`verify_writer_file_space.py` checks DRAW, large, manager-free and user-block
variants: HDF5 creation-plist strategy/threshold/page size, exact free-space
totals, page-aligned zero-filled sections, compressed data, continued HDF5
writes, reopen and MoonBit reads. The registry remains at 0.4.4; no publication
accompanies this work.

## Post-release null dataspace output

`add_null_dataset` creates a version-2 null dataspace while preserving the
caller datatype and allowing ordinary attributes. The layout uses the
contiguous class with no raw-data address, so both MoonBit and HDF5 report zero
stored bytes. Primitive, compound and variable-length string datatypes, scalar
and empty-simple neighbours, root/duplicate/invalid-datatype failures, HDF5
continued writes and MoonBit rereads are covered.

`Hdf5Writer::add_null_attribute` and `Hdf5File::add_null_attribute` use the
same dataspace representation for attributes. Primitive, compound and
variable-length datatypes are covered on groups and datasets; scalar and empty
simple attributes remain distinct; file-editor rename and delete preserve the
null dataspace; patch attempts are rejected. `Hdf5File::add_null_dataset`
appends null datasets to existing files with the same datatype and layout
rules. Five null-dataspace regressions extend the suite from 592 to 597 tests
per target.
`verify_null_dataset_output.py` checks `h5py.Empty` shapes and dtypes, zero
storage, null dataset and attribute dtypes, scalar/empty distinctions, HDF5
continued dataset creation, reopen and MoonBit reads. The registry remains at
0.4.4; no publication accompanies this work.

## Post-release hard-link output

`Hdf5Writer::add_hard_link` adds a group link to an existing group, dataset or
committed datatype. Targets may be canonical object paths or earlier hard-link
aliases; compact and dense groups encode the same target address, creation
order and new-file address width. Writer paths resolve hard-link aliases in
every prefix, so attributes and new groups, datasets, committed datatypes and
links addressed through a group alias apply to the canonical group. Duplicate
paths and missing targets are rejected explicitly, as are dataset or
soft/external-link parents.

Two regressions extend the suite from 597 to 599 tests per target.
`verify_writer_hard_links.py` compares object addresses across canonical paths
and aliases, checks a dense group, a named-datatype alias, an alias-of-alias,
objects created through root and nested alias prefixes, HDF5 continued
creation on both canonical and aliased paths, reopen and MoonBit reads. The
registry remains at 0.4.4; no publication accompanies this work.

## Post-release aliased-reference output

Writer reference values resolve hard-link aliases before address assignment.
Legacy and version-4 object, region and attribute references accept canonical
paths, exact aliases and paths below group aliases, including references nested
in compounds, arrays and variable-length sequences. Normalization happens
before any sink bytes change, so a missing target still fails without a partial
output image. Callback-provided source values continue to use their caller's
paths because they are not resident in the builder.

One regression extends the suite from 599 to 600 tests per target.
`verify_writer_hard_links.py` now also checks an HDF5 object-reference dataset
whose entries address objects through root, group-prefix and exact aliases.
The registry remains at 0.4.4; no publication accompanies this work.

## Post-release implicit-index deletion

Dataset deletion now reclaims the complete dense maximum-grid array backing an
unfiltered, early-allocated implicit chunk index. Filter pipelines remain
excluded because their stored slot sizes are not represented by the implicit
address-only index. Live implicit datasets participate in overlap validation
using the same maximum-grid calculation. This stage left implicit relocation
and resize as explicit limitations.

One regression extends the suite from 600 to 601 tests per target.
`verify_implicit_deletion_space.py` deletes a fixture dataset with nine chunk
slots, checks the exact 216-byte free-space increase and HDF5 free sections,
preserves a live implicit neighbour and a contiguous dataset, then reopens the
output and creates another 216-byte dataset with HDF5 1.14.6. The registry
remains at 0.4.4; no publication accompanies this work.

## Post-release implicit-index lifecycle

Implicit indexes now support the complete implemented lifecycle for
unfiltered, early-allocated dense spans. Relocation moves the maximum-grid span
intact and rewrites the single layout base address. Resize keeps the reserved
span, sanitizes values outside a shrunken extent in every affected current
chunk, and fills newly exposed elements during growth. Append uses the same
growth initialization before patching the trailing block. HDF5 continues to
read the result as an implicit-index dataset.

Four regressions extend the suite from 601 to 605 tests per target. They cover
deleting an extendible implicit span with a current extent smaller than its
maximum, repeated relocation with unchanged free-space totals, shrink/regrow
fill semantics, append with partially filled new regions, and maximum-grid span
allocation when growth starts from a zero extent.
`verify_implicit_lifecycle.py` independently checks HDF5's implicit chunk-index
type, exact free-space accounting, relocation, shape changes, fill values,
continued dataset creation and live-neighbour preservation with HDF5 1.14.6.
The registry remains at 0.4.4; no publication accompanies this work.

## Post-release full-precision scale-offset

HDF5 1.14.6 writes automatic integer, f32 and f64 scale-offset chunks as a
21-byte parameter header followed by native-order raw values when quantization
needs the complete storage width. Its decoder rejects that same representation,
so the 1.14.6 writer can produce chunks its reader cannot open. moon-hdf5 now
decodes those headers for both byte orders and for downstream lossless filters.

Writer detection covers automatic integer spans, including full-range 64-bit
values, plus f32/f64 decimal scaling whose computed minimum bits consume the
datatype width. Such chunks keep raw values, set the scale-offset bit in the
per-chunk filter mask, and still apply later deflate/Fletcher stages. HDF5
1.14.6 therefore reads the values normally while retaining the declared
scale-offset pipeline.

One regression extends the suite from 605 to 606 tests per target.
`scaleoffset_full.h5` contains HDF5-generated integer, f32 and f64 cases at both
byte orders and a deflate pipeline. The reader test covers values, selections,
fill-aware chunks and byte-order conversion; writer tests cover integer and
floating full-width fallback, pipeline masks and 64-bit full-range spans.
`verify_scaleoffset_full_fixture.py` independently checks each canonical
header and raw payload with HDF5 1.14.6, and `verify_writer_output.py` reads the
writer's skip-mask chunks through that same HDF5 build. The registry remains at
0.4.4; no publication accompanies this work.

## Post-release scale-offset edit lifecycle

Patch and partial-shrink paths now use the writer's effective-mask encoder
instead of assuming every scale-offset chunk remains quantized. Re-encoding
retries scale-offset even when the old chunk skipped it, then either clears the
mask for a quantizable replacement or sets it when the new values need the full
datatype width. Skipped big-endian chunks stay in dataset byte order; only
quantized pipelines switch to the filter's little-endian working form. The
updated mask is written to single-chunk messages and v1/v2 B-tree, fixed-array
and extensible-array records, including their checksums. Other filter skip bits
remain unchanged.

Four regressions extend the suite from 606 to 610 tests per target. They cover
full-width/quantized transitions, both byte orders, f32/f64, deflate pipelines,
missing and allocated chunks, partial shrinking, and every implemented chunk
index. `scaleoffset_full_v1.h5` supplies an earliest-format v1 B-tree fixture.
The release gate runs `scaleoffset_patch_demo` and
`verify_scaleoffset_patch_output.py`, which reads every patched dataset with
HDF5 1.14.6 and checks exact values, raw/quantized filter masks and pipeline
shape. The registry remains at 0.4.4; no publication accompanies this work.

## Post-release IEEE binary128

The reader already decoded arbitrary implied-MSB binary layouts through its
wide floating-point path. This round gives IEEE binary128 a distinct writer
datatype instead of conflating 16-byte storage with the x87 80-bit layout.
`Datatype::write_ieee_float128` emits sign 127, exponent 112/15, mantissa
0/112 and bias 16383 in either byte order. Values arrive as `Double` and are
widened exactly, including signed zero, infinities, NaN payloads, subnormals
and all finite double magnitudes; type-level strict conversion only permits
binary128 to narrower floats in lossy mode.

The writer accepts binary128 in structured datasets, attributes, fill values
and patch paths. Semantic datatype comparison keeps 16-byte x87 and binary128
distinct. Two tests extend the suite from 610 to 612 tests per target.
`wide_numeric.h5` now contains HDF5-generated little- and big-endian
`IEEE_F128LE`/`IEEE_F128BE` datasets, and the release gate independently reads
writer output through HDF5 1.14.6. The writer value model remains limited to
`Double`; binary128 is a storage/output widening, not a new higher-precision
arithmetic type. The registry remains at 0.4.4; no publication accompanies
this work.

## Post-release explicit compound layouts

`Datatype::write_compound_with_layout` now accepts caller-supplied member
offsets and total datatype size in addition to the existing packed
`write_compound` convenience API. The writer preserves member order, zero-fills
inter-member gaps and trailing padding, and rejects negative or out-of-range
offsets, duplicate names, overlapping members and member sizes that exceed the
declared storage. The same validator runs for directly constructed compound
datatypes, so malformed layouts cannot bypass `write_compound_with_layout`.
Dataset, fill-value, attribute, conversion and patch paths all encode records
through their explicit offsets.

The demo writes a 24-byte record with offsets 0/4/8/16 as a committed datatype,
a contiguous dataset, a shuffle/deflate chunked dataset and an attribute.
`verify_writer_output.py` checks names, offsets, total size, committed type
metadata, values, filters and every padding byte through HDF5 1.14.6. Its
continued-write checks now run on a temporary copy, so repeated verification
does not mutate the supplied file. Two regressions extend the suite from 612 to
619 tests per target. The registry remains at 0.4.4; no publication accompanies
this work.

## Post-release SZIP chunks

The built-in SZIP filter (HDF5 filter ID 4) now decodes and encodes standard
chunks in both NEAREST_NEIGHBOR and ENTROPY_CODING modes. Supported sample
widths are 8, 16, 32 and 64 bits in either byte order, including the HDF5
four-byte decoded-size header, scanline padding, zero blocks and second-extension
codes. The writer derives pixels per scanline from the fastest chunk dimension,
serializes the standard four SZIP parameters, and supports the documented
`Shuffle -> SZIP -> Fletcher32` pipeline. SZIP is reserved as a built-in ID and
cannot be replaced by a custom decoder; incompatible ordering and unsupported
parameter combinations are rejected before output.

`szip_filters.h5` covers every supported width, both coding modes and byte
orders, edge/partial/missing chunks, nonzero scanline padding, and shuffle or
Fletcher32 combinations. Five regressions exercise fixture decoding, encoder
round trips, malformed parameters, writer output and filtered patch/shrink
re-encoding, raising the suite from 614 to 619 tests per target. The
`szip_demo` and `szip_patch_demo` outputs are independently read and rewritten
with h5py 3.13.0/HDF5 1.14.6. This compatibility is limited to HDF5's standard
SZIP codec and documented numeric chunk geometry; arbitrary vendor extensions
and unsupported parameter combinations remain outside the subset.

## Post-release whole-file compaction

`Hdf5File::compact()` and `Hdf5File::compact_to()` now rebuild a fresh image
from the root group by following real hard-link addresses and recording every
reachable hard alias.
The writer reconstructs groups, datasets, attributes, committed datatypes,
compact/contiguous/chunked/virtual layouts, filters, fill values and
hard/soft/external links in dependency order. Unreachable object headers,
abandoned heaps and index pages, replaced chunks, interior holes and trailing
bytes are not copied. This provides explicit whole-file metadata and storage
reclamation without changing the semantics of ordinary in-place edits.

Legacy four-byte object and region references are normalized to the writer's
eight- and twelve-byte forms, while version-4 object, region and attribute
references remain version 4. Nested compound, array and vlen datatypes are
normalized recursively; compound member offsets are repacked when a reference
width changes. Fixed-string padding and charset metadata are retained.
External raw-data slots are rewritten as metadata without copying their
external bytes. A compact layout that no longer fits falls back to contiguous
storage. The original paged page size and user block are retained by default;
`Hdf5CompactionOptions` can choose a page size and raw reserve for continued
HDF5 writes.

Eight regressions cover deletion reclamation, hard/soft/external links,
attributes, compact and contiguous layouts, legacy and version-4 references,
nested references, vlen strings, SZIP, custom filters, external raw storage,
user blocks and paged reserve space, raising the suite from 619 to 627 tests per
target.

`compact_to` accepts bytes- or source-backed input and writes through a
caller-provided random-access sink. Contiguous values use a value source with
logical blocks targeting approximately 1 MiB, chunked and extensible values use
a chunk source read one chunk at a time, and the user block is copied in bounded
reads after writer output. Compact datasets, attribute values and layout/index
metadata remain resident. Five further source-backed regressions exercise a
300,000-element contiguous dataset with a 1 MiB maximum source read, references,
vlen strings and SZIP chunks, a version-1 symbol table, variable-length fills
and external raw storage, raising the suite from 627 to 632 tests per target.
The compaction demo now emits both in-memory and streamed files; they are
byte-identical in the release fixture, and both pass the independent h5py
3.13.0/HDF5 1.14.6 value, layout, link, reference, SZIP, user-block, paged
reserve and continued-write checks. The image shrinks from 1,054,991 to 17,168
bytes.

## Post-release in-place metadata reclamation

Documented rebuilds now return superseded metadata to the persistent metadata
free-space manager instead of leaving it referred to only by the append history.
Object-header rebuilds release the previous continuation chunk and replaced
dense link/attribute heaps and v2 B-trees. Symbol-table conversion releases its
local heap, group B-tree and symbol nodes. Metadata releases use free-space
manager slot 0; non-paged files coalesce class-local sections, while paged files
keep sub-page releases in the metadata/DRAW path and promote complete pages to
the generic large manager. The image itself is never shortened.

Rebuilds now reuse released metadata in the same transaction instead of
unconditionally appending. Continuations and dense link/attribute heap,
name-index and order-index components are placed independently; each prefers
its previous address, then a best-fit released extent, and appends only when
neither fits. Up to seven zero-filled alignment bytes are merged into a
component span, and fractal heap accounting includes the header checksum so the
whole heap can be recovered and reused. Non-paged files use metadata-manager
sections; paged files use DRAW/small sections or the large manager, carving a
page when a small component only fits that way. Manager changes commit once per
edit, and the image is never shortened.

`delete_object` removes every hard alias, then compares reachable object
addresses before and after the edit. Every newly unreachable subtree object
contributes its headers, continuations, dense metadata, symbol table, chunk
indexes and virtual heap. Global heap collections referenced by removed objects
or attributes are released only when no surviving object, attribute or fill
value still references them; shared GCOL payloads remain. Same-file reference
datatypes in datasets, attributes and fills are resolved to target object
addresses, including legacy object/region references and version-4
object/region/attribute references; only referenced targets are protected,
while external references do not protect local objects. Eligible payloads now
include variable-length datasets, and unrelated vlen/reference/virtual objects
no longer block reclamation. A deleted group releases eligible descendant
contiguous and chunked payloads, including vlen storage, while unknown
traversal or unreadable live references retain the conservative fallback.

Resize applies the same metadata transaction to chunk-index replacement. A
shrunk v1 or v2 B-tree is encoded at a reused released extent or appended and
the replaced tree is returned to the metadata manager. Fixed-array and
extensible-array records are cleared in place, so their structural pages remain
live. Global heap collections that were reachable before the resize but are no
longer referenced by any resulting object, attribute or fill are released;
collections still referenced by retained values remain.

The earlier seven regressions plus three in-place reuse checks extend the suite
from 632 to 642 tests per target. Three further regressions extend it to 645.
They cover descendant group raw reclamation, v2 B-tree index reuse or release,
and resize-time global heap reclamation, alongside dense link and dense
attribute replacement, repeated compact and paged in-place reuse, deleted
fixed-array/extensible-array/v2 chunk indexes, v1 chunk B-tree extent
enumeration, group subtree metadata reclamation, variable-length fill
reachability and vlen attribute deletion.
Precise same-file reference reachability and vlen payload reclamation add eight
regressions, extending the suite from 645 to 653 tests per target. They cover
vlen payload deletion with surviving reference targets, unrelated
vlen/virtual/reference objects, subtree deletion, version-4 region/object/
attribute references and reference fills, plus vlen-string shrink chunk
reclamation.
`verify_metadata_reclaim.py` independently creates persistent HDF5 1.14.6 files
with a dense group and a v1 chunk index, deletes them through MoonBit, verifies
the former object/header and chunk addresses are covered by
`H5Fget_free_sections`, reconciles `H5Fget_freespace`, and confirms HDF5 can
continue allocating into the released space. `verify_deletion_space.py` also
creates a vlen dataset with HDF5 1.14.6, deletes it through MoonBit, verifies
its former storage is covered by `H5Fget_free_sections`, and confirms HDF5 can
allocate into the released space while surviving vlen data stays readable. The
release check runs these interoperability tests alongside the native/wasm
suites.

## Migration and retained boundaries

Shrinking now discards removed fixed-width values permanently; callers must
not expect shrink/regrow to recover old chunk contents. Variable-length,
nested variable-length and documented reference shrinking is supported with
recursive heap cloning. New writer files keep subsequent HDF5 messages
local even when initial output uses sharing. Existing API signatures are
preserved; `set_file_space_reserve`, `set_file_space_page_size`,
`Hdf5Writer::add_null_dataset`, `Hdf5Writer::add_null_attribute`,
`Hdf5File::add_null_dataset`/`add_null_attribute` plus
`Hdf5Writer::add_hard_link`, `Hdf5SzipMode`, `Szip`,
`Hdf5CompactionOptions` and `Hdf5File::compact` are additive APIs.

SWMR, MPI/parallel output, non-seekable sinks, arbitrary background garbage
collection and a complete page-strategy allocator remain outside this subset.
Documented edits and object deletion reclaim their owned metadata and eligible
descendant raw payloads in place when a persistent manager exists. Resize
reclaims replaced v1/v2 B-tree metadata and unshared heap collections, while
fixed/extensible-array structural pages and shared heaps remain. Whole-file
reclamation remains an explicit `compact()` or source/sink `compact_to()`
rebuild over the supported value/filter/reference subset. In-place reclamation
is not an arbitrary-liveness allocator.
Malformed-input detection is not exhaustive, and recorded free sections are not
a liveness proof for arbitrary corrupt files. Memory, datatype and mapping
limits are stated in the compatibility matrix and design document.

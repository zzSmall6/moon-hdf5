# Design

moon-hdf5 separates framing, navigation, metadata, value conversion and output
planning while sharing one datatype/value model between reader and writer.
[compatibility.md](compatibility.md) is the supported boundary;
[audit.md](audit.md) records the current safety evidence and residual risks.

## Layers

| Layer | Responsibility |
| --- | --- |
| Framing | Superblocks, object headers, messages, address widths and checksums |
| Navigation | Groups, links, lexical paths, dense collections and cross-file resolution |
| Metadata | Dataspaces, datatypes, layouts, filters, fills and shared messages |
| Values | Numeric/structured decoding, selections, references and chunk iteration |
| Sources | In-memory bytes, bounded random-access reads and external-file registries |
| Writer/editor | Validation, address planning, sink output, transactional metadata reuse and raw-space reuse |

## Reader

### Framing and navigation

`Hdf5File::parse` accepts bytes; `parse_source` accepts bounded random-access
storage. File addresses remain `UInt64` and byte offsets are checked before
reads. `read_dataset_metadata` avoids payload I/O, while `read_dataset` decodes
the requested values. Full dataset or selection results are materialized;
`chunk_iterator` and `selection_iterator` keep memory bounded.

Groups use symbol tables or v1/v2 link messages. Compact groups store inline
links; dense groups use a fractal heap with v2 B-tree name and creation-order
indexes. Attributes use the same machinery. Hard-link traversal stops when an
address repeats in the current ancestor chain. Paths normalize empty and `.`
segments and fold `..` lexically across `Hdf5File` and `Hdf5Resolver`.

### Storage, indexes and filters

Compact, contiguous, virtual and chunked datasets share one layout model.
Chunked readers cover v1 B-trees, single-chunk, implicit, fixed-array,
extensible-array and v2 B-tree indexes, validating headers, signatures, counts,
coordinates, addresses and checksums. Missing or undefined chunks use the
effective fill value, including `FILL_TIME_NEVER`. Unsupported variants are
rejected rather than guessed.

Filters use one ordered pipeline model: shuffle, deflate, Fletcher32, SZIP,
N-bit, integer scale-offset and f32/f64 decimal scale-offset. SZIP implements
HDF5's four-byte decoded-size header, AEC split/uncompressed/zero-block
encodings, nearest-neighbor preprocessing, scanline padding, 32/64-bit byte
interleaving and the filter endian flag. Writer parameters follow the numeric
datatype and the chunk's fastest dimension, so shared messages distinguish
different SZIP geometries.

Automatic full-width scale-offset chunks written by HDF5 1.14.6 store a
21-byte header followed by native-order raw values; the reader decodes both
byte orders and later lossless filters. The writer emits the raw form with the
scale-offset mask bit set, and patches/partial shrinks recompute the bit from
replacement values while preserving later filter stages. N-bit decoding
restores declared precision and padding bits. Custom filters implement
`Hdf5CustomFilter` and may serve dataset chunks and fractal-heap metadata.
Pipeline output size, mask and residual length are validated.

### Datatypes, conversion and references

Datatype decoding handles fixed-point (including `BigInt`), IEEE
binary16/32/64/128, x87 extended floats, fixed/vlen strings, compound, enum,
array, time, bitfield, opaque, sequence, reference and complex classes.
Fixed-point values honor byte order, offset, precision, sign extension and
padding; variable-length values fetch global-heap objects on demand.

Conversion uses `Strict`, `Lossy` and `NoConversion` policies. `Strict`
requires type-level losslessness; `Lossy` applies HDF5-style wrapping,
truncation and zero-fill; `NoConversion` accepts only identical layouts.
Compound members match by name, and missing target members require an explicit
option. Complex class-11, compound and two-element array forms can bridge when
both component types remain compatible. Dataset, selection, tile, page and
attribute methods share the converter, including `*_as`, typed read/write/edit
APIs and bounded conversion iterators.

Legacy object references resolve to an object header and deterministic
hard-link path. Legacy region references resolve a global-heap selection.
Version-4 object references carry an address token; region and attribute
references carry a heap payload. `Hdf5File` resolves same-file targets;
`Hdf5Resolver` resolves registered external files through hard, soft and
external links with cycle rejection and an indirection bound.

### Virtual data, external sources and shared messages

Virtual datasets use version-4 layouts whose global-heap mappings describe
source and virtual selections. The reader validates mapping checksums, bounds,
rank and selection compatibility, supports all/empty/hyperslab mappings, one
unlimited axis with `%b`/`%%`, fill gaps and bounded page/tile reads.

Contiguous external raw-data slots use the same external registry. Reads
concatenate declared slots across files and element boundaries; a short source
contributes its prefix and zero-fills the remainder. `Hdf5File` leaves external
links and raw data unresolved.

The reader resolves the superblock-extension SOHM table through SMTB indexes and
fractal heaps. Wrapper versions 1-3 cover heap IDs and committed object-header
targets; dense attributes and fill/filter messages reuse the heap-ID path.
Cycles, malformed indexes and checksum failures are rejected. Object deletion
also scans SOHM indexes and dense shared records to a fixed point so live
location-one targets and their global heaps remain protected while unreachable
indexes can be reclaimed. The writer emits at most one master table and stores
newly created HDF5 messages locally.

## Writer

### Output and streaming

`Hdf5Writer` validates paths, names, shapes, datatypes, values, filters and
fills when objects are added. Encoding plans addresses before writing
checksummed metadata and emits superblock v3, v2 object headers and OCHK
continuations.

`write_to` accepts a random-access `Hdf5Sink` and emits metadata and payloads as
they are encoded; the sink must support out-of-order writes, zero-filled gaps
and final length truncation. `encode` writes to an in-memory sink.
`Hdf5File::copy_to` streams bytes- or source-backed files in 1 MiB blocks.

`Hdf5ChunkSource` and `Hdf5ValueSource` keep planning and emission bounded:
chunks are regenerated and filtered one at a time, and contiguous values are
read in row-major, edge-clipped blocks. Variable-length values are pre-scanned
to plan global heaps. Source callbacks must be repeatable because planning and
emission may request the same data twice. Sources are immutable in the builder
because resize and patch APIs require resident values.

`set_user_block` reserves a zero-filled 512 B-1 GiB power-of-two prefix;
`set_user_block_content` stores caller bytes and zero-pads the remainder. Layout
addresses remain relative to the base while superblock EOF is absolute.

### Objects, layouts and values

New objects include groups, compact/contiguous/chunked/external/virtual
datasets, committed datatypes, scalar/simple/null attributes and
hard/soft/external links. Null datasets keep their datatype and attributes,
report zero storage, and reject resize or patch. Null attributes stay distinct
from scalar and zero-sized simple dataspaces.

Hard links record additional group entries to an existing object address.
Targets may be canonical paths or earlier aliases; writer path resolution
normalizes aliases in every prefix, while dataset and soft/external-link
parents are rejected. Compact payloads are limited to 65,524 bytes. Chunked
output uses fixed-array, extensible-array (one unlimited axis) or bulk-built v2
B-tree indexes.

Numeric output covers signed/unsigned integers, IEEE float16/32/64/128 and x87
80-bit extended floats in either byte order. IEEE binary128 values are widened
exactly from `Double`; the writer does not provide wider source arithmetic.
`Datatype::write_compound` is packed sugar over
`Datatype::write_compound_with_layout`, which preserves supplied member order,
validates ordered non-overlapping offsets, and zero-fills gaps and trailing
padding. Variable-length and reference values use shared global heaps; forward
targets and hard-link aliases are resolved after final layout. Region
references use a dedicated heap.

External creation writes unfiltered contiguous slots for fixed-width values and
legacy object references without opening sources. Virtual creation writes a
checksummed mapping heap and version-4 layout but records source names without
opening them. Built-in filters are shuffle, deflate, Fletcher32, SZIP, N-bit and
scale-offset; built-in IDs cannot be overridden. Per-chunk masks are keyed by
chunk-grid coordinates so edits do not move masks between logical chunks.

Dense links use the 64-bit creation-order field; dense attributes are capped at
65,535 records. Dense output supports multiple direct heap blocks, indirect
roots and huge objects. File-space settings and shared-message output are
mutually exclusive because the persisted SOHM indexes are not verified for
arbitrary libhdf5 metadata creation.

## Editing and space management

### Transactions and persistent free space

All editor APIs return a new byte image. Patching preserves object identity:
allocated compact/contiguous payloads are rewritten in place with checksum
repair; unallocated contiguous payloads append and update the layout message.
Chunk patches decode only affected chunks, preserve edge padding, and can
create missing fixed-array, extensible-array or v1/v2 B-tree records when a
non-fill value requires them.

Raw-space changes use a transaction-local manager state. Missing chunks and
growing filtered chunks allocate from existing free sections or append;
replaced storage and shrink tails are held until every index update succeeds.
When a resize both edits chunk-index structure and releases raw storage, those
releases are deferred and validated against the final image before the
free-space managers commit them together. The final image coalesces releases
and rewrites FSHD/FSSE data once. A patch never overwrites input bytes still
needed by a later chunk.

`file_space_info` reads explicit allocation settings from the superblock
extension; `free_space_managers` reads file-client FSHD/FSSE metadata and checks
checksums, owners, counts, totals, ranges and overlaps. Inspection reads
metadata only and never infers holes. Fractal-heap client FSHD/FSSE managers
are decoded and validated as part of heap ownership, including serialized
first-row sections and heap-offset ranges.

Persistent aggregate allocation uses aligned best fit, preserves split remnants
and coalesces adjacent sections. Paged files route sub-page raw storage through
the DRAW manager and page-or-larger requests through the generic large manager;
small requests may carve a page from the large manager, and completed pages are
promoted back. Metadata releases use the metadata manager (non-paged) or the
same DRAW/large routing (paged). `set_file_space_reserve` creates an explicit
zero-filled reserve in a new file; `set_file_space_page_size` records the paged
strategy and routes reserves below one page to DRAW and larger reserves to the
large manager. Without a reserve, paged settings install no manager so HDF5 can
create one when writing continues.

### Metadata reuse and global heaps

Attribute, link and object-header rebuilds use a metadata transaction: replaced
continuations, dense heaps and name/order indexes are preferred by previous
address, then best-fit released extents, with short zero alignment gaps merged;
otherwise the replacement appends. Remaining extents and unshared global heap
collections are returned to the metadata manager. A collection is reclaimed only
when no surviving object, attribute or fill value references it. Fractal-heap
ownership includes the heap's internal free-space manager header and serialized
section allocation, so reclaimed dense and SOHM heaps do not strand those
metadata extents.

### Resize, shrink and append

`resize_dataset` rewrites the dataspace, sanitizes partial boundary chunks and
prunes fully removed records from v1/v2 B-trees, single-chunk, fixed-array and
extensible-array indexes. Mixed resize keeps the old/new extent intersection;
regrowing returns fill values in discarded regions. Single-chunk and
fixed-array datasets stay within declared maxima; a zero single-chunk extent
clears its entry so regrowth reads fill. Implicit indexes keep their bounded
maximum-grid span, fill discarded/newly exposed cells, and allocate the span
when growing from a zero extent.

Fixed-array shrink clears out-of-range slots and repairs each affected page or
data-block checksum. When no allocated chunk remains, the fixed-array header's
data-block address is cleared and the entire data-block extent is returned to
metadata free space. Extensible-array shrink removes data blocks with no
retained chunk, removes super blocks with no retained child, and clears each
child pointer plus only that child's packed page-bitmap bits. When no index
entry, data block or super block remains, the index block is released and the
header index address is cleared. EAHD block counts, sizes, maximum set and
realized element count are updated after each completed structure change, while
retained data blocks clear only discarded slots. `append_dataset` applies the
same growth initialization at the trailing corner.

Shrinking discards removed values permanently. Heap-backed boundary values are
cloned into independent global-heap objects so later HDF5 overwrites cannot
delete data shared by another slot, a fill or another dataset. The clone walk
recurses through strings, sequences, compounds, arrays and legacy/version-4
reference values; version-4 same-file object references remain inline.
Sequences clone every allocated retained chunk to isolate shared heap
ownership. Collections split at 65,535 objects. String and compound/array
boundary descriptors are cloned; heap payloads are buffered per batch.

### Deletion

`delete_object` removes every hard alias before committing reclamation. It
compares reachable object addresses before and after the edit and returns
newly unreachable subtree metadata: headers, continuations, dense heaps and
indexes, symbol tables, chunk indexes and virtual heaps. Eligible descendant
contiguous and explicit-index chunk payloads, including variable-length data,
are released; an unfiltered early-allocated implicit index releases its whole
maximum-grid dense array.

Same-file reference datatypes in datasets, attributes and fills are resolved to
target object addresses; only referenced targets are protected, and external
references do not protect local storage. Unknown traversal or unreadable live
references retain the conservative fallback. Live datasets (including implicit
maximum-grid spans) are checked for overlap with released raw regions. GCOL
collections referenced only by removed objects/attributes are then released.
SOHM indexes whose last live shared message disappeared are returned together
with their fractal heaps and internal free-space managers; location-one
targets still reachable through a live index are retained, and attribute and
fill global-heap references are followed transitively. Planning errors abort
the deletion atomically instead of releasing metadata that a retained index may
need.
Deleting a link alone does not reclaim storage.

### Whole-file compaction

`Hdf5File::compact()` treats reachability, not byte reuse, as the liveness
boundary. Starting at the root group, it follows every real hard link by object
header address, records each reachable group, dataset and committed datatype
once, and preserves all hard, soft and external links. Unreachable objects,
stale symbol-table entries, abandoned heaps/index pages, replaced chunks,
free-space holes and trailing bytes are omitted.

`compact_to(sink)` builds a fresh `Hdf5Writer` and streams through a
caller-provided random-access sink; the sink must not alias the input and may
be partially written on error. `compact()` is the bytes-backed convenience
form. Contiguous values use `Hdf5ValueSource` in approximately 1 MiB logical
blocks; chunked/extensible values use `Hdf5ChunkSource` one chunk at a time.
Compact datasets, attribute values and layout/index metadata remain resident;
variable-length/reference blocks may transiently allocate decoded heap values.

Compact, contiguous, chunked and virtual layouts are reconstructed when
representable; compact storage falls back to contiguous when it no longer fits.
External raw slots keep their metadata without copying external bytes.
Legacy four-byte object/region references normalize to the writer's eight- and
twelve-byte forms; version-4 references remain version 4. Compound/array/vlen
datatypes normalize recursively and compound offsets are repacked when a
reference width changes. By default an existing paged page size and the original
user block are retained; `Hdf5CompactionOptions` can select a page size, add a
paged reserve or drop the user block. Unsupported values, filters, references
or layouts raise instead of truncating the rewrite.

## Memory and error contracts

Unsupported structures raise `UnsupportedFeature`; malformed metadata normally
raises `InvalidField` or `UnexpectedEof`; invalid caller input raises
`InvalidArgument`. Dataspace, chunk-layout and datatype validation run before
value allocation or editing arithmetic.

Ordinary reads, the writer, iterators and `compact_to` keep value buffers
bounded by block or chunk size. The following paths remain resident or scale
with logical structure: complete file images in `Bytes` editors, per-chunk
scratch tables for chunked patches (sparse index bookkeeping, but payloads and
grid traversal follow dataset shape), attribute values, layout/index metadata,
and decoded heap batches during heavily nested variable-length/reference
shrinking. Variable-length/reference reachability scans stream compact/contiguous
values in bounded blocks, chunked values one chunk at a time and directly
addressable same-file virtual mappings in bounded blocks for bytes- and
source-backed files; external raw and non-streamable virtual mappings retain the
conservative fallback. Sparse 16 GB logical extents are tested under a 1 GB
process address-space limit, but file images and index records are still in
memory.

## Verification

Tests run on wasm and native against committed h5py/hdf5storage fixtures.
`scripts/release_check.sh` adds interface/format/documentation/package checks,
writer/editor demos, 669 tests per target and independent h5py 3.13.0/HDF5
1.14.6 interoperability. See [audit.md](audit.md) for the evidence matrix and
[testdata/README.md](../testdata/README.md) for fixture provenance.

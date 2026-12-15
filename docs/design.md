# Design

moon-hdf5 separates framing, navigation, metadata, value decoding and encoding,
while sharing one datatype/value model between reader and writer.

## Layers

| Layer | Responsibility |
| --- | --- |
| Framing | Superblocks, object headers, messages, address widths and checksums |
| Navigation | Groups, links, paths, dense collections and cross-file resolution |
| Metadata | Dataspaces, datatypes, layouts, filters, fills and shared messages |
| Values | Numeric/structured decoding, selections, references and chunk iteration |
| Sources | In-memory bytes, bounded random-access reads and external-file registries |
| Writer/editor | Validation, address planning, complete-file encoding, transactional metadata reuse/append and contiguous raw-space reuse |

## Reader

`Hdf5File::parse` accepts bytes; `parse_source` accepts bounded random-access
storage. File addresses remain `UInt64`. Metadata and value reads are separate:
`read_dataset_metadata` avoids payload I/O, while `read_dataset` decodes only the
requested values. A full dataset or single selection result is materialized;
`chunk_iterator` and `selection_iterator` keep memory bounded.

Groups use symbol tables or v1/v2 link messages. Compact groups store inline
links; dense groups use a fractal heap with v2 B-tree name and creation-order
indexes. Attributes use the same dense machinery. Hard-link traversal stops when
an address repeats in the current ancestor chain. Paths normalize empty and `.`
segments and fold `..` lexically; `Hdf5File` and `Hdf5Resolver` share this path
logic.

Chunked storage is normalized behind one layout model. Readers cover v1
B-trees, single-chunk, implicit, fixed-array, extensible-array and v2 B-tree
indexes, validating headers, signatures, counts, coordinates, addresses and
checksums. Missing or undefined chunks use the effective fill value, including
undefined and `FILL_TIME_NEVER` policies.

Filters use one pipeline model: shuffle, deflate, Fletcher32, SZIP, N-bit,
integer scale-offset and f32/f64 decimal scale-offset. SZIP implements the HDF5
4-byte decoded-size header, AEC split/uncompressed/zero-block codes,
nearest-neighbor preprocessing, scanline padding, 32/64-bit byte interleaving
and the filter's endian flag. Writer parameters are derived from the numeric
datatype and chunk's fastest dimension, so shared filter messages distinguish
datasets with different SZIP geometry. Full-width automatic
scale-offset headers are decoded as native-order raw payloads and converted to
dataset byte order. On write, the same case leaves values raw and sets the
chunk's filter-mask bit, avoiding the header form that HDF5 1.14.6 emits but
cannot decode. Patches and partial shrinks recompute that decision from the new
values: raw full-width output keeps dataset byte order, while quantized output
uses the filter's little-endian working form. The effective mask is written
back to single-chunk messages and v1/v2 B-tree, fixed-array and extensible-array
records with their metadata checksums. Per-chunk masks follow filter order. N-bit decoding restores
declared precision and padding bits. Caller filters implement
`Hdf5CustomFilter`; the same registry can decode dataset chunks and
fractal-heap metadata. Pipeline output size and bounds are validated.

Datatype decoding recursively handles fixed-point (including arbitrary precision
through `BigInt`), IEEE binary16/32/64/128 and extended floats, fixed/vlen
strings, compound, enum,
array, time, bitfield, opaque, sequence, reference and complex classes.
Fixed-point values honor byte order, offset, precision, sign extension and
padding. Variable-length values fetch global-heap objects on demand.

Explicit conversion reuses the same datatype model. `Strict` requires
type-level losslessness and rejects narrowing, fractional integer results,
precision loss and range overflow. `Lossy` applies HDF5-style wrapping,
truncation and zero-fill, while `NoConversion` accepts only identical layouts.
Compound members are matched by name; missing target members require an option
and receive a typed default. Complex class-11, compound and two-element array
forms can bridge to one another when both component types are compatible under
the selected policy. Dataset, selection, tile, page and attribute
`convert_to` methods share the converter; `read_*_as`, typed writer/editor
methods and `chunk_iterator_as` / `selection_iterator_as` expose it across the
API without changing storage layout.

Legacy object references resolve to an object header and deterministic hard-link
path. Legacy dataset-region references resolve a heap selection through the
normal dataset selection path. Version-4 object references carry an address
token; region and attribute references carry a heap payload. `Hdf5File`
resolves same-file targets; `Hdf5Resolver` resolves registered external targets.

Virtual datasets use version-4 layouts whose global-heap mappings describe source
and virtual selections. The reader validates mapping checksums, ranks, bounds,
source registration and datatype compatibility. All, empty and hyperslab
mappings are supported, along with fill gaps, nested virtual datasets and one
unlimited axis with `%b`/`%%` substitutions. Numeric, enum, complex, array,
compound, fixed-string and fixed-to-vlen-string conversions are supported.
Directly addressable all/hyperslab mappings keep page and tile reads bounded;
point and irregular block mappings expand their mapping metadata.

## External sources

`Hdf5Resolver` owns named sources. The primary file is `<root>`; `add_source`
registers external targets. Resolution follows hard, soft and external links,
tries exact, relative and basename matches, rejects cycles and applies an
indirection bound.

Contiguous external raw-data slots use the same registry. Reads concatenate
declared slots and apply each file offset, so a read may cross files or element
boundaries. A short source contributes its prefix and zero-fills the remainder.
`Hdf5File` leaves external links and raw data unresolved.

## Shared messages

The reader resolves the superblock-extension SOHM table through SMTB indexes and
fractal heaps. Wrapper versions 1–3 cover heap IDs and committed object-header
targets. Dense attribute records may reference SOHM heap objects, and fill or
filter-pipeline messages use the same heap-ID path. A reserved index without a
heap is accepted when empty; an index claiming entries must provide one.
Cycles, malformed indexes and checksum failures are rejected.

The writer optionally emits one SOHM master table with per-message-type indexes
and managed heaps, interning equal messages. Committed datatypes use wrapper
version 3 type 2. The format exposes only one master table, which is the output
boundary.

## File-space inspection

`file_space_info` reads explicit allocation settings from the superblock
extension; `free_space_managers` reads file-client FSHD/FSSE metadata and
checks checksums, owners, counts, totals, ranges and overlapping free sections.
Settings without persistence expose no manager slots. Inspection reads metadata
only and does not infer free space from gaps or make allocation decisions.

## Writer

`Hdf5Writer` is a value-building API. Adding an object validates paths, names,
shapes, datatypes, values, filters and fill values immediately. Encoding plans
all addresses before writing checksummed metadata. Output uses superblock v3,
v2 object headers and checksummed OCHK continuations.

`write_to` accepts a random-access `Hdf5Sink` and emits metadata and payloads as
they are encoded, without retaining a complete output image. The sink contract
allows out-of-order writes, zero-filled gaps and final length truncation.
`encode` is the convenience path that writes to `Hdf5MemorySink` and returns a
snapshot. `Hdf5File::copy_to` uses the same sink to copy bytes- or source-backed
files in 1 MiB chunks.

`Hdf5ChunkSource` backs finite and extensible chunked datasets with repeatable
edge-clipped chunks. Address planning records just the stored size of each
chunk; final emission regenerates and filters one chunk at a time directly into
the sink. The complete dataset and the complete set of compressed chunks are
therefore never resident. Variable-length values are pre-scanned to build the
global heaps. Source-backed datasets are immutable in the builder because its
resize and patch APIs require resident values.

`Hdf5ValueSource` provides the same bounded-memory model for contiguous
datasets. Logical blocks are edge-clipped and requested in row-major order;
each encoded block is written into its row-major destination, so a partial
block never overwrites adjacent dataset rows. Block dimensions affect memory
use only, not the on-disk contiguous layout. Variable-length and structured
blocks are likewise pre-scanned for global-heap planning.

The three `*_from_source_typed` methods wrap their sources with per-block
datatype conversion using the existing strict, lossy or no-conversion policy.
Prototype and fill conversion happen at registration; block conversion errors
are reported during output planning or emission.

`set_user_block` reserves a zero-filled 512 B–1 GiB prefix;
`set_user_block_content` stores caller bytes in the smallest legal size and
zero-pads the remainder. Layout addresses are relative to the user-block base,
while the v3 superblock records the base and an absolute EOF.

Datasets normally use scalar or simple dataspaces. `add_null_dataset` emits an
HDF5 null dataspace with no elements or raw-data address while retaining the
datatype and attributes. HDF5 reports the result as an empty dataset, and its
layout remains immutable. `add_null_attribute` and the file editor's
`add_null_attribute` apply the same representation to attributes, keeping null
distinct from scalar and zero-sized simple dataspaces. Null attributes retain
their datatype and can be renamed or deleted, but their values cannot be
patched. The file editor's `add_null_dataset` likewise appends an immutable
null dataset with no raw-data address.

New objects include groups, contiguous, compact, chunked, external and virtual
datasets, committed datatypes, attributes and hard/soft/external links. Hard
links are recorded as additional group entries to an existing object address;
targets may be canonical objects or earlier hard-link aliases. Writer paths
resolve aliases in every prefix, so new groups, datasets, datatypes,
attributes and links may be created through a group alias and still land in the
canonical group. Dataset and soft/external-link parents remain invalid.
Compact payloads are limited to 65,524 bytes. Chunked output supports fixed-array indexes, an
extensible-array index for one unlimited axis and a v2 B-tree for multiple
unlimited axes. The v2 tree is bulk-built from the final chunk set. Source-backed
chunks use the same indexes but keep only per-chunk sizes during planning.

Numeric output covers signed/unsigned integers, IEEE float16/32/64/128 and x87
80-bit extended floats in either byte order. IEEE binary128 values are widened
from the writer's `Double` value model without introducing wider input
precision. Structured encoding recursively
validates compounds, enums, arrays, sequences, variable-length values and
references. Variable-length strings and sequences use 16-byte descriptors and
shared global heaps. References resolve after final layout, so forward targets
work. Hard-link aliases in reference target paths are normalized in every
prefix before encoding, including references nested in compound, array and
sequence values. Region references use a dedicated heap to avoid mixing payload types.
Typed creation and editing methods convert memory values before the normal
writer validation and encoding, so contiguous, compact, chunked, external and
virtual layouts share the same conversion rules.

`Datatype::write_compound` remains a packed convenience API over
`Datatype::write_compound_with_layout`. The latter accepts explicit member
offsets and a total datatype size, preserves the supplied member order, and
rejects negative offsets, duplicate names, overlapping members and storage
that extends beyond the declared size. Values are encoded member by member
into a zero-filled record buffer, so inter-member gaps and trailing padding
have deterministic zero bytes and cannot be controlled independently by the
caller. The same layout validation runs when a manually constructed compound
datatype is written.

Built-in filters cover shuffle, deflate, Fletcher32, SZIP, N-bit and
scale-offset, including automatic full-precision fallback through per-chunk
skip masks. SZIP output is lossless and uses the same encoder for patches and
partial shrinking.
Dataset patches and partial shrinking reuse the same encoding decision, so an
edit may set or clear the scale-offset bit while retaining other skipped masks.
Caller filters are registered before use, receive the chunk parameters and
may change the stored size. Per-chunk masks are keyed by chunk-grid coordinates,
so resize and append do not move masks between logical chunks.

External dataset creation writes unfiltered raw-data slots for fixed-width values
and legacy object references; variable-length and heap-backed reference values
are rejected. Virtual dataset creation writes a checksummed mapping heap and
layout-v4 message, but records source names without opening or validating them.

Dense links are not capped at 65,535 records and use the format's 64-bit
creation-order field. Dense attributes are capped at 65,535 by the
attribute-info field. Dense output supports multiple direct heap blocks,
indirect roots and huge objects. Shared-message output is not combined with
file-space reservation because its persisted indexes are not verified for
arbitrary libhdf5 metadata creation.

## Editing

Value patching preserves object identity and layout. Allocated contiguous and
compact payloads are rewritten in place with checksum repair. Unallocated
contiguous payloads are appended and linked through the layout message.
Chunked patching walks the active index, decodes filtered chunks, overlays only
in-bounds elements and preserves edge padding. Relocated chunks are appended at
aligned offsets and all affected index, page, header and superblock checksums are
updated.

Patching can allocate into undefined slots and existing fixed- or
extensible-array pages. It can create missing fixed-array data blocks,
extensible-array index/super/data blocks and missing v1/v2 B-tree records when a
non-fill value requires them. Missing chunks stay sparse when patched values
equal the effective fill. Variable-length and reference patches append heap
payloads before rewriting fixed-width descriptors. Old payloads remain
unreferenced.

`resize_dataset` rewrites the simple dataspace, sanitizes partial boundary
chunks and prunes fully removed records from v1/v2 B-tree, single-chunk,
fixed-array and extensible-array indexes. Fixed-array and single-chunk datasets
stay within their declared maximum extent. Regrowing returns fill values in
discarded regions. `append_dataset` grows axes whose maximum permits it,
including finite fixed-array and single-chunk axes, and patches each affected
chunk at the old trailing corner.
When persistent aggregate file space has no raw-data manager yet, released
chunk or contiguous storage creates a checksummed `DRAW` `FSHD`/`FSSE` manager
at an appended aligned location and installs its address in the corresponding
superblock-extension slot. Explicit relocation follows the same path when no
manager exists, appending the selected payload or chunks before registering
their previous storage.
Variable-length and reference heap prefixes are copied verbatim from the prior
EOF to preserve alignment.

Attribute patching updates inline values or fractal-heap objects in place and
refreshes OCHK/direct-block checksums. Attribute add, rename and delete rebuild
the complete compact or dense collection, converting storage when needed and
preserving available creation order. Link add, rename and delete likewise
rebuild compact/dense links or convert symbol-table groups. Object creation
appends v2 headers and attaches through the same link-rebuild path.
`delete_object` removes every hard link to the target and rejects the root;
soft and external links remain unresolved.

Metadata edits are transactional. An object rebuild collects the continuation
chunks and dense link/attribute heap and name/order indexes it will replace,
releases those extents into a transaction-local metadata allocation state, and
lays out replacement components before committing the free-space manager.
Dense components prefer their previous addresses and are placed independently;
continuations and other metadata use best fit across released extents, with
append as the fallback when no extent fits. Up to seven zero-filled alignment
bytes between a structure's header and direct block are merged into a component
so the complete structure can be reused. Object-header rebuilds release old
continuation chunks and replaced dense heaps and v2 B-trees; symbol-table
conversion releases its local heap, group B-tree and symbol nodes. When object
deletion makes a subtree unreachable, its object headers, continuations, dense
storage, symbol tables, chunk indexes and virtual heaps are collected after the
final hard link is removed. Eligible descendant dataset payloads, including
variable-length data, are returned to the raw manager; surviving same-file
references protect only the datasets they target, while unknown traversal or
unreadable live references retain the conservative fallback. External and
virtual layouts own no reclaimable local raw payload. Global heap collections
referenced only by removed objects or attributes release their GCOL payloads; a
collection retained by any surviving object, attribute or fill value is
preserved. Metadata releases use the persistent metadata manager slot and are
ignored when no supported persisted file-space strategy exists.
The file is never shrunk. Contiguous allocation can reuse an existing
persistent aggregate or paged raw manager; `relocate_dataset_storage` also
returns the old payload region. Non-paged allocation uses aligned best fit,
preserves split remnants and coalesces adjacent simple sections. Paged files
route sub-page storage through the DRAW manager and page-sized or larger storage
through the generic large manager. Small allocation prefers DRAW, otherwise
carves an aligned page from the large manager and keeps the remainder as a small
section; a released complete page is promoted back to the large manager.
Sub-page metadata releases stay in the metadata/DRAW class; complete pages are
promoted to the large manager. FSHD/FSSE counts, sizes and checksums are
rewritten; serialized images retain their capacity or append when they grow.
Empty managers clear their section allocation. Version-1 allocation boundaries
are updated for subsequent HDF5 writes. Relocation creates a missing DRAW or
large manager slot when released storage needs recording; ordinary allocation
only updates installed managers. `set_file_space_reserve` explicitly creates a
raw manager in new files: output appends a zero-filled reserve, FSHD/FSSE
metadata and a checksummed superblock extension. Allocation addresses remain
relative to the user-block base. The reserve is optional and zero disables it.
`set_file_space_page_size` selects the persistent paged strategy and records
the requested page size. Paged reserves start on a page boundary; reserves
smaller than one page use the DRAW slot and class, while page-or-larger reserves
use the generic large slot and class. Paged settings without a reserve emit no
manager, so HDF5 can create one when it continues writing. Either option
prevents shared-message output.
Reserved files also emit group-info messages needed for HDF5 link creation.
Shared-message settings are rejected before the sink is reset; default output
without file-space settings retains its existing layout.

Chunk relocation plans destinations for every allocated chunk before returning
any original region. It copies stored bytes unchanged, rewrites explicit index
addresses and recomputes all affected metadata checksums, including unfiltered
v2 B-tree nodes. Sparse fill slots, filter masks and heap references are retained.
The operation fails without returning an edited image when an existing reserve
is too small. An implicit index is treated as one maximum-grid dense span;
the span moves intact and the single layout base address is rewritten, so the
derived chunk addresses remain valid. Filtered implicit indexes are rejected.

Chunk patches use a transaction-local raw-space state. Missing chunks and
growing filtered chunks allocate from the original free sections or append
when no section fits. Replaced storage and shrink tails are held separately
until every chunk and index update succeeds, so later writes cannot overwrite
input bytes still needed by the patch. The final image then coalesces releases,
applies the manager threshold and writes the manager once. Attribute and link
rebuilds use a metadata transaction: replacements reuse released continuation
and dense-storage extents when they fit, then return the remainder to the
metadata manager after the new messages are laid out. Global heap collections
referenced by the edited object before the rebuild are released only when no
object, attribute or fill value in the resulting image still references them.
Chunk-index pages rebuilt by resize use the same transaction: replaced v1/v2
B-trees are reused or released. Fixed-array and extensible-array records are
cleared in place, so their structural pages remain live.

Dataset deletion prepares a raw-payload release plan before modifying links,
then commits it only after every hard alias is removed. It returns internal
contiguous and explicit-index chunk payloads, including variable-length data,
and the entire early-allocated dense array of an unfiltered implicit chunk
index. Same-file reference values, fills and attributes are resolved to target
object addresses; only referenced targets are protected, and external
references do not protect local storage. Unknown traversal and unreadable live
references retain the conservative fallback; filtered implicit indexes and
external datasets contribute no reclaimable local payload. Other reachable
dataset payloads, including the maximum-grid arrays of live implicit indexes,
are checked for overlapping raw regions. After the final hard link is removed,
the metadata of every newly unreachable object is reclaimed, including headers,
continuations, dense heaps and indexes, symbol tables, chunk indexes and virtual
heaps. GCOL payloads are reclaimed when no surviving object, attribute or fill
value references them. Deleting a link alone does not reclaim storage. Deleting
a group reclaims its unreachable subtree metadata and unshared GCOL payloads,
and releases eligible descendant raw payloads under the same precise same-file
reference rules.

Implicit chunk indexes resize within their bounded maximum dimensions without
reallocating the reserved maximum-grid span. Shrinking fills discarded elements
in every affected current chunk, including fully excluded chunks, so later
growth cannot expose stale values. Growth fills newly exposed elements and
partial boundary regions with the effective fill value before rewriting the
dataspace. Growth from an undefined zero-extent address appends the complete
maximum-grid span, fills the newly active slots and rewrites the layout base
address. Appends use the same growth path and then patch the trailing block.
An existing fixed dense span is retained, so implicit resize does not return
raw bytes to the free-space manager.

Shrinking v1/v2 B-tree datasets uses the same conservative eligibility checks
for raw-space reclamation. The index is rebuilt without fully removed chunks,
the dataspace is rewritten, then eligible removed payloads are returned to the
raw manager. Chunk-aligned shrinking preserves retained bytes and addresses;
v2 record widths remain unchanged. Zero extents use valid empty
trees. Regrowth reads removed regions as fill. Old index pages remain allocated.
Fixed-array shrinking clears removed address/size/mask entries in place and
updates each affected page or block checksum; page allocation bits remain set.
Single-chunk shrinking keeps the sole chunk for a nonzero extent and clears its
address, stored size and mask when any dimension reaches zero, so subsequent
growth reads fill. Its chunk shape remains the declared maximum extent.
Extensible-array shrinking clears removed address/size/mask slots in place,
updates each affected block/page checksum and recomputes the highest retained
slot in the header. Allocated metadata blocks, page bitmap bits and realized
element counts remain intact for reuse after regrowth. Empty slots do not
release bytes. Original maximum-dimension geometry determines slot order, so
finite-axis shrinking and non-leading unlimited dimensions remain consistent.
Partial chunks are sanitized before index pruning, processing one allocated
boundary chunk at a time. Discarded elements receive the effective fill bytes;
interior chunks keep their stored bytes and addresses, and missing slots remain
unallocated. Raw values never pass through `Double`. Filtered replacements reuse
space and return old payloads/tails transactionally; v2 B-trees widen stored-size
fields when needed. Temporary value buffers follow chunk/filter sizes rather
than the dataset extent; the file image and collected index records remain
resident. Independent checks resize sparse 16 GB logical extents under a 1 GB
process address-space limit.
Index pruning also runs without a manager, leaving removed payloads untracked
rather than exposing stale records on regrowth. Mixed resize keeps the old/new
extent intersection. Sanitized heap-backed values clone descriptors into
independent heap objects, including custom fills: later HDF5 overwrites must
not delete objects still used by another slot or the fill message. The clone
walk recurses through sequences, compounds, arrays, nested strings and legacy
or version-4 region/attribute references. Version-4 same-file object references
remain inline. Collections split at 65,535 objects and must fit the file length
width. In-place shrinking reuses or releases replaced v1/v2 B-tree metadata and
heap collections that no surviving value references; fixed/extensible-array
structural pages and shared collections remain. Explicit compaction is the
whole-file reclamation path. Heap payloads are buffered per batch, and partial
sanitization supports only shuffle/deflate. Strings and compound/array boundary
values are cloned in sanitized chunks. Sequences, including sequences of
references or nested variable-length values, clone every allocated retained
chunk, including aligned shrink, to isolate values shared with fills, other
slots or other datasets. This uses per-chunk/batch buffers and retains shared or
still-referenced heaps. Fixed compound/array bases and numeric byte orders keep
raw payload bits.

### Explicit whole-file compaction

`Hdf5File::compact()` treats reachability, not byte reuse, as the liveness
boundary. It starts at the root group, follows every real hard link by object
header address, and records each reachable group, dataset and committed
datatype once. A second pass preserves all hard, soft and external links. This
address-based walk keeps hard aliases valid and avoids copying unreachable
trees, stale symbol-table entries, abandoned heaps or index pages, replaced
chunks, free-space holes and trailing bytes beyond the old end of file.

`Hdf5File::compact_to(sink)` builds a fresh `Hdf5Writer` and streams the result
directly through a caller-provided random-access `Hdf5Sink` instead of deleting
bytes in place. `Hdf5File::compact()` is the bytes-backed convenience form that
collects the same sink output into one image. The sink must not alias the input
and is reset before writing, but may remain partially written if an encoding or
I/O error occurs.

Groups, committed datatypes, datasets, attributes, fill values, filter
pipelines and links are reconstructed in dependency order. Compact,
contiguous, chunked and virtual layouts are retained when representable by the
writer; compact storage falls back to contiguous when its values no longer fit
an inline header. External raw-data datasets keep their file names, offsets and
sizes without copying the external bytes. Values are decoded through the
reader, references are resolved to stable paths and re-encoded, and custom
filters registered on the input are registered on the output.

Contiguous values are read through `Hdf5ValueSource` in logical blocks targeting
approximately 1 MiB, clipped to the dataspace edge and datatype size. Chunked
and extensible datasets are read through `Hdf5ChunkSource` one chunk at a time.
Compact datasets stay inline because they are object-header metadata, and
attribute values plus layout/index metadata remain resident. Variable-length
and reference values are converted one source block or chunk at a time. Source
callbacks must be repeatable because address planning can request a payload
again; vlen/reference-heavy blocks can still allocate their decoded heap values
transiently.

Reference widths follow the writer's format: four-byte legacy object and
region references become the standard eight- and twelve-byte forms, while
version-4 object, region and attribute references remain version 4. Compound,
array, vlen and nested datatypes are normalized recursively; when a member
reference changes width, following compound offsets are repacked and padding
is zero-filled. Fixed-string padding and charset metadata are preserved.

By default a pre-existing paged page size is retained, the original user block
is copied verbatim in bounded reads after the writer output is complete, and no
raw reserve is added. `Hdf5CompactionOptions` can select a page size, request a
page-aligned reserve for continued HDF5 writes, or drop the user block.
`compact_to` accepts bytes- or source-backed input; `compact()` additionally
requires bytes-backed input and materializes the result. Unsupported values,
filters, references or layouts raise instead of silently producing a truncated
logical rewrite. Compaction does not make ordinary in-place edits compact, and
it does not claim a complete general-purpose page allocator: subsequent
allocations still use the writer's documented raw-space manager and append
paths.

Writer-produced groups include group-info messages and store the next unused
link creation order. Shared-message output includes checksummed SOHM lists
with type-seeded hashes, heap IDs and reference counts. Its minimum sharing
size is set to UInt32 maximum: HDF5 can maintain existing shared messages,
but stores newly created messages locally. Continued-write checks create,
rename and delete links, replace attributes, rewrite data, reopen with HDF5
and read the resulting file with MoonBit. Shared messages and new-file
file-space settings remain mutually exclusive.

## Errors and verification

Unsupported structures raise `UnsupportedFeature`; malformed metadata normally
raises `InvalidField` or `UnexpectedEof`; invalid caller input raises
`InvalidArgument`. Detection is not exhaustive.
Dataspace parsing checks ranks, scalar/null consistency, reserved flags and
extent/maximum ordering before value allocation. Legacy permutation flags are
unsupported. Resize encoding rejects dimensions that exceed their integer width.
Chunk-layout parsing checks positive dimensions, rank and byte-size bounds for
v1–v4. Dataset metadata also checks chunk/dataspace rank and datatype element
size consistency before selection reads or editing arithmetic.

Tests run against committed h5py/hdf5storage fixtures on wasm and native. The
release gate adds documentation/package checks, writer/editor demos and
independent h5py verification with HDF5 1.14.6. See
[compatibility.md](compatibility.md), [audit.md](audit.md) and
[testdata/README.md](../testdata/README.md).

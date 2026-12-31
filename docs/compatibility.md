# Compatibility

moon-hdf5 1.0.0 implements a verified subset of the HDF5 1.14.6 common-file profile.
“Supported” means a fixture, test or independent h5py check covers that form.
This document is the delivery boundary; rationale and evidence are in
[design.md](design.md) and [audit.md](audit.md).

## Profile

- **Baseline:** h5py 3.13.0 with HDF5 1.14.6 on wasm and native.
- **Outside the profile:** non-seekable output, SWMR, parallel HDF5, arbitrary
  background in-place garbage collection, metadata edits outside the documented
  APIs, and high-level netCDF-4 or MATLAB semantics. In-place edits reclaim
  owned metadata through a persistent manager; `compact()` rebuilds a whole
  file from reachable objects.
- **Release gate:** `scripts/release_check.sh` runs formatting, documentation
  and package checks, both test targets, demos and independent h5py checks.

## Reader

| Area | Supported | Key limits |
| --- | --- | --- |
| Framing and navigation | Superblocks v0–v3, user blocks, 2/4/8-byte address and length widths, compact/dense groups, hard/soft links, source reads, bounded `copy_to` | Input must fit declared widths; path normalization is lexical; traversal stops on an address repeated in the current ancestor chain |
| File-space inspection | Allocation policies, legacy/v1 file-space messages, checksummed FSHD/FSSE file-client managers and simple/small/large sections, from bytes or source | Persisted file-client sections only; no inferred holes or allocation; fractal-heap client managers are validated as owned heap metadata rather than reported by `free_space_managers` |
| Cross-file data | `Hdf5Resolver` follows chained external links and references; contiguous external raw data spans registered files and element boundaries | `Hdf5File` alone does not open external files; short sources are zero-filled |
| Storage and indexes | Compact, contiguous, virtual and chunked datasets; v1 B-tree, single-chunk, implicit, fixed-array, extensible-array and v2 B-tree indexes; default/custom/undefined fills | Unsupported index variants are rejected; missing chunks use the effective fill value |
| Filters | Deflate, shuffle, Fletcher32, SZIP, N-bit and integer/f32/f64 scale-offset, including full-precision raw headers; custom dataset and metadata-heap decoders | SZIP: 8/16/32/64-bit numeric samples in either byte order, standard HDF5 geometry. N-bit ordering is validated. Full-width scale-offset chunks written by HDF5 1.14.6 are decoded even though that HDF5 version rejects them. Unsupported modes and unregistered required filters are rejected |
| Datatypes and values | Fixed-point (including `BigInt`), IEEE binary16/32/64/128 and x87 extended floats, fixed/vlen strings, packed or explicit compound, enum, array, time, bitfield, opaque, sequence, reference and complex | Values beyond `Double` precision are rounded; writer binary128 is widened exactly from `Double`; explicit compounds require ordered, non-overlapping members and zero-fill gaps; reference bytes are resolved separately |
| Datatype conversion | Strict, lossy and no-conversion policies; numeric, string, enum, opaque, compound, array, sequence, time, bitfield, reference and complex; typed APIs and bounded iterators | Target enums must contain the value; references need matching kind and width; strict compound conversion needs every target member unless explicitly allowed; class-11 complex is a post-profile extension; binary16 rounding differs from HDF5 on some subnormal ties and overflows |
| Attributes and shared metadata | Inline v1–v3, dense, SOHM wrappers, shared datatype/dataspace fields, fills and filter pipelines; SOHM list/B-tree and heap storage validation | Unsupported attribute datatypes fail; SOHM requires the superblock extension and one master table; mixed message types in one index are scanned conservatively for nested references |
| Virtual datasets | All/empty/hyperslab mappings; same-file and registered external sources; fill gaps; one unlimited axis with `%b`/`%%`; supported numeric/string/compound/array/enum/complex conversions; bounded page/tile reads | Point/block mappings and multiple unlimited axes are rejected by HDF5 1.14.6; unlimited source selections and vlen/reference conversions are unsupported; a single selection result is memory resident |
| References | Legacy object/region and version-4 object/region/attribute references at 4- or 8-byte widths; same-file and registered external targets | External targets require `Hdf5Resolver`; unresolved object targets may have a null path |

## Writer and editing

| Area | Supported | Key limits |
| --- | --- | --- |
| Framing and output | Superblock v3, v2 object headers, OCHK continuations, user blocks; `write_to`, `copy_to`, one-chunk `Hdf5ChunkSource` and one-block `Hdf5ValueSource` | User blocks are 0 or power-of-two 512 B–1 GiB; sinks need random access and truncation; sources must be repeatable |
| Object creation | Groups, scalar/simple/null datasets and attributes, all storage classes, committed types, hard/soft/external links, fills, chunk indexes, nested vlen/reference values, x87 and binary128 | Compact payloads ≤ 65,524 bytes; v2 B-tree bulk-built; external creation does not open sources; source-backed/null datasets are not resizable or patchable; null attributes are immutable; hard targets must exist; aliases work as targets and parent prefixes, not as parents for datasets or soft/external links; callback values are not alias-normalized |
| Dense and shared metadata | Compact/dense links, dense attributes, SOHM fills/filter pipelines/attributes, committed types, huge objects, direct/indirect heap roots and fractal-heap internal free-space managers; HDF5 continued link/attribute edits | Dense attributes cap at 65,535 records; dense links use 64-bit creation order; one SOHM master table; writer-created SOHM indexes maintain existing shared messages while subsequent HDF5 messages are stored locally; fractal-heap client FSHD/FSSE storage is owned and reclaimed with its heap |
| Filters and fills | Built-in shuffle, deflate, Fletcher32, SZIP, N-bit and scale-offset; custom codecs; named v2 entries; per-chunk masks; custom fills | Built-ins are not overridable; SZIP accepts 8/16/32/64-bit numeric chunks and `Shuffle -> SZIP -> Fletcher32`, not SZIP with deflate; full-width scale-offset stores raw with the mask bit and edits can switch raw/quantized forms; vlen chunks allow only none/shuffle/deflate; 4-byte structured vlen/ref fills are rejected |
| Value editing | Compact, allocated/unallocated contiguous, filtered/unfiltered chunked, resize, trailing-corner append, vlen and reference values | Patching extends writable storage or reconstructs missing chunk-index records; unrelated metadata is not created |
| Raw-space reuse | Aggregate/paged reserves; patch and relocation reuse; dataset/subtree/shrink reclamation; paged DRAW/large routing; metadata reuse/reclamation; unreferenced SOHM index/heap reclamation | Persistent manager required with class-local sections and no ghosts; paged reserves are aligned (small DRAW, otherwise large), or no manager without a reserve; patches append when needed; file-space settings reject shared messages; same-file references protect only targets, with conservative fallback; filtered implicit indexes are excluded; files never shrink; fully dead fixed-array data blocks and unreferenced extensible-array data/super/index blocks are reclaimed, while partially live fixed/extensible pages and alignment fragments may remain; no general page allocator |
| Resize semantics | Shrink, mixed resize and append for supported indexes; vlen, nested vlen and reference sanitization with recursive descriptor cloning | Supports v1/v2 B-tree, single-chunk, implicit, fixed-array and extensible-array; partial shrink fills discarded cells; implicit spans stay fixed and are not reclaimed on shrink; missing raw managers gain DRAW/large slots; heap sanitization supports shuffle/deflate; sequences clone retained chunks; v4 same-file object references stay inline; collections split at 65,535; file images, index records, dataset payloads and heap batches stay resident while chunk-patch index bookkeeping scales with stored/updated chunks; replaced v1/v2 B-tree metadata, unreferenced fixed/extensible structure blocks and unshared heaps are reclaimed; `compact()` rebuilds the file |
| Attribute editing | Add/rename/delete scalar/simple/null attributes; compact/dense conversion; vlen/reference values; shared attributes rebuilt locally; metadata and unshared-heap reclamation | Same-file targets must exist; null attributes are immutable; external version-4 targets need registered sources; metadata filters need encoders; reclamation requires a persistent manager, otherwise output appends; files are not shortened |
| Link and object editing | Hard/soft/external link add/rename/delete; object deletion; symbol-table conversion; compact/dense rebuilds; dense metadata reuse; unreachable-subtree metadata, eligible descendant payloads, unreferenced SOHM indexes/heaps, live location-one targets and unshared global heaps reclaimed | Hard targets must exist; `delete_object` removes every hard link and rejects the root; external targets are stored unresolved; descendant payloads survive when a same-file reference targets them or when unknown traversal/unreadable live references require fallback; partially live SOHM indexes keep their existing records; SOHM planning errors abort atomically rather than releasing retained targets; reference/vlen reachability scans stream compact/contiguous blocks, chunked chunks and directly addressable same-file virtual mappings for bytes- and source-backed files, while external raw and non-streamable virtual mappings keep the conservative fallback |
| Whole-file compaction | `compact()` / `compact_to()` rebuild reachable objects, links, references, filters and supported layouts; bounded contiguous blocks and one-chunk reads; optional paged reserve and user-block retention | Supported subset only; `compact_to` needs a separate random-access sink and may leave it partially written on error; attribute values and layout/index metadata stay resident; external raw storage keeps metadata without copying bytes; reference-width changes may normalize layouts; compact storage falls back to contiguous; rebuild only, not an in-place allocator |
| External raw data | Contiguous unfiltered slots for fixed-width values and legacy object references, including nested compound/fixed-array members | Vlen and heap-backed region/version-4 references are rejected; external storage cannot be chunked or filtered |

## Reproduce

```sh
moon test --target wasm --no-parallelize -j 2
moon test --target native --no-parallelize -j 2
H5PY_PYTHON=/path/to/python scripts/release_check.sh
```

Fixture generation and provenance are in [testdata/README.md](../testdata/README.md).

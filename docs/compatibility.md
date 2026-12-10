# Compatibility

moon-hdf5 implements a verified subset of the HDF5 1.14.6 common-file profile.
“Supported” means the repository contains a fixture, test or h5py check for
that form. This document is the delivery boundary; detailed evidence is in
[audit.md](audit.md).

## Profile

- Baseline: h5py 3.13.0 with HDF5 1.14.6 on wasm and native targets.
- Outside the profile: non-seekable streaming output, SWMR, parallel HDF5,
  automatic in-place garbage collection, metadata edits outside the documented
  APIs, and high-level netCDF-4 or MATLAB semantics. Reclamation is explicit
  through `Hdf5File::compact()`.
- The release gate is `scripts/release_check.sh`: formatting, documentation and
  package checks; both test targets; writer/editor demos; independent h5py
  verification.

## Reader

| Area | Supported | Boundary |
| --- | --- | --- |
| Framing and navigation | Superblocks v0–v3, user blocks, 2/4/8-byte address and length widths, compact/dense groups, hard and soft links, source-backed reads and bounded `copy_to` output | Values must fit the declared widths; path normalization is lexical; traversal stops on an address repeated in the current ancestor chain |
| File-space inspection | Allocation policies, legacy/v1 file-space messages, checksummed file-client managers and simple/small/large serialized sections; bytes- and source-backed reads | Reports persisted sections only; excludes transient aggregators and untracked holes; no allocation or reclamation; fractal-heap client managers are separate |
| Cross-file data | `Hdf5Resolver` follows chained external links and references; contiguous external raw data spans registered files and element boundaries | `Hdf5File` alone does not open external files; short sources are zero-filled |
| Storage and indexes | Compact, contiguous, virtual and chunked datasets; v1 B-tree, single-chunk, implicit, fixed-array, extensible-array and v2 B-tree indexes; default/custom/undefined fills | Unsupported index variants are rejected; missing chunks use the effective fill value |
| Filters | Deflate, shuffle, Fletcher32, SZIP, N-bit and integer/f32/f64 scale-offset, including full-precision raw headers; registered dataset and metadata-heap decoders | SZIP reads NEAREST/ENTROPY modes for 8/16/32/64-bit samples and either byte order; writer SZIP targets numeric datatypes and derives pixels per scanline from the chunk's fastest dimension. N-bit must precede lossless filters and follow only shuffle; full-precision chunks written by HDF5 1.14.6 are decoded although that HDF5 version cannot read them; patches and partial shrinks recompute the scale-offset skip bit and preserve later filters; unsupported scale modes and unregistered required filters are rejected |
| Datatypes and values | Fixed-point (including `BigInt`), IEEE binary16/32/64/128 and x87 extended floats, fixed/vlen strings, packed or explicitly laid-out compound, enum, array, time, bitfield, opaque, sequence, reference and complex values | Values beyond `Double` precision are rounded; writer inputs originate as `Double`, so binary128 output is widened exactly but cannot introduce wider source precision; explicit compound layouts require ordered, non-overlapping members that fit the declared size, with gaps and trailing padding written as zero bytes; reference bytes are decoded but resolved separately |
| Datatype conversion | Strict, lossy and no-conversion policies; numeric, string, enum, opaque, compound, array, sequence, time, bitfield, reference and complex values; typed read/write/edit APIs and bounded conversion iterators | Target enums must contain the converted value; references require matching kind and width; strict compound conversion requires every target member unless missing members are explicitly allowed; strict complex bridges compare both component types; no-conversion requires identical datatypes even for empty inputs. Binary16 uses IEEE round-to-nearest-even; HDF5 1.14.6's generic converter differs at some subnormal ties and overflow values. HDF5 1.14.6 interoperates through compound or two-element array complex forms; class-11 complex is a post-profile extension |
| Attributes and shared metadata | Inline v1–v3, dense, SOHM wrappers, shared datatype/dataspace fields, fills and filter pipelines | Unsupported attribute datatypes fail the read; SOHM must be referenced by the superblock extension and use one master table |
| Virtual datasets | All, empty and hyperslab mappings; same-file and registered external sources; fill gaps; one unlimited axis with `%b`/`%%`; numeric, enum, complex, array, compound, fixed-string and fixed-to-vlen-string conversion; bounded page/tile reads | Point/block mappings and multiple unlimited axes are rejected by HDF5 1.14.6; unlimited source selections and vlen/reference conversions are unsupported; a single selection result is memory resident |
| References | Legacy object/region references and version-4 object/region/attribute references at 4- or 8-byte widths; same-file and registered external targets | Unresolved external targets require `Hdf5Resolver`; object targets may remain unresolved with a null path |

## Writer and editing

| Area | Supported | Boundary |
| --- | --- | --- |
| Framing and output | Superblock v3, v2 object headers, OCHK continuations, user blocks; direct `Hdf5Writer::write_to` emission, bounded `Hdf5File::copy_to`, one-chunk-at-a-time `Hdf5ChunkSource` and one-block-at-a-time `Hdf5ValueSource` output | New output uses v3; user blocks are 0 or powers of two from 512 B through 1 GiB; sinks must support random access and truncation; sources must be repeatable |
| Object creation | Groups, scalar/simple/null dataspace datasets and attributes through the writer and file editor, contiguous/compact/chunked/external/virtual storage, committed datatypes, hard/soft/external links; fills; finite, extensible-array and v2 B-tree chunks; in-memory, streamed chunk or contiguous block values; nested variable-length and reference values; x87 extended and IEEE binary128 floating-point values | Compact payloads are limited to 65,524 bytes; v2 B-tree output is bulk-built; external creation does not open or validate sources; source-backed and null datasets cannot be resized or patched; null attributes cannot be patched; hard-link targets must already exist. Hard-link aliases resolve as reference targets and as parent prefixes for later writer objects and links, while dataset or soft/external-link parents are rejected. Callback-provided source values are not alias-normalized |
| Dense and shared metadata | Compact/dense links, dense attributes, SOHM fills/filter pipelines/attributes, committed datatypes, huge objects and indirect heap roots; HDF5 link creation/rename/deletion and attribute replacement after reopen | Dense attributes cap at 65,535 records; dense links use 64-bit creation order; one SOHM master table; writer-created SOHM indexes maintain existing shared messages, while subsequent HDF5 messages are stored locally |
| Filters and fills | Built-in shuffle, deflate, Fletcher32, SZIP, N-bit and scale-offset filters plus caller-registered encoders/decoders; named v2 entries; per-chunk masks; custom fills | Built-in IDs cannot be overridden; SZIP accepts 8/16/32/64-bit numeric chunks and the standard `Shuffle -> SZIP -> Fletcher32` ordering, while combining SZIP with deflate is rejected; automatic full-width scale-offset chunks store raw values with the filter skipped for that chunk, and edits can switch between skipped raw and quantized forms; vlen chunk data supports no filter, shuffle or deflate, not Fletcher32/SZIP/scale-offset; four-byte structured vlen/ref custom fills are rejected |
| Value editing | Compact, allocated/unallocated contiguous, filtered/unfiltered chunked, resize, trailing-corner append, vlen and reference values | Patching extends existing writable storage or reconstructs missing chunk-index records; unrelated metadata is not created |
| Raw-space reuse | New-file aggregate and paged settings with reserves; contiguous/chunk patch reuse; filtered chunk replacement/tail recovery; explicit relocation including implicit maximum-grid spans; eligible dataset deletion including unfiltered implicit maximum-grid arrays; whole-chunk reclamation during v1/v2 B-tree, fixed-array and extensible-array shrinking; paged DRAW/small and generic large manager routing | Persistent aggregate or paged strategy required. Paged reserves are page-aligned and use DRAW below one page or the large manager otherwise; settings without a reserve install no manager. Reuse needs raw managers with class-local sections/no ghosts; relocation creates missing slots by appending aligned payloads. Paged small requests prefer DRAW and carve pages from the large manager; completed pages are promoted back. Patches append if needed; file-space settings reject shared messages; conservative reference/vlen exclusions; filtered implicit indexes are excluded. In-place edits do not shrink files or collect abandoned heap/index pages; use explicit whole-file compaction. A complete page-strategy allocator is not claimed |
| Resize semantics | Fixed-width, variable-length, nested variable-length and documented reference datasets shrink by clearing discarded values and removing fully excluded chunk records; mixed resize retains the old/new extent intersection; single-chunk, fixed-array and implicit datasets resize and append within their declared maximum extent | Requires v1 B-tree, single-chunk, implicit, fixed-array, extensible-array or v2 B-tree indexes. Partial single-chunk and implicit shrinking fills discarded cells; implicit growth fills newly exposed regions and allocates the maximum-grid span when starting from a zero extent; a zero single-chunk extent clears its index entry so regrowth reads fill. Fixed-array, single-chunk and implicit appends stay within the maximum. Implicit storage remains a fixed maximum-grid span and is not reclaimed on shrink. Persistent aggregate or paged files without a raw-data manager gain a checksummed DRAW manager when released small storage requires one, and paged files gain a large manager for page-or-larger releases. Heap-backed sanitization supports shuffle/deflate. Strings and compound/array boundary descriptors are cloned; sequences and reference sequences clone all allocated retained chunks into independent heap objects, including aligned shrink, to isolate shared values/fills. Version-4 same-file object references remain inline. Nested collections split at 65,535 objects. Chunk/filter and heap-batch buffers, file images and index records remain resident. In-place shrinking leaves old index/heap metadata allocated; `compact()` rebuilds the file from reachable objects |
| Attribute editing | Add scalar/simple/null-dataspace attributes, rename and delete on v1/v2 headers; compact/dense conversion; vlen and reference values; shared attributes rebuilt as local messages | Same-file targets must exist; null attributes cannot be patched; external version-4 targets require registered sources; metadata-heap filters need available encoders |
| Link and object editing | Hard/soft/external link add, rename and delete; object deletion; symbol-table conversion; compact/dense rebuilds | Hard targets must already exist; `delete_object` removes every hard link and rejects the root; external targets are stored without resolution |
| Whole-file compaction | `Hdf5File::compact()` and source/sink `Hdf5File::compact_to()` traverse real hard links from the root and rebuild groups, datasets, attributes, committed datatypes, references, filters and compact/contiguous/chunked/virtual layouts into a fresh image; contiguous values use bounded blocks and chunked values are read one chunk at a time; unreachable objects, obsolete headers, heaps, index pages, chunks and holes are omitted; optional paged reserve and user-block retention | Requires the supported reader/writer subset. `compact_to` accepts bytes- or source-backed input, requires a separate random-access sink, and may leave that sink partially written on error; `compact()` is the in-memory bytes-backed form. Attribute values and layout/index metadata remain resident. External raw storage keeps its slot metadata without copying the external bytes. Layouts may be normalized when a reference width changes; compact storage falls back to contiguous when it no longer fits. This is a rebuild, not an in-place allocator |
| External raw data | Contiguous unfiltered slots for fixed-width values and legacy object references, including nested compound/fixed-array members | Variable-length and heap-backed region/version-4 references are rejected; HDF5 external storage cannot be chunked or filtered |

## Reproduce

```sh
moon test --target wasm
moon test --target native
moon run src/cmd/write_demo --target native -- output.h5
python scripts/verify_writer_output.py output.h5
moon run src/cmd/resize_append_demo --target native -- resize-append.h5
python scripts/verify_resize_append_output.py resize-append.h5
moon run src/cmd/conversion_demo --target native -- conversion.h5 \
  testdata/datatypes_v114.h5 testdata/numeric_layouts.h5 \
  testdata/wide_numeric.h5
python scripts/verify_conversion_interop.py conversion.h5 \
  testdata/datatypes_v114.h5 testdata/numeric_layouts.h5 \
  testdata/wide_numeric.h5
```

`scripts/release_check.sh` runs the complete gate. Fixture generation is in
[testdata/README.md](../testdata/README.md).

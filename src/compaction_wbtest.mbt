///|
test "compaction rebuilds a reachable hierarchy without deleted storage" {
  let writer = Hdf5Writer::new()
  writer.add_group("/keep")
  writer.add_dataset(
    "/keep/values",
    [8UL],
    Int64Values([1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L]),
  )
  writer.add_attribute(
    "/keep/values",
    "unit",
    [],
    FixedStringValues(["count"], 8),
  )
  writer.add_compact_dataset("/keep/small", [2UL], Int32Values([7, 8]))
  writer.add_dataset(
    "/discard",
    [1024UL],
    Int32Values(Array::makei(1024, index => index)),
  )
  writer.add_hard_link("/", "values_alias", "/keep/values")
  writer.add_soft_link("/", "soft_values", "/values_alias")
  writer.add_external_link("/", "external", "other.h5", "/data")

  let original_bytes = writer.encode() catch {
    error => fail("encode deleted file: " + error.message())
  }
  let edited = Hdf5File::parse(original_bytes).delete_object("/discard") catch {
    error => fail("delete object: " + error.message())
  }
  let compacted = Hdf5File::parse(edited).compact() catch {
    error => fail("compact deleted file: " + error.message())
  }
  assert_true(compacted.length() < edited.length())

  let file = Hdf5File::parse(compacted)
  assert_eq(integer_values(file.read_dataset("/keep/values")), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
  ])
  assert_eq(integer_values(file.read_dataset("/values_alias")), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
  ])
  assert_eq(integer_values(file.read_dataset("/soft_values")), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
  ])
  assert_false(file.exists("/discard"))
  assert_eq(file.read_dataset_metadata("/keep/small").layout.kind(), Compact)
  assert_eq(
    file.read_dataset_metadata("/keep/values").layout.kind(),
    Contiguous,
  )
  assert_eq(integer_values(file.read_dataset("/keep/small")), [7L, 8L])
  assert_eq(file.attributes("/keep/values")[0].name, "unit")
  assert_true(
    file.walk().any(node => node.path == "/external" && node.kind == Unknown),
  )
}

///|
test "compaction preserves references variable-length values and filters" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [3UL], Int32Values([10, 20, 30]))
  writer.add_dataset(
    "/refs",
    [3UL],
    ObjectReferenceValues([Some("/target"), Some("/names"), None]),
  )
  writer.add_dataset(
    "/names",
    [3UL],
    VariableStringValues(["alpha", "beta", "gamma"]),
  )
  writer.add_dataset(
    "/compressed",
    [12UL, 12UL],
    Int32Values(Array::makei(144, index => index * 3)),
  )
  writer.add_chunked_dataset(
    "/szip",
    [6UL, 8UL],
    [3U, 8U],
    Int32Values(Array::makei(48, index => index * 7 - 100)),
    filters=[Szip(NearestNeighbor, 8)],
  )
  let original = Hdf5File::parse(writer.encode())
  let compacted = Hdf5File::parse(original.compact()) catch {
    error => fail("compact references: " + error.message())
  }

  let target = compacted.resolve("/target")
  assert_eq(integer_values(compacted.read_dataset("/target")), [10L, 20L, 30L])
  let references = reference_value_bytes(compacted.read_dataset("/refs"))
  assert_eq(
    compacted.resolve_object_reference(references[0]).unwrap().path,
    Some("/target"),
  )
  assert_eq(
    compacted.resolve_object_reference(references[1]).unwrap().path,
    Some("/names"),
  )
  assert_true(compacted.resolve_object_reference(references[2]) is None)
  match compacted.read_dataset("/names").values {
    Strings(values) => assert_eq(values, ["alpha", "beta", "gamma"])
    _ => abort("expected compacted variable-length strings")
  }
  assert_eq(
    integer_values(compacted.read_dataset("/szip")),
    Array::makei(48, index => (index * 7 - 100).to_int64()),
  )
  assert_true(target.address != 0UL)
}

///|
test "compaction retains a user block and installs paged reserve space" {
  let writer = Hdf5Writer::new()
  writer.set_user_block_content(b"prefix")
  writer.add_dataset("/values", [4UL], Int32Values([1, 2, 3, 4]))
  let original = Hdf5File::parse(writer.encode())
  let options : Hdf5CompactionOptions = {
    page_size: 4096,
    reserve_bytes: 8192,
    keep_user_block: true,
  }
  let compacted = original.compact(options~)
  let file = Hdf5File::parse(compacted)
  let info = file.file_space_info().unwrap()
  assert_true(info.strategy == Paged && info.persistent)
  assert_eq(info.page_size, 4096UL)
  assert_eq(info.manager_addresses[6] != undefined_address, true)
  assert_eq(compacted[0], b'p')
  assert_eq(file.superblock.base_address, original.superblock.base_address)
  assert_eq(integer_values(file.read_dataset("/values")), [1L, 2L, 3L, 4L])
}

///|
test "compaction preserves version-4 references and committed datatypes" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/references_v4.h5"),
  )
  let region_metadata = original.read_dataset_metadata("/region_refs")
  assert_eq(region_metadata.datatype.version, 4)
  assert_eq(region_metadata.datatype.reference_kind, 2)
  let compacted = Hdf5File::parse(
    original.compact() catch {
      error => fail("compact version-4 references: " + error.message())
    },
  )
  let objects = reference_value_bytes(compacted.read_dataset("/object_refs"))
  assert_eq(
    compacted.resolve_object_reference(objects[0]).unwrap().path,
    Some("/target"),
  )
  assert_eq(
    compacted.resolve_object_reference(objects[1]).unwrap().path,
    Some("/group"),
  )
  assert_eq(
    compacted.resolve_object_reference(objects[4]).unwrap().path,
    Some("/named_i4"),
  )
  assert_eq(compacted.object_kind_at("/named_i4"), Datatype)

  let regions = reference_value_bytes(compacted.read_dataset("/region_refs"))
  let region = compacted.resolve_region_reference(regions[0]).unwrap()
  assert_eq(region.path, Some("/target"))
  assert_eq(region.selection, RegionHyperslab([1UL], [2UL], [2UL], [1UL]))

  let attributes = reference_value_bytes(
    compacted.read_dataset("/attribute_refs"),
  )
  let attribute = compacted.resolve_attribute_reference(attributes[0]).unwrap()
  assert_eq(attribute.path, Some("/target"))
  assert_eq(attribute.attribute_name, "unit")
  assert_eq(integer_values(compacted.read_dataset("/target")), [
    0L, 1L, 2L, 3L, 4L, 5L,
  ])
}

///|
test "compaction normalizes four-byte nested legacy references" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/nested_reference_32.h5"),
  )
  assert_eq(original.superblock.offset_size, 4)
  let compacted = Hdf5File::parse(
    original.compact() catch {
      error => fail("compact nested legacy references: " + error.message())
    },
  )
  assert_eq(compacted.superblock.offset_size, 8)
  let datatype = compacted.read_dataset("/records").datatype
  assert_eq(datatype.compound_members[1].datatype.size, 8)
  assert_eq(datatype.compound_members[2].datatype.size, 12)
  let records = match compacted.read_dataset("/records").values {
    Structured(values) => values
    _ => abort("expected compacted nested reference records")
  }
  let first = match records[0] {
    Compound(fields) => fields
    _ => abort("expected a compacted nested reference compound")
  }
  match first[1].value {
    Reference(bytes) => {
      assert_eq(bytes.length(), 8)
      assert_true(compacted.resolve_object_reference(bytes) is Some(_))
    }
    _ => abort("expected an eight-byte nested object reference")
  }
  match first[2].value {
    Reference(bytes) => {
      assert_eq(bytes.length(), 12)
      assert_true(compacted.resolve_region_reference(bytes) is Some(_))
    }
    _ => abort("expected a twelve-byte nested region reference")
  }
}

///|
test "compaction preserves external raw storage" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/external_storage.h5"),
  )
  let compacted = original.compact() catch {
    error => fail("compact external storage: " + error.message())
  }
  let resolver = Hdf5Resolver::new(compacted)
  resolver.add_source(
    "external_storage_0.bin",
    @fs.read_file_to_bytes("testdata/external_storage_0.bin"),
  )
  resolver.add_source(
    "external_storage_1.bin",
    @fs.read_file_to_bytes("testdata/external_storage_1.bin"),
  )
  resolver.add_source(
    "external_storage_offset.bin",
    @fs.read_file_to_bytes("testdata/external_storage_offset.bin"),
  )
  resolver.add_source(
    "external_storage_unaligned_0.bin",
    @fs.read_file_to_bytes("testdata/external_storage_unaligned_0.bin"),
  )
  resolver.add_source(
    "external_storage_unaligned_1.bin",
    @fs.read_file_to_bytes("testdata/external_storage_unaligned_1.bin"),
  )
  assert_eq(integer_values(resolver.read_dataset("/multi")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L,
  ])
  assert_eq(integer_values(resolver.read_dataset("/offset")), [
    101L, 102L, 103L, 104L,
  ])
  assert_eq(integer_values(resolver.read_dataset("/unaligned")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L,
  ])

  let original_32 = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/external_storage_32.h5"),
  )
  let compacted_32 = original_32.compact() catch {
    error => fail("compact four-byte external storage: " + error.message())
  }
  let resolver_32 = Hdf5Resolver::new(compacted_32)
  resolver_32.add_source(
    "external_storage_32.bin",
    @fs.read_file_to_bytes("testdata/external_storage_32.bin"),
  )
  assert_eq(integer_values(resolver_32.read_dataset("/legacy")), [7L, 8L, 9L])
}

///|
test "compaction re-encodes multiple custom-filtered datasets" {
  let writer = Hdf5Writer::new()
  let custom : &Hdf5CustomFilter = { marker: 1, }
  writer.add_custom_filter(custom)
  writer.add_chunked_dataset(
    "/first",
    [8UL],
    [4U],
    Int32Values([1, 2, 3, 4, 5, 6, 7, 8]),
    filters=[Custom(42, [6U])],
  )
  writer.add_chunked_dataset(
    "/second",
    [8UL],
    [4U],
    Int32Values([8, 7, 6, 5, 4, 3, 2, 1]),
    filters=[Custom(42, [6U])],
  )
  let file = Hdf5File::parse(writer.encode()).with_custom_filter(custom)
  let compacted = Hdf5File::parse(
    file.compact() catch {
      error => fail("compact custom filters: " + error.message())
    },
  ).with_custom_filter(custom)
  assert_eq(integer_values(compacted.read_dataset("/first")), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
  ])
  assert_eq(integer_values(compacted.read_dataset("/second")), [
    8L, 7L, 6L, 5L, 4L, 3L, 2L, 1L,
  ])
}

///|
test "compaction preserves generic version-4 references and string layouts" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [4UL], Int32Values([0, 1, 2, 3]))
  writer.add_attribute("/target", "unit", [], Int32Values([7]))
  let reference_type = Datatype::write_version4_object_reference()
  writer.add_dataset(
    "/mixed",
    [4UL],
    StructuredValues(reference_type, [
      ObjectReference(Some("/target")),
      RegionReference(
        Some("/target"),
        RegionHyperslab([1UL], [2UL], [1UL], [1UL]),
      ),
      AttributeReference(Some("/target"), "unit"),
      ObjectReference(None),
    ]),
  )
  let ascii_string = {
    ..Datatype::write_fixed_string(8),
    string_padding: 0,
    string_charset: 0,
  }
  writer.add_dataset(
    "/ascii",
    [2UL],
    StructuredValues(ascii_string, [Text("left"), Text("right")]),
  )
  let original = Hdf5File::parse(writer.encode())
  let compacted = Hdf5File::parse(
    original.compact() catch {
      error => fail("compact generic references: " + error.message())
    },
  )
  let references = reference_value_bytes(compacted.read_dataset("/mixed"))
  assert_eq(references[0][0], b'\x02')
  assert_eq(references[1][0], b'\x03')
  assert_eq(references[2][0], b'\x04')
  assert_eq(
    compacted.resolve_object_reference(references[0]).unwrap().path,
    Some("/target"),
  )
  assert_eq(
    compacted.resolve_region_reference(references[1]).unwrap().path,
    Some("/target"),
  )
  assert_eq(
    compacted.resolve_attribute_reference(references[2]).unwrap().attribute_name,
    "unit",
  )
  assert_true(compacted.resolve_object_reference(references[3]) is None)
  let ascii_metadata = compacted.read_dataset_metadata("/ascii").datatype
  assert_eq(ascii_metadata.string_padding, 0)
  assert_eq(ascii_metadata.string_charset, 0)
  match compacted.read_dataset("/ascii").values {
    Strings(values) => assert_eq(values, ["left", "right"])
    _ => abort("expected compacted ASCII strings")
  }
}

///|
test "source-backed compaction bounds contiguous value reads" {
  let writer = Hdf5Writer::new()
  writer.set_user_block_content(b"streaming compaction")
  writer.add_dataset(
    "/keep",
    [300000UL],
    Int32Values(Array::makei(300000, index => index * 5 - 17)),
  )
  writer.add_compact_dataset("/small", [3UL], Int32Values([7, 8, 9]))
  writer.add_dataset(
    "/discard",
    [262144UL],
    Int32Values(Array::makei(262144, index => index)),
  )
  let edited = Hdf5File::parse(writer.encode()).delete_object("/discard")
  let source = CountingSource::{
    bytes: edited,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let file = Hdf5File::parse_source(sources[0])
  let sink = Hdf5MemorySink::new()
  let options : Hdf5CompactionOptions = {
    page_size: 4096,
    reserve_bytes: 8192,
    keep_user_block: true,
  }
  file.compact_to(sink, options~)
  let compacted = sink.to_bytes()
  assert_true(compacted.length() < edited.length())
  assert_true(source.largest_read <= 1048576)
  assert_true(source.reads > 1)

  let result = Hdf5File::parse(compacted)
  assert_eq(result.read_dataset_metadata("/keep").layout.kind(), Contiguous)
  assert_eq(result.read_dataset_metadata("/small").layout.kind(), Compact)
  assert_eq(integer_values(result.read_dataset("/keep"))[0], -17L)
  assert_eq(integer_values(result.read_dataset("/keep"))[299999], 1499978L)
  assert_eq(integer_values(result.read_dataset("/small")), [7L, 8L, 9L])
  assert_false(result.exists("/discard"))
  assert_eq(compacted[0], b's')
  let info = result.file_space_info().unwrap()
  assert_true(info.strategy == Paged)
  assert_eq(info.page_size, 4096UL)
}

///|
test "source-backed compaction streams references vlen and SZIP chunks" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [3UL], Int32Values([10, 20, 30]))
  writer.add_dataset(
    "/refs",
    [3UL],
    ObjectReferenceValues([Some("/target"), Some("/names"), None]),
  )
  writer.add_dataset(
    "/names",
    [3UL],
    VariableStringValues(["alpha", "beta", "gamma"]),
  )
  writer.add_chunked_dataset(
    "/szip",
    [6UL, 8UL],
    [3U, 8U],
    Int32Values(Array::makei(48, index => index * 7 - 100)),
    filters=[Szip(NearestNeighbor, 8)],
  )
  let original = writer.encode()
  let source = CountingSource::{
    bytes: original,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let sink = Hdf5MemorySink::new()
  Hdf5File::parse_source(sources[0]).compact_to(sink)
  let compacted = Hdf5File::parse(sink.to_bytes())
  assert_true(source.largest_read < original.length())
  assert_eq(integer_values(compacted.read_dataset("/target")), [10L, 20L, 30L])
  let references = reference_value_bytes(compacted.read_dataset("/refs"))
  assert_eq(
    compacted.resolve_object_reference(references[0]).unwrap().path,
    Some("/target"),
  )
  assert_eq(
    compacted.resolve_object_reference(references[1]).unwrap().path,
    Some("/names"),
  )
  assert_true(compacted.resolve_object_reference(references[2]) is None)
  match compacted.read_dataset("/names").values {
    Strings(values) => assert_eq(values, ["alpha", "beta", "gamma"])
    _ => abort("expected streamed variable-length strings")
  }
  assert_eq(
    integer_values(compacted.read_dataset("/szip")),
    Array::makei(48, index => (index * 7 - 100).to_int64()),
  )
}

///|
test "source-backed compaction reads version-1 symbol tables" {
  let bytes = @fs.read_file_to_bytes("testdata/basic_v0.h5")
  let source = CountingSource::{
    bytes,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let sink = Hdf5MemorySink::new()
  Hdf5File::parse_source(sources[0]).compact_to(sink) catch {
    error => fail("compact version-1 symbol table: " + error.message())
  }
  let compacted = Hdf5File::parse(sink.to_bytes())
  assert_eq(
    integer_values(compacted.read_dataset("/group/values")).length(),
    10,
  )
  assert_eq(compacted.attributes("/group")[0].name, "answer")
}

///|
test "source-backed compaction preserves variable-length fills" {
  let bytes = @fs.read_file_to_bytes("testdata/vlen_fills.h5")
  let source = CountingSource::{
    bytes,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let sink = Hdf5MemorySink::new()
  Hdf5File::parse_source(sources[0]).compact_to(sink) catch {
    error => fail("compact variable-length fills: " + error.message())
  }
  let compacted = Hdf5File::parse(sink.to_bytes())
  assert_eq(string_values(compacted.read_dataset("/contiguous")), [
    "missing", "missing", "missing", "missing",
  ])
  assert_eq(string_values(compacted.read_dataset("/chunked")), [
    "first", "fallback", "fallback", "fallback", "fallback", "last",
  ])
  assert_eq(string_values(compacted.read_dataset("/extensible")), [
    "grow", "grow", "grow", "grow", "grow",
  ])
}

///|
test "source-backed compaction preserves external raw storage" {
  let bytes = @fs.read_file_to_bytes("testdata/external_storage.h5")
  let source = CountingSource::{
    bytes,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let sink = Hdf5MemorySink::new()
  Hdf5File::parse_source(sources[0]).compact_to(sink) catch {
    error => fail("compact external storage: " + error.message())
  }
  let resolver = Hdf5Resolver::new(sink.to_bytes())
  for index in 0..<2 {
    resolver.add_source(
      "external_storage_" + index.to_string() + ".bin",
      @fs.read_file_to_bytes(
        "testdata/external_storage_" + index.to_string() + ".bin",
      ),
    )
  }
  resolver.add_source(
    "external_storage_offset.bin",
    @fs.read_file_to_bytes("testdata/external_storage_offset.bin"),
  )
  assert_eq(integer_values(resolver.read_dataset("/multi")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L,
  ])
  assert_eq(integer_values(resolver.read_dataset("/offset")), [
    101L, 102L, 103L, 104L,
  ])
}

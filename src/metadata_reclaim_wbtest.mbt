///|
test "dense group compaction releases previous heap and indexes" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_group("/many")
  for index in 0..<10 {
    writer.add_dataset(
      "/many/value_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  let file = Hdf5File::parse(writer.encode())
  let header = file.object_header_at(file.resolve("/many").address)
  let dense = file.dense_link_storage_sections(header)
  assert_true(!dense.is_empty())
  let mut bytes = file.bytes
  for index in 0..<3 {
    let current = Hdf5File::parse(bytes)
    bytes = current.delete_link("/many", "value_" + index.to_string())
  }
  let edited = Hdf5File::parse(bytes)
  let links = edited.links(
    edited.object_header_at(edited.resolve("/many").address),
  )
  assert_eq(links.length(), 7)
  for section in dense {
    assert_true(free_sections_contain(edited, section.address, section.size))
  }
}

///|
test "dense attribute compaction releases previous heap and indexes" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/dense", [1UL], Int32Values([0]))
  for index in 0..<10 {
    writer.add_attribute(
      "/dense",
      "attr_" + index.to_string(),
      [1UL],
      Int32Values([index]),
    )
  }
  let file = Hdf5File::parse(writer.encode())
  let header = file.object_header_at(file.resolve("/dense").address)
  let dense = file.dense_attribute_storage_sections(header)
  assert_true(!dense.is_empty())
  let mut bytes = file.bytes
  for index in 0..<3 {
    let current = Hdf5File::parse(bytes)
    bytes = current.delete_attribute("/dense", "attr_" + index.to_string())
  }
  let edited = Hdf5File::parse(bytes)
  assert_eq(edited.attributes("/dense").length(), 7)
  for section in dense {
    assert_true(free_sections_contain(edited, section.address, section.size))
  }
}

///|
test "deleted datasets release fixed extensible and v2 chunk indexes" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_chunked_dataset(
    "/fixed",
    [16UL, 16UL],
    [4U, 4U],
    Int32Values(Array::make(256, 1)),
  )
  writer.add_extensible_dataset(
    "/extensible",
    [4UL],
    [None],
    [2U],
    Int32Values([1, 2, 3, 4]),
  )
  writer.add_extensible_dataset(
    "/btree",
    [2UL, 2UL],
    [None, None],
    [2U, 2U],
    Int32Values([1, 2, 3, 4]),
  )
  for path in ["/fixed", "/extensible", "/btree"] {
    let file = Hdf5File::parse(writer.encode())
    let metadata = file.read_dataset_metadata(path)
    match metadata.layout.chunk_index {
      FixedArray(_) | ExtensibleArray(_) | BTreeV2(_) => ()
      _ => fail(path + " did not use an indexed chunk layout")
    }
    let node = file.resolve(path)
    let sections = file.object_metadata_storage_sections(
      node.address,
      file.object_header_at(node.address),
    )
    let edited = Hdf5File::parse(file.delete_object(path))
    assert_true(!edited.exists(path))
    for section in sections {
      assert_true(free_sections_contain(edited, section.address, section.size))
    }
  }
}

///|
test "v1 chunk B-tree storage extents are enumerable" {
  let file = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/interop_earliest.h5"),
  )
  let metadata = file.read_dataset_metadata("/data/chunked_sparse")
  assert_true(metadata.layout.chunk_index is BTreeV1)
  let sections = file.chunk_index_storage_sections(metadata)
  assert_true(!sections.is_empty())
  let file_size = file.bytes.length().to_uint64()
  for section in sections {
    assert_true(section.address < file_size)
    assert_true(section.size <= file_size - section.address)
  }
}

///|
test "vlen fill values participate in heap reachability" {
  let file = Hdf5File::parse(@fs.read_file_to_bytes("testdata/vlen_fills.h5"))
  let node = file.resolve("/chunked")
  let header = file.object_header_at(node.address)
  let metadata = file.read_dataset_metadata("/chunked")
  let (enabled, fill) = dataset_fill_value_info(header, metadata.datatype)
  assert_true(enabled && fill.length() > 0)
  let refs : Array[UInt64] = []
  file.object_global_heap_refs(header, refs)
  assert_true(!refs.is_empty())
  let fill_refs : Array[UInt64] = []
  file.collect_value_heap_refs(metadata.datatype, fill, 0, fill_refs, 0)
  assert_true(fill_refs.all(address => refs.contains(address)))
}

///|
test "deleting a group reclaims descendant metadata and vlen heaps" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_group("/group")
  writer.add_dataset(
    "/group/names",
    [2UL],
    VariableStringValues(["alpha", "月亮"]),
  )
  writer.add_dataset("/group/keep", [4UL], Int32Values([1, 2, 3, 4]))
  let file = Hdf5File::parse(writer.encode())
  let names = file.resolve("/group/names")
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(names.address), heap_refs)
  assert_true(!heap_refs.is_empty())
  let metadata : Array[Hdf5FreeSection] = []
  for path in ["/group", "/group/names", "/group/keep"] {
    let node = file.resolve(path)
    metadata_add_regions(
      metadata,
      file.object_metadata_storage_sections(
        node.address,
        file.object_header_at(node.address),
      ),
    )
  }
  let raw_free = raw_allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_object("/group"))
  assert_true(!edited.exists("/group"))
  assert_eq(raw_allocation_free_total(edited), raw_free)
  for section in metadata {
    assert_true(free_sections_contain(edited, section.address, section.size))
  }
  for address in heap_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(free_sections_contain(edited, section.address, section.size))
  }
}

///|
test "deleting a vlen attribute reclaims its former global heap" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/values", [1UL], Int32Values([7]))
  writer.add_attribute(
    "/values",
    "names",
    [2UL],
    VariableStringValues(["old-alpha", "旧值"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let header = file.object_header_at(file.resolve("/values").address)
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(header, heap_refs)
  assert_true(!heap_refs.is_empty())
  let edited = Hdf5File::parse(file.delete_attribute("/values", "names"))
  assert_eq(edited.attributes("/values").length(), 0)
  for address in heap_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(free_sections_contain(edited, section.address, section.size))
  }
  assert_eq(integer_values(edited.read_dataset("/values")), [7L])
}

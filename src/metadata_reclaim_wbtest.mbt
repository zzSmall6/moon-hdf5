///|
fn metadata_section_reuses_released_storage(
  released : Array[Hdf5FreeSection],
  section : Hdf5FreeSection,
) -> Bool {
  released.any(old => {
    old.address <= section.address &&
    section.address + section.size <= old.address + old.size
  })
}

///|
test "dense group compaction reclaims previous heap and indexes" {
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
  let edited_header = edited.object_header_at(edited.resolve("/many").address)
  let rewritten = edited.dense_link_storage_sections(edited_header)
  if !rewritten.is_empty() {
    for section in rewritten {
      assert_true(metadata_section_reuses_released_storage(dense, section))
    }
  }
}

///|
test "dense attribute compaction reclaims previous heap and indexes" {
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
  let edited_header = edited.object_header_at(edited.resolve("/dense").address)
  let rewritten = edited.dense_attribute_storage_sections(edited_header)
  if !rewritten.is_empty() {
    for section in rewritten {
      assert_true(metadata_section_reuses_released_storage(dense, section))
    }
  }
}

///|
test "repeated dense group edits reuse metadata in place" {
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
  let original = file.dense_link_storage_sections(
    file.object_header_at(file.resolve("/many").address),
  )
  assert_true(!original.is_empty())
  let mut bytes = file.bytes
  let mut stable_length = -1
  for index in 0..<4 {
    let current = Hdf5File::parse(bytes)
    let old_name = if index == 0 {
      "value_0"
    } else {
      "renamed" + (index - 1).to_string()
    }
    bytes = current.rename_link(
      "/many",
      old_name,
      "renamed" + index.to_string(),
    )
    let edited = Hdf5File::parse(bytes)
    let header = edited.object_header_at(edited.resolve("/many").address)
    let rewritten = edited.dense_link_storage_sections(header)
    assert_true(!rewritten.is_empty())
    for section in rewritten {
      assert_true(metadata_section_reuses_released_storage(original, section))
    }
    if stable_length < 0 {
      stable_length = edited.bytes.length()
    } else {
      assert_eq(edited.bytes.length(), stable_length)
    }
  }
}

///|
test "repeated dense attribute edits reuse metadata in place" {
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
  let original = file.dense_attribute_storage_sections(
    file.object_header_at(file.resolve("/dense").address),
  )
  assert_true(!original.is_empty())
  let mut bytes = file.bytes
  let mut stable_length = -1
  for index in 0..<4 {
    let current = Hdf5File::parse(bytes)
    let old_name = if index == 0 {
      "attr_0"
    } else {
      "attr_x" + (index - 1).to_string()
    }
    bytes = current.rename_attribute(
      "/dense",
      old_name,
      "attr_x" + index.to_string(),
    )
    let edited = Hdf5File::parse(bytes)
    let header = edited.object_header_at(edited.resolve("/dense").address)
    let rewritten = edited.dense_attribute_storage_sections(header)
    assert_true(!rewritten.is_empty())
    for section in rewritten {
      assert_true(metadata_section_reuses_released_storage(original, section))
    }
    if stable_length < 0 {
      stable_length = edited.bytes.length()
    } else {
      assert_eq(edited.bytes.length(), stable_length)
    }
  }
}

///|
test "paged files reuse dense metadata in place" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_page_size(4096)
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
  assert_true(file.file_space_info().unwrap().strategy == Paged)
  let original = file.dense_attribute_storage_sections(
    file.object_header_at(file.resolve("/dense").address),
  )
  assert_true(!original.is_empty())
  let mut bytes = file.bytes
  let mut stable_length = -1
  for index in 0..<3 {
    let current = Hdf5File::parse(bytes)
    let old_name = if index == 0 {
      "attr_0"
    } else {
      "attr_p" + (index - 1).to_string()
    }
    bytes = current.rename_attribute(
      "/dense",
      old_name,
      "attr_p" + index.to_string(),
    )
    let edited = Hdf5File::parse(bytes)
    let header = edited.object_header_at(edited.resolve("/dense").address)
    let rewritten = edited.dense_attribute_storage_sections(header)
    assert_true(!rewritten.is_empty())
    for section in rewritten {
      assert_true(metadata_section_reuses_released_storage(original, section))
    }
    if stable_length < 0 {
      stable_length = edited.bytes.length()
    } else {
      assert_eq(edited.bytes.length(), stable_length)
    }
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
  let names_raw = file.read_dataset_metadata("/group/names").layout.data_size
  let keep_raw = file.read_dataset_metadata("/group/keep").layout.data_size
  let edited = Hdf5File::parse(file.delete_object("/group"))
  assert_true(!edited.exists("/group"))
  assert_eq(raw_allocation_free_total(edited), raw_free + names_raw + keep_raw)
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

///|
test "global heap section rejects addresses outside the file" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/values", [1UL], Int32Values([7]))
  let bytes = writer.encode()
  for file in [Hdf5File::parse(bytes), Hdf5File::parse_source(bytes)] {
    let error = try {
      file.global_heap_collection_section(
        file.superblock.end_of_file_address + 8UL,
      )
      |> ignore
      None
    } catch {
      error => Some(error)
    }
    assert_true(error is Some(InvalidField(_)))
  }
}

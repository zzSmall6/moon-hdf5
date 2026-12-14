///|
test "deleting fixed-width datasets returns contiguous and chunk raw space" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_group("/edits")
  writer.add_dataset("/contiguous", [256UL], Int32Values(Array::make(256, 1)))
  writer.add_chunked_dataset(
    "/chunked",
    [16UL, 16UL],
    [4U, 4U],
    Int32Values(Array::make(256, 2)),
    filters=[Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let contiguous_node = file.resolve("/contiguous")
  let contiguous_header = file.object_header_at(contiguous_node.address)
  let contiguous_metadata = file.object_metadata_storage_sections(
    contiguous_node.address,
    contiguous_header,
  )
  let contiguous = file.read_dataset_metadata("/contiguous").layout.data_size
  let chunked = patch_space_stored(file, "/chunked")
  let chunked_node = file.resolve("/chunked")
  let chunked_header = file.object_header_at(chunked_node.address)
  let chunked_metadata = file.object_metadata_storage_sections(
    chunked_node.address,
    chunked_header,
  )
  let after_contiguous = Hdf5File::parse(file.delete_object("/contiguous"))
  assert_eq(raw_allocation_free_total(after_contiguous), free + contiguous)
  assert_true(metadata_allocation_free_total(after_contiguous) > metadata_free)
  for section in contiguous_metadata {
    assert_true(
      free_sections_contain(after_contiguous, section.address, section.size),
    )
  }
  assert_true(
    try {
      after_contiguous.resolve("/contiguous") |> ignore
      false
    } catch {
      _ => true
    },
  )
  let after_chunked = Hdf5File::parse(
    after_contiguous.delete_object("/chunked"),
  )
  assert_eq(
    raw_allocation_free_total(after_chunked),
    free + contiguous + chunked,
  )
  for section in chunked_metadata {
    assert_true(
      free_sections_contain(after_chunked, section.address, section.size),
    )
  }
  let reopened = Hdf5File::parse(after_chunked.add_group("/edits", "new"))
  assert_eq(raw_allocation_free_total(reopened), free + contiguous + chunked)
}

///|
test "deleting a group reclaims descendant raw storage except aliases" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(65536)
  writer.add_group("/tree")
  writer.add_group("/tree/nested")
  writer.add_dataset(
    "/tree/nested/drop",
    [128UL],
    Int32Values(Array::make(128, 7)),
  )
  writer.add_chunked_dataset(
    "/tree/chunked",
    [16UL, 16UL],
    [4U, 4U],
    Int32Values(Array::make(256, 9)),
  )
  writer.add_dataset("/tree/kept", [64UL], Int32Values(Array::make(64, 11)))
  writer.add_hard_link("/", "keep_alias", "/tree/kept")
  let file = Hdf5File::parse(writer.encode())
  let drop = file.read_dataset_metadata("/tree/nested/drop").layout.data_size
  let chunked = patch_space_stored(file, "/tree/chunked")
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_object("/tree"))
  assert_eq(raw_allocation_free_total(edited), free + drop + chunked)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
  assert_true(!edited.exists("/tree"))
  assert_eq(
    integer_values(edited.read_dataset("/keep_alias")),
    Array::make(64, 11L),
  )
}

///|
test "deleting a hard link keeps the target and does not reclaim storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(8192)
  writer.add_group("/edits")
  writer.add_dataset("/values", [8UL], Int32Values([1, 2, 3, 4, 5, 6, 7, 8]))
  let file = Hdf5File::parse(
    Hdf5File::parse(writer.encode()).add_hard_link("/edits", "alias", "/values"),
  )
  let free = allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_link("/", "values"))
  assert_eq(allocation_free_total(edited), free)
  assert_eq(integer_values(edited.read_dataset("/edits/alias")), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
  ])
}

///|
test "references and variable-length values protect deleted raw storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset("/names", [2UL], VariableStringValues(["alpha", "月亮"]))
  writer.add_dataset(
    "/refs",
    [1UL],
    StructuredValues(Datatype::write_object_reference(), [
      ObjectReference(Some("/target")),
    ]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let names = file.resolve("/names")
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(names.address), heap_refs)
  assert_true(!heap_refs.is_empty())
  let after_names = Hdf5File::parse(file.delete_object("/names"))
  assert_eq(raw_allocation_free_total(after_names), free)
  assert_true(metadata_allocation_free_total(after_names) > metadata_free)
  for address in heap_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(
      free_sections_contain(after_names, section.address, section.size),
    )
  }
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(after_target), free)
  assert_true(metadata_allocation_free_total(after_target) > metadata_free)
}

///|
test "deleting an implicit chunk index returns its maximum-grid storage" {
  let file = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/implicit_space.h5"),
  )
  let info = match file.file_space_info() {
    Some(info) => info
    None => fail("expected persisted file-space information")
  }
  assert_true(info.persistent)
  let metadata = file.read_dataset_metadata("/implicit/deleted")
  assert_true(metadata.layout.chunk_index is Implicit)
  let address = metadata.layout.data_address
  let storage_size = 216UL
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_object("/implicit/deleted"))
  assert_eq(raw_allocation_free_total(edited), free + storage_size)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
  assert_true(!edited.exists("/implicit/deleted"))
  assert_true(
    edited
    .free_space_managers()
    .any(manager => {
      manager.sections.any(section => {
        section.address <= address &&
        address + storage_size <= section.address + section.size
      })
    }),
  )
  assert_eq(integer_values(edited.read_dataset("/implicit/live")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L, 16L, 17L,
    18L, 19L, 20L, 21L, 22L, 23L,
  ])
  assert_eq(integer_values(edited.read_dataset("/keep")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L,
  ])
}

///|
test "deleting an extendible implicit index frees its maximum-grid span" {
  let file = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/implicit_space.h5"),
  )
  let metadata = file.read_dataset_metadata("/implicit/extendible")
  assert_true(metadata.layout.chunk_index is Implicit)
  assert_eq(metadata.dataspace.dimensions, [4UL, 6UL])
  assert_eq(metadata.dataspace.maximum_dimensions, [8UL, 12UL])
  let address = metadata.layout.data_address
  let storage_size = 384UL
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_object("/implicit/extendible"))
  assert_eq(raw_allocation_free_total(edited), free + storage_size)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
  assert_true(!edited.exists("/implicit/extendible"))
  assert_true(
    edited
    .free_space_managers()
    .any(manager => {
      manager.sections.any(section => {
        section.address <= address &&
        address + storage_size <= section.address + section.size
      })
    }),
  )
  assert_eq(integer_values(edited.read_dataset("/implicit/live")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L, 16L, 17L,
    18L, 19L, 20L, 21L, 22L, 23L,
  ])
}

///|
test "deletion rejects malformed overlap before returning a changed image" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(4096)
  writer.add_dataset("/values", [8UL], Int32Values(Array::make(8, 1)))
  let file = Hdf5File::parse(writer.encode())
  let layout = file.read_dataset_metadata("/values").layout
  let header = file.object_header_at(file.resolve("/values").address)
  let manager = file.free_space_managers()[0].sections[0]
  let output = file.bytes.to_fixedarray()
  patch_little_endian_uint(
    output,
    layout.data_address_offset,
    layout.data_address_width,
    manager.address,
    "overlap test",
  )
  let message = header.first(msg_data_layout).unwrap()
  patch_metadata_checksum_in_place(
    output,
    message.chunk_start,
    message.checksum_offset,
  )
  let corrupt = Hdf5File::parse(output.unsafe_reinterpret_as_bytes())
  assert_true(
    try {
      corrupt.delete_object("/values") |> ignore
      false
    } catch {
      InvalidField(message) => message.contains("overlaps recorded free space")
      _ => false
    },
  )
}

///|
test "object deletion removes every hard alias before reclaiming a payload once" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(8192)
  writer.add_group("/edits")
  writer.add_dataset("/values", [8UL], Int32Values(Array::make(8, 42)))
  let original = Hdf5File::parse(writer.encode())
  let aliased = Hdf5File::parse(
    original.add_hard_link("/edits", "alias", "/values"),
  )
  let free = raw_allocation_free_total(aliased)
  let metadata_free = metadata_allocation_free_total(aliased)
  let edited = Hdf5File::parse(aliased.delete_object("/values"))
  assert_true(!edited.exists("/values") && !edited.exists("/edits/alias"))
  assert_eq(raw_allocation_free_total(edited), free + 32UL)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
  assert_true(
    try {
      edited.delete_object("/values") |> ignore
      false
    } catch {
      _ => true
    },
  )
}

///|
test "vlen and group deletion reclaim metadata while references protect raw storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(8192)
  writer.add_group("/group")
  writer.add_dataset(
    "/group/names",
    [2UL],
    VariableStringValues(["alpha", "月亮"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let names = file.resolve("/group/names")
  let names_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(names.address), names_refs)
  assert_true(!names_refs.is_empty())
  let after_names = Hdf5File::parse(file.delete_object("/group/names"))
  assert_eq(raw_allocation_free_total(after_names), free)
  assert_true(metadata_allocation_free_total(after_names) > metadata_free)
  for address in names_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(
      free_sections_contain(after_names, section.address, section.size),
    )
  }
  let after_group = Hdf5File::parse(file.delete_object("/group"))
  assert_eq(raw_allocation_free_total(after_group), free)
  assert_true(metadata_allocation_free_total(after_group) > metadata_free)
  for address in names_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(
      free_sections_contain(after_group, section.address, section.size),
    )
  }
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(8192)
  writer.add_dataset("/values", [2UL], Int32Values([1, 2]))
  writer.add_attribute(
    "/",
    "reference",
    [1UL],
    ObjectReferenceValues([Some("/values")]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_object("/values"))
  assert_eq(raw_allocation_free_total(edited), free)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
}

///|
test "paged deletion coalesces chunk pages and promotes completed pages" {
  let file = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/free_space_chunks_page.h5"),
  )
  let info = file.file_space_info().unwrap()
  assert_true(info.strategy == Paged && info.persistent)
  let free = allocation_free_total(file)
  let chunk_records = relocation_chunk_records(file, "/chunked")
  let chunked = patch_space_stored(file, "/chunked")
  let filtered = patch_space_stored(file, "/filtered")
  let large = file.read_dataset_metadata("/large").layout
  let after_chunked = Hdf5File::parse(file.delete_object("/chunked"))
  assert_true(allocation_free_total(after_chunked) >= free + chunked)
  let chunk_managers = after_chunked.free_space_managers()
  for record in chunk_records {
    assert_true(
      chunk_managers.any(manager => {
        manager.sections.any(section => {
          section.address <= record.address &&
          record.address + record.size <= section.address + section.size
        })
      }),
    )
  }
  assert_true(
    chunk_managers.any(manager => {
      manager.sections.any(section => {
        section.section_type == 2 && section.size >= 4096UL
      })
    }),
  )
  let after_filtered = Hdf5File::parse(after_chunked.delete_object("/filtered"))
  assert_true(
    allocation_free_total(after_filtered) >= free + chunked + filtered,
  )
  let after_large = Hdf5File::parse(after_filtered.delete_object("/large"))
  assert_true(
    allocation_free_total(after_large) >=
    free + chunked + filtered + large.data_size,
  )
  assert_true(
    after_large
    .free_space_managers()
    .any(manager => {
      manager.sections.any(section => {
        section.section_type == 2 &&
        section.address <= large.data_address &&
        large.data_address + large.data_size <= section.address + section.size
      })
    }),
  )
  assert_eq(
    integer_values(after_large.read_dataset("/keep")),
    Array::makei(64, index => index.to_int64()),
  )
  let keep = file.read_dataset_metadata("/keep").layout
  let after_keep = Hdf5File::parse(after_large.delete_object("/keep"))
  assert_true(
    allocation_free_total(after_keep) >=
    free + chunked + filtered + large.data_size + keep.data_size,
  )
  assert_true(
    after_keep
    .free_space_managers()
    .any(manager => {
      manager.sections.any(section => {
        section.address <= keep.data_address &&
        keep.data_address + keep.data_size <= section.address + section.size
      })
    }),
  )
  let reopened = Hdf5File::parse(after_keep.add_group("/edits", "new"))
  assert_true(reopened.exists("/edits/new"))
}

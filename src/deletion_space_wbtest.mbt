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
test "vlen payloads are reclaimed while live references protect their targets" {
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
  let names_raw = file.read_dataset_metadata("/names").layout.data_size
  let names = file.resolve("/names")
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(names.address), heap_refs)
  assert_true(!heap_refs.is_empty())
  let after_names = Hdf5File::parse(file.delete_object("/names"))
  assert_eq(raw_allocation_free_total(after_names), free + names_raw)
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
  let names_raw = file.read_dataset_metadata("/group/names").layout.data_size
  let names = file.resolve("/group/names")
  let names_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(names.address), names_refs)
  assert_true(!names_refs.is_empty())
  let after_names = Hdf5File::parse(file.delete_object("/group/names"))
  assert_eq(raw_allocation_free_total(after_names), free + names_raw)
  assert_true(metadata_allocation_free_total(after_names) > metadata_free)
  for address in names_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(
      free_sections_contain(after_names, section.address, section.size),
    )
  }
  let after_group = Hdf5File::parse(file.delete_object("/group"))
  assert_eq(raw_allocation_free_total(after_group), free + names_raw)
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
  writer.add_dataset("/other", [2UL], Int32Values([3, 4]))
  writer.add_attribute(
    "/",
    "reference",
    [1UL],
    ObjectReferenceValues([Some("/values")]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let other_raw = file.read_dataset_metadata("/other").layout.data_size
  let edited = Hdf5File::parse(file.delete_object("/values"))
  assert_eq(raw_allocation_free_total(edited), free)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
  let after_other = Hdf5File::parse(file.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free + other_raw)
}

///|
test "unrelated vlen virtual and reference objects do not block raw reclaim" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [32UL], Int32Values(Array::make(32, 3)))
  writer.add_dataset("/keep", [2UL], Int32Values([4, 5]))
  writer.add_dataset("/names", [2UL], VariableStringValues(["alpha", "月亮"]))
  writer.add_dataset("/refs", [1UL], ObjectReferenceValues([Some("/keep")]))
  writer.add_virtual_dataset(
    "/virtual",
    [2UL],
    Datatype::write_integer(true, 4),
    [
      {
        source_file: ".",
        source_dataset: "/keep",
        source_selection: RegionAll,
        virtual_selection: RegionAll,
      },
    ],
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let target = file.read_dataset_metadata("/target").layout.data_size
  let names_node = file.resolve("/names")
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(
    file.object_header_at(names_node.address),
    heap_refs,
  )
  assert_true(!heap_refs.is_empty())
  let edited = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(edited), free + target)
  assert_true(!edited.exists("/target"))
  assert_eq(integer_values(edited.read_dataset("/keep")), [4L, 5L])
  edited.read_dataset("/names") |> ignore
  edited.read_dataset("/virtual") |> ignore
  for address in heap_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(!free_sections_contain(edited, section.address, section.size))
  }
}

///|
test "subtree deletion protects only referenced descendant raw storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(65536)
  writer.add_group("/tree")
  writer.add_dataset("/tree/drop", [32UL], Int32Values(Array::make(32, 7)))
  writer.add_dataset("/tree/kept", [16UL], Int32Values(Array::make(16, 9)))
  writer.add_dataset(
    "/refs",
    [1UL],
    ObjectReferenceValues([Some("/tree/kept")]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let metadata_free = metadata_allocation_free_total(file)
  let drop = file.read_dataset_metadata("/tree/drop").layout
  let kept = file.read_dataset_metadata("/tree/kept").layout
  let edited = Hdf5File::parse(file.delete_object("/tree"))
  assert_true(!edited.exists("/tree"))
  assert_eq(raw_allocation_free_total(edited), free + drop.data_size)
  assert_true(metadata_allocation_free_total(edited) > metadata_free)
  assert_true(!free_sections_contain(edited, kept.data_address, kept.data_size))
  assert_true(edited.exists("/refs"))
}

///|
test "version-4 region reference deletion reclaims raw values and indirect heaps" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(65536)
  writer.add_dataset("/target", [2UL], Int64Values([1L, 2L]))
  let region_type = Datatype::write_version4_region_reference()
  writer.add_dataset(
    "/refs",
    [2UL],
    StructuredValues(region_type, [
      RegionReference(Some("/target"), RegionAll),
      RegionReference(None, RegionEmpty),
    ]),
  )
  let file = Hdf5File::parse(writer.encode())
  let node = file.resolve("/refs")
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(node.address), heap_refs)
  assert_true(!heap_refs.is_empty())
  let free = raw_allocation_free_total(file)
  let raw = file.read_dataset_metadata("/refs").layout.data_size
  let edited = Hdf5File::parse(file.delete_object("/refs"))
  assert_eq(raw_allocation_free_total(edited), free + raw)
  for address in heap_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(free_sections_contain(edited, section.address, section.size))
  }
  assert_eq(integer_values(edited.read_dataset("/target")), [1L, 2L])
}

///|
test "version-4 object references protect only targeted raw storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset("/other", [2UL], Int32Values([3, 4]))
  let object_type = Datatype::write_version4_object_reference()
  writer.add_dataset(
    "/refs",
    [2UL],
    StructuredValues(object_type, [
      ObjectReference(Some("/target")),
      ObjectReference(None),
    ]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let other = file.read_dataset_metadata("/other").layout.data_size
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(after_target), free)
  let after_other = Hdf5File::parse(file.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free + other)
  assert_eq(integer_values(after_target.read_dataset("/other")), [3L, 4L])
}

///|
test "legacy region references protect only targeted raw storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset("/other", [2UL], Int32Values([3, 4]))
  let region_type = Datatype::write_region_reference()
  writer.add_dataset(
    "/refs",
    [1UL],
    StructuredValues(region_type, [RegionReference(Some("/target"), RegionAll)]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let other = file.read_dataset_metadata("/other").layout.data_size
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(after_target), free)
  let after_other = Hdf5File::parse(file.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free + other)
  assert_eq(integer_values(after_target.read_dataset("/other")), [3L, 4L])
}

///|
test "version-4 attribute references protect targets and release owned heaps" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_attribute("/target", "unit", [], FixedStringValues(["m"], 1))
  writer.add_dataset("/holder", [1UL], Int32Values([5]))
  let attribute_type = Datatype::write_version4_attribute_reference()
  writer.add_attribute(
    "/holder",
    "ref",
    [1UL],
    StructuredValues(attribute_type, [
      AttributeReference(Some("/target"), "unit"),
    ]),
  )
  let file = Hdf5File::parse(writer.encode())
  let holder = file.resolve("/holder")
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(holder.address), heap_refs)
  assert_true(!heap_refs.is_empty())
  let free = raw_allocation_free_total(file)
  let target_raw = file.read_dataset_metadata("/target").layout.data_size
  let holder_raw = file.read_dataset_metadata("/holder").layout.data_size
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(after_target), free)
  let after_holder = Hdf5File::parse(file.delete_object("/holder"))
  assert_eq(raw_allocation_free_total(after_holder), free + holder_raw)
  for address in heap_refs {
    let section = file.global_heap_collection_section(address)
    assert_true(
      free_sections_contain(after_holder, section.address, section.size),
    )
  }
  assert_true(target_raw > 0UL)
}

///|
test "reference fill values protect targeted raw storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset(
    "/filled",
    [2UL],
    ObjectReferenceValues([None, None]),
    fill_value=ObjectReferenceValues([Some("/target")]),
  )
  let file = Hdf5File::parse(writer.encode())
  let free = raw_allocation_free_total(file)
  let edited = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(edited), free)
  assert_true(!edited.exists("/target"))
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

///|
test "chunked reference reachability scans sparse chunks" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset("/other", [2UL], Int32Values([3, 4]))
  let object_type = Datatype::write_version4_object_reference()
  writer.add_extensible_dataset(
    "/refs",
    [5UL],
    [None],
    [2U],
    StructuredValues(object_type, [
      ObjectReference(None),
      ObjectReference(None),
      ObjectReference(None),
      ObjectReference(None),
      ObjectReference(Some("/target")),
    ]),
  )
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  assert_true(
    file.read_dataset_metadata("/refs").layout.chunk_index is ExtensibleArray(_),
  )
  let free = raw_allocation_free_total(file)
  let other = file.read_dataset_metadata("/other").layout.data_size
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_true(after_target.exists("/refs"))
  assert_eq(raw_allocation_free_total(after_target), free)
  let after_other = Hdf5File::parse(after_target.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free + other)
  assert_true(!after_other.exists("/other"))
  let source = CountingSource::{
    bytes,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let source_file = Hdf5File::parse_source(sources[0])
  let targets = source_file.reachable_reference_targets()
  assert_true(targets.contains(file.resolve("/target").address))
  assert_true(source.largest_read <= 1048576)
}

///|
test "contiguous and compact reference reachability use bounded scans" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset("/other", [4UL], Int32Values([3, 4, 5, 6]))
  writer.add_compact_dataset(
    "/compact",
    [2UL],
    ObjectReferenceValues([Some("/target"), None]),
  )
  let refs : Array[String?] = Array::make(140000, None)
  refs[139999] = Some("/target")
  writer.add_dataset("/contiguous", [140000UL], ObjectReferenceValues(refs))
  writer.add_chunked_dataset(
    "/chunked_refs",
    [5UL],
    [2U],
    ObjectReferenceValues([None, None, None, None, Some("/target")]),
    filters=[Shuffle, Deflate(6)],
  )
  writer.add_extensible_dataset(
    "/extensible_refs",
    [5UL],
    [None],
    [2U],
    ObjectReferenceValues([None, None, None, None, Some("/target")]),
  )
  writer.add_extensible_dataset(
    "/btree_refs",
    [2UL, 2UL],
    [None, None],
    [1U, 1U],
    ObjectReferenceValues([None, None, None, Some("/target")]),
  )
  writer.add_chunked_dataset(
    "/names",
    [3UL],
    [2U],
    VariableStringValues(["alpha", "月亮", "gamma"]),
    filters=[Shuffle, Deflate(4)],
  )
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  assert_eq(file.read_dataset_metadata("/compact").layout.kind(), Compact)
  assert_eq(file.read_dataset_metadata("/contiguous").layout.kind(), Contiguous)
  let target = file.resolve("/target").address
  let targets = file.reachable_reference_targets()
  assert_true(targets.contains(target))
  assert_true(!targets.contains(file.resolve("/other").address))
  let source = CountingSource::{
    bytes,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let source_file = Hdf5File::parse_source(sources[0])
  let source_targets = source_file.reachable_reference_targets()
  assert_true(source_targets.contains(target))
  let names = source_file.resolve("/names")
  let heap_refs : Array[UInt64] = []
  source_file.object_global_heap_refs(
    source_file.object_header_at(names.address),
    heap_refs,
  )
  assert_true(!heap_refs.is_empty())
  assert_true(source.largest_read <= 1048576)
  let free = raw_allocation_free_total(file)
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(after_target), free)
  let other_raw = file.read_dataset_metadata("/other").layout.data_size
  let after_other = Hdf5File::parse(after_target.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free + other_raw)
}

///|
test "source chunk record collection matches bytes-backed records" {
  let fixtures = [
    "testdata/fixed_array.h5", "testdata/extensible_array.h5", "testdata/btree_v2.h5",
    "testdata/implicit_space.h5", "testdata/chunked_edge.h5", "testdata/free_space_chunks_page.h5",
    "testdata/filters_v1.h5", "testdata/filters_v2.h5",
  ]
  let mut compared = 0
  for fixture in fixtures {
    let bytes = @fs.read_file_to_bytes(fixture)
    let file = Hdf5File::parse(bytes)
    let source = CountingSource::{
      bytes,
      reads: 0,
      requested: 0UL,
      largest_read: 0,
    }
    let sources : Array[&Hdf5Source] = [source]
    for node in file.walk() {
      if node.kind != Dataset {
        continue
      }
      let header = file.object_header_at(node.address)
      if header.first(msg_external_data_files) is Some(_) {
        continue
      }
      let metadata = read_dataset_metadata(
        header,
        file.superblock.offset_size,
        file.superblock.length_size,
      )
      if metadata.layout.kind() != Chunked {
        continue
      }
      let filters = match header.first(msg_filter_pipeline) {
        Some(message) =>
          parse_filters(message, custom_filters=file.custom_filters)
        None => []
      }
      let expected = collect_raw_chunk_records(
        bytes,
        metadata.layout,
        metadata.dataspace,
        metadata.datatype,
        filters,
        file.superblock.offset_size,
        file.superblock.length_size,
        file.superblock.base_address,
      )
      let actual = collect_source_raw_chunk_records(
        sources[0],
        metadata.layout,
        metadata.dataspace,
        metadata.datatype,
        filters,
        file.superblock.offset_size,
        file.superblock.length_size,
        file.superblock.base_address,
      )
      let expected_allocated = expected.filter(record => {
        record.address != undefined_address
      })
      let actual_allocated = actual.filter(record => {
        record.address != undefined_address
      })
      assert_eq(actual_allocated.length(), expected_allocated.length())
      for index in 0..<expected_allocated.length() {
        assert_eq(
          actual_allocated[index].offsets,
          expected_allocated[index].offsets,
        )
        assert_eq(
          actual_allocated[index].address,
          expected_allocated[index].address,
        )
        assert_eq(actual_allocated[index].size, expected_allocated[index].size)
        assert_eq(actual_allocated[index].mask, expected_allocated[index].mask)
      }
      compared = compared + 1
    }
  }
  assert_true(compared > 0)
}

///|
test "same-file virtual references stream with bounded reads" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [32UL], Int32Values(Array::make(32, 3)))
  writer.add_dataset("/other", [4UL], Int32Values([4, 5, 6, 7]))
  let refs : Array[String?] = Array::make(140000, None)
  refs[139999] = Some("/target")
  writer.add_dataset("/source", [140000UL], ObjectReferenceValues(refs))
  writer.add_virtual_dataset(
    "/view",
    [140000UL],
    Datatype::write_object_reference(),
    [
      {
        source_file: ".",
        source_dataset: "/source",
        source_selection: RegionAll,
        virtual_selection: RegionAll,
      },
    ],
  )
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let target_address = file.resolve("/target").address
  let targets = file.reachable_reference_targets()
  assert_true(targets.contains(target_address))
  let view = file.resolve("/view")
  let view_header = file.object_header_at(view.address)
  let view_metadata = file.read_dataset_metadata("/view")
  let offsets : Array[Int32] = []
  let visit = fn(payload : Bytes, offset : Int32) -> Unit raise Hdf5Error {
    guard offset >= 0 else {
      raise InvalidField("virtual dataset element offset is negative")
    }
    payload.length() |> ignore
    offsets.push(offset)
  }
  assert_true(file.stream_dataset_elements(view_header, view_metadata, visit))
  assert_eq(offsets.length(), 140000)
  assert_eq(offsets[0], 0)
  let heap_refs : Array[UInt64] = []
  file.object_global_heap_refs(view_header, heap_refs)
  assert_true(heap_refs.is_empty())
  let source = CountingSource::{
    bytes,
    reads: 0,
    requested: 0UL,
    largest_read: 0,
  }
  let sources : Array[&Hdf5Source] = [source]
  let source_file = Hdf5File::parse_source(sources[0])
  let source_targets = source_file.reachable_reference_targets()
  assert_true(source_targets.contains(target_address))
  assert_true(source.largest_read <= 1048576)
  let free = raw_allocation_free_total(file)
  let after_target = Hdf5File::parse(file.delete_object("/target"))
  assert_eq(raw_allocation_free_total(after_target), free)
  assert_true(!after_target.exists("/target"))
  let other_raw = file.read_dataset_metadata("/other").layout.data_size
  let after_other = Hdf5File::parse(after_target.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free + other_raw)
}

///|
test "same-file virtual vlen values preserve global heap reachability" {
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/names",
    [3UL],
    VariableStringValues(["alpha", "月亮", "gamma"]),
  )
  writer.add_virtual_dataset("/view", [3UL], Datatype::write_vlen_string(), [
    {
      source_file: ".",
      source_dataset: "/names",
      source_selection: RegionAll,
      virtual_selection: RegionAll,
    },
  ])
  let file = Hdf5File::parse(writer.encode())
  let names_header = file.object_header_at(file.resolve("/names").address)
  let view_header = file.object_header_at(file.resolve("/view").address)
  let names_refs : Array[UInt64] = []
  file.object_global_heap_refs(names_header, names_refs)
  assert_true(!names_refs.is_empty())
  let view_refs : Array[UInt64] = []
  file.object_global_heap_refs(view_header, view_refs)
  assert_eq(view_refs, names_refs)
}

///|
test "cross-file virtual layouts retain conservative fallback" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(32768)
  writer.add_dataset("/target", [32UL], Int32Values(Array::make(32, 3)))
  writer.add_dataset("/other", [4UL], Int32Values([4, 5, 6, 7]))
  writer.add_dataset("/source", [1UL], ObjectReferenceValues([Some("/target")]))
  writer.add_virtual_dataset(
    "/view",
    [1UL],
    Datatype::write_object_reference(),
    [
      {
        source_file: "external.h5",
        source_dataset: "/source",
        source_selection: RegionAll,
        virtual_selection: RegionAll,
      },
    ],
  )
  let file = Hdf5File::parse(writer.encode())
  let view_header = file.object_header_at(file.resolve("/view").address)
  let view_metadata = file.read_dataset_metadata("/view")
  let visited : Array[Int32] = []
  let visit = fn(payload : Bytes, offset : Int32) -> Unit raise Hdf5Error {
    guard offset >= 0 else {
      raise InvalidField("virtual dataset element offset is negative")
    }
    payload.length() |> ignore
    visited.push(offset)
  }
  assert_true(!file.stream_dataset_elements(view_header, view_metadata, visit))
  assert_true(visited.is_empty())
  let error = try {
    file.reachable_reference_targets() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_true(error is Some(UnsupportedFeature(_)))
  let free = raw_allocation_free_total(file)
  let other_raw = file.read_dataset_metadata("/other").layout.data_size
  assert_true(other_raw > 0UL)
  let after_other = Hdf5File::parse(file.delete_object("/other"))
  assert_eq(raw_allocation_free_total(after_other), free)
}

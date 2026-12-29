///|
fn shared_message_section_covered(
  file : Hdf5File,
  target : Hdf5FreeSection,
) -> Bool raise Hdf5Error {
  for manager in file.free_space_managers() {
    for section in manager.sections {
      if section.address <= target.address &&
        target.address + target.size <= section.address + section.size {
        return true
      }
    }
  }
  false
}

///|
fn shared_message_values(
  file : Hdf5File,
  path : String,
) -> Array[Int64] raise Hdf5Error {
  match file.read_dataset(path).values {
    Integers(values) => values
    _ => raise InvalidField("expected integer dataset values")
  }
}

///|
fn shared_message_global_heap_addresses(file : Hdf5File) -> Array[UInt64] {
  let result : Array[UInt64] = []
  let bytes = file.bytes
  if bytes.length() < 4 {
    return result
  }
  let base = file.superblock.base_address
  for offset in 0..<(bytes.length() - 3) {
    if bytes.unsafe_get(offset) == b'G' &&
      bytes.unsafe_get(offset + 1) == b'C' &&
      bytes.unsafe_get(offset + 2) == b'O' &&
      bytes.unsafe_get(offset + 3) == b'L' {
      let absolute = offset.to_uint64()
      if absolute >= base {
        result.push(absolute - base)
      }
    }
  }
  result
}

///|
test "persistent SOHM indexes reclaim only after their last live message" {
  let bytes = @fs.read_file_to_bytes("testdata/shared_messages_persist.h5")
  let file = Hdf5File::parse(bytes)
  let initial = file.parse_shared_message_table_state().unwrap()
  assert_eq(initial.entries.length(), 5)
  assert_eq(initial.entries[0].index_type, 1)
  assert_eq(initial.entries[1].index_type, 1)
  assert_eq(initial.entries[2].index_type, 0)
  assert_eq(initial.entries[3].index_type, 0)
  assert_eq(initial.entries[4].message_count, 0)
  validate_shared_message_table_state(initial, file.superblock.offset_size)

  let datatype_storage = file.sohm_index_storage(initial.entries[0])
  let attribute_storage = file.sohm_index_storage(initial.entries[1])
  let fill_storage = file.sohm_index_storage(initial.entries[2])
  let filter_storage = file.sohm_index_storage(initial.entries[3])
  assert_true(!datatype_storage.sections.is_empty())
  assert_true(!attribute_storage.sections.is_empty())
  assert_true(!fill_storage.sections.is_empty())
  assert_true(!filter_storage.sections.is_empty())

  let after_dead = Hdf5File::parse(file.delete_object("/dead"))
  let dead_exists = try {
    after_dead.resolve("/dead") |> ignore
    true
  } catch {
    _ => false
  }
  assert_true(!dead_exists)
  assert_eq(shared_message_values(after_dead, "/keep/value"), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L,
  ])
  let after_dead_table = after_dead.parse_shared_message_table_state().unwrap()
  assert_true(after_dead_table.entries[0].message_count > 0)
  assert_true(after_dead_table.entries[1].message_count > 0)
  assert_true(after_dead_table.entries[2].message_count > 0)
  assert_eq(after_dead_table.entries[3].message_count, 0)
  assert_eq(
    after_dead_table.entries[3].index_address,
    heap_undefined_address(8),
  )
  assert_eq(after_dead_table.entries[3].heap_address, heap_undefined_address(8))
  for section in filter_storage.sections {
    assert_true(shared_message_section_covered(after_dead, section))
  }

  let after_dense_a = Hdf5File::parse(after_dead.delete_object("/dense_a"))
  let after_dense_a_table = after_dense_a
    .parse_shared_message_table_state()
    .unwrap()
  assert_true(after_dense_a_table.entries[1].message_count > 0)

  let after_dense_b = Hdf5File::parse(after_dense_a.delete_object("/dense_b"))
  let after_dense_b_table = after_dense_b
    .parse_shared_message_table_state()
    .unwrap()
  assert_eq(after_dense_b_table.entries[1].message_count, 0)
  assert_eq(after_dense_b_table.entries[1].index_type, 0)
  assert_eq(
    after_dense_b_table.entries[1].index_address,
    heap_undefined_address(8),
  )
  assert_eq(
    after_dense_b_table.entries[1].heap_address,
    heap_undefined_address(8),
  )
  for section in attribute_storage.sections {
    assert_true(shared_message_section_covered(after_dense_b, section))
  }

  let after_value = Hdf5File::parse(after_dense_b.delete_object("/keep/value"))
  let final_table = after_value.parse_shared_message_table_state().unwrap()
  validate_shared_message_table_state(final_table, 8)
  for index in 0..<5 {
    assert_eq(final_table.entries[index].message_count, 0)
    assert_eq(final_table.entries[index].index_type, 0)
    assert_eq(
      final_table.entries[index].index_address,
      heap_undefined_address(8),
    )
    assert_eq(
      final_table.entries[index].heap_address,
      heap_undefined_address(8),
    )
  }
  for section in datatype_storage.sections {
    assert_true(shared_message_section_covered(after_value, section))
  }
  for section in fill_storage.sections {
    assert_true(shared_message_section_covered(after_value, section))
  }
  assert_true(after_value.free_space_managers().length() >= 1)
}

///|
test "SOHM location-one targets and shared vlen heaps stay live until reclaimed" {
  let bytes = @fs.read_file_to_bytes("testdata/shared_messages_edges.h5")
  let file = Hdf5File::parse(bytes)
  let initial = file.parse_shared_message_table_state().unwrap()
  let datatype_storage = file.sohm_index_storage(initial.entries[0])
  let attribute_storage = file.sohm_index_storage(initial.entries[1])
  let fill_storage = file.sohm_index_storage(initial.entries[2])
  assert_eq(datatype_storage.in_oh_targets.length(), 2)
  assert_eq(attribute_storage.heap_ids.length(), 4)
  let unique_address = file.resolve("/unique").address
  assert_true(
    datatype_storage.in_oh_targets.all(target => {
      target.address == unique_address
    }),
  )
  let target_header = file.object_header_at(unique_address)
  let target_metadata = file.object_metadata_storage_sections(
    unique_address, target_header,
  )
  let global_heaps = shared_message_global_heap_addresses(file)
  assert_eq(global_heaps.length(), 2)

  let after_dead = Hdf5File::parse(file.delete_object("/dead"))
  let after_dead_table = after_dead.parse_shared_message_table_state().unwrap()
  assert_true(after_dead_table.entries[0].message_count > 0)
  assert_true(after_dead_table.entries[1].message_count > 0)
  let live_heap_refs = after_dead.reachable_global_heap_refs()
  let unreferenced_heaps = global_heaps.filter(address => {
    !live_heap_refs.contains(address)
  })
  assert_eq(unreferenced_heaps.length(), 1)
  for address in global_heaps {
    let section = after_dead.global_heap_collection_section(address)
    assert_true(!shared_message_section_covered(after_dead, section))
  }

  let after_unique = Hdf5File::parse(after_dead.delete_object("/unique"))
  let after_unique_table = after_unique
    .parse_shared_message_table_state()
    .unwrap()
  assert_true(after_unique_table.entries[0].message_count > 0)
  for section in target_metadata {
    assert_true(!shared_message_section_covered(after_unique, section))
  }

  let after_keep = Hdf5File::parse(after_unique.delete_object("/keep"))
  let after_keep_table = after_keep.parse_shared_message_table_state().unwrap()
  assert_eq(after_keep_table.entries[1].message_count, 0)
  assert_eq(after_keep_table.entries[1].index_type, 0)
  for section in attribute_storage.sections {
    assert_true(shared_message_section_covered(after_keep, section))
  }
  for address in global_heaps {
    let section = after_keep.global_heap_collection_section(address)
    assert_true(shared_message_section_covered(after_keep, section))
  }

  let after_common_a = Hdf5File::parse(after_keep.delete_object("/common0"))
  let after_common_a_table = after_common_a
    .parse_shared_message_table_state()
    .unwrap()
  assert_true(after_common_a_table.entries[0].message_count > 0)

  let final_file = Hdf5File::parse(after_common_a.delete_object("/common1"))
  let final_table = final_file.parse_shared_message_table_state().unwrap()
  validate_shared_message_table_state(final_table, 8)
  for index in 0..<5 {
    assert_eq(final_table.entries[index].message_count, 0)
    assert_eq(final_table.entries[index].index_type, 0)
    assert_eq(
      final_table.entries[index].index_address,
      heap_undefined_address(8),
    )
    assert_eq(
      final_table.entries[index].heap_address,
      heap_undefined_address(8),
    )
  }
  for section in datatype_storage.sections {
    assert_true(shared_message_section_covered(final_file, section))
  }
  for section in fill_storage.sections {
    assert_true(shared_message_section_covered(final_file, section))
  }
  for section in target_metadata {
    assert_true(shared_message_section_covered(final_file, section))
  }
}

///|
test "fractal heap internal free-space managers decode and validate" {
  let bytes = @fs.read_file_to_bytes("testdata/shared_messages_persist.h5")
  let file = Hdf5File::parse(bytes)
  let table = file.parse_shared_message_table_state().unwrap()
  let heap_address = table.entries[3].heap_address
  let heap = parse_fractal_heap(bytes, heap_address, 8, 8, 0UL)
  assert_true(heap.free_space_manager != heap_undefined_address(8))
  let sources : Array[&Hdf5Source] = [bytes]
  let header = parse_source_free_space_manager_header(
    sources[0],
    heap.free_space_manager,
    8,
    8,
    0UL,
    0,
  )
  assert_eq(header.client, 0)
  assert_eq(header.classes, 4)
  assert_eq(header.address_bits, 40)
  assert_true(header.serialized_sections > 0UL)
  assert_true(header.allocated_size > 0UL)
  let sections = verify_free_space_section_image(
    sources[0],
    header,
    8,
    0UL,
    0UL,
    heap.managed_space_size,
    fractal_heap_offset_size=Some(heap.managed_offset_size),
  )
  assert_true(!sections.is_empty())
  assert_eq(
    sections.fold(init=0UL, (total, section) => total + section.size),
    header.total_space,
  )
  let with_manager = fractal_heap_storage_sections_from_heap(
    sources[0],
    heap,
    8,
    8,
    0UL,
  )
  assert_true(with_manager.any(section => section.address == header.address))
  assert_true(
    with_manager.any(section => section.address == header.section_address),
  )
  let without_manager = fractal_heap_storage_sections_from_heap(
    sources[0],
    heap,
    8,
    8,
    0UL,
    include_free_space_manager=false,
  )
  assert_true(
    !without_manager.any(section => section.address == header.address),
  )
  assert_true(
    !without_manager.any(section => section.address == header.section_address),
  )

  let managers = file.free_space_managers()
  assert_true(!managers.is_empty())
  let client_error = try {
    parse_source_free_space_manager_header(
      sources[0],
      managers[0].address,
      8,
      8,
      0UL,
      0,
    )
    |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    client_error,
    Some(InvalidField("free-space manager client mismatch")),
  )

  let corrupted = bytes.to_array()
  let image_offset = address_to_offset(header.section_address, 0UL)
  corrupted[image_offset + 5] = corrupted[image_offset + 5] ^ b'\x01'
  let corrupt_bytes = Bytes::from_array(corrupted)
  let corrupt_sources : Array[&Hdf5Source] = [corrupt_bytes]
  let corrupt_header = parse_source_free_space_manager_header(
    corrupt_sources[0],
    heap.free_space_manager,
    8,
    8,
    0UL,
    0,
  )
  let checksum_error = try {
    verify_free_space_section_image(
      corrupt_sources[0],
      corrupt_header,
      8,
      0UL,
      0UL,
      heap.managed_space_size,
      fractal_heap_offset_size=Some(heap.managed_offset_size),
    )
    |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    checksum_error,
    Some(InvalidField("free-space sections checksum mismatch")),
  )
}

///|
test "shared message table validation rejects inconsistent entries" {
  let entry : SharedMessageTableEntry = {
    index_type: 0,
    message_types: 0x4000,
    minimum_size: 0U,
    list_max: 4,
    btree_min: 2,
    message_count: 0,
    index_address: heap_undefined_address(8),
    heap_address: heap_undefined_address(8),
  }
  let unknown = try {
    validate_shared_message_table_state(
      { address: 0UL, size: 0, entries: [entry], },
      8,
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    unknown,
    Some(
      UnsupportedFeature("shared-message table contains unknown message types"),
    ),
  )

  let overlapping = try {
    validate_shared_message_table_state(
      {
        address: 0UL,
        size: 0,
        entries: [
          { ..entry, message_types: 0x000A, },
          { ..entry, message_types: 0x0008, },
        ],
      },
      8,
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    overlapping,
    Some(InvalidField("shared-message indexes overlap message types")),
  )

  let empty_with_storage = try {
    validate_shared_message_table_state(
      {
        address: 0UL,
        size: 0,
        entries: [{ ..entry, message_types: 0x000A, index_address: 64UL, }],
      },
      8,
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    empty_with_storage,
    Some(InvalidField("empty shared-message index still owns storage")),
  )
}

///|
test "corrupt SOHM index aborts object deletion atomically" {
  let bytes = @fs.read_file_to_bytes("testdata/shared_messages_persist.h5")
  let file = Hdf5File::parse(bytes)
  let table = file.parse_shared_message_table_state().unwrap()
  let entry = table.entries[3]
  assert_eq(entry.index_type, 0)
  assert_true(entry.message_count > 0)
  let corrupted = bytes.to_array()
  let offset = address_to_offset(
    entry.index_address,
    file.superblock.base_address,
  )
  corrupted[offset + 4] = corrupted[offset + 4] ^ b'\x01'
  let corrupt_file = Hdf5File::parse(Bytes::from_array(corrupted))
  let error = try {
    corrupt_file.delete_object("/dead") |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(error, Some(InvalidField("SOHM list index checksum mismatch")))
}

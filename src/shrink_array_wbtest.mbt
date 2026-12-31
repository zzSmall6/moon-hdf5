///|
fn shrink_array_released_structure(
  source : Hdf5File,
  target : Hdf5File,
  path : String,
) -> Bool raise Hdf5Error {
  let source_metadata = source.read_dataset_metadata(path)
  let target_metadata = target.read_dataset_metadata(path)
  let old_sections = source.chunk_index_storage_sections(source_metadata)
  let new_sections = target.chunk_index_storage_sections(target_metadata)
  for section in old_sections {
    if section.address == source_metadata.layout.data_address &&
      section.address == target_metadata.layout.data_address {
      continue
    }
    let retained = new_sections.any(candidate => {
      candidate.address <= section.address &&
      section.address + section.size <= candidate.address + candidate.size
    })
    if !retained &&
      !free_sections_contain(target, section.address, section.size) {
      return false
    }
  }
  true
}

///|
test "aligned extensible-array shrink clears slots and regrowth uses fill values" {
  for filtered in [false, true] {
    for columns in [false, true] {
      let writer = Hdf5Writer::new()
      writer.set_file_space_reserve(16384)
      writer.set_user_block_content(b"array-shrink")
      let values = Array::makei(64, index => index + 1)
      let filters : Array[Hdf5WriteFilter] = if filtered {
        [Shuffle, Deflate(4)]
      } else {
        []
      }
      writer.add_extensible_dataset(
        "/data",
        [8UL, 8UL],
        [None, Some(8UL)],
        [2U, 2U],
        Int32Values(values),
        fill_value=Int32Values([-1]),
        filters~,
      )
      let file = Hdf5File::parse(writer.encode())
      let shape = if columns { [8UL, 4UL] } else { [4UL, 8UL] }
      let original = relocation_chunk_records(file, "/data")
      let mut released = 0UL
      for record in original {
        if record.offsets[0] >= shape[0] || record.offsets[1] >= shape[1] {
          released = released + record.size
        }
      }
      let shrunk = Hdf5File::parse(file.resize_dataset("/data", shape))
      assert_eq(allocation_free_total(shrunk), 16384UL + released)
      assert_true(shrink_array_released_structure(file, shrunk, "/data"))
      assert_eq(relocation_chunk_records(shrunk, "/data").length(), 8)
      let grown = Hdf5File::parse(shrunk.resize_dataset("/data", [8UL, 8UL]))
      let expected = values.map(value => value.to_int64())
      for row in 0..<8 {
        for column in 0..<8 {
          if row.to_uint64() >= shape[0] || column.to_uint64() >= shape[1] {
            expected[row * 8 + column] = -1L
          }
        }
      }
      assert_eq(integer_values(grown.read_dataset("/data")), expected)
      let patched = Hdf5File::parse(
        grown.patch_dataset_values("/data", Int32Values(values)),
      )
      assert_eq(
        integer_values(patched.read_dataset("/data")),
        values.map(value => value.to_int64()),
      )
    }
  }
}

///|
test "extensible arrays shrink to zero and reclaim index blocks" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  writer.add_extensible_dataset(
    "/data",
    [8UL, 8UL],
    [None, Some(8UL)],
    [2U, 2U],
    Int32Values(Array::make(64, 42)),
    fill_value=Int32Values([-1]),
    filters=[Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let before = read_extensible_array_header_info(
    file.bytes,
    file.read_dataset_metadata("/data").layout,
    8,
    8,
    file.superblock.base_address,
  )
  let empty = Hdf5File::parse(file.resize_dataset("/data", [0UL, 8UL]))
  assert_eq(
    raw_allocation_free_total(empty),
    16384UL + patch_space_stored(file, "/data"),
  )
  assert_true(
    metadata_allocation_free_total(empty) > metadata_allocation_free_total(file),
  )
  assert_true(shrink_array_released_structure(file, empty, "/data"))
  let after = read_extensible_array_header_info(
    empty.bytes,
    empty.read_dataset_metadata("/data").layout,
    8,
    8,
    empty.superblock.base_address,
  )
  assert_eq(after.maximum_set, 0UL)
  assert_true(before.data_block_count > 0UL)
  assert_eq(
    after.index_address,
    heap_undefined_address(empty.superblock.offset_size),
  )
  assert_eq(after.secondary_block_count, 0UL)
  assert_eq(after.secondary_block_size, 0UL)
  assert_eq(after.data_block_count, 0UL)
  assert_eq(after.data_block_size, 0UL)
  assert_eq(after.realized_elements, 0UL)
  let grown = Hdf5File::parse(empty.resize_dataset("/data", [8UL, 8UL]))
  assert_eq(integer_values(grown.read_dataset("/data")), Array::make(64, -1L))
  assert_eq(
    integer_values(
      Hdf5File::parse(
        grown.patch_dataset_values("/data", Int32Values(Array::make(64, 7))),
      ).read_dataset("/data"),
    ),
    Array::make(64, 7L),
  )
}

///|
test "sparse array shrink ignores empty slots and reuses removed storage" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(8192)
  let values = Array::make(128, -1)
  values[0] = 42
  values[100] = 7
  writer.add_extensible_dataset(
    "/data",
    [32UL, 4UL],
    [None, Some(4UL)],
    [2U, 2U],
    Int32Values(values),
    fill_value=Int32Values([-1]),
    filters=[Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let records = relocation_chunk_records(file, "/data")
  assert_eq(records.length(), 2)
  let shrunk = Hdf5File::parse(file.resize_dataset("/data", [16UL, 4UL]))
  assert_eq(relocation_chunk_records(shrunk, "/data").length(), 1)
  let mut released = 0UL
  for record in records {
    if record.offsets[0] >= 16UL {
      released = released + record.size
    }
  }
  assert_eq(raw_allocation_free_total(shrunk), 8192UL + released)
  assert_true(
    metadata_allocation_free_total(shrunk) >
    metadata_allocation_free_total(file),
  )
  assert_true(shrink_array_released_structure(file, shrunk, "/data"))
  let shrunk_info = read_extensible_array_header_info(
    shrunk.bytes,
    shrunk.read_dataset_metadata("/data").layout,
    8,
    8,
    shrunk.superblock.base_address,
  )
  assert_true(
    shrunk_info.index_address !=
    heap_undefined_address(shrunk.superblock.offset_size),
  )
  assert_eq(shrunk_info.maximum_set, 1UL)
  assert_eq(shrunk_info.data_block_count, 0UL)
  assert_eq(shrunk_info.data_block_size, 0UL)
  assert_eq(shrunk_info.realized_elements, 4UL)
  let grown = Hdf5File::parse(shrunk.resize_dataset("/data", [32UL, 4UL]))
  let expected = Array::make(128, -1L)
  expected[0] = 42L
  assert_eq(integer_values(grown.read_dataset("/data")), expected)
  let restored = Hdf5File::parse(
    grown.patch_dataset_values("/data", Int32Values(values)),
  )
  assert_eq(
    integer_values(restored.read_dataset("/data")),
    values.map(value => value.to_int64()),
  )
}

///|
test "empty extensible arrays reclaim and rebuild their index on shrink" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  writer.add_extensible_dataset(
    "/data",
    [8UL, 8UL],
    [None, Some(8UL)],
    [2U, 2U],
    Int32Values(Array::make(64, -1)),
    fill_value=Int32Values([-1]),
  )
  let file = Hdf5File::parse(writer.encode())
  let metadata = file.read_dataset_metadata("/data")
  assert_true(metadata.layout.chunk_index is ExtensibleArray(_))
  let before = read_extensible_array_header_info(
    file.bytes,
    metadata.layout,
    8,
    8,
    file.superblock.base_address,
  )
  assert_eq(before.maximum_set, 0UL)
  assert_true(
    before.index_address != heap_undefined_address(file.superblock.offset_size),
  )
  let shrunk = Hdf5File::parse(file.resize_dataset("/data", [4UL, 8UL]))
  assert_true(
    metadata_allocation_free_total(shrunk) >
    metadata_allocation_free_total(file),
  )
  assert_true(shrink_array_released_structure(file, shrunk, "/data"))
  let after = read_extensible_array_header_info(
    shrunk.bytes,
    shrunk.read_dataset_metadata("/data").layout,
    8,
    8,
    shrunk.superblock.base_address,
  )
  assert_eq(
    after.index_address,
    heap_undefined_address(shrunk.superblock.offset_size),
  )
  assert_eq(after.maximum_set, 0UL)
  assert_eq(after.data_block_count, 0UL)
  assert_eq(after.secondary_block_count, 0UL)
  assert_eq(after.realized_elements, 0UL)
  assert_eq(integer_values(shrunk.read_dataset("/data")), Array::make(32, -1L))
  let grown = Hdf5File::parse(shrunk.resize_dataset("/data", [8UL, 8UL]))
  assert_eq(integer_values(grown.read_dataset("/data")), Array::make(64, -1L))
  let patched = Hdf5File::parse(
    grown.patch_dataset_values("/data", Int32Values(Array::make(64, 7))),
  )
  assert_eq(integer_values(patched.read_dataset("/data")), Array::make(64, 7L))
}

///|
test "fixed arrays reclaim data blocks at zero and retain pages during partial shrink" {
  for filtered in [false, true] {
    let writer = Hdf5Writer::new()
    writer.set_file_space_reserve(16384)
    let filters : Array[Hdf5WriteFilter] = if filtered {
      [Shuffle, Deflate(4)]
    } else {
      []
    }
    writer.add_chunked_dataset(
      "/data",
      [8UL, 8UL],
      [2U, 2U],
      Int32Values(Array::makei(64, index => index)),
      fill_value=Int32Values([-1]),
      filters~,
    )
    let file = Hdf5File::parse(writer.encode())
    assert_true(
      file.read_dataset_metadata("/data").layout.chunk_index is FixedArray(_),
    )
    let original = relocation_chunk_records(file, "/data")
    assert_eq(original.length(), 16)
    let mut released = 0UL
    for record in original {
      if record.offsets[0] >= 4UL {
        released = released + record.size
      }
    }
    let partial = Hdf5File::parse(file.resize_dataset("/data", [4UL, 8UL]))
    assert_eq(raw_allocation_free_total(partial), 16384UL + released)
    assert_true(shrink_array_released_structure(file, partial, "/data"))
    let partial_header = partial.read_shrink_fixed_array_header(
      partial.read_dataset_metadata("/data").layout,
    )
    assert_true(
      partial_header.block_address !=
      heap_undefined_address(partial.superblock.offset_size),
    )
    assert_eq(
      integer_values(partial.read_dataset("/data")),
      Array::makei(32, index => index.to_int64()),
    )
    let empty = Hdf5File::parse(partial.resize_dataset("/data", [0UL, 8UL]))
    assert_eq(
      raw_allocation_free_total(empty),
      16384UL + patch_space_stored(file, "/data"),
    )
    assert_true(
      metadata_allocation_free_total(empty) >
      metadata_allocation_free_total(partial),
    )
    assert_true(shrink_array_released_structure(partial, empty, "/data"))
    let empty_header = empty.read_shrink_fixed_array_header(
      empty.read_dataset_metadata("/data").layout,
    )
    assert_eq(
      empty_header.block_address,
      heap_undefined_address(empty.superblock.offset_size),
    )
    assert_eq(integer_values(empty.read_dataset("/data")).length(), 0)
    let grown = Hdf5File::parse(empty.resize_dataset("/data", [8UL, 8UL]))
    assert_eq(integer_values(grown.read_dataset("/data")), Array::make(64, -1L))
    let patched = Hdf5File::parse(
      grown.patch_dataset_values("/data", Int32Values(Array::make(64, 42))),
    )
    assert_eq(
      integer_values(patched.read_dataset("/data")),
      Array::make(64, 42L),
    )
  }
}

///|
test "extensible-array super bitmap clears only removed child blocks" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  let values = Array::make(140000, -1)
  values[131060] = 123
  values[133108] = 456
  writer.add_extensible_dataset(
    "/data",
    [140000UL],
    [None],
    [1U],
    Int32Values(values),
    fill_value=Int32Values([-1]),
  )
  let file = Hdf5File::parse(writer.encode())
  let metadata = file.read_dataset_metadata("/data")
  assert_true(metadata.layout.chunk_index is ExtensibleArray(_))
  let before = read_extensible_array_header_info(
    file.bytes,
    metadata.layout,
    8,
    8,
    file.superblock.base_address,
  )
  assert_eq(before.data_block_count, 2UL)
  assert_eq(before.secondary_block_count, 1UL)
  assert_eq(relocation_chunk_records(file, "/data").length(), 2)
  let shrunk = Hdf5File::parse(file.resize_dataset("/data", [133108UL]))
  let shrunk_values = integer_values(shrunk.read_dataset("/data"))
  assert_eq(shrunk_values.length(), 133108)
  assert_eq(shrunk_values[131060], 123L)
  assert_eq(shrunk_values[132000], -1L)
  assert_eq(relocation_chunk_records(shrunk, "/data").length(), 1)
  assert_true(shrink_array_released_structure(file, shrunk, "/data"))
  let after = read_extensible_array_header_info(
    shrunk.bytes,
    shrunk.read_dataset_metadata("/data").layout,
    8,
    8,
    shrunk.superblock.base_address,
  )
  assert_eq(after.maximum_set, 131061UL)
  assert_eq(after.data_block_count, 1UL)
  assert_eq(after.secondary_block_count, 1UL)
  let grown = Hdf5File::parse(shrunk.resize_dataset("/data", [140000UL]))
  let grown_values = integer_values(grown.read_dataset("/data"))
  assert_eq(grown_values[131060], 123L)
  assert_eq(grown_values[133108], -1L)
  let patched_values = Array::make(140000, -1)
  patched_values[131060] = 77
  patched_values[133108] = 88
  let patched = Hdf5File::parse(
    grown.patch_dataset_values("/data", Int32Values(patched_values)),
  )
  let result = integer_values(patched.read_dataset("/data"))
  assert_eq(result[131060], 77L)
  assert_eq(result[133108], 88L)
}

///|
test "array reference files retain storage while partial shrinking reclaims whole chunks" {
  for references in [false, true] {
    let writer = Hdf5Writer::new()
    writer.set_file_space_reserve(8192)
    writer.add_extensible_dataset(
      "/data",
      [8UL, 4UL],
      [None, Some(4UL)],
      [2U, 2U],
      Int32Values(Array::make(32, 42)),
    )
    if references {
      writer.add_dataset("/refs", [1UL], ObjectReferenceValues([Some("/data")]))
    }
    let file = Hdf5File::parse(writer.encode())
    let shape = if references { [4UL, 4UL] } else { [5UL, 4UL] }
    let shrunk = Hdf5File::parse(file.resize_dataset("/data", shape))
    assert_eq(
      allocation_free_total(shrunk),
      if references {
        8192UL
      } else {
        8224UL
      },
    )
  }
}

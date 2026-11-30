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
test "extensible arrays shrink to zero without freeing index blocks" {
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
    allocation_free_total(empty),
    16384UL + patch_space_stored(file, "/data"),
  )
  let after = read_extensible_array_header_info(
    empty.bytes,
    empty.read_dataset_metadata("/data").layout,
    8,
    8,
    empty.superblock.base_address,
  )
  assert_eq(after.maximum_set, 0UL)
  assert_eq(after.data_block_count, before.data_block_count)
  assert_eq(after.realized_elements, before.realized_elements)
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
  assert_eq(allocation_free_total(shrunk), 8192UL + released)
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

///|
test "aligned v2 shrink removes records returns bytes and regrowth reads fills" {
  for filtered in [false, true] {
    let writer = Hdf5Writer::new()
    writer.set_file_space_reserve(16384)
    let filters : Array[Hdf5WriteFilter] = if filtered {
      [Shuffle, Deflate(4)]
    } else {
      []
    }
    writer.add_extensible_dataset(
      "/data",
      [4UL, 4UL],
      [None, None],
      [2U, 2U],
      Int32Values([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]),
      fill_value=Int32Values([-1]),
      filters~,
    )
    let original = Hdf5File::parse(writer.encode())
    let records = relocation_chunk_records(original, "/data")
    let mut released = 0UL
    for record in records {
      if record.offsets[0] >= 2UL {
        released = released + record.size
      }
    }
    let shrunk = Hdf5File::parse(original.resize_dataset("/data", [2UL, 4UL]))
    assert_eq(allocation_free_total(shrunk), 16384UL + released)
    assert_eq(relocation_chunk_records(shrunk, "/data").length(), 2)
    assert_eq(integer_values(shrunk.read_dataset("/data")), [
      1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
    ])
    let grown = Hdf5File::parse(shrunk.resize_dataset("/data", [4UL, 4UL]))
    assert_eq(integer_values(grown.read_dataset("/data")), [
      1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L,
    ])
    let patched = Hdf5File::parse(
      grown.patch_dataset_values("/data", Int32Values(Array::make(16, 42))),
    )
    assert_eq(
      integer_values(patched.read_dataset("/data")),
      Array::make(16, 42L),
    )
  }
}

///|
test "zero extent shrink leaves an empty valid tree and can grow again" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(8192)
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    Int32Values(Array::make(16, 42)),
    fill_value=Int32Values([-1]),
    filters=[Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let raw = patch_space_stored(file, "/data")
  let empty = Hdf5File::parse(file.resize_dataset("/data", [0UL, 4UL]))
  assert_eq(allocation_free_total(empty), 8192UL + raw)
  assert_eq(integer_values(empty.read_dataset("/data")).length(), 0)
  let grown = Hdf5File::parse(empty.resize_dataset("/data", [4UL, 4UL]))
  assert_eq(integer_values(grown.read_dataset("/data")), Array::make(16, -1L))
}

///|
test "unaligned shrink and reference files conservatively keep raw allocations" {
  for references in [false, true] {
    let writer = Hdf5Writer::new()
    writer.set_file_space_reserve(8192)
    writer.add_extensible_dataset(
      "/data",
      [4UL, 4UL],
      [None, None],
      [2U, 2U],
      Int32Values(Array::make(16, 42)),
    )
    if references {
      writer.add_dataset("/refs", [1UL], ObjectReferenceValues([Some("/data")]))
    }
    let file = Hdf5File::parse(writer.encode())
    let shrunk = Hdf5File::parse(
      file.resize_dataset(
        "/data",
        if references {
          [2UL, 4UL]
        } else {
          [3UL, 4UL]
        },
      ),
    )
    assert_eq(allocation_free_total(shrunk), 8192UL)
  }
}

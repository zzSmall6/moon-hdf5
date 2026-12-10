///|
fn resize_test_integers(dataset : Dataset) -> Array[Int64] raise Hdf5Error {
  match dataset.values {
    Integers(values) => values
    _ => raise InvalidField("expected integer dataset values")
  }
}

///|
fn resize_test_strings(dataset : Dataset) -> Array[String] raise Hdf5Error {
  match dataset.values {
    Strings(values) => values
    _ => raise InvalidField("expected string dataset values")
  }
}

///|
test "existing files resize extensible-array datasets without moving chunks" {
  let writer = Hdf5Writer::new()
  try {
    writer.add_extensible_dataset(
      "/series",
      [2UL],
      [None],
      [2U],
      Int64Values([1L, 2L]),
      fill_value=Int64Values([-1L]),
    )
    writer.add_attribute("/series", "unit", [], FixedStringValues(["items"], 8))
  } catch {
    error => abort("create: " + error.message())
  }
  let file = Hdf5File::parse(writer.encode())
  let resized = file.resize_dataset("/series", [6UL]) catch {
    error => abort("resize: " + error.message())
  }
  let grown = Hdf5File::parse(resized)
  let dataset = grown.read_dataset("/series") catch {
    error => abort("read: " + error.message())
  }
  assert_eq(dataset.dataspace.dimensions, [6UL])
  assert_eq(dataset.dataspace.maximum_dimensions, [0xFFFFFFFFFFFFFFFFUL])
  assert_true(dataset.layout.chunk_index is ExtensibleArray(_))
  assert_eq(resize_test_integers(dataset), [1L, 2L, -1L, -1L, -1L, -1L])
  assert_eq(grown.attributes("/series")[0].name, "unit")

  let shrunk = Hdf5File::parse(grown.resize_dataset("/series", [2UL])) catch {
    error => abort("shrink: " + error.message())
  }
  assert_eq(resize_test_integers(shrunk.read_dataset("/series")), [1L, 2L])
  let regrown = Hdf5File::parse(shrunk.resize_dataset("/series", [6UL])) catch {
    error => abort("regrow: " + error.message())
  }
  assert_eq(resize_test_integers(regrown.read_dataset("/series")), [
    1L, 2L, -1L, -1L, -1L, -1L,
  ])
}

///|
test "existing files resize multiple unlimited dimensions through a v2 b-tree" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/matrix",
    [2UL, 2UL],
    [None, None],
    [1U, 1U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
  )
  let file = Hdf5File::parse(writer.encode())
  let grown = Hdf5File::parse(file.resize_dataset("/matrix", [3UL, 4UL]))
  let dataset = grown.read_dataset("/matrix")
  assert_eq(dataset.dataspace.dimensions, [3UL, 4UL])
  assert_eq(dataset.dataspace.maximum_dimensions, [
    0xFFFFFFFFFFFFFFFFUL, 0xFFFFFFFFFFFFFFFFUL,
  ])
  assert_true(dataset.layout.chunk_index is BTreeV2(_))
  assert_eq(resize_test_integers(dataset), [
    1L, 2L, -1L, -1L, 3L, 4L, -1L, -1L, -1L, -1L, -1L, -1L,
  ])
}

///|
test "existing files resize fixed-array chunks within their maximum extent" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/fixed", [2UL], Int64Values([1L, 2L]))
  writer.add_chunked_dataset(
    "/fixed_chunks",
    [4UL, 4UL],
    [2U, 2U],
    Int64Values(Array::makei(16, index => index.to_int64())),
    fill_value=Int64Values([-1L]),
  )
  writer.add_extensible_dataset(
    "/bounded",
    [2UL],
    [None],
    [2U],
    Int64Values([1L, 2L]),
  )
  let file = Hdf5File::parse(writer.encode())
  let contiguous = try {
    file.resize_dataset("/fixed", [3UL]) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    contiguous,
    Some(UnsupportedFeature("dataset resize requires chunked storage")),
  )
  let shrunk = Hdf5File::parse(file.resize_dataset("/fixed_chunks", [3UL, 3UL]))
  let fixed_chunks = shrunk.read_dataset("/fixed_chunks")
  assert_true(fixed_chunks.layout.chunk_index is FixedArray(_))
  assert_eq(fixed_chunks.dataspace.dimensions, [3UL, 3UL])
  assert_eq(resize_test_integers(fixed_chunks), [
    0L, 1L, 2L, 4L, 5L, 6L, 8L, 9L, 10L,
  ])
  let regrown = Hdf5File::parse(
    shrunk.resize_dataset("/fixed_chunks", [4UL, 4UL]),
  )
  assert_eq(resize_test_integers(regrown.read_dataset("/fixed_chunks")), [
    0L, 1L, 2L, -1L, 4L, 5L, 6L, -1L, 8L, 9L, 10L, -1L, -1L, -1L, -1L, -1L,
  ])
  let beyond = try {
    file.resize_dataset("/fixed_chunks", [5UL, 5UL]) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    beyond,
    Some(InvalidArgument("resized dataset exceeds its maximum dimensions")),
  )
  let wrong_rank = try {
    file.resize_dataset("/bounded", [5UL, 1UL]) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_rank,
    Some(InvalidArgument("resized dataset rank does not match")),
  )
}

///|
test "existing files append values at the trailing corner" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/series",
    [2UL],
    [None],
    [2U],
    Int64Values([1L, 2L]),
    fill_value=Int64Values([-1L]),
  )
  writer.add_extensible_dataset(
    "/matrix",
    [2UL, 2UL],
    [None, None],
    [1U, 1U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
  )
  let file = Hdf5File::parse(writer.encode())
  let appended_bytes = file.append_dataset(
    "/series",
    [2UL],
    Int64Values([3L, 4L]),
  ) catch {
    error => abort("append integers: " + error.message())
  }
  let appended = Hdf5File::parse(appended_bytes) catch {
    error => abort("parse appended integers: " + error.message())
  }
  let appended_values = appended.read_dataset("/series") catch {
    error => abort("read appended integers: " + error.message())
  }
  assert_eq(resize_test_integers(appended_values), [1L, 2L, 3L, 4L])
  let matrix_bytes = file.append_dataset(
    "/matrix",
    [1UL, 1UL],
    Int64Values([5L]),
  ) catch {
    error => abort("append matrix: " + error.message())
  }
  let matrix_file = Hdf5File::parse(matrix_bytes) catch {
    error => abort("parse appended matrix: " + error.message())
  }
  let matrix = matrix_file.read_dataset("/matrix") catch {
    error => abort("read appended matrix: " + error.message())
  }
  assert_eq(matrix.dataspace.dimensions, [3UL, 3UL])
  assert_eq(resize_test_integers(matrix), [
    1L, 2L, -1L, 3L, 4L, -1L, -1L, -1L, 5L,
  ])
}

///|
test "implicit chunk indexes resize and regrow with sanitized fill values" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/implicit_space.h5"),
  )
  let free = raw_allocation_free_total(original)
  let metadata_free = metadata_allocation_free_total(original)
  let metadata = original.read_dataset_metadata("/implicit/extendible")
  assert_true(metadata.layout.chunk_index is Implicit)
  assert_eq(metadata.dataspace.maximum_dimensions, [8UL, 12UL])
  let shrunk = Hdf5File::parse(
    original.resize_dataset("/implicit/extendible", [3UL, 4UL]),
  )
  assert_eq(raw_allocation_free_total(shrunk), free)
  assert_true(metadata_allocation_free_total(shrunk) >= metadata_free)
  assert_eq(integer_values(shrunk.read_dataset("/implicit/extendible")), [
    0L, 1L, 2L, 3L, 6L, 7L, 8L, 9L, 12L, 13L, 14L, 15L,
  ])
  let regrown = Hdf5File::parse(
    shrunk.resize_dataset("/implicit/extendible", [4UL, 6UL]),
  )
  assert_eq(raw_allocation_free_total(regrown), free)
  assert_true(metadata_allocation_free_total(regrown) >= metadata_free)
  assert_eq(integer_values(regrown.read_dataset("/implicit/extendible")), [
    0L, 1L, 2L, 3L, -4L, -4L, 6L, 7L, 8L, 9L, -4L, -4L, 12L, 13L, 14L, 15L, -4L,
    -4L, -4L, -4L, -4L, -4L, -4L, -4L,
  ])
  assert_eq(raw_allocation_free_total(regrown), free)
}

///|
test "implicit chunk indexes append within their maximum grid and fill gaps" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/implicit_space.h5"),
  )
  let free = allocation_free_total(original)
  let appended = Hdf5File::parse(
    original.append_dataset(
      "/implicit/extendible",
      [2UL, 3UL],
      Int32Values([100, 101, 102, 103, 104, 105]),
    ),
  )
  assert_eq(allocation_free_total(appended), free)
  let dataset = appended.read_dataset("/implicit/extendible")
  assert_eq(dataset.dataspace.dimensions, [6UL, 9UL])
  assert_eq(integer_values(dataset), [
    0L, 1L, 2L, 3L, 4L, 5L, -4L, -4L, -4L, 6L, 7L, 8L, 9L, 10L, 11L, -4L, -4L, -4L,
    12L, 13L, 14L, 15L, 16L, 17L, -4L, -4L, -4L, 18L, 19L, 20L, 21L, 22L, 23L, -4L,
    -4L, -4L, -4L, -4L, -4L, -4L, -4L, -4L, 100L, 101L, 102L, -4L, -4L, -4L, -4L,
    -4L, -4L, 103L, 104L, 105L,
  ])
}

///|
test "implicit zero extents allocate maximum-grid storage on growth" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/implicit_space.h5"),
  )
  let metadata = original.read_dataset_metadata("/implicit/empty")
  assert_true(metadata.layout.chunk_index is Implicit)
  assert_eq(metadata.dataspace.dimensions, [0UL, 4UL])
  assert_eq(metadata.dataspace.maximum_dimensions, [8UL, 12UL])
  let free = allocation_free_total(original)
  let grown = Hdf5File::parse(
    original.resize_dataset("/implicit/empty", [2UL, 3UL]),
  )
  assert_eq(allocation_free_total(grown), free)
  let dataset = grown.read_dataset("/implicit/empty")
  assert_eq(dataset.dataspace.dimensions, [2UL, 3UL])
  assert_eq(integer_values(dataset), [-4L, -4L, -4L, -4L, -4L, -4L])
}

///|
test "existing files append variable-length values" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/names",
    [1UL],
    [None],
    [1U],
    VariableStringValues(["moon"]),
    fill_value=VariableStringValues(["missing"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let appended_bytes = file.append_dataset(
    "/names",
    [2UL],
    VariableStringValues(["数据", ""]),
  ) catch {
    error => abort("append vlen: " + error.message())
  }
  let appended = Hdf5File::parse(appended_bytes) catch {
    error => abort("parse appended vlen: " + error.message())
  }
  let appended_values = appended.read_dataset("/names") catch {
    error => abort("read appended vlen: " + error.message())
  }
  assert_eq(resize_test_strings(appended_values), ["moon", "数据", ""])
}

///|
test "existing files append filtered variable-length values" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/names",
    [1UL],
    [None],
    [2U],
    VariableStringValues(["moon"]),
    fill_value=VariableStringValues(["missing"]),
    filters=[Shuffle, Deflate(6)],
  )
  let file = Hdf5File::parse(writer.encode())
  let bytes = file.append_dataset(
    "/names",
    [3UL],
    VariableStringValues(["数据", "", "tail"]),
  ) catch {
    error => abort("append filtered vlen: " + error.message())
  }
  let appended = Hdf5File::parse(bytes)
  assert_eq(resize_test_strings(appended.read_dataset("/names")), [
    "moon", "数据", "", "tail",
  ])
}

///|
test "existing files append across extensible-array data blocks" {
  let cases : Array[(Array[Int32], Array[Hdf5WriteFilter])] = [
    (Array::make(2000, 5), []),
    (Array::make(513, 7), [Shuffle, Deflate(6)]),
  ]
  for (appended_values, filters) in cases {
    let writer = Hdf5Writer::new()
    writer.add_extensible_dataset(
      "/data",
      [4UL],
      [None],
      [4U],
      Int32Values([1, 2, 3, 4]),
      fill_value=Int32Values([-7]),
      filters~,
    )
    let file = Hdf5File::parse(writer.encode())
    let bytes = file.append_dataset(
      "/data",
      [appended_values.length().to_uint64()],
      Int32Values(appended_values),
    ) catch {
      error => abort("append across data blocks: " + error.message())
    }
    let appended = Hdf5File::parse(bytes)
    let dataset = appended.read_dataset("/data")
    assert_true(dataset.layout.chunk_index is ExtensibleArray(_))
    let expected = [1L, 2L, 3L, 4L]
    for value in appended_values {
      expected.push(value.to_int64())
    }
    assert_eq(resize_test_integers(dataset), expected)
  }
}

///|
test "existing files append v1 and v2 b-tree datasets" {
  let v1_bytes = @fs.read_file_to_bytes("testdata/interop_earliest.h5")
  let v1 = Hdf5File::parse(v1_bytes)
  let v1_before = resize_test_integers(v1.read_dataset("/data/unlimited_one"))
  let v1_appended_values = Array::make(14, 900)
  let v1_bytes = v1.append_dataset(
    "/data/unlimited_one",
    [2UL, 7UL],
    Int32Values(v1_appended_values),
  ) catch {
    error => abort("append v1 tree: " + error.message())
  }
  let v1_after = Hdf5File::parse(v1_bytes)
  let v1_dataset = v1_after.read_dataset("/data/unlimited_one")
  assert_true(v1_dataset.layout.chunk_index is BTreeV1)
  assert_eq(v1_dataset.dataspace.dimensions, [7UL, 7UL])
  let v1_expected = v1_before.copy()
  for value in v1_appended_values {
    v1_expected.push(value.to_int64())
  }
  assert_eq(resize_test_integers(v1_dataset), v1_expected)

  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [2UL, 2UL],
    [None, None],
    [1U, 1U],
    Int32Values([1, 2, 3, 4]),
    fill_value=Int32Values([-1]),
    filters=[Shuffle, Deflate(5)],
  )
  let v2 = Hdf5File::parse(writer.encode())
  let v2_bytes = v2.append_dataset(
    "/data",
    [2UL, 2UL],
    Int32Values([5, 6, 7, 8]),
  ) catch {
    error => abort("append v2 tree: " + error.message())
  }
  let v2_dataset = Hdf5File::parse(v2_bytes).read_dataset("/data")
  assert_true(v2_dataset.layout.chunk_index is BTreeV2(_))
  assert_eq(v2_dataset.dataspace.dimensions, [4UL, 4UL])
  assert_eq(resize_test_integers(v2_dataset), [
    1L, 2L, -1L, -1L, 3L, 4L, -1L, -1L, -1L, -1L, 5L, 6L, -1L, -1L, 7L, 8L,
  ])
}

///|
test "existing files append fixed-array chunks within their maximum extent" {
  let file = Hdf5File::parse(@fs.read_file_to_bytes("testdata/fixed_array.h5"))
  let before = file.read_dataset("/resizable")
  assert_true(before.layout.chunk_index is FixedArray(_))
  assert_eq(before.dataspace.dimensions, [3UL, 4UL])
  assert_eq(before.dataspace.maximum_dimensions, [6UL, 8UL])
  let appended = Hdf5File::parse(
    file.append_dataset(
      "/resizable",
      [2UL, 2UL],
      Int32Values([100, 101, 102, 103]),
    ) catch {
      error => fail("append fixed array: " + error.message())
    },
  )
  let dataset = appended.read_dataset("/resizable")
  assert_true(dataset.layout.chunk_index is FixedArray(_))
  assert_eq(dataset.dataspace.dimensions, [5UL, 6UL])
  assert_eq(dataset.dataspace.maximum_dimensions, [6UL, 8UL])
  assert_eq(resize_test_integers(dataset), [
    0L, 1L, 2L, 3L, -9L, -9L, 4L, 5L, 6L, 7L, -9L, -9L, 8L, 9L, 10L, 11L, -9L, -9L,
    -9L, -9L, -9L, -9L, 100L, 101L, -9L, -9L, -9L, -9L, 102L, 103L,
  ])
}

///|
test "single-chunk datasets resize and append within their maximum extent" {
  let file = Hdf5File::parse(@fs.read_file_to_bytes("testdata/layout_v4.h5"))
  let shrunk = file.read_dataset("/single/shrunk")
  assert_true(shrunk.layout.chunk_index is Single(_, _))
  assert_eq(shrunk.dataspace.dimensions, [2UL, 4UL])
  assert_eq(shrunk.dataspace.maximum_dimensions, [4UL, 4UL])
  assert_eq(resize_test_integers(shrunk), [0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L])

  let appended_bytes = file.append_dataset(
    "/single/shrunk",
    [2UL, 4UL],
    Int32Values([100, 101, 102, 103, 104, 105, 106, 107]),
  ) catch {
    error => fail("append single chunk: " + error.message())
  }
  let appended = Hdf5File::parse(appended_bytes)
  assert_true(
    appended.read_dataset("/single/shrunk").layout.chunk_index is Single(_, _),
  )
  assert_eq(resize_test_integers(appended.read_dataset("/single/shrunk")), [
    0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 100L, 101L, 102L, 103L, 104L, 105L, 106L, 107L,
  ])

  let partial = Hdf5File::parse(
    appended.resize_dataset("/single/shrunk", [1UL, 3UL]),
  )
  assert_eq(resize_test_integers(partial.read_dataset("/single/shrunk")), [
    0L, 1L, 2L,
  ])
  let regrown = Hdf5File::parse(
    partial.resize_dataset("/single/shrunk", [4UL, 4UL]),
  )
  assert_eq(resize_test_integers(regrown.read_dataset("/single/shrunk")), [
    0L, 1L, 2L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L,
  ])

  let empty = Hdf5File::parse(
    appended.resize_dataset("/single/shrunk", [0UL, 4UL]),
  )
  assert_eq(resize_test_integers(empty.read_dataset("/single/shrunk")), [])
  let refilled = Hdf5File::parse(
    empty.resize_dataset("/single/shrunk", [4UL, 4UL]),
  )
  assert_eq(
    resize_test_integers(refilled.read_dataset("/single/shrunk")),
    Array::make(16, -1L),
  )
}

///|
test "shrinking installs a raw free-space manager when absent" {
  let original = Hdf5File::parse(
    @fs.read_file_to_bytes("testdata/free_space_single.h5"),
  )
  let absent = btree_v1_undefined_address(original.superblock.offset_size)
  let info = original.file_space_info().unwrap()
  assert_eq(info.manager_addresses[2], absent)
  let metadata = original.read_dataset_metadata("/data")
  let chunk_address = metadata.layout.data_address
  let chunk_size = chunk_byte_size(
    metadata.layout.chunk_dimensions,
    metadata.datatype.size,
  )
  let before = original.free_space_managers()
  let mut before_total = 0UL
  for manager in before {
    before_total = before_total + manager.total_space
  }
  let shrunk = Hdf5File::parse(
    original.resize_dataset("/data", [0UL, 4UL]) catch {
      error => fail("shrink single chunk: " + error.message())
    },
  )
  let updated = shrunk.file_space_info().unwrap()
  assert_true(updated.manager_addresses[2] != absent)
  let managers = shrunk.free_space_managers()
  let mut manager : Hdf5FreeSpaceManager? = None
  let mut after_total = 0UL
  for item in managers {
    if item.address == updated.manager_addresses[2] {
      manager = Some(item)
    }
    after_total = after_total + item.total_space
  }
  let manager = manager.unwrap()
  assert_eq(manager.total_space, chunk_size.to_uint64())
  assert_eq(manager.sections.length(), 1)
  assert_eq(manager.sections[0].address, chunk_address)
  assert_eq(manager.sections[0].size, chunk_size.to_uint64())
  assert_eq(after_total, before_total + chunk_size.to_uint64())
  assert_eq(resize_test_integers(shrunk.read_dataset("/data")), [])
  let regrown = Hdf5File::parse(shrunk.resize_dataset("/data", [4UL, 4UL]))
  assert_eq(
    resize_test_integers(regrown.read_dataset("/data")),
    Array::make(16, -1L),
  )
}

///|
test "existing files append variable-length values beyond the index entries" {
  let writer = Hdf5Writer::new()
  let initial = ["moon"]
  writer.add_extensible_dataset(
    "/names",
    [1UL],
    [None],
    [1U],
    VariableStringValues(initial),
    fill_value=VariableStringValues(["missing"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let appended_values : Array[String] = []
  for index in 0..<200 {
    appended_values.push("value-" + index.to_string())
  }
  let bytes = file.append_dataset(
    "/names",
    [appended_values.length().to_uint64()],
    VariableStringValues(appended_values),
  ) catch {
    error => abort("append large vlen: " + error.message())
  }
  let appended = Hdf5File::parse(bytes)
  let expected = ["moon"]
  for value in appended_values {
    expected.push(value)
  }
  assert_eq(resize_test_strings(appended.read_dataset("/names")), expected)
}

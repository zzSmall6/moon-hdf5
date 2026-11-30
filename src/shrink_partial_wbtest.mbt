///|
test "partial shrink discards removed values with and without a raw manager" {
  for reserve in [0, 16384] {
    for array in [false, true] {
      for filtered in [false, true] {
        let writer = Hdf5Writer::new()
        writer.set_file_space_reserve(reserve)
        let filters : Array[Hdf5WriteFilter] = if filtered {
          [Shuffle, Deflate(4), Fletcher32]
        } else {
          []
        }
        let values = Array::makei(36, index => index + 1)
        writer.add_extensible_dataset(
          "/data",
          [6UL, 6UL],
          if array {
            [None, Some(6UL)]
          } else {
            [None, None]
          },
          [2U, 2U],
          Int32Values(values),
          fill_value=Int32Values([-1]),
          filters~,
        )
        let file = Hdf5File::parse(writer.encode())
        let small = Hdf5File::parse(file.resize_dataset("/data", [3UL, 3UL]))
        assert_eq(integer_values(small.read_dataset("/data")), [
          1L, 2L, 3L, 7L, 8L, 9L, 13L, 14L, 15L,
        ])
        let grown = Hdf5File::parse(small.resize_dataset("/data", [6UL, 6UL]))
        let expected = Array::make(36, -1L)
        for row in 0..<3 {
          for column in 0..<3 {
            expected[row * 6 + column] = values[row * 6 + column].to_int64()
          }
        }
        assert_eq(integer_values(grown.read_dataset("/data")), expected)
      }
    }
  }
}

///|
test "mixed shrinking and growing dimensions never resurrect removed values" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    Int32Values(Array::makei(16, index => index + 1)),
    fill_value=Int32Values([-1]),
  )
  let file = Hdf5File::parse(writer.encode())
  let mixed = Hdf5File::parse(file.resize_dataset("/data", [3UL, 6UL]))
  assert_eq(integer_values(mixed.read_dataset("/data")), [
    1L, 2L, 3L, 4L, -1L, -1L, 5L, 6L, 7L, 8L, -1L, -1L, 9L, 10L, 11L, 12L, -1L, -1L,
  ])
  let grown = Hdf5File::parse(mixed.resize_dataset("/data", [4UL, 6UL]))
  let values = integer_values(grown.read_dataset("/data"))
  for index in 18..<24 {
    assert_eq(values[index], -1L)
  }
}

///|
test "heap-backed and reference shrink is explicitly rejected" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/names",
    [4UL],
    [None],
    [2U],
    VariableStringValues(["a", "b", "c", "d"]),
  )
  let file = Hdf5File::parse(writer.encode())
  assert_true(
    try {
      file.resize_dataset("/names", [3UL]) |> ignore
      false
    } catch {
      UnsupportedFeature(message) => message.contains("heap-backed")
      _ => false
    },
  )
  assert_eq(file.read_dataset_metadata("/names").dataspace.dimensions, [4UL])
}

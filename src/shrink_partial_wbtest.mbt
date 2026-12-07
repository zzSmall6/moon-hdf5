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
test "nested heap-backed array shrinking preserves retained values" {
  let writer = Hdf5Writer::new()
  let datatype = Datatype::write_array(Datatype::write_vlen_string(), [1UL])
  let values : Array[DatasetValue] = Array::makei(4, index => {
    Elements([Text("value-" + index.to_string())])
  })
  writer.add_extensible_dataset(
    "/names",
    [4UL],
    [None],
    [2U],
    StructuredValues(datatype, values),
    fill_value=StructuredValues(datatype, [Elements([Text("fill")])]),
    filters=[Shuffle, Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/names", [3UL]))
  assert_eq(structured_values(small.read_dataset("/names")), [
    values[0],
    values[1],
    values[2],
  ])
  let grown = Hdf5File::parse(small.resize_dataset("/names", [4UL]))
  assert_eq(structured_values(grown.read_dataset("/names")), [
    values[0],
    values[1],
    values[2],
    Elements([Text("fill")]),
  ])
}

///|
priv struct ShrinkProbeFilter {
  mut decodes : Int32
  mut encodes : Int32
  mut expand : Bool
  mut fail_at : Int32
}

///|
impl Hdf5CustomFilter for ShrinkProbeFilter with fn id(
  _self : ShrinkProbeFilter,
) -> Int32 {
  32001
}

///|
impl Hdf5CustomFilter for ShrinkProbeFilter with fn decode(
  self : ShrinkProbeFilter,
  data : Bytes,
  _parameters : Array[UInt32],
  _element_size : Int32,
  expected_size : Int32,
) -> Bytes raise Hdf5Error {
  self.decodes = self.decodes + 1
  Reader::new(data).read_bytes(expected_size)
}

///|
impl Hdf5CustomFilter for ShrinkProbeFilter with fn encode(
  self : ShrinkProbeFilter,
  data : Bytes,
  _parameters : Array[UInt32],
  _element_size : Int32,
  _expected_size : Int32,
) -> Bytes raise Hdf5Error {
  self.encodes = self.encodes + 1
  if self.fail_at > 0 && self.encodes == self.fail_at {
    raise InvalidArgument("injected shrink encoder failure")
  }
  if self.expand {
    let output = FixedArray::make(data.length() + 70000, b'\x00')
    output.blit_from_bytes(0, data, 0, data.length())
    output.unsafe_reinterpret_as_bytes()
  } else {
    data
  }
}

///|
test "partial shrink handles sparse logical payloads larger than the image limit" {
  for array in [false, true] {
    let writer = Hdf5Writer::new()
    writer.add_extensible_dataset(
      "/data",
      [4UL, 4UL],
      if array {
        [None, Some(4UL)]
      } else {
        [None, None]
      },
      [2U, 2U],
      Int32Values(Array::makei(16, index => index + 1)),
      fill_value=Int32Values([-1]),
      filters=[Deflate(4)],
    )
    let original = Hdf5File::parse(writer.encode())
    let huge = Hdf5File::parse(
      original.resize_dataset("/data", [1000000000UL, 4UL]),
    )
    let small = Hdf5File::parse(
      huge.resize_dataset("/data", [999999999UL, 3UL]),
    )
    let grown = Hdf5File::parse(
      small.resize_dataset("/data", [1000000000UL, 4UL]),
    )
    match
      grown.read_dataset_selection(
        "/data",
        Points([[0UL, 0UL], [3UL, 2UL], [3UL, 3UL], [999999999UL, 3UL]]),
      ).values {
      Integers(values) => assert_eq(values, [1L, 15L, -1L, -1L])
      _ => fail("expected integer selection")
    }
    assert_true(grown.bytes.length() < 65536)
  }
}

///|
test "partial shrink decodes only allocated boundary chunks" {
  for array in [false, true] {
    let filter : ShrinkProbeFilter = {
      decodes: 0,
      encodes: 0,
      expand: false,
      fail_at: 0,
    }
    let writer = Hdf5Writer::new()
    writer.add_custom_filter(filter)
    writer.add_extensible_dataset(
      "/data",
      [6UL, 6UL],
      if array {
        [None, Some(6UL)]
      } else {
        [None, None]
      },
      [2U, 2U],
      Int32Values(Array::makei(36, index => index + 1)),
      fill_value=Int32Values([-1]),
      filters=[Custom(32001, [])],
    )
    let file = Hdf5File::parse(writer.encode()).with_custom_filter(filter)
    filter.encodes = 0
    let resized = file.resize_dataset("/data", [3UL, 3UL])
    assert_eq(filter.decodes, 3)
    assert_eq(filter.encodes, 3)
    let small = Hdf5File::parse(resized).with_custom_filter(filter)
    assert_eq(integer_values(small.read_dataset("/data")), [
      1L, 2L, 3L, 7L, 8L, 9L, 13L, 14L, 15L,
    ])
  }
}

///|
test "partial shrink widens v2 records and preserves input on encoder failure" {
  for reserve in [0, 16384] {
    let filter : ShrinkProbeFilter = {
      decodes: 0,
      encodes: 0,
      expand: false,
      fail_at: 0,
    }
    let writer = Hdf5Writer::new()
    writer.set_file_space_reserve(reserve)
    writer.add_custom_filter(filter)
    writer.add_extensible_dataset(
      "/data",
      [4UL, 4UL],
      [None, None],
      [2U, 2U],
      Int32Values(Array::makei(16, index => index + 1)),
      fill_value=Int32Values([-1]),
      filters=[Custom(32001, [])],
    )
    let original = writer.encode()
    let file = Hdf5File::parse(original).with_custom_filter(filter)
    let layout = file.read_dataset_metadata("/data").layout
    let original_record_size = read_uint_at(
      file.bytes,
      address_to_offset(layout.data_address, file.superblock.base_address) + 10,
      2,
      true,
    )
    assert_eq(original_record_size, 30UL)
    filter.expand = true
    filter.encodes = 0
    filter.fail_at = 2
    let rejected = try {
      file.resize_dataset("/data", [3UL, 3UL]) |> ignore
      false
    } catch {
      InvalidArgument(message) => message == "injected shrink encoder failure"
      _ => false
    }
    assert_true(rejected)
    assert_eq(file.bytes, original)
    if reserve > 0 {
      assert_eq(allocation_free_total(file), reserve.to_uint64())
    }
    filter.fail_at = 0
    let small = Hdf5File::parse(file.resize_dataset("/data", [3UL, 3UL])).with_custom_filter(
      filter,
    )
    let layout = small.read_dataset_metadata("/data").layout
    assert_eq(
      read_uint_at(
        small.bytes,
        address_to_offset(layout.data_address, small.superblock.base_address) +
        10,
        2,
        true,
      ),
      original_record_size + 1UL,
    )
    let grown = Hdf5File::parse(small.resize_dataset("/data", [4UL, 4UL])).with_custom_filter(
      filter,
    )
    assert_eq(integer_values(grown.read_dataset("/data")), [
      1L, 2L, 3L, -1L, 5L, 6L, 7L, -1L, 9L, 10L, 11L, -1L, -1L, -1L, -1L, -1L,
    ])
  }
}

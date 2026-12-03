///|
test "fixed-base sequence shrinking preserves intersections custom fills and sparse slots" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  let values : Array[DatasetValue] = Array::makei(16, index => {
    if index % 3 == 0 {
      Sequence([])
    } else {
      Sequence([SignedInteger(index.to_int64()), SignedInteger(-1L)])
    }
  })
  for reserve in [0, 16384] {
    for array in [false, true] {
      for filtered in [false, true] {
        for
          fill in [
            Sequence([]),
            Sequence([SignedInteger(99L), SignedInteger(100L)]),
          ] {
          let writer = Hdf5Writer::new()
          writer.set_file_space_reserve(reserve)
          writer.add_extensible_dataset(
            "/data",
            [4UL, 4UL],
            if array {
              [None, Some(4UL)]
            } else {
              [None, None]
            },
            [2U, 2U],
            StructuredValues(datatype, values),
            fill_value=StructuredValues(datatype, [fill]),
            filters=if filtered { [Shuffle, Deflate(4)] } else { [] },
          )
          let file = Hdf5File::parse(writer.encode())
          for dimensions in [[3UL, 3UL], [2UL, 4UL], [0UL, 4UL]] {
            let small = Hdf5File::parse(
              file.resize_dataset("/data", dimensions),
            )
            let grown = Hdf5File::parse(
              small.resize_dataset("/data", [4UL, 4UL]),
            )
            assert_eq(
              structured_values(grown.read_dataset("/data")),
              Array::makei(16, index => {
                if index / 4 < dimensions[0].to_int() &&
                  index % 4 < dimensions[1].to_int() {
                  values[index]
                } else {
                  fill
                }
              }),
            )
          }
          assert_eq(structured_values(file.read_dataset("/data")), values)
        }
      }
    }
  }
}

///|
test "sequence bases include fixed compound array and big-endian floating point values" {
  let integer = Datatype::write_integer(true, 4)
  let compound = Datatype::write_compound([("value", integer)])
  let array = Datatype::write_array(integer, [2UL])
  let cases : Array[(Datatype, DatasetValue)] = [
    (Datatype::write_float_with_order(8, false), FloatingPoint(-0.0)),
    (compound, Compound([{ name: "value", value: SignedInteger(42L), }])),
    (array, Elements([SignedInteger(1L), SignedInteger(2L)])),
  ]
  for (base, value) in cases {
    let datatype = Datatype::write_vlen_sequence(base)
    let writer = Hdf5Writer::new()
    writer.add_extensible_dataset(
      "/data",
      [4UL],
      [None],
      [2U],
      StructuredValues(datatype, Array::make(4, Sequence([value]))),
      filters=[Deflate(4)],
    )
    let file = Hdf5File::parse(writer.encode())
    let small = Hdf5File::parse(file.resize_dataset("/data", [3UL]))
    let grown = Hdf5File::parse(small.resize_dataset("/data", [4UL]))
    assert_eq(structured_values(grown.read_dataset("/data")), [
      Sequence([value]),
      Sequence([value]),
      Sequence([value]),
      Sequence([]),
    ])
  }
}

///|
test "mixed sequence resize repeated shrink and append retain correct values" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    StructuredValues(
      datatype,
      Array::makei(16, index => Sequence([SignedInteger(index.to_int64())])),
    ),
    fill_value=StructuredValues(datatype, [Sequence([SignedInteger(-1L)])]),
  )
  let file = Hdf5File::parse(writer.encode())
  let mixed = Hdf5File::parse(file.resize_dataset("/data", [3UL, 6UL]))
  let small = Hdf5File::parse(mixed.resize_dataset("/data", [1UL, 3UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/data", [4UL, 4UL]))
  assert_eq(
    structured_values(grown.read_dataset("/data")),
    Array::makei(16, index => {
      Sequence([SignedInteger(if index < 3 { index.to_int64() } else { -1L })])
    }),
  )
  let appended = Hdf5File::parse(
    grown.append_dataset(
      "/data",
      [1UL, 1UL],
      StructuredValues(datatype, [Sequence([SignedInteger(123L)])]),
    ),
  )
  match
    appended.read_dataset_selection("/data", Points([[4UL, 4UL], [3UL, 3UL]])).values {
    Structured(values) =>
      assert_eq(values, [
        Sequence([SignedInteger(123L)]),
        Sequence([SignedInteger(-1L)]),
      ])
    _ => fail("expected sequence values")
  }
}

///|
test "sequence heap length overflow and missing objects leave original image intact" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  writer.add_extensible_dataset(
    "/data",
    [4UL],
    [None],
    [2U],
    StructuredValues(datatype, Array::make(4, Sequence([SignedInteger(1L)]))),
  )
  let file = Hdf5File::parse(writer.encode())
  let record = relocation_chunk_records(file, "/data")[1]
  for
    (relative, value) in [
      (0, 0x80000000UL),
      (0, 10UL),
      (12, 0UL),
      (12, 65536UL),
    ] {
    let output = file.bytes.to_fixedarray()
    patch_little_endian_uint(
      output,
      record.address.to_int() + relative,
      4,
      value,
      "test malformed sequence",
    )
    let bytes = output.unsafe_reinterpret_as_bytes()
    let malformed = Hdf5File::parse(bytes)
    let error = try {
      malformed.resize_dataset("/data", [3UL]) |> ignore
      None
    } catch {
      error => Some(error)
    }
    assert_true(error is Some(InvalidField(_)))
    assert_eq(malformed.bytes, bytes)
    assert_eq(allocation_free_total(malformed), 16384UL)
    assert_eq(malformed.read_dataset_metadata("/data").dataspace.dimensions, [
      4UL,
    ])
  }
}

///|
test "sequence heap splitting preserves descriptor element counts" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [65536UL],
    [None],
    [65536U],
    StructuredValues(
      datatype,
      Array::make(65536, Sequence([SignedInteger(1L), SignedInteger(2L)])),
    ),
    fill_value=StructuredValues(datatype, [Sequence([SignedInteger(9L)])]),
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/data", [65535UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/data", [65536UL]))
  match
    grown.read_dataset_selection("/data", Points([[0UL], [65534UL], [65535UL]])).values {
    Structured(values) =>
      assert_eq(values, [
        Sequence([SignedInteger(1L), SignedInteger(2L)]),
        Sequence([SignedInteger(1L), SignedInteger(2L)]),
        Sequence([SignedInteger(9L)]),
      ])
    _ => fail("expected sequence values")
  }
  let record = relocation_chunk_records(grown, "/data")[0]
  let first = read_uint_at(grown.bytes, record.address.to_int() + 4, 8, true)
  let last = read_uint_at(
    grown.bytes,
    record.address.to_int() + 65535 * 16 + 4,
    8,
    true,
  )
  assert_true(first != last)
}

///|
test "sparse sequence shrinking preserves skipped filter masks without dense allocation" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  for array in [false, true] {
    let writer = Hdf5Writer::new()
    let values : Array[DatasetValue] = Array::make(16, Sequence([]))
    values[0] = Sequence([SignedInteger(1L)])
    values[14] = Sequence([SignedInteger(2L), SignedInteger(3L)])
    values[15] = Sequence([SignedInteger(4L)])
    writer.add_extensible_dataset(
      "/data",
      [4UL, 4UL],
      if array {
        [None, Some(4UL)]
      } else {
        [None, None]
      },
      [2U, 2U],
      StructuredValues(datatype, values),
      filters=[Shuffle, Deflate(4)],
    )
    writer.set_chunk_filter_mask("/data", 3, 3U)
    let file = Hdf5File::parse(writer.encode())
    let allocated = relocation_chunk_records(file, "/data").length()
    let huge = Hdf5File::parse(
      file.resize_dataset("/data", [1000000000UL, 4UL]),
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
      Structured(result) =>
        assert_eq(result, [values[0], values[14], Sequence([]), Sequence([])])
      _ => fail("expected sequence values")
    }
    assert_true(grown.bytes.length() < 65536)
    let records = relocation_chunk_records(grown, "/data")
    assert_eq(records.length(), allocated)
    assert_true(
      records.any(record => record.offsets == [2UL, 2UL] && record.mask == 3U),
    )
  }
}

///|
test "sequences containing references or nested heaps remain explicitly unsupported" {
  let nested = {
    ..Datatype::write_vlen_sequence(Datatype::write_integer(true, 4)),
    base_types: [Datatype::write_vlen_string()],
  }
  assert_true(!shrink_supported_vlen(nested))
  for
    base in [
      Datatype::write_object_reference(),
      Datatype::write_version4_object_reference(),
    ] {
    let datatype = Datatype::write_vlen_sequence(base)
    let writer = Hdf5Writer::new()
    writer.add_extensible_dataset(
      "/data",
      [4UL],
      [None],
      [2U],
      StructuredValues(datatype, Array::make(4, Sequence([]))),
    )
    let original = writer.encode()
    let file = Hdf5File::parse(original)
    for extent in [3UL, 2UL, 0UL] {
      let error = try {
        file.resize_dataset("/data", [extent]) |> ignore
        None
      } catch {
        error => Some(error)
      }
      assert_true(error is Some(UnsupportedFeature(_)))
      assert_eq(file.bytes, original)
      assert_eq(file.read_dataset_metadata("/data").dataspace.dimensions, [4UL])
    }
  }
}

///|
test "aligned sequence shrink gives retained slots independent ownership from fills and other datasets" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  let value = Sequence([SignedInteger(99L), SignedInteger(100L)])
  let writer = Hdf5Writer::new()
  writer.add_dataset("/keep", [1UL], StructuredValues(datatype, [value]))
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    StructuredValues(datatype, Array::make(16, value)),
    fill_value=StructuredValues(datatype, [value]),
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/data", [2UL, 4UL]))
  let header = small.object_header_at(small.resolve("/data").address)
  let fill = effective_fill_element(header, datatype)
  let original_token = (
    read_uint_at(fill, 4, 8, true),
    read_uint_at(fill, 12, 4, true),
  )
  let seen : Array[(UInt64, UInt64)] = []
  for record in relocation_chunk_records(small, "/data") {
    for element in 0..<4 {
      let start = record.address.to_int() + element * 16
      let token = (
        read_uint_at(small.bytes, start + 4, 8, true),
        read_uint_at(small.bytes, start + 12, 4, true),
      )
      assert_true(token != original_token && !seen.contains(token))
      seen.push(token)
    }
  }
  assert_eq(seen.length(), 8)
  assert_eq(
    structured_values(small.read_dataset("/data")),
    Array::make(8, value),
  )
  assert_eq(structured_values(small.read_dataset("/keep")), [value])
}

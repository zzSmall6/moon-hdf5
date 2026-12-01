///|
fn audit_dataspace_bytes(
  version : Int32,
  rank : Int32,
  flags : Int32,
  kind : Int32,
  dimensions : Array[UInt64],
  maximum : Array[UInt64],
  width : Int32,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_byte(version.to_byte())
  buffer.write_byte(rank.to_byte())
  buffer.write_byte(flags.to_byte())
  buffer.write_byte(kind.to_byte())
  if version == 1 {
    buffer.write_uint_le(0U)
  }
  for value in dimensions {
    write_uint_width(buffer, value, width)
  }
  for value in maximum {
    write_uint_width(buffer, value, width)
  }
  buffer.to_bytes()
}

///|
test "dataspace ranks flags and maximum extents fail before value allocation" {
  for width in [2, 4, 8] {
    for version in [1, 2] {
      let valid = audit_dataspace_bytes(version, 1, 1, 1, [4UL], [8UL], width)
      assert_eq(parse_dataspace_data(valid, width).dimensions, [4UL])
      let cases = [
        audit_dataspace_bytes(
          version,
          33,
          0,
          1,
          Array::make(33, 1UL),
          [],
          width,
        ),
        audit_dataspace_bytes(version, 1, 1, 1, [4UL], [3UL], width),
        audit_dataspace_bytes(version, 1, 4, 1, [4UL], [], width),
        audit_dataspace_bytes(version, 1, 128, 1, [4UL], [], width),
      ]
      for bytes in cases {
        let error = try {
          parse_dataspace_data(bytes, width) |> ignore
          None
        } catch {
          error => Some(error)
        }
        assert_true(error is Some(InvalidField(_)))
      }
      for length in 0..<valid.length() {
        let bytes = Reader::new(valid).read_bytes(length)
        let error = try {
          parse_dataspace_data(bytes, width) |> ignore
          None
        } catch {
          error => Some(error)
        }
        assert_true(error is Some(UnexpectedEof(_)))
      }
    }
  }
  for kind in [0, 2] {
    let bytes = audit_dataspace_bytes(2, 1, 0, kind, [1UL], [], 8)
    let error = try {
      parse_dataspace_data(bytes, 8) |> ignore
      None
    } catch {
      error => Some(error)
    }
    assert_eq(error, Some(InvalidField("invalid dataspace rank")))
    let valid = parse_dataspace_data(
      audit_dataspace_bytes(2, 0, 0, kind, [], [], 8),
      8,
    )
    assert_eq(valid.element_count(), if kind == 0 { 1L } else { 0L })
  }
  let permutation = try {
    parse_dataspace_data(audit_dataspace_bytes(1, 1, 2, 0, [1UL], [], 8), 8)
    |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_true(permutation is Some(UnsupportedFeature(_)))
}

///|
test "checksummed malformed dataspace metadata is rejected by bytes and source reads" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [4UL],
    [None],
    [2U],
    Int32Values([1, 2, 3, 4]),
  )
  let original = writer.encode()
  let file = Hdf5File::parse(original)
  let header = file.object_header_at(file.resolve("/data").address)
  let message = header.first(msg_dataspace).unwrap()
  for mutation in 0..<6 {
    let output = original.to_fixedarray()
    let start = message.data_offset
    match mutation {
      0 => output[start + 1] = b'\x21'
      1 => output[start + 3] = b'\x00'
      2 => output[start + 3] = b'\x02'
      3 => output[start + 2] = b'\x80'
      4 => patch_little_endian_uint(output, start + 12, 8, 3UL, "test maximum")
      _ =>
        patch_little_endian_uint(
          output,
          start + 4,
          8,
          0xFFFFFFFFFFFFFFFFUL,
          "test extent",
        )
    }
    patch_metadata_checksum_in_place(
      output,
      message.chunk_start,
      message.checksum_offset,
    )
    let bytes = output.unsafe_reinterpret_as_bytes()
    let sources : Array[&Hdf5Source] = [bytes]
    let files = [Hdf5File::parse(bytes), Hdf5File::parse_source(sources[0])]
    for malformed in files {
      for operation in 0..<(if malformed.source is None { 4 } else { 3 }) {
        let error = try {
          match operation {
            0 => malformed.read_dataset_metadata("/data") |> ignore
            1 => malformed.read_dataset("/data") |> ignore
            2 =>
              malformed.read_dataset_selection("/data", Points([[0UL]]))
              |> ignore
            _ => malformed.resize_dataset("/data", [2UL]) |> ignore
          }
          None
        } catch {
          error => Some(error)
        }
        assert_true(error is Some(InvalidField(_)))
      }
    }
  }
  assert_eq(integer_values(file.read_dataset("/data")), [1L, 2L, 3L, 4L])
}

///|
test "resize encoder rejects narrowing and rank overflow" {
  for width in [2, 4] {
    let limit = (1UL << (width * 8)) - 1UL
    let valid = parse_dataspace_data(
      encode_resized_dataspace([limit - 1UL], [limit], width),
      width,
    )
    assert_eq(valid.dimensions, [limit - 1UL])
    for
      (dimensions, maximum) in [
        ([limit + 1UL], [0xFFFFFFFFFFFFFFFFUL]),
        ([2UL], [1UL]),
        ([1UL], [limit + 1UL]),
        (Array::make(33, 1UL), Array::make(33, 2UL)),
      ] {
      let error = try {
        encode_resized_dataspace(dimensions, maximum, width) |> ignore
        None
      } catch {
        error => Some(error)
      }
      assert_true(error is Some(InvalidArgument(_)))
    }
  }
}

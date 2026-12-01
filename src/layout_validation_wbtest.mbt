///|
fn audit_chunk_layout_message(
  version : Int32,
  dimensions : Array[UInt32],
  element_size : UInt32,
  rank~ : Int32 = -1,
) -> HeaderMessage {
  let dimensionality = if rank < 0 { dimensions.length() + 1 } else { rank }
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_byte(version.to_byte())
  if version <= 2 {
    buffer.write_byte(dimensionality.to_byte())
    buffer.write_bytes(b"\x02\x00\x00\x00\x00\x00")
    buffer.write_uint64_le(100UL)
  } else if version == 3 {
    buffer.write_byte(b'\x02')
    buffer.write_byte(dimensionality.to_byte())
    buffer.write_uint64_le(100UL)
  } else {
    buffer.write_bytes(b"\x02\x00")
    buffer.write_byte(dimensionality.to_byte())
    buffer.write_byte(b'\x04')
  }
  for dimension in dimensions {
    buffer.write_uint_le(dimension)
  }
  buffer.write_uint_le(element_size)
  if version == 4 {
    buffer.write_byte(b'\x01')
    buffer.write_uint64_le(100UL)
  }
  {
    msg_type: msg_data_layout,
    flags: b'\x00',
    data: buffer.to_bytes(),
    data_offset: -1,
    chunk_start: -1,
    checksum_offset: -1,
  }
}

///|
test "all chunk layout versions reject invalid ranks dimensions and byte sizes" {
  for version in [1, 2, 3, 4] {
    let valid = parse_data_layout(
      audit_chunk_layout_message(version, [2U, 3U], 4U),
      8,
      8,
    )
    assert_eq(valid.chunk_shape(), [2U, 3U])
    assert_eq(valid.element_size, 4)
    let maximum = parse_data_layout(
      audit_chunk_layout_message(version, Array::make(32, 1U), 4U),
      8,
      8,
    )
    assert_eq(maximum.chunk_shape().length(), 32)
    for
      message in [
        audit_chunk_layout_message(version, [], 4U, rank=0),
        audit_chunk_layout_message(version, [], 4U, rank=1),
        audit_chunk_layout_message(version, Array::make(33, 1U), 4U),
        audit_chunk_layout_message(version, [0U, 2U], 4U),
        audit_chunk_layout_message(version, [2U, 0U], 4U),
        audit_chunk_layout_message(version, [2U], 0U),
        audit_chunk_layout_message(version, [0x80000000U], 4U),
        audit_chunk_layout_message(version, [2U], 0x80000000U),
        audit_chunk_layout_message(version, [65536U, 65536U], 4U),
        audit_chunk_layout_message(version, [1073741824U], 4U),
      ] {
      let error = try {
        parse_data_layout(message, 8, 8) |> ignore
        None
      } catch {
        error => Some(error)
      }
      assert_true(error is Some(InvalidField(_)))
    }
  }
}

///|
test "chunk layout truncation never reaches unchecked dimension access" {
  for version in [1, 2, 3, 4] {
    let message = audit_chunk_layout_message(version, [2U, 3U], 4U)
    for length in 0..<message.data.length() {
      let truncated = {
        ..message,
        data: Reader::new(message.data).read_bytes(length),
      }
      let error = try {
        parse_data_layout(truncated, 8, 8) |> ignore
        None
      } catch {
        error => Some(error)
      }
      assert_true(error is Some(UnexpectedEof(_)))
    }
  }
}

///|
test "checksummed chunk layout corruption fails before resize arithmetic" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    Int32Values(Array::makei(16, index => index + 1)),
  )
  let original = writer.encode()
  let file = Hdf5File::parse(original)
  let header = file.object_header_at(file.resolve("/data").address)
  let layout = header.first(msg_data_layout).unwrap()
  let dataspace = header.first(msg_dataspace).unwrap()
  let width = layout.data[4].to_int()
  for mutation in 0..<6 {
    let output = original.to_fixedarray()
    let start = layout.data_offset
    match mutation {
      0 =>
        patch_little_endian_uint(
          output,
          start + 5,
          width,
          0UL,
          "test zero chunk width",
        )
      1 =>
        patch_little_endian_uint(
          output,
          start + 5 + width,
          width,
          0UL,
          "test zero chunk width",
        )
      2 => output[start + 3] = b'\x22'
      3 =>
        patch_little_endian_uint(
          output,
          start + 5 + 2 * width,
          width,
          8UL,
          "test element size",
        )
      4 => output[dataspace.data_offset + 1] = b'\x01'
      _ => {
        output[dataspace.data_offset + 1] = b'\x00'
        output[dataspace.data_offset + 2] = b'\x00'
        output[dataspace.data_offset + 3] = b'\x00'
      }
    }
    patch_metadata_checksum_in_place(
      output,
      layout.chunk_start,
      layout.checksum_offset,
    )
    if dataspace.chunk_start != layout.chunk_start {
      patch_metadata_checksum_in_place(
        output,
        dataspace.chunk_start,
        dataspace.checksum_offset,
      )
    }
    let bytes = output.unsafe_reinterpret_as_bytes()
    let sources : Array[&Hdf5Source] = [bytes]
    for
      malformed in [Hdf5File::parse(bytes), Hdf5File::parse_source(sources[0])] {
      for operation in 0..<(if malformed.source is None { 5 } else { 3 }) {
        let error = try {
          match operation {
            0 => malformed.read_dataset_metadata("/data") |> ignore
            1 => malformed.read_dataset("/data") |> ignore
            2 =>
              malformed.read_dataset_selection("/data", Points([[0UL, 0UL]]))
              |> ignore
            3 => malformed.resize_dataset("/data", [3UL, 3UL]) |> ignore
            _ =>
              malformed.patch_dataset_values(
                "/data",
                Int32Values(Array::make(16, 42)),
              )
              |> ignore
          }
          None
        } catch {
          error => Some(error)
        }
        assert_true(error is Some(InvalidField(_)))
      }
    }
  }
  assert_eq(
    integer_values(file.read_dataset("/data")),
    Array::makei(16, index => index.to_int64() + 1L),
  )
}

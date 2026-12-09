///|
fn szip_expected_integers(
  length : Int32,
  scale : Int32,
  modulus : Int32,
) -> Array[Int64] {
  let values : Array[Int64] = []
  for index in 0..<length {
    values.push(
      index.to_int64() * scale.to_int64() % modulus.to_int64() -
      (modulus / 2).to_int64(),
    )
  }
  values
}

///|
test "SZIP fixture decodes widths, byte orders, modes, and edge chunks" {
  let file = Hdf5File::parse(@fs.read_file_to_bytes("testdata/szip_filters.h5"))

  let unsigned : Array[UInt64] = []
  for index in 0..<55 {
    unsigned.push(
      (index.to_int64() * 17L % 200L * 3L % 256L).reinterpret_as_uint64(),
    )
  }
  assert_eq(unsigned_values(file.read_dataset("/u8_nn")), unsigned)

  for
    name in [
      "i16_ec", "i16_be_nn", "i32_nn", "i32_be_ec", "i64_nn", "i64_be_ec", "shuffle_szip",
      "szip_fletcher", "shuffle_szip_fletcher",
    ] {
    let dataset = file.read_dataset("/" + name)
    let length = writer_shape_count(dataset.dataspace.dimensions)
    assert_eq(integer_values(dataset), szip_expected_integers(length, 17, 200))
  }

  let zero_blocks : Array[Int64] = []
  for index in 0..<128 {
    let expected = if index % 32 % 5 == 0 {
      index.to_int64() * 17L % 200L - 100L + 40L
    } else {
      0L
    }
    zero_blocks.push(expected)
  }
  assert_eq(integer_values(file.read_dataset("/zero_blocks")), zero_blocks)
  assert_eq(
    integer_values(file.read_dataset("/partial")),
    szip_expected_integers(7, 11, 90),
  )
  assert_eq(integer_values(file.read_dataset("/missing")), [
    -15L, -8L, -9L, -9L, -9L, -9L, -9L, -9L,
  ])

  let source = Hdf5File::parse_source(
    @fs.read_file_to_bytes("testdata/szip_filters.h5"),
  )
  assert_eq(
    integer_values(source.read_dataset("/i32_be_ec")),
    szip_expected_integers(60, 17, 200),
  )
  match
    source.read_dataset_selection(
      "/i64_nn",
      Hyperslab([1UL, 2UL], [2UL, 2UL], [1UL, 1UL]),
    ).values {
    Integers(values) =>
      assert_eq(values, [
        (1L * 5L + 2L) * 17L % 200L - 100L,
        (1L * 5L + 3L) * 17L % 200L - 100L,
        (2L * 5L + 2L) * 17L % 200L - 100L,
        (2L * 5L + 3L) * 17L % 200L - 100L,
      ])
    _ => abort("expected SZIP integer selection")
  }
}

///|
test "SZIP encoder round trips every supported sample width and mode" {
  let cases : Array[(Array[UInt32], Int32)] = [
    ([169U, 8U, 8U, 13U], 1),
    ([141U, 8U, 16U, 11U], 2),
    ([177U, 8U, 16U, 11U], 2),
    ([169U, 4U, 32U, 9U], 4),
    ([141U, 8U, 32U, 9U], 4),
    ([169U, 8U, 64U, 5U], 8),
    ([149U, 12U, 64U, 13U], 8),
  ]
  for (parameters, element_size) in cases {
    let length = element_size * 41
    let data = Bytes::makei(length, index => {
      ((index * index * 37 + index / element_size * 11 + 3) & 0xFF).to_byte()
    })
    let encoded = encode_szip_chunk(data, parameters)
    let decoded = decode_szip_chunk(encoded, parameters, length)
    assert_eq(decoded, data)
  }
}

///|
test "SZIP rejects malformed parameters and truncated chunks" {
  let error = try {
    decode_szip_chunk(b"\x00\x00\x00\x00", [169U, 8U, 8U], 0) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(error, Some(InvalidField("invalid SZIP filter parameter count")))
  let error = try {
    decode_szip_chunk(b"\x00\x00\x00\x00", [169U, 7U, 8U, 8U], 0) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(error, Some(InvalidField("invalid SZIP pixels per block")))
  let error = try {
    decode_szip_chunk(b"\x01\x00\x00\x00", [169U, 8U, 8U, 8U], 2) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    error,
    Some(InvalidField("SZIP chunk declares a different decoded size")),
  )
}

///|
test "writer emits readable SZIP pipelines across numeric widths" {
  let writer = Hdf5Writer::new()
  let u8 : Array[UInt32] = Array::makei(55, index => {
    ((index * 13) & 255).reinterpret_as_uint()
  })
  let i16 : Array[Int32] = Array::makei(78, index => index * 17 % 200 - 100)
  let i32 : Array[Int32] = Array::makei(68, index => index * 19 % 300 - 150)
  let i64 : Array[Int64] = Array::makei(80, index => {
    (index * 23 % 500 - 250).to_int64()
  })
  writer.add_chunked_dataset("/u8", [5UL, 11UL], [3U, 8U], UInt8Values(u8), filters=[
    Szip(NearestNeighbor, 8),
  ]) catch {
    error => abort("SZIP writer u8: " + error.message())
  }
  writer.add_chunked_dataset("/i16", [6UL, 13UL], [3U, 8U], Int16Values(i16), filters=[
    Shuffle,
    Szip(EntropyCoding, 8),
    Fletcher32,
  ])
  writer.add_chunked_dataset("/i32", [4UL, 17UL], [3U, 9U], Int32Values(i32), filters=[
    Szip(NearestNeighbor, 4),
  ])
  writer.add_chunked_dataset("/i64", [4UL, 20UL], [2U, 5U], Int64Values(i64), filters=[
    Szip(EntropyCoding, 8),
    Fletcher32,
  ])
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  assert_eq(
    unsigned_values(file.read_dataset("/u8")),
    u8.map(value => value.to_uint64()),
  )
  assert_eq(
    integer_values(file.read_dataset("/i16")),
    i16.map(value => value.to_int64()),
  )
  assert_eq(
    integer_values(file.read_dataset("/i32")),
    i32.map(value => value.to_int64()),
  )
  assert_eq(integer_values(file.read_dataset("/i64")), i64)
  let source = Hdf5File::parse_source(bytes)
  assert_eq(integer_values(source.read_dataset("/i64")), i64)
}

///|
test "filtered chunk patches preserve SZIP payloads and free-space accounting" {
  let file = Hdf5File::parse(@fs.read_file_to_bytes("testdata/szip_filters.h5"))
  let replacement : Array[Int32] = Array::makei(36, index => 1000 + index)
  let patched = Hdf5File::parse(
    file.patch_dataset_values("/shuffle_szip", Int32Values(replacement)) catch {
      error => abort("SZIP patch: " + error.message())
    },
  )
  assert_eq(
    integer_values(patched.read_dataset("/shuffle_szip")),
    replacement.map(value => value.to_int64()),
  )
  assert_eq(
    integer_values(patched.read_dataset("/i32_be_ec")),
    szip_expected_integers(60, 17, 200),
  )
  let resized = Hdf5File::parse(
    patched.resize_dataset("/shuffle_szip", [3UL, 9UL]) catch {
      error => abort("SZIP resize: " + error.message())
    },
  )
  assert_eq(resized.read_dataset("/shuffle_szip").dataspace.dimensions, [
    3UL, 9UL,
  ])
}

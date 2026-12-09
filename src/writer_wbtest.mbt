///|
test "writer round-trips groups datasets and attributes" {
  let writer = Hdf5Writer::new()
  writer.add_group("/science/results")
  writer.add_dataset(
    "/science/results/counts",
    [2UL, 2UL],
    Int64Values([1L, -2L, 3L, 4L]),
  )
  writer.add_dataset("/weight", [], Float64Values([1.5]))
  writer.add_dataset("/labels", [2UL], FixedStringValues(["moon", "数据"], 8))
  writer.add_dataset("/empty", [0UL, 3UL], UInt64Values([]))
  writer.add_attribute("/", "title", [], FixedStringValues(["writer demo"], 12))
  writer.add_attribute("/science", "version", [], UInt64Values([1UL]))
  writer.add_attribute(
    "/science/results/counts",
    "unit",
    [],
    FixedStringValues(["items"], 8),
  )

  let encoded = writer.encode()
  let file = Hdf5File::parse(encoded)
  assert_eq(file.superblock.version, 3)
  assert_eq(file.walk().map(node => node.path), [
    "/science", "/science/results", "/science/results/counts", "/weight", "/labels",
    "/empty",
  ])
  assert_eq(integer_values(file.read_dataset("/science/results/counts")), [
    1L, -2L, 3L, 4L,
  ])
  assert_eq(float_values(file.read_dataset("/weight")), [1.5])
  assert_eq(string_values(file.read_dataset("/labels")), ["moon", "数据"])
  assert_eq(unsigned_values(file.read_dataset("/empty")), [])
  match file.attributes("/")[0].values {
    Some(Strings(values)) => assert_eq(values, ["writer demo"])
    _ => abort("expected root string attribute")
  }
  match file.attributes("/science")[0].values {
    Some(UnsignedIntegers(values)) => assert_eq(values, [1UL])
    _ => abort("expected group integer attribute")
  }
  match file.attributes("/science/results/counts")[0].values {
    Some(Strings(values)) => assert_eq(values, ["items"])
    _ => abort("expected dataset string attribute")
  }
}

///|
test "writer emits a user block with relative addresses" {
  let writer = Hdf5Writer::new()
  writer.set_user_block(512)
  writer.add_group("/group")
  writer.add_dataset("/group/values", [4UL], Int64Values([1L, 2L, 3L, 4L]))
  writer.add_attribute(
    "/group/values",
    "unit",
    [],
    FixedStringValues(["count"], 8),
  )

  let bytes = writer.encode()
  for index in 0..<512 {
    assert_eq(bytes[index], b'\x00')
  }
  assert_true(signature_at(bytes, 512))
  let file = Hdf5File::parse(bytes)
  assert_eq(file.superblock.version, 3)
  assert_eq(file.superblock._superblock_offset, 512)
  assert_eq(file.superblock.base_address, 512UL)
  assert_eq(file.superblock.end_of_file_address, bytes.length().to_uint64())
  assert_eq(integer_values(file.read_dataset("/group/values")), [1L, 2L, 3L, 4L])
  match find_attribute(file.attributes("/group/values"), "unit").values {
    Some(Strings(values)) => assert_eq(values, ["count"])
    _ => abort("expected a user-block attribute")
  }
}

///|
test "writer emits caller-provided user-block content" {
  let writer = Hdf5Writer::new()
  let content = Bytes::makei(700, i => ((i * 37 + 11) & 0xFF).to_byte())
  writer.set_user_block_content(content)
  writer.add_dataset("/value", [], UInt64Values([9UL]))
  let bytes = writer.encode()
  assert_eq(bytes.get_view(start=0, end=700).unwrap().to_owned(), content)
  for index in 700..<1024 {
    assert_eq(bytes[index], b'\x00')
  }
  assert_true(signature_at(bytes, 1024))
  let file = Hdf5File::parse(bytes)
  assert_eq(file.superblock.base_address, 1024UL)
  assert_eq(file.superblock.end_of_file_address, bytes.length().to_uint64())
  assert_eq(unsigned_values(file.read_dataset("/value")), [9UL])
}

///|
test "writer validates user-block content" {
  let writer = Hdf5Writer::new()
  let error = try {
    let _ = user_block_size_for_content(1073741825)
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    error,
    Some(InvalidArgument("user block content exceeds 1073741824 bytes")),
  )
  assert_eq(user_block_size_for_content(0), 0)
  assert_eq(user_block_size_for_content(512), 512)
  assert_eq(user_block_size_for_content(513), 1024)
  writer.set_user_block_content(Bytes::make(512, b'x'))
  writer.set_user_block(512)
  writer.add_dataset("/empty", [], UInt64Values([0UL]))
  let bytes = writer.encode()
  for index in 0..<512 {
    assert_eq(bytes[index], b'\x00')
  }
}

///|
test "writer emits user blocks larger than one MiB" {
  let writer = Hdf5Writer::new()
  writer.set_user_block(2 * 1024 * 1024)
  writer.add_dataset("/value", [], UInt64Values([9UL]))
  let bytes = writer.encode()
  assert_true(signature_at(bytes, 2 * 1024 * 1024))
  assert_eq(bytes[0], b'\x00')
  assert_eq(bytes[2 * 1024 * 1024 - 1], b'\x00')
  let file = Hdf5File::parse(bytes)
  assert_eq(file.superblock.base_address, (2 * 1024 * 1024).to_uint64())
  assert_eq(unsigned_values(file.read_dataset("/value")), [9UL])
  let source_file = Hdf5File::parse_source(bytes)
  assert_eq(source_file.superblock._superblock_offset, 2 * 1024 * 1024)
  assert_eq(unsigned_values(source_file.read_dataset("/value")), [9UL])
}

///|
test "writer promotes user-block content above one MiB" {
  let writer = Hdf5Writer::new()
  let length = 1024 * 1024 + 1
  let content = Bytes::makei(length, index => {
    ((index * 37 + 11) & 0xFF).to_byte()
  })
  writer.set_user_block_content(content)
  writer.add_dataset("/value", [], UInt64Values([5UL]))
  let bytes = writer.encode()
  assert_true(signature_at(bytes, 2 * 1024 * 1024))
  assert_eq(bytes.get_view(start=0, end=length).unwrap().to_owned(), content)
  assert_eq(bytes[length], b'\x00')
  let file = Hdf5File::parse(bytes)
  assert_eq(file.superblock.base_address, (2 * 1024 * 1024).to_uint64())
  assert_eq(unsigned_values(file.read_dataset("/value")), [5UL])
}

///|
test "user-block patches keep an absolute end-of-file address" {
  let writer = Hdf5Writer::new()
  writer.set_user_block(1024)
  writer.add_compact_dataset(
    "/labels",
    [2UL],
    VariableStringValues(["one", "two"]),
  )
  let original = writer.encode()
  let file = Hdf5File::parse(original)
  let patched = file.patch_dataset_values(
    "/labels",
    VariableStringValues(["a longer value", "second"]),
  )
  assert_true(patched.length() > original.length())
  let patched_file = Hdf5File::parse(patched)
  assert_eq(patched_file.superblock.base_address, 1024UL)
  assert_eq(
    patched_file.superblock.end_of_file_address,
    patched.length().to_uint64(),
  )
  assert_eq(string_values(patched_file.read_dataset("/labels")), [
    "a longer value", "second",
  ])
}

///|
test "writer rejects invalid user block sizes" {
  for size in [-1, 1, 511, 513, 1048577, 2147483647] {
    let writer = Hdf5Writer::new()
    let error = try {
      writer.set_user_block(size)
      None
    } catch {
      error => Some(error)
    }
    assert_eq(
      error,
      Some(
        InvalidArgument(
          "user block size must be zero or a power of two of at least 512 bytes",
        ),
      ),
    )
  }
}

///|
test "writer emits compact datasets and patches them in place" {
  let writer = Hdf5Writer::new()
  writer.add_compact_dataset("/scalar", [], Int64Values([42L]))
  writer.add_compact_dataset("/values", [4UL], Int32Values([1, 2, 3, 4]))
  writer.add_compact_dataset(
    "/half",
    [3UL],
    Float16Values([Float(-1.5), Float(0.25), Float(1024.0)]),
  )
  writer.add_compact_dataset(
    "/names",
    [2UL],
    VariableStringValues(["moon", "数据"]),
  )
  writer.add_attribute("/values", "unit", [], FixedStringValues(["items"], 8))
  let encoded = writer.encode()
  let file = Hdf5File::parse(encoded)
  for path in ["/scalar", "/values", "/half", "/names"] {
    assert_eq(file.read_dataset_metadata(path).layout.kind(), Compact)
  }
  assert_eq(integer_values(file.read_dataset("/scalar")), [42L])
  assert_eq(integer_values(file.read_dataset("/values")), [1L, 2L, 3L, 4L])
  assert_eq(float_values(file.read_dataset("/half")), [-1.5, 0.25, 1024.0])
  assert_eq(string_values(file.read_dataset("/names")), ["moon", "数据"])

  let patched = file.patch_dataset_values("/values", Int32Values([9, 8, 7, 6]))
  let patched_file = Hdf5File::parse(patched)
  assert_eq(
    patched_file.read_dataset_metadata("/values").layout.kind(),
    Compact,
  )
  assert_eq(integer_values(patched_file.read_dataset("/values")), [
    9L, 8L, 7L, 6L,
  ])
  assert_eq(string_values(patched_file.read_dataset("/names")), [
    "moon", "数据",
  ])
  match patched_file.attributes("/values")[0].values {
    Some(Strings(values)) => assert_eq(values, ["items"])
    _ => abort("expected compact dataset attribute")
  }
}

///|
test "writer stores fill values on contiguous and compact datasets" {
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/contiguous",
    [3UL],
    Int32Values([1, 2, 3]),
    fill_value=Int32Values([-7]),
  )
  writer.add_compact_dataset(
    "/compact",
    [3UL],
    Int32Values([4, 5, 6]),
    fill_value=Int32Values([-7]),
  )
  writer.add_compact_dataset(
    "/names",
    [2UL],
    VariableStringValues(["moon", "数据"]),
    fill_value=VariableStringValues(["missing"]),
  )
  let file = Hdf5File::parse(writer.encode())
  for path in ["/contiguous", "/compact"] {
    let metadata = file.read_dataset_metadata(path)
    let header = file.object_header_at(file.resolve(path).address)
    assert_true(header.first(msg_fill_value) is Some(_))
    assert_eq(
      dataset_fill_value(header, metadata.datatype),
      b"\xf9\xff\xff\xff",
    )
  }
  assert_eq(integer_values(file.read_dataset("/contiguous")), [1L, 2L, 3L])
  assert_eq(integer_values(file.read_dataset("/compact")), [4L, 5L, 6L])
  assert_eq(string_values(file.read_dataset("/names")), ["moon", "数据"])
  let names_header = file.object_header_at(file.resolve("/names").address)
  assert_true(names_header.first(msg_fill_value) is Some(_))

  let mismatch = try {
    let invalid = Hdf5Writer::new()
    invalid.add_dataset(
      "/bad",
      [1UL],
      Int32Values([1]),
      fill_value=Int64Values([-1L]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    mismatch,
    Some(InvalidArgument("fill value must be one value of the dataset type")),
  )
}

///|
test "writer enforces the HDF5 compact dataset payload boundary" {
  let writer = Hdf5Writer::new()
  writer.add_compact_dataset(
    "/boundary",
    [65524UL],
    UInt8Values(Array::make(65524, 1U)),
  )
  let file = Hdf5File::parse(writer.encode())
  assert_eq(file.read_dataset_metadata("/boundary").layout.kind(), Compact)
  match file.read_dataset("/boundary").values {
    UnsignedIntegers(items) => {
      assert_eq(items.length(), 65524)
      assert_eq(items[0], 1UL)
      assert_eq(items[65523], 1UL)
    }
    _ => fail("expected boundary compact integer values")
  }
  let oversized = Hdf5Writer::new()
  let error = try {
    oversized.add_compact_dataset(
      "/large",
      [65525UL],
      UInt8Values(Array::make(65525, 0U)),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    error,
    Some(InvalidArgument("compact dataset values exceed 65524 bytes")),
  )
}

///|
test "writer encodes complex values as canonical real and imaginary compounds" {
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/complex64",
    [2UL],
    Complex64Values([(1.5, -2.25), (3.0, 4.5)]),
  )
  writer.add_dataset("/complex128", [1UL], Complex128Values([(-5.5, 6.25)]))
  writer.add_attribute(
    "/complex64",
    "prototype",
    [],
    Complex128Values([(7.5, -8.25)]),
  )

  let file = Hdf5File::parse(writer.encode())
  let complex64 = file.read_dataset("/complex64")
  assert_eq(complex64.datatype.class, 6)
  assert_eq(complex64.datatype.size, 8)
  assert_eq(complex64.datatype.compound_members.map(field => field.name), [
    "r", "i",
  ])
  assert_eq(complex64.datatype.compound_members.map(field => field.offset), [
    0, 4,
  ])
  match complex64.values {
    Structured(
      [
        Compound(
          [
            { name: "r", value: FloatingPoint(1.5), },
            { name: "i", value: FloatingPoint(-2.25), },
          ]
        ),
        Compound(
          [
            { name: "r", value: FloatingPoint(3.0), },
            { name: "i", value: FloatingPoint(4.5), },
          ]
        ),
      ]
    ) => ()
    _ => abort("expected complex64 values")
  }
  let complex128 = file.read_dataset("/complex128")
  assert_eq(complex128.datatype.size, 16)
  assert_eq(complex128.datatype.compound_members.map(field => field.offset), [
    0, 8,
  ])
  match file.attributes("/complex64")[0].values {
    Some(
      Structured(
        [
          Compound(
            [
              { name: "r", value: FloatingPoint(7.5), },
              { name: "i", value: FloatingPoint(-8.25), },
            ]
          ),
        ]
      )
    ) => ()
    _ => abort("expected complex attribute")
  }
}

///|
test "writer supports explicit compound offsets and padding" {
  let padded_type = Datatype::write_compound_with_layout(
    [
      { name: "tag", offset: 0, datatype: Datatype::write_integer(false, 1), },
      { name: "count", offset: 4, datatype: Datatype::write_integer(true, 4), },
      { name: "weight", offset: 8, datatype: Datatype::write_float(8), },
      { name: "code", offset: 16, datatype: Datatype::write_integer(false, 2), },
    ],
    24,
  )
  let first = Compound([
    { name: "tag", value: UnsignedInteger(7UL), },
    { name: "count", value: SignedInteger(-5L), },
    { name: "weight", value: FloatingPoint(1.5), },
    { name: "code", value: UnsignedInteger(0x1234UL), },
  ])
  let second = Compound([
    { name: "tag", value: UnsignedInteger(255UL), },
    { name: "count", value: SignedInteger(42L), },
    { name: "weight", value: FloatingPoint(-2.25), },
    { name: "code", value: UnsignedInteger(65535UL), },
  ])
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/padded",
    [2UL],
    StructuredValues(padded_type, [first, second]),
    fill_value=StructuredValues(padded_type, [first]),
  )
  writer.add_attribute(
    "/padded",
    "prototype",
    [],
    StructuredValues(padded_type, [second]),
  )
  let file = Hdf5File::parse(writer.encode())
  let dataset = file.read_dataset("/padded")
  assert_eq(dataset.datatype.size, 24)
  assert_eq(dataset.datatype.compound_members.map(field => field.name), [
    "tag", "count", "weight", "code",
  ])
  assert_eq(dataset.datatype.compound_members.map(field => field.offset), [
    0, 4, 8, 16,
  ])
  match dataset.values {
    Structured(values) => assert_eq(values, [first, second])
    _ => fail("expected explicit-layout compound dataset values")
  }
  let metadata = file.read_dataset_metadata("/padded")
  let address = metadata.layout.data_address.to_int()
  for record in 0..<2 {
    let base = address + record * 24
    for offset in [1, 2, 3, 18, 19, 20, 21, 22, 23] {
      assert_eq(file.bytes.unsafe_get(base + offset), b'\x00')
    }
  }
  match file.read_attribute("/padded", "prototype").values.unwrap() {
    Structured(values) => assert_eq(values, [second])
    _ => fail("expected explicit-layout compound attribute value")
  }

  let source_type = Datatype::write_compound([
    ("tag", Datatype::write_integer(false, 1)),
    ("count", Datatype::write_integer(true, 4)),
    ("weight", Datatype::write_float(8)),
    ("code", Datatype::write_integer(false, 2)),
  ])
  assert_true(source_type.can_convert_to(padded_type))
  assert_eq(source_type.convert_value(first, padded_type), first)

  let replacement = [second, first]
  let patched = file.patch_dataset_values(
    "/padded",
    StructuredValues(padded_type, replacement),
  )
  let patched_file = Hdf5File::parse(patched)
  match patched_file.read_dataset("/padded").values {
    Structured(values) => assert_eq(values, replacement)
    _ => fail("expected patched explicit-layout compound values")
  }
  let patched_attribute = patched_file.patch_attribute_values(
    "/padded",
    "prototype",
    StructuredValues(padded_type, [first]),
  )
  match
    Hdf5File::parse(patched_attribute).read_attribute("/padded", "prototype").values.unwrap() {
    Structured(values) => assert_eq(values, [first])
    _ => fail("expected patched explicit-layout compound attribute")
  }
}

///|
test "compound layout rejects overlap truncation and duplicate names" {
  let byte_type = Datatype::write_integer(false, 1)
  let word_type = Datatype::write_integer(false, 4)
  let overlap = try {
    Datatype::write_compound_with_layout(
      [
        { name: "a", offset: 0, datatype: word_type, },
        { name: "b", offset: 2, datatype: word_type, },
      ],
      8,
    )
    |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(overlap, Some(InvalidArgument("compound writer members overlap")))
  let truncated = try {
    Datatype::write_compound_with_layout(
      [{ name: "a", offset: 6, datatype: word_type, }],
      8,
    )
    |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    truncated,
    Some(InvalidArgument("compound member extends beyond datatype size")),
  )
  let duplicate = try {
    Datatype::write_compound_with_layout(
      [
        { name: "a", offset: 0, datatype: byte_type, },
        { name: "a", offset: 2, datatype: byte_type, },
      ],
      4,
    )
    |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(duplicate, Some(InvalidArgument("duplicate compound member name")))
}

///|
test "writer uses dense links and attributes above the compact threshold" {
  let writer = Hdf5Writer::new()
  writer.add_group("/dense")
  for index in 0..<9 {
    writer.add_dataset(
      "/dense/value_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
    writer.add_attribute(
      "/dense",
      "dense_attr_" + index.to_string(),
      [],
      UInt64Values([(index + 10).to_uint64()]),
    )
  }
  writer.add_external_link("/dense", "external", "target.h5", "/value_0")
  writer.add_attribute(
    "/dense",
    "dense_text",
    [],
    VariableStringValues(["密集属性"]),
  )
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let header = parse_object_header(
    bytes,
    file.resolve("/dense").address,
    8,
    8,
    0UL,
  )
  assert_eq(file.links(header).length(), 10)
  let attributes = file.attributes("/dense")
  assert_eq(attributes.length(), 10)
  match attributes.search_by(attribute => attribute.name == "dense_text") {
    Some(index) =>
      match attributes[index].values {
        Some(Strings(values)) => assert_eq(values, ["密集属性"])
        _ => abort("expected dense variable-length string attribute")
      }
    None => abort("expected dense_text attribute")
  }
  assert_eq(unsigned_values(file.read_dataset("/dense/value_8")), [8UL])
  for message_type in [msg_link_info, msg_attribute_info] {
    let info = header.find(message_type)[0]
    let reader = Reader::new(info.data)
    assert_eq(reader.read_u8(), b'\x00')
    assert_eq(reader.read_u8(), b'\x03')
    reader.skip(if message_type == msg_link_info { 8 } else { 2 })
    for _ in 0..<3 {
      assert_true(reader.read_uint_le(8) != 0xFFFFFFFFFFFFFFFFUL)
    }
  }
  assert_true(!header.messages.any(message => message.msg_type == msg_link))
  assert_true(
    !header.messages.any(message => message.msg_type == msg_attribute),
  )

  let compact = Hdf5Writer::new()
  compact.add_group("/compact")
  for index in 0..<8 {
    compact.add_dataset(
      "/compact/value_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  let compact_bytes = compact.encode()
  let compact_file = Hdf5File::parse(compact_bytes)
  let compact_header = parse_object_header(
    compact_bytes,
    compact_file.resolve("/compact").address,
    8,
    8,
    0UL,
  )
  let info = compact_header.find(msg_link_info)[0]
  let info_reader = Reader::new(info.data)
  info_reader.skip(2)
  assert_eq(info_reader.read_uint_le(8), 0xFFFFFFFFFFFFFFFFUL)
  assert_eq(info_reader.read_uint_le(8), 0xFFFFFFFFFFFFFFFFUL)
}

///|
fn writer_test_btree_depth(
  bytes : Bytes,
  address : UInt64,
) -> Int32 raise Hdf5Error {
  let start = source_address_to_offset(address, 0UL).to_int()
  let reader = Reader::at(bytes, start)
  guard reader.read_bytes(4) == b"BTHD" else {
    raise InvalidField("expected a v2 B-tree header")
  }
  reader.skip(1 + 1 + 4 + 2)
  reader.read_u16_le().to_int()
}

///|
test "writer dense metadata spans multiple B-tree nodes" {
  let writer = Hdf5Writer::new()
  writer.add_group("/large")
  for index in 0..<1200 {
    writer.add_dataset(
      "/large/link_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  for index in 0..<600 {
    writer.add_attribute(
      "/large",
      "attr_" + index.to_string(),
      [],
      UInt64Values([(index + 1000).to_uint64()]),
    )
  }
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let object = file.resolve("/large")
  let header = parse_object_header(bytes, object.address, 8, 8, 0UL)
  assert_eq(file.links(header).length(), 1200)
  let attributes = file.attributes("/large")
  assert_eq(attributes.length(), 600)
  assert_eq(attributes[0].name, "attr_0")
  assert_eq(attributes[599].name, "attr_599")
  assert_eq(unsigned_values(file.read_dataset("/large/link_1199")), [1199UL])
  for message_type in [msg_link_info, msg_attribute_info] {
    let reader = Reader::new(header.find(message_type)[0].data)
    assert_eq(reader.read_u8(), b'\x00')
    assert_eq(reader.read_u8(), b'\x03')
    reader.skip(if message_type == msg_link_info { 8 } else { 2 })
    reader.skip(8)
    let index_address = reader.read_uint_le(8)
    assert_true(writer_test_btree_depth(bytes, index_address) > 0)
  }
}

///|
test "writer indexes dense links and attributes by creation order" {
  let writer = Hdf5Writer::new()
  writer.add_group("/ordered")
  let link_names = [
    "zeta", "alpha", "mu", "beta", "omega", "delta", "theta", "gamma", "sigma", "kappa",
  ]
  for index in 0..<link_names.length() {
    writer.add_dataset(
      "/ordered/" + link_names[index],
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  let attribute_names = [
    "version", "units", "title", "owner", "status", "source", "time", "kind", "tag",
    "note",
  ]
  for index in 0..<attribute_names.length() {
    writer.add_attribute(
      "/ordered",
      attribute_names[index],
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let object = file.resolve("/ordered")
  let header = parse_object_header(bytes, object.address, 8, 8, 0UL)
  assert_eq(file.links(header).map(link => link.name), link_names)
  assert_eq(
    file.attributes("/ordered").map(attribute => attribute.name),
    attribute_names,
  )
  for message_type in [msg_link_info, msg_attribute_info] {
    let reader = Reader::new(header.find(message_type)[0].data)
    assert_eq(reader.read_u8(), b'\x00')
    assert_eq(reader.read_u8(), b'\x03')
    assert_eq(
      reader.read_uint_le(if message_type == msg_link_info { 8 } else { 2 }),
      if message_type == msg_link_info {
        10UL
      } else {
        9UL
      },
    )
  }
}

///|
test "writer stores dense links beyond the 16-bit record boundary" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [], UInt64Values([7UL]))
  writer.add_group("/links")
  let link_count = 65536
  for index in 0..<link_count {
    writer.add_soft_link("/links", "link_" + index.to_string(), "/target")
  }
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let object = file.resolve("/links")
  let header = parse_object_header(bytes, object.address, 8, 8, 0UL)
  let links = file.links(header)
  assert_eq(links.length(), link_count)
  assert_eq(links[0].name, "link_0")
  assert_eq(links[link_count - 1].name, "link_65535")
  assert_true(!header.messages.any(message => message.msg_type == msg_link))
  let info = header.find(msg_link_info)[0]
  let reader = Reader::new(info.data)
  assert_eq(reader.read_u8(), b'\x00')
  assert_eq(reader.read_u8(), b'\x03')
  assert_eq(reader.read_uint_le(8), link_count.to_uint64())
  for _ in 0..<3 {
    assert_true(reader.read_uint_le(8) != 0xFFFFFFFFFFFFFFFFUL)
  }

  let edited = file.add_soft_link("/links", "link_after", "/target")
  let edited_file = Hdf5File::parse(edited)
  let edited_object = edited_file.resolve("/links")
  let edited_header = parse_object_header(
    edited,
    edited_object.address,
    8,
    8,
    0UL,
  )
  let edited_links = edited_file.links(edited_header)
  assert_eq(edited_links.length(), link_count + 1)
  assert_eq(edited_links[link_count].name, "link_after")
}

///|
fn writer_test_attribute_name(
  payload : Bytes,
) -> (String, Int32) raise Hdf5Error {
  let reader = Reader::new(payload)
  let version = reader.read_u8().to_int()
  let flags = reader.read_u8().to_int()
  let name_size = reader.read_u16_le().to_int()
  let _datatype_size = reader.read_u16_le()
  let _dataspace_size = reader.read_u16_le()
  if version >= 3 {
    let _encoding = reader.read_u8()
  }
  (decode_c_string(reader.read_bytes(name_size)), flags)
}

///|
fn writer_test_dense_attribute_payloads(
  bytes : Bytes,
  address : UInt64,
) -> Array[Bytes] raise Hdf5Error {
  let header = parse_object_header(bytes, address, 8, 8, 0UL)
  let info = match header.first(msg_attribute_info) {
    Some(message) => message.data
    None => raise InvalidField("dense attributes have no info message")
  }
  let reader = Reader::new(info)
  let _version = reader.read_u8()
  let flags = reader.read_u8().to_int()
  if (flags & 0x01) != 0 {
    reader.skip(2)
  }
  let heap_address = reader.read_uint_le(8)
  let name_index_address = reader.read_uint_le(8)
  let heap = parse_fractal_heap(bytes, heap_address, 8, 8, 0UL)
  let records = read_metadata_btree_records(
    bytes,
    name_index_address,
    8,
    8,
    0UL,
    [8, 9],
  )
  let payloads : Array[Bytes] = []
  for record in records {
    if (record.flags.to_int() & shared_message_flag) == 0 {
      payloads.push(heap.get_data(record.heap_id))
    }
  }
  payloads
}

///|
fn writer_test_filter_message(
  bytes : Bytes,
  address : UInt64,
) -> (Int32, Bytes) raise Hdf5Error {
  let header = parse_object_header(bytes, address, 8, 8, 0UL)
  match header.first(msg_filter_pipeline) {
    Some(message) => (message.flags.to_int(), message.data)
    None => raise InvalidField("dataset has no filter pipeline message")
  }
}

///|
fn writer_test_shared_heap_id(payload : Bytes) -> Bytes raise Hdf5Error {
  let reader = Reader::new(payload)
  guard reader.read_u8() == b'\x03' && reader.read_u8() == b'\x01' else {
    raise InvalidField("expected a SOHM heap-ID wrapper")
  }
  let id = reader.read_bytes(8)
  guard reader.remaining() == 0 else {
    raise InvalidField("shared filter pipeline has trailing bytes")
  }
  id
}

///|
test "writer shares attributes through SOHM" {
  let writer = Hdf5Writer::new()
  writer.set_attribute_sharing(true)
  writer.set_fill_sharing(true)
  writer.add_group("/shared")
  writer.add_dataset("/shared/value", [1UL], UInt64Values([7UL]))
  writer.add_attribute("/shared/value", "compact", [], UInt64Values([7UL]))
  writer.add_group("/shared/duplicate")
  writer.add_attribute("/shared/duplicate", "compact", [], UInt64Values([7UL]))
  writer.add_group("/shared/dense")
  for index in 0..<10 {
    writer.add_attribute(
      "/shared/dense",
      "shared_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  writer.add_attribute(
    "/shared/dense",
    "text",
    [],
    VariableStringValues(["共享属性"]),
  )
  let large = "l".repeat(5000)
  writer.add_attribute(
    "/shared/dense",
    "large",
    [],
    FixedStringValues([large], 5000),
  )
  writer.add_group("/shared/large")
  let large_first = "a".repeat(5000)
  let large_second = "b".repeat(5000)
  writer.add_attribute(
    "/shared/large",
    "first",
    [],
    FixedStringValues([large_first], 5000),
  )
  writer.add_attribute(
    "/shared/large",
    "second",
    [],
    FixedStringValues([large_second], 5000),
  )
  writer.add_group("/shared/all")
  for index in 0..<9 {
    writer.add_attribute(
      "/shared/all",
      "all_" + index.to_string(),
      [],
      UInt64Values([(index + 20).to_uint64()]),
    )
  }
  writer.add_group("/shared/fills")
  for (name, fill) in [("negative", -7L), ("positive", 23L)] {
    writer.add_extensible_dataset(
      "/shared/fills/" + name,
      [0UL],
      [None],
      [1U],
      Int64Values([]),
      fill_value=Int64Values([fill]),
    )
    writer.resize_dataset("/shared/fills/" + name, [3UL])
  }
  writer.add_extensible_dataset(
    "/shared/fills/duplicate_negative",
    [0UL],
    [None],
    [1U],
    Int64Values([]),
    fill_value=Int64Values([-7L]),
  )
  writer.resize_dataset("/shared/fills/duplicate_negative", [3UL])
  let layout = assign_writable_addresses(
    writer,
    initial_writable_objects(writer),
  ) catch {
    error => abort("layout failed: " + error.message())
  }
  match layout.shared {
    Some(shared) => {
      assert_eq(shared.attributes.length(), 25)
      assert_eq(shared.message_count, 26)
      assert_eq(shared.fills.length(), 3)
      assert_eq(shared.message_types, 0x1020)
      let compact = match
        writer_shared_attribute(shared.attributes, "/shared/value", "compact") {
        Some(attribute) => attribute
        None => abort("expected compact shared attribute")
      }
      let duplicate = match
        writer_shared_attribute(
          shared.attributes,
          "/shared/duplicate",
          "compact",
        ) {
        Some(attribute) => attribute
        None => abort("expected duplicate shared attribute")
      }
      assert_eq(compact.id, duplicate.id)
      let negative = match
        writer_shared_fill(shared.fills, "/shared/fills/negative") {
        Some(fill) => fill
        None => abort("expected shared negative fill")
      }
      let duplicate_negative = match
        writer_shared_fill(shared.fills, "/shared/fills/duplicate_negative") {
        Some(fill) => fill
        None => abort("expected duplicate shared negative fill")
      }
      let positive = match
        writer_shared_fill(shared.fills, "/shared/fills/positive") {
        Some(fill) => fill
        None => abort("expected shared positive fill")
      }
      assert_eq(negative.id, duplicate_negative.id)
      assert_true(negative.id != positive.id)
    }
    None => abort("expected shared-message metadata")
  }

  let bytes = writer.encode() catch {
    error => abort("encode failed: " + error.message())
  }
  assert_true(bytes.find(b"SMTB") is Some(_))
  let file = Hdf5File::parse(bytes) catch {
    error => abort("parse failed: " + error.message())
  }
  let compact_header = parse_object_header(
    bytes,
    file.resolve("/shared/value").address,
    8,
    8,
    0UL,
  )
  match compact_header.first(msg_attribute) {
    Some(message) => assert_true((message.flags.to_int() & 0x02) != 0)
    None => abort("expected compact shared attribute")
  }
  for
    entry in writer_test_dense_attribute_payloads(
      bytes,
      file.resolve("/shared/dense").address,
    ) {
    let (name, flags) = writer_test_attribute_name(entry)
    if name == "large" {
      assert_eq(flags & shared_message_flag, shared_message_flag)
    }
  }
  let large_header = parse_object_header(
    bytes,
    file.resolve("/shared/large").address,
    8,
    8,
    0UL,
  )
  let large_messages = large_header.find(msg_attribute)
  assert_eq(large_messages.length(), 2)
  for message in large_messages {
    assert_eq(message.flags.to_int() & shared_message_flag, shared_message_flag)
    assert_eq(message.data[0], b'\x03')
    assert_eq(message.data[1], b'\x01')
  }
  for
    (name, fill) in [
      ("negative", -7L),
      ("positive", 23L),
      ("duplicate_negative", -7L),
    ] {
    let path = "/shared/fills/" + name
    let fill_header = parse_object_header(
      bytes,
      file.resolve(path).address,
      8,
      8,
      0UL,
    )
    match fill_header.first(msg_fill_value) {
      Some(message) => {
        assert_eq(message.flags.to_int() & shared_message_flag, 0x02)
        assert_eq(message.data[0], b'\x03')
        assert_eq(message.data[1], b'\x01')
      }
      None => abort("expected shared fill message")
    }
    assert_eq(integer_values(file.read_dataset(path)), [fill, fill, fill])
  }
  let attributes = file.attributes("/shared/dense") catch {
    error => abort("attributes failed: " + error.message())
  }
  let duplicate_attributes = file.attributes("/shared/duplicate") catch {
    error => abort("duplicate attributes failed: " + error.message())
  }
  match duplicate_attributes[0].values {
    Some(UnsignedIntegers(values)) => assert_eq(values, [7UL])
    _ => abort("expected deduplicated integer attribute")
  }
  assert_eq(attributes.length(), 12)
  for index in 0..<10 {
    match
      attributes.search_by(attribute => {
        attribute.name == "shared_" + index.to_string()
      }) {
      Some(position) =>
        match attributes[position].values {
          Some(UnsignedIntegers(values)) =>
            assert_eq(values, [index.to_uint64()])
          _ => abort("expected shared integer attribute")
        }
      None => abort("expected shared attribute")
    }
  }
  match attributes.search_by(attribute => attribute.name == "text") {
    Some(position) =>
      match attributes[position].values {
        Some(Strings(values)) => assert_eq(values, ["共享属性"])
        _ => abort("expected shared variable string")
      }
    None => abort("expected shared text attribute")
  }
  match attributes.search_by(attribute => attribute.name == "large") {
    Some(position) =>
      match attributes[position].values {
        Some(Strings(values)) => assert_eq(values, [large])
        _ => abort("expected shared large string")
      }
    None => abort("expected large attribute")
  }
  let large_attributes = file.attributes("/shared/large") catch {
    error => abort("large attributes failed: " + error.message())
  }
  assert_eq(large_attributes.length(), 2)
  for (name, value) in [("first", large_first), ("second", large_second)] {
    match large_attributes.search_by(attribute => attribute.name == name) {
      Some(position) =>
        match large_attributes[position].values {
          Some(Strings(values)) => assert_eq(values, [value])
          _ => abort("expected shared large string")
        }
      None => abort("expected large shared-field attribute")
    }
  }
  let all_shared = file.attributes("/shared/all") catch {
    error => abort("all-shared attributes failed: " + error.message())
  }
  assert_eq(all_shared.length(), 9)
  for index in 0..<9 {
    match
      all_shared.search_by(attribute => {
        attribute.name == "all_" + index.to_string()
      }) {
      Some(position) =>
        match all_shared[position].values {
          Some(UnsignedIntegers(values)) =>
            assert_eq(values, [(index + 20).to_uint64()])
          _ => abort("expected all-shared integer attribute")
        }
      None => abort("expected all-shared attribute")
    }
  }
  let all_header = parse_object_header(
    bytes,
    file.resolve("/shared/all").address,
    8,
    8,
    0UL,
  )
  let all_info = match all_header.first(msg_attribute_info) {
    Some(message) => message.data
    None => abort("expected all-shared attribute info")
  }
  let all_reader = Reader::new(all_info)
  let _version = all_reader.read_u8()
  let all_flags = all_reader.read_u8().to_int()
  if (all_flags & 0x01) != 0 {
    all_reader.skip(2)
  }
  let all_heap_address = all_reader.read_uint_le(8)
  let all_heap = parse_fractal_heap(bytes, all_heap_address, 8, 8, 0UL)
  assert_eq(all_heap.blocks.length(), 0)
}

///|
test "writer shares encoded filter pipelines through SOHM" {
  let writer = Hdf5Writer::new()
  writer.set_filter_sharing(true)
  writer.add_group("/filters")
  let shared_pipeline = [Shuffle, Deflate(6), Fletcher32]
  writer.add_chunked_dataset(
    "/filters/fixed_a",
    [4UL],
    [2U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
    filters=shared_pipeline,
  )
  writer.add_chunked_dataset(
    "/filters/fixed_b",
    [4UL],
    [2U],
    Int64Values([5L, 6L, 7L, 8L]),
    fill_value=Int64Values([-2L]),
    filters=shared_pipeline,
  )
  writer.add_extensible_dataset(
    "/filters/growing",
    [4UL],
    [None],
    [2U],
    Int64Values([9L, 10L, 11L, 12L]),
    fill_value=Int64Values([-3L]),
    filters=shared_pipeline,
  )
  writer.add_chunked_dataset(
    "/filters/different",
    [4UL],
    [2U],
    Int64Values([13L, 14L, 15L, 16L]),
    filters=[Deflate(9)],
  )
  writer.add_chunked_dataset(
    "/filters/scale_a",
    [4UL],
    [2U],
    Int32Values([1, 2, 3, 4]),
    fill_value=Int32Values([-1]),
    filters=[ScaleOffset(4)],
  )
  writer.add_chunked_dataset(
    "/filters/scale_b",
    [4UL],
    [2U],
    Int32Values([5, 6, 7, 8]),
    fill_value=Int32Values([-2]),
    filters=[ScaleOffset(4)],
  )

  let layout = assign_writable_addresses(
    writer,
    initial_writable_objects(writer),
  ) catch {
    error => abort("layout failed: " + error.message())
  }
  let (fixed_id, growing_id, different_id, scale_a_id, scale_b_id) = match
    layout.shared {
    Some(shared) => {
      assert_eq(shared.filters.length(), 6)
      assert_eq(shared.message_count, 4)
      assert_eq(shared.message_types, 1 << 0x0B)
      let fixed_a = match
        writer_shared_filter(shared.filters, "/filters/fixed_a") {
        Some(filter) => filter
        None => abort("expected shared fixed pipeline")
      }
      let fixed_b = match
        writer_shared_filter(shared.filters, "/filters/fixed_b") {
        Some(filter) => filter
        None => abort("expected duplicate fixed pipeline")
      }
      let growing = match
        writer_shared_filter(shared.filters, "/filters/growing") {
        Some(filter) => filter
        None => abort("expected shared growing pipeline")
      }
      let different = match
        writer_shared_filter(shared.filters, "/filters/different") {
        Some(filter) => filter
        None => abort("expected distinct pipeline")
      }
      let scale_a = match
        writer_shared_filter(shared.filters, "/filters/scale_a") {
        Some(filter) => filter
        None => abort("expected first scale-offset pipeline")
      }
      let scale_b = match
        writer_shared_filter(shared.filters, "/filters/scale_b") {
        Some(filter) => filter
        None => abort("expected second scale-offset pipeline")
      }
      assert_eq(fixed_a.id, fixed_b.id)
      assert_eq(fixed_a.id, growing.id)
      assert_true(fixed_a.id != different.id)
      assert_true(scale_a.id != scale_b.id)
      (fixed_a.id, growing.id, different.id, scale_a.id, scale_b.id)
    }
    None => abort("expected shared filter metadata")
  }

  let bytes = writer.encode() catch {
    error => abort("encode failed: " + error.message())
  }
  let file = Hdf5File::parse(bytes) catch {
    error => abort("parse failed: " + error.message())
  }
  assert_eq(integer_values(file.read_dataset("/filters/fixed_a")), [
    1L, 2L, 3L, 4L,
  ])
  assert_eq(integer_values(file.read_dataset("/filters/fixed_b")), [
    5L, 6L, 7L, 8L,
  ])
  assert_eq(integer_values(file.read_dataset("/filters/growing")), [
    9L, 10L, 11L, 12L,
  ])
  assert_eq(integer_values(file.read_dataset("/filters/different")), [
    13L, 14L, 15L, 16L,
  ])
  assert_eq(integer_values(file.read_dataset("/filters/scale_a")), [
    1L, 2L, 3L, 4L,
  ])
  assert_eq(integer_values(file.read_dataset("/filters/scale_b")), [
    5L, 6L, 7L, 8L,
  ])
  let (fixed_flags, fixed_payload) = writer_test_filter_message(
    bytes,
    file.resolve("/filters/fixed_a").address,
  ) catch {
    error => abort("fixed filter message failed: " + error.message())
  }
  let (growing_flags, growing_payload) = writer_test_filter_message(
    bytes,
    file.resolve("/filters/growing").address,
  ) catch {
    error => abort("growing filter message failed: " + error.message())
  }
  let (different_flags, different_payload) = writer_test_filter_message(
    bytes,
    file.resolve("/filters/different").address,
  ) catch {
    error => abort("different filter message failed: " + error.message())
  }
  let (scale_a_flags, scale_a_payload) = writer_test_filter_message(
    bytes,
    file.resolve("/filters/scale_a").address,
  ) catch {
    error => abort("first scale-offset message failed: " + error.message())
  }
  let (scale_b_flags, scale_b_payload) = writer_test_filter_message(
    bytes,
    file.resolve("/filters/scale_b").address,
  ) catch {
    error => abort("second scale-offset message failed: " + error.message())
  }
  assert_eq(fixed_flags & shared_message_flag, shared_message_flag)
  assert_eq(growing_flags & shared_message_flag, shared_message_flag)
  assert_eq(different_flags & shared_message_flag, shared_message_flag)
  assert_eq(scale_a_flags & shared_message_flag, shared_message_flag)
  assert_eq(scale_b_flags & shared_message_flag, shared_message_flag)
  assert_eq(writer_test_shared_heap_id(fixed_payload), fixed_id)
  assert_eq(writer_test_shared_heap_id(growing_payload), growing_id)
  assert_eq(writer_test_shared_heap_id(different_payload), different_id)
  assert_eq(writer_test_shared_heap_id(scale_a_payload), scale_a_id)
  assert_eq(writer_test_shared_heap_id(scale_b_payload), scale_b_id)
}

///|
test "writer emits independent SOHM indexes and heaps by message type" {
  let writer = Hdf5Writer::new()
  writer.set_attribute_sharing(true)
  writer.set_fill_sharing(true)
  writer.set_filter_sharing(true)
  writer.add_group("/mixed/attributes")
  writer.add_attribute("/mixed/attributes", "first", [], UInt64Values([11UL]))
  writer.add_attribute(
    "/mixed/attributes",
    "second",
    [],
    FixedStringValues(["shared index"], 12),
  )
  writer.add_chunked_dataset(
    "/mixed/data",
    [4UL],
    [2U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-9L]),
    filters=[Shuffle, Deflate(4)],
  )

  let layout = assign_writable_addresses(
    writer,
    initial_writable_objects(writer),
  ) catch {
    error => abort("layout failed: " + error.message())
  }
  match layout.shared {
    Some(shared) => {
      assert_eq(shared.heaps.length(), 3)
      assert_eq(shared.heaps[0].message_types, 1 << 5)
      assert_eq(shared.heaps[1].message_types, 1 << 0x0B)
      assert_eq(shared.heaps[2].message_types, 1 << 0x0C)
      assert_true(shared.heaps[0].address != shared.heaps[1].address)
      assert_true(shared.heaps[1].address != shared.heaps[2].address)
      assert_true(shared.heaps[0].address < shared.heaps[1].address)
      assert_true(shared.heaps[1].address < shared.heaps[2].address)
      assert_eq(shared.heaps[0].messages.length(), 1)
      assert_eq(shared.heaps[1].messages.length(), 1)
      assert_eq(shared.heaps[2].messages.length(), 2)
    }
    None => abort("expected independent SOHM indexes")
  }

  let bytes = writer.encode() catch {
    error => abort("encode failed: " + error.message())
  }
  let file = Hdf5File::parse(bytes) catch {
    error => abort("parse failed: " + error.message())
  }
  assert_eq(integer_values(file.read_dataset("/mixed/data")), [1L, 2L, 3L, 4L])
  let attributes = file.attributes("/mixed/attributes")
  assert_eq(attributes.length(), 2)
  match attributes.search_by(attribute => attribute.name == "first") {
    Some(index) =>
      match attributes[index].values {
        Some(UnsignedIntegers(values)) => assert_eq(values, [11UL])
        _ => abort("expected shared unsigned attribute")
      }
    None => abort("expected shared first attribute")
  }
  match attributes.search_by(attribute => attribute.name == "second") {
    Some(index) =>
      match attributes[index].values {
        Some(Strings(values)) => assert_eq(values, ["shared index"])
        _ => abort("expected shared fixed-string attribute")
      }
    None => abort("expected shared second attribute")
  }
}

///|
test "writer extends SOHM heaps with direct blocks and an indirect root" {
  let writer = Hdf5Writer::new()
  writer.set_attribute_sharing(true)
  let first = "a".repeat(30000)
  let second = "b".repeat(30000)
  let third = "c".repeat(30000)
  for (name, value) in [("first", first), ("second", second), ("third", third)] {
    let group = "/large/" + name
    writer.add_group(group)
    writer.add_attribute(
      group,
      "payload",
      [],
      FixedStringValues([value], 30000),
    )
  }
  let bytes = writer.encode() catch {
    error => abort("encode failed: " + error.message())
  }
  assert_true(bytes.find(b"FHIB") is Some(_))
  let file = Hdf5File::parse(bytes) catch {
    error => abort("parse failed: " + error.message())
  }
  for (name, value) in [("first", first), ("second", second), ("third", third)] {
    let attributes = file.attributes("/large/" + name)
    match find_attribute(attributes, "payload").values {
      Some(Strings(values)) => assert_eq(values, [value])
      _ => abort("expected extended-heap fixed string")
    }
  }
}

///|
test "writer references committed datatypes from datasets and attributes" {
  let writer = Hdf5Writer::new()
  let record_type = Datatype::write_compound([
    ("id", Datatype::write_integer(true, 4)),
    ("value", Datatype::write_float(8)),
  ])
  let count_type = Datatype::write_integer(false, 8)
  writer.add_committed_datatype("/types/record", record_type)
  writer.add_committed_datatype("/types/count", count_type)
  writer.add_dataset(
    "/records",
    [1UL],
    StructuredValues(record_type, [
      Compound([
        { name: "id", value: SignedInteger(7L), },
        { name: "value", value: FloatingPoint(2.5), },
      ]),
    ]),
  )
  writer.add_attribute("/records", "count", [], UInt64Values([3UL]))

  let bytes = writer.encode() catch {
    error => abort("encode failed: " + error.message())
  }
  let file = Hdf5File::parse(bytes) catch {
    error => abort("parse failed: " + error.message())
  }
  let record_address = file.resolve("/types/record").address
  assert_eq(file.resolve("/types/record").kind, Datatype)
  assert_eq(file.resolve("/types/count").kind, Datatype)

  let type_header = parse_object_header(bytes, record_address, 8, 8, 0UL)
  assert_true(type_header.first(msg_dataspace) is None)
  assert_true(type_header.first(msg_data_layout) is None)
  match type_header.first(msg_datatype) {
    Some(message) => {
      assert_eq(message.flags.to_int() & shared_message_flag, 0)
      assert_eq(message.data, encode_writer_datatype(record_type))
    }
    None => abort("committed datatype has no datatype message")
  }

  let dataset_header = parse_object_header(
    bytes,
    file.resolve("/records").address,
    8,
    8,
    0UL,
  )
  match dataset_header.first(msg_datatype) {
    Some(message) => {
      assert_eq(
        message.flags.to_int() & shared_message_flag,
        shared_message_flag,
      )
      let datatype_reader = Reader::new(message.data)
      assert_eq(datatype_reader.read_u8(), b'\x03')
      assert_eq(datatype_reader.read_u8(), b'\x02')
      assert_eq(datatype_reader.read_uint_le(8), record_address)
      assert_eq(datatype_reader.remaining(), 0)
    }
    None => abort("dataset has no datatype message")
  }
  match dataset_header.first(msg_attribute) {
    Some(message) => {
      let attribute_reader = Reader::new(message.data)
      assert_eq(attribute_reader.read_u8(), b'\x03')
      assert_eq(attribute_reader.read_u8().to_int() & 0x01, 0x01)
      let name_size = attribute_reader.read_u16_le().to_int()
      let datatype_size = attribute_reader.read_u16_le().to_int()
      let _dataspace_size = attribute_reader.read_u16_le()
      let _encoding = attribute_reader.read_u8()
      attribute_reader.skip(name_size)
      let datatype_reader = Reader::new(
        attribute_reader.read_bytes(datatype_size),
      )
      assert_eq(datatype_reader.read_u8(), b'\x03')
      assert_eq(datatype_reader.read_u8(), b'\x02')
      assert_eq(
        datatype_reader.read_uint_le(8),
        file.resolve("/types/count").address,
      )
    }
    None => abort("dataset has no attribute message")
  }

  let record = file.read_dataset("/records")
  assert_eq(record.datatype.class, 6)
  assert_eq(record.datatype.compound_members.map(field => field.name), [
    "id", "value",
  ])
  match record.values {
    Structured(
      [
        Compound(
          [
            { name: "id", value: SignedInteger(7L), },
            { name: "value", value: FloatingPoint(2.5), },
          ]
        ),
      ]
    ) => ()
    _ => abort("expected committed compound values")
  }
  match file.attributes("/records")[0].values {
    Some(UnsignedIntegers(values)) => assert_eq(values, [3UL])
    _ => abort("expected committed integer attribute")
  }
}

///|
test "writer validates committed datatype paths" {
  let writer = Hdf5Writer::new()
  let value_type = Datatype::write_integer(true, 4)
  writer.add_group("/types")
  writer.add_committed_datatype("/types/value", value_type)
  let root = try {
    writer.add_committed_datatype("/", value_type)
    None
  } catch {
    error => Some(error)
  }
  let duplicate = try {
    writer.add_committed_datatype("/types/value", value_type)
    None
  } catch {
    error => Some(error)
  }
  let child = try {
    writer.add_dataset("/types/value/child", [], Int64Values([1L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    root,
    Some(InvalidArgument("a datatype cannot replace the root group")),
  )
  assert_eq(
    duplicate,
    Some(InvalidArgument("writer object path already exists")),
  )
  assert_eq(
    child,
    Some(InvalidArgument("writer path conflicts with a committed datatype")),
  )
}

///|
test "writer round-trips object reference datasets and attributes" {
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/refs",
    [4UL],
    ObjectReferenceValues([
      Some("/target"),
      Some("/group"),
      None,
      Some("/group/later"),
    ]),
  )
  writer.add_chunked_dataset(
    "/chunked_refs",
    [2UL],
    [1U],
    ObjectReferenceValues([Some("/target"), None]),
  )
  writer.add_dataset("/target", [2UL], Int64Values([1L, 2L]))
  writer.add_attribute(
    "/target",
    "self_ref",
    [],
    ObjectReferenceValues([Some("/target")]),
  )
  writer.add_group("/group")
  writer.add_dataset("/group/later", [], UInt64Values([7UL]))

  let file = Hdf5File::parse(writer.encode())
  let dataset = file.read_dataset("/refs")
  assert_eq(dataset.datatype.class, 7)
  assert_eq(dataset.datatype.reference_kind, 0)
  assert_eq(dataset.datatype.size, 8)
  let references = match dataset.values {
    Structured(values) => values
    _ => abort("expected structured object references")
  }
  assert_eq(references.length(), 4)
  let target = file.resolve("/target")
  let group = file.resolve("/group")
  let later = file.resolve("/group/later")
  match references[0] {
    Reference(bytes) =>
      assert_eq(
        file.resolve_object_reference(bytes),
        Some({ address: target.address, kind: Dataset, path: Some("/target"), }),
      )
    _ => abort("expected target object reference")
  }
  match references[1] {
    Reference(bytes) =>
      assert_eq(
        file.resolve_object_reference(bytes),
        Some({ address: group.address, kind: Group, path: Some("/group"), }),
      )
    _ => abort("expected group object reference")
  }
  match references[2] {
    Reference(bytes) => assert_eq(file.resolve_object_reference(bytes), None)
    _ => abort("expected null object reference")
  }
  match references[3] {
    Reference(bytes) =>
      assert_eq(
        file.resolve_object_reference(bytes),
        Some({
          address: later.address,
          kind: Dataset,
          path: Some("/group/later"),
        }),
      )
    _ => abort("expected forward object reference")
  }
  let chunked = match file.read_dataset("/chunked_refs").values {
    Structured([Reference(first), Reference(second)]) => (first, second)
    _ => abort("expected chunked object references")
  }
  assert_eq(
    file.resolve_object_reference(chunked.0),
    Some({ address: target.address, kind: Dataset, path: Some("/target"), }),
  )
  assert_eq(file.resolve_object_reference(chunked.1), None)
  let attributes = file.attributes("/target")
  let self_ref = attributes.search_by(attribute => attribute.name == "self_ref")
  match self_ref {
    Some(index) =>
      match attributes[index].values {
        Some(Structured([Reference(bytes)])) =>
          assert_eq(
            file.resolve_object_reference(bytes),
            Some({
              address: target.address,
              kind: Dataset,
              path: Some("/target"),
            }),
          )
        _ => abort("expected self reference attribute")
      }
    None => abort("expected self_ref attribute")
  }
}

///|
test "writer writes object references nested in structured values" {
  let writer = Hdf5Writer::new()
  let object_ref = Datatype::write_object_reference()
  let pair_type = Datatype::write_array(object_ref, [2UL])
  let history_type = Datatype::write_vlen_sequence(object_ref)
  let record_type = Datatype::write_compound([
    ("label", Datatype::write_fixed_string(6)),
    ("target", object_ref),
    ("pair", pair_type),
    ("history", history_type),
  ])
  writer.add_dataset("/target", [1UL], Int64Values([5L]))
  writer.add_group("/group")
  writer.add_dataset("/group/later", [], UInt64Values([9UL]))
  let first = Compound([
    { name: "label", value: Text("first"), },
    { name: "target", value: ObjectReference(Some("/target")), },
    {
      name: "pair",
      value: Elements([ObjectReference(Some("/group")), ObjectReference(None)]),
    },
    {
      name: "history",
      value: Sequence([
        ObjectReference(Some("/target")),
        ObjectReference(Some("/group/later")),
      ]),
    },
  ])
  let second = Compound([
    { name: "label", value: Text("second"), },
    { name: "target", value: ObjectReference(Some("/group/later")), },
    {
      name: "pair",
      value: Elements([ObjectReference(None), ObjectReference(Some("/group"))]),
    },
    { name: "history", value: Sequence([]), },
  ])
  writer.add_dataset(
    "/records",
    [2UL],
    StructuredValues(record_type, [first, second]),
  )
  writer.add_attribute(
    "/records",
    "prototype",
    [],
    StructuredValues(record_type, [first]),
  )

  let file = Hdf5File::parse(writer.encode())
  let target = file.resolve("/target")
  let group = file.resolve("/group")
  let later = file.resolve("/group/later")
  let records = match file.read_dataset("/records").values {
    Structured(values) => values
    _ => abort("expected structured reference records")
  }
  assert_eq(records.length(), 2)
  let first_fields = match records[0] {
    Compound(fields) => fields
    _ => abort("expected first reference compound")
  }
  assert_eq(first_fields[0].value, Text("first"))
  match first_fields[1].value {
    Reference(bytes) =>
      assert_eq(
        file.resolve_object_reference(bytes),
        Some({ address: target.address, kind: Dataset, path: Some("/target"), }),
      )
    _ => abort("expected compound object reference")
  }
  match first_fields[2].value {
    Elements([Reference(first_ref), Reference(null_ref)]) => {
      assert_eq(
        file.resolve_object_reference(first_ref),
        Some({ address: group.address, kind: Group, path: Some("/group"), }),
      )
      assert_eq(file.resolve_object_reference(null_ref), None)
    }
    _ => abort("expected reference array")
  }
  match first_fields[3].value {
    Sequence([Reference(first_ref), Reference(forward_ref)]) => {
      assert_eq(
        file.resolve_object_reference(first_ref),
        Some({ address: target.address, kind: Dataset, path: Some("/target"), }),
      )
      assert_eq(
        file.resolve_object_reference(forward_ref),
        Some({
          address: later.address,
          kind: Dataset,
          path: Some("/group/later"),
        }),
      )
    }
    _ => abort("expected reference sequence")
  }
  let second_fields = match records[1] {
    Compound(fields) => fields
    _ => abort("expected second reference compound")
  }
  match second_fields[1].value {
    Reference(bytes) =>
      assert_eq(
        file.resolve_object_reference(bytes),
        Some({
          address: later.address,
          kind: Dataset,
          path: Some("/group/later"),
        }),
      )
    _ => abort("expected forward compound object reference")
  }
  match second_fields[3].value {
    Sequence([]) => ()
    _ => abort("expected empty reference sequence")
  }
  let attributes = file.attributes("/records")
  match attributes.search_by(attribute => attribute.name == "prototype") {
    Some(index) =>
      match attributes[index].values {
        Some(Structured([Compound(fields)])) =>
          match fields[1].value {
            Reference(bytes) =>
              assert_eq(
                file.resolve_object_reference(bytes),
                Some({
                  address: target.address,
                  kind: Dataset,
                  path: Some("/target"),
                }),
              )
            _ => abort("expected prototype object reference")
          }
        _ => abort("expected structured prototype attribute")
      }
    None => abort("expected prototype attribute")
  }
}

///|
fn writer_region_integer_values(
  file : Hdf5File,
  reference : Bytes,
) -> Array[Int64] raise Hdf5Error {
  match file.read_region_reference(reference) {
    Some(result) =>
      match result.values {
        Integers(values) => values
        _ => abort("expected region reference integers")
      }
    None => abort("expected a non-null region reference")
  }
}

///|
test "writer round-trips region reference datasets" {
  let writer = Hdf5Writer::new()
  let region_ref = Datatype::write_region_reference()
  writer.add_dataset(
    "/region_refs",
    [7UL],
    StructuredValues(region_ref, [
      RegionReference(None, RegionEmpty),
      RegionReference(Some("/source"), RegionPoints([[4UL], [0UL], [3UL]])),
      RegionReference(
        Some("/source"),
        RegionHyperslab([1UL], [1UL], [1UL], [2UL]),
      ),
      RegionReference(
        Some("/source"),
        RegionHyperslab([0UL], [3UL], [2UL], [2UL]),
      ),
      RegionReference(
        Some("/source"),
        RegionBlocks([
          { start: [0UL], end: [1UL], },
          { start: [4UL], end: [4UL], },
        ]),
      ),
      RegionReference(Some("/source"), RegionAll),
      RegionReference(
        Some("/matrix"),
        RegionHyperslab([0UL, 0UL], [2UL, 3UL], [2UL, 2UL], [2UL, 1UL]),
      ),
    ]),
  )
  writer.add_dataset("/source", [6UL], Int64Values([0L, 1L, 2L, 3L, 4L, 5L]))
  writer.add_dataset(
    "/matrix",
    [6UL, 5UL],
    Int64Values([
      0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L, 16L,
      17L, 18L, 19L, 20L, 21L, 22L, 23L, 24L, 25L, 26L, 27L, 28L, 29L,
    ]),
  )

  let file = Hdf5File::parse(writer.encode())
  let dataset = file.read_dataset("/region_refs")
  assert_eq(dataset.datatype.class, 7)
  assert_eq(dataset.datatype.reference_kind, 1)
  assert_eq(dataset.datatype.size, 12)
  let references = match dataset.values {
    Structured(values) => values
    _ => abort("expected structured region references")
  }
  assert_eq(references.length(), 7)
  match references[0] {
    Reference(bytes) =>
      assert_true(file.resolve_region_reference(bytes) is None)
    _ => abort("expected null region reference")
  }
  match references[1] {
    Reference(bytes) => {
      let target = match file.resolve_region_reference(bytes) {
        Some(target) => target
        None => abort("expected points region reference")
      }
      assert_eq(target.path, Some("/source"))
      assert_eq(target.selection, RegionPoints([[4UL], [0UL], [3UL]]))
      assert_eq(writer_region_integer_values(file, bytes), [4L, 0L, 3L])
    }
    _ => abort("expected points region reference bytes")
  }
  match references[2] {
    Reference(bytes) =>
      assert_eq(writer_region_integer_values(file, bytes), [1L, 2L])
    _ => abort("expected slab region reference")
  }
  match references[3] {
    Reference(bytes) =>
      assert_eq(writer_region_integer_values(file, bytes), [0L, 1L, 3L, 4L])
    _ => abort("expected regular region reference")
  }
  match references[4] {
    Reference(bytes) =>
      assert_eq(writer_region_integer_values(file, bytes), [0L, 1L, 4L])
    _ => abort("expected block region reference")
  }
  match references[5] {
    Reference(bytes) =>
      assert_eq(writer_region_integer_values(file, bytes), [
        0L, 1L, 2L, 3L, 4L, 5L,
      ])
    _ => abort("expected all region reference")
  }
  match references[6] {
    Reference(bytes) =>
      assert_eq(writer_region_integer_values(file, bytes), [
        0L, 3L, 5L, 8L, 10L, 13L, 15L, 18L,
      ])
    _ => abort("expected matrix region reference")
  }
}

///|
test "writer writes region references nested in structured values" {
  let writer = Hdf5Writer::new()
  let region_ref = Datatype::write_region_reference()
  let pair_type = Datatype::write_array(region_ref, [2UL])
  let record_type = Datatype::write_compound([
    ("label", Datatype::write_fixed_string(6)),
    ("target", region_ref),
    ("pair", pair_type),
  ])
  let record = Compound([
    { name: "label", value: Text("first"), },
    {
      name: "target",
      value: RegionReference(Some("/source"), RegionPoints([[2UL]])),
    },
    {
      name: "pair",
      value: Elements([
        RegionReference(
          Some("/source"),
          RegionHyperslab([1UL], [1UL], [1UL], [2UL]),
        ),
        RegionReference(None, RegionEmpty),
      ]),
    },
  ])
  writer.add_dataset("/records", [1UL], StructuredValues(record_type, [record]))
  writer.add_chunked_dataset(
    "/chunked_regions",
    [2UL],
    [1U],
    StructuredValues(region_ref, [
      RegionReference(Some("/source"), RegionAll),
      RegionReference(None, RegionEmpty),
    ]),
  )
  writer.add_attribute(
    "/records",
    "prototype",
    [],
    StructuredValues(record_type, [record]),
  )
  writer.add_dataset("/source", [4UL], Int64Values([10L, 11L, 12L, 13L]))

  let file = Hdf5File::parse(writer.encode())
  let record_values = match file.read_dataset("/records").values {
    Structured([Compound(fields)]) => fields
    _ => abort("expected one region reference record")
  }
  match record_values[1].value {
    Reference(bytes) =>
      assert_eq(writer_region_integer_values(file, bytes), [12L])
    _ => abort("expected compound region reference")
  }
  match record_values[2].value {
    Elements([Reference(slab), Reference(null_ref)]) => {
      assert_eq(writer_region_integer_values(file, slab), [11L, 12L])
      assert_true(file.resolve_region_reference(null_ref) is None)
    }
    _ => abort("expected region reference array")
  }
  match file.read_dataset("/chunked_regions").values {
    Structured([Reference(all_ref), Reference(null_ref)]) => {
      assert_eq(writer_region_integer_values(file, all_ref), [
        10L, 11L, 12L, 13L,
      ])
      assert_true(file.resolve_region_reference(null_ref) is None)
    }
    _ => abort("expected chunked region references")
  }
  let attributes = file.attributes("/records")
  match attributes.search_by(attribute => attribute.name == "prototype") {
    Some(index) =>
      match attributes[index].values {
        Some(Structured([Compound(fields)])) =>
          match fields[1].value {
            Reference(bytes) =>
              assert_eq(writer_region_integer_values(file, bytes), [12L])
            _ => abort("expected prototype region reference")
          }
        _ => abort("expected structured prototype attribute")
      }
    None => abort("expected prototype attribute")
  }
}

///|
test "writer writes region references in variable-length sequence bases" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/source", [6UL], Int64Values([0L, 1L, 2L, 3L, 4L, 5L]))
  let legacy = Datatype::write_region_reference()
  let legacy_sequence = Datatype::write_vlen_sequence(legacy)
  let version4 = Datatype::write_version4_region_reference()
  let version4_sequence = Datatype::write_vlen_sequence(version4)
  let legacy_values = [
    Sequence([
      RegionReference(Some("/source"), RegionPoints([[2UL], [5UL]])),
      RegionReference(Some("/source"), RegionAll),
    ]),
    Sequence([]),
  ]
  writer.add_dataset(
    "/legacy_sequences",
    [2UL],
    StructuredValues(legacy_sequence, legacy_values),
  )
  writer.add_dataset(
    "/version4_sequences",
    [1UL],
    StructuredValues(version4_sequence, [
      Sequence([
        RegionReference(
          Some("/source"),
          RegionHyperslab([2UL], [2UL], [2UL], [1UL]),
        ),
        RegionReference(None, RegionEmpty),
      ]),
    ]),
  )
  writer.add_attribute(
    "/legacy_sequences",
    "prototype",
    [2UL],
    StructuredValues(legacy_sequence, legacy_values),
  )

  let file = Hdf5File::parse(writer.encode())
  match file.read_dataset("/legacy_sequences").values {
    Structured([Sequence([Reference(points), Reference(all)]), Sequence([])]) => {
      assert_eq(writer_region_integer_values(file, points), [2L, 5L])
      assert_eq(writer_region_integer_values(file, all), [
        0L, 1L, 2L, 3L, 4L, 5L,
      ])
    }
    _ => abort("expected legacy region-reference sequences")
  }
  match file.read_dataset("/version4_sequences").values {
    Structured([Sequence([Reference(slab), Reference(null_ref)])]) => {
      assert_eq(writer_region_integer_values(file, slab), [2L, 4L])
      assert_true(file.resolve_region_reference(null_ref) is None)
    }
    _ => abort("expected version-4 region-reference sequences")
  }
  match
    file
    .attributes("/legacy_sequences")
    .search_by(attribute => attribute.name == "prototype") {
    Some(index) =>
      match file.attributes("/legacy_sequences")[index].values {
        Some(
          Structured(
            [Sequence([Reference(points), Reference(all)]), Sequence([])]
          )
        ) => {
          assert_eq(writer_region_integer_values(file, points), [2L, 5L])
          assert_eq(writer_region_integer_values(file, all), [
            0L, 1L, 2L, 3L, 4L, 5L,
          ])
        }
        _ => abort("expected legacy region-reference sequence attribute")
      }
    None => abort("expected prototype attribute")
  }
}

///|
test "writer round-trips version-4 references" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [6UL], Int64Values([0L, 1L, 2L, 3L, 4L, 5L]))
  writer.add_dataset(
    "/matrix",
    [2UL, 3UL],
    Int64Values([0L, 1L, 2L, 3L, 4L, 5L]),
  )
  writer.add_group("/group")
  writer.add_attribute("/target", "unit", [], Int64Values([7L]))
  writer.add_attribute("/matrix", "unit", [], Int64Values([11L]))

  let object_type = Datatype::write_version4_object_reference()
  writer.add_dataset(
    "/objects",
    [4UL],
    StructuredValues(object_type, [
      ObjectReference(Some("/target")),
      ObjectReference(Some("/group")),
      ObjectReference(Some("/matrix")),
      ObjectReference(None),
    ]),
  )

  let region_type = Datatype::write_version4_region_reference()
  writer.add_dataset(
    "/regions",
    [2UL],
    StructuredValues(region_type, [
      RegionReference(
        Some("/target"),
        RegionHyperslab([1UL], [2UL], [2UL], [1UL]),
      ),
      RegionReference(None, RegionEmpty),
    ]),
  )

  let attribute_type = Datatype::write_version4_attribute_reference()
  writer.add_dataset(
    "/attributes",
    [3UL],
    StructuredValues(attribute_type, [
      AttributeReference(Some("/target"), "unit"),
      AttributeReference(Some("/matrix"), "unit"),
      AttributeReference(None, ""),
    ]),
  )

  let encoded = writer.encode()
  let file = Hdf5File::parse(encoded)
  let object_metadata = file.read_dataset_metadata("/objects").datatype
  assert_eq(object_metadata.version, 4)
  assert_eq(object_metadata.reference_kind, 2)
  assert_eq(object_metadata.size, 18)
  let objects = reference_value_bytes(file.read_dataset("/objects"))
  let target = file.resolve("/target")
  assert_eq(
    file.resolve_object_reference(objects[0]),
    Some({ address: target.address, kind: Dataset, path: Some("/target"), }),
  )
  let group = file.resolve("/group")
  assert_eq(
    file.resolve_object_reference(objects[1]),
    Some({ address: group.address, kind: Group, path: Some("/group"), }),
  )
  assert_true(file.resolve_object_reference(objects[3]) is None)

  let region_metadata = file.read_dataset_metadata("/regions").datatype
  assert_eq(region_metadata.version, 4)
  assert_eq(region_metadata.reference_kind, 3)
  let regions = reference_value_bytes(file.read_dataset("/regions"))
  let region = match file.resolve_region_reference(regions[0]) {
    Some(region) => region
    None => abort("expected a version-4 region reference")
  }
  assert_eq(region.path, Some("/target"))
  assert_eq(region.selection, RegionHyperslab([1UL], [2UL], [2UL], [1UL]))
  assert_eq(writer_region_integer_values(file, regions[0]), [1L, 3L])
  assert_true(file.resolve_region_reference(regions[1]) is None)

  let attribute_metadata = file.read_dataset_metadata("/attributes").datatype
  assert_eq(attribute_metadata.version, 4)
  assert_eq(attribute_metadata.reference_kind, 4)
  let references = reference_value_bytes(file.read_dataset("/attributes"))
  assert_eq(
    file.resolve_attribute_reference(references[0]),
    Some({
      address: target.address,
      kind: Dataset,
      path: Some("/target"),
      attribute_name: "unit",
    }),
  )
  let attribute = match file.read_attribute_reference(references[1]) {
    Some(attribute) => attribute
    None => abort("expected a version-4 attribute reference")
  }
  assert_eq(attribute.name, "unit")
  match attribute.values {
    Some(Integers(values)) => assert_eq(values, [11L])
    _ => abort("expected the referenced attribute value")
  }
  assert_true(file.resolve_attribute_reference(references[2]) is None)
}

///|
test "writer validates version-4 reference inputs" {
  let wrong_attribute_kind = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_version4_attribute_reference(), [
        ObjectReference(None),
      ]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_attribute_kind,
    Some(InvalidArgument("attribute reference value has the wrong kind")),
  )

  let missing_attribute = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset("/target", [1UL], Int64Values([1L]))
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_version4_attribute_reference(), [
        AttributeReference(Some("/target"), "missing"),
      ]),
    )
    writer.encode() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    missing_attribute,
    Some(
      InvalidArgument(
        "attribute reference attribute does not exist: /target.missing",
      ),
    ),
  )
}

///|
test "writer validates region references" {
  let wrong_kind = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_region_reference(), [
        ObjectReference(Some("/source")),
      ]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_kind,
    Some(InvalidArgument("region reference value has the wrong kind")),
  )

  let missing = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_region_reference(), [
        RegionReference(Some("/missing"), RegionAll),
      ]),
    )
    writer.encode() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    missing,
    Some(InvalidArgument("region reference target does not exist: /missing")),
  )

  let group_target = try {
    let writer = Hdf5Writer::new()
    writer.add_group("/group")
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_region_reference(), [
        RegionReference(Some("/group"), RegionAll),
      ]),
    )
    writer.encode() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    group_target,
    Some(InvalidArgument("region reference target is not a dataset: /group")),
  )

  let out_of_bounds = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset("/source", [2UL], Int64Values([1L, 2L]))
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_region_reference(), [
        RegionReference(Some("/source"), RegionPoints([[2UL]])),
      ]),
    )
    writer.encode() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    out_of_bounds,
    Some(InvalidField("region point is outside the dataset")),
  )
}

///|
test "writer validates object reference paths and targets" {
  let relative = try {
    Hdf5Writer::new().add_dataset(
      "/refs",
      [1UL],
      ObjectReferenceValues([Some("target")]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(relative, Some(InvalidArgument("writer paths must be absolute")))

  let missing = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset(
      "/refs",
      [1UL],
      ObjectReferenceValues([Some("/missing")]),
    )
    writer.encode() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    missing,
    Some(InvalidArgument("object reference target does not exist: /missing")),
  )

  let wrong_kind = try {
    let writer = Hdf5Writer::new()
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(Datatype::write_object_reference(), [
        Reference(b"\x00\x00\x00\x00\x00\x00\x00\x00"),
      ]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_kind,
    Some(InvalidArgument("object reference value has the wrong kind")),
  )

  let nested_missing = try {
    let writer = Hdf5Writer::new()
    let record_type = Datatype::write_compound([
      ("target", Datatype::write_object_reference()),
    ])
    writer.add_dataset(
      "/refs",
      [1UL],
      StructuredValues(record_type, [
        Compound([{ name: "target", value: ObjectReference(Some("/missing")), }]),
      ]),
    )
    writer.encode() |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    nested_missing,
    Some(InvalidArgument("object reference target does not exist: /missing")),
  )
}

///|
test "writer enforces exact dense metadata limits" {
  let entry = {
    name: "item",
    hash: 0U,
    data: b"",
    creation_order: 0UL,
    flags: b'\x00',
    shared_id: None,
  }
  assert_true(
    !writer_dense_entries_fit(Array::make(8, entry), kind=WritableDenseLinks),
  )
  assert_true(
    writer_dense_entries_fit(Array::make(9, entry), kind=WritableDenseLinks),
  )
  assert_true(
    writer_dense_entries_fit(Array::make(65536, entry), kind=WritableDenseLinks),
  )
  assert_true(
    !writer_dense_entries_fit(
      Array::make(65536, entry),
      kind=WritableDenseAttributes,
    ),
  )

  let at_limit = {
    name: "item",
    hash: 0U,
    data: Bytes::makei(65535, _ => b'\x00'),
    creation_order: 0UL,
    flags: b'\x00',
    shared_id: None,
  }
  let over_limit = {
    name: "item",
    hash: 0U,
    data: Bytes::makei(65536, _ => b'\x00'),
    creation_order: 0UL,
    flags: b'\x00',
    shared_id: None,
  }
  assert_true(
    writer_dense_entries_fit(
      Array::make(9, at_limit),
      kind=WritableDenseAttributes,
    ),
  )
  assert_true(
    writer_dense_entries_fit(
      Array::make(9, over_limit),
      kind=WritableDenseAttributes,
    ),
  )

  let btree_header = encode_writer_metadata_btree_header(
    8, 1024, 17, 0UL, 65535, 0, 65535UL,
  )
  let reader = Reader::new(btree_header)
  reader.skip(24)
  assert_eq(reader.read_u16_le(), 65535)
}

///|
test "writer continues oversized compact links and attributes" {
  let writer = Hdf5Writer::new()
  let value = "v".repeat(9000)
  writer.add_dataset("/continued", [], UInt64Values([7UL]))
  for index in 0..<8 {
    writer.add_attribute(
      "/continued",
      "large_" + index.to_string(),
      [],
      FixedStringValues([value], 9000),
    )
  }
  writer.add_group("/continued_links")
  let target = "/" + "t".repeat(9000)
  for index in 0..<8 {
    writer.add_soft_link(
      "/continued_links",
      "link_" + index.to_string(),
      target,
    )
  }

  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let attributes = file.attributes("/continued")
  assert_eq(attributes.length(), 8)
  match attributes[0].values {
    Some(Strings(values)) => assert_eq(values, [value])
    _ => abort("expected initial fixed-string attribute")
  }
  match attributes[7].values {
    Some(Strings(values)) => {
      assert_eq(values.length(), 1)
      assert_eq(values[0], value)
    }
    _ => abort("expected continued fixed-string attribute")
  }
  let attribute_header = parse_object_header(
    bytes,
    file.resolve("/continued").address,
    8,
    8,
    0UL,
  )
  assert_true(
    attribute_header.messages.any(message => {
      message.msg_type == msg_object_continuation
    }),
  )

  let links_header = parse_object_header(
    bytes,
    file.resolve("/continued_links").address,
    8,
    8,
    0UL,
  )
  let links = file.links(links_header)
  assert_eq(links.length(), 8)
  assert_eq(links[7].name, "link_7")
  assert_eq(links[7].link_target, Some(target))
  assert_true(
    links_header.messages.any(message => {
      message.msg_type == msg_object_continuation
    }),
  )
}

///|
test "writer continues oversized compact object headers" {
  let writer = Hdf5Writer::new()
  let value = "m".repeat(60000)
  writer.add_dataset("/multi_continuation", [], UInt64Values([1UL]))
  for index in 0..<8 {
    writer.add_attribute(
      "/multi_continuation",
      "multi_" + index.to_string(),
      [],
      FixedStringValues([value], 60000),
    )
  }

  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let attributes = file.attributes("/multi_continuation")
  assert_eq(attributes.length(), 8)
  match attributes[7].values {
    Some(Strings(values)) => assert_eq(values, [value])
    _ => abort("expected last chained continuation attribute")
  }
  let header = parse_object_header(
    bytes,
    file.resolve("/multi_continuation").address,
    8,
    8,
    0UL,
  )
  assert_eq(header.find(msg_object_continuation).length(), 1)
}

///|
test "writer round-trips absolute relative and dangling soft links" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/experiment/counts", [3UL], Int64Values([1L, 2L, 3L]))
  writer.add_group("/experiment/archive")
  writer.add_soft_link("/experiment", "latest", "/experiment/counts")
  writer.add_soft_link("/experiment", "relative", "counts")
  writer.add_soft_link("/experiment", "archive_link", "archive")
  writer.add_soft_link("/experiment", "missing", "/does/not/exist")

  let file = Hdf5File::parse(writer.encode())
  assert_eq(file.resolve("/experiment/latest").path, "/experiment/counts")
  assert_eq(file.resolve("/experiment/latest").kind, Dataset)
  assert_eq(integer_values(file.read_dataset("/experiment/latest")), [
    1L, 2L, 3L,
  ])
  assert_eq(file.resolve("/experiment/relative").path, "/experiment/counts")
  assert_eq(
    file.resolve("/experiment/archive_link").path,
    "/experiment/archive",
  )
  assert_eq(file.resolve("/experiment/archive_link").kind, Group)
  let dangling = try {
    file.resolve("/experiment/missing") |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(dangling, Some(InvalidField("path component not found: does")))
}

///|
test "writer round-trips external links" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/experiment/counts", [3UL], Int64Values([1L, 2L, 3L]))
  writer.add_external_link(
    "/experiment", "external", "external-target.h5", "/experiment/counts",
  )
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let header = file.object_header_at(file.resolve("/experiment").address)
  let links = file.links(header)
  let index = links.search_by(link => link.name == "external").unwrap()
  assert_eq(links[index].cache_type, 64U)
  match links[index].link_target {
    Some(target) => assert_eq(target, "external-target.h5")
    None => abort("expected external link target file")
  }
  match links[index].external_path {
    Some(path) => assert_eq(path, "/experiment/counts")
    None => abort("expected external link target path")
  }
  assert_true(
    file
    .walk()
    .any(node => node.path == "/experiment/external" && node.kind == Unknown),
  )
  let unresolved = try {
    file.resolve("/experiment/external") |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    unresolved,
    Some(
      UnsupportedFeature(
        "external links are not resolved: external-target.h5:/experiment/counts",
      ),
    ),
  )
}

///|
test "writer emits external raw-data slots" {
  let writer = Hdf5Writer::new()
  writer.add_external_dataset(
    "/external",
    [6UL],
    Int32Values([10, 20, 30, 40, 50, 60]),
    [
      { file_name: "external_0.bin", file_offset: 4UL, data_size: 8UL, },
      { file_name: "external_1.bin", file_offset: 0UL, data_size: 16UL, },
    ],
  )
  let bytes = writer.encode()
  let direct = Hdf5File::parse(bytes)
  let direct_error = try {
    direct.read_dataset("/external") |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    direct_error,
    Some(UnsupportedFeature("external dataset storage requires Hdf5Resolver")),
  )

  let first = @buffer.Buffer::Buffer(size_hint=12)
  writer_write_zeros(first, 4)
  first.write_uint_le(10U)
  first.write_uint_le(20U)
  let second = @buffer.Buffer::Buffer(size_hint=16)
  for value in [30U, 40U, 50U, 60U] {
    second.write_uint_le(value)
  }
  let resolver = Hdf5Resolver::new(bytes)
  resolver.add_source("external_0.bin", first.to_bytes())
  resolver.add_source("external_1.bin", second.to_bytes())
  let dataset = resolver.read_dataset("/external")
  assert_eq(dataset.layout.kind(), Contiguous)
  assert_eq(integer_values(dataset), [10L, 20L, 30L, 40L, 50L, 60L])
  let selected = resolver.read_dataset_selection(
    "/external",
    Points([[5UL], [1UL], [3UL]]),
  )
  match selected.values {
    Integers(values) => assert_eq(values, [60L, 20L, 40L])
    _ => abort("expected external integer selection")
  }
}

///|
test "writer emits external raw-data object references" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/matrix", [2UL], Int64Values([1L, 2L]))
  writer.add_group("/group")
  writer.add_dataset("/group/child", [1UL], Int64Values([9L]))
  let references = ObjectReferenceValues([
    Some("/matrix"),
    None,
    Some("/group/child"),
  ])
  writer.add_external_dataset(
    "/external_references",
    [3UL],
    references,
    [
      {
        file_name: "writer_external_references.bin",
        file_offset: 4UL,
        data_size: 24UL,
      },
    ],
    fill_value=ObjectReferenceValues([Some("/matrix")]),
  )
  let object_type = Datatype::write_object_reference()
  let record_type = Datatype::write_compound([
    ("id", Datatype::write_integer(false, 4)),
    ("target", object_type),
    ("pair", Datatype::write_array(object_type, [2UL])),
  ])
  let records = StructuredValues(record_type, [
    Compound([
      { name: "id", value: UnsignedInteger(1UL), },
      { name: "target", value: ObjectReference(Some("/matrix")), },
      {
        name: "pair",
        value: Elements([
          ObjectReference(Some("/group/child")),
          ObjectReference(None),
        ]),
      },
    ]),
  ])
  writer.add_external_dataset("/external_records", [1UL], records, [
    {
      file_name: "writer_external_records.bin",
      file_offset: 0UL,
      data_size: record_type.size.to_uint64(),
    },
  ])
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let objects = file.created_reference_objects()
  let resolver = Hdf5Resolver::new(bytes)
  resolver.add_source(
    "writer_external_references.bin",
    external_source_with_prefix(
      encode_write_values(references, objects~).payload,
      4,
    ),
  )
  resolver.add_source(
    "writer_external_records.bin",
    encode_write_values(records, objects~).payload,
  )

  let references = match resolver.read_dataset("/external_references").values {
    Structured(items) => items
    _ => fail("expected external object references")
  }
  let matrix = match references[0] {
    Reference(bytes) => bytes
    _ => fail("expected a matrix reference")
  }
  assert_eq(
    resolver.resolve_object_reference(matrix).unwrap().target.path,
    Some("/matrix"),
  )
  let child = match references[2] {
    Reference(bytes) => bytes
    _ => fail("expected a child reference")
  }
  assert_eq(
    resolver.resolve_object_reference(child).unwrap().target.path,
    Some("/group/child"),
  )

  let records = match resolver.read_dataset("/external_records").values {
    Structured(items) => items
    _ => fail("expected external compound records")
  }
  let fields = match records[0] {
    Compound(fields) => fields
    _ => fail("expected a compound record")
  }
  let target = match fields[1].value {
    Reference(bytes) => bytes
    _ => fail("expected a nested target reference")
  }
  assert_eq(
    resolver.resolve_object_reference(target).unwrap().target.path,
    Some("/matrix"),
  )
  let pair = match fields[2].value {
    Elements(items) => items
    _ => fail("expected a nested reference pair")
  }
  let child = match pair[0] {
    Reference(bytes) => bytes
    _ => fail("expected a nested child reference")
  }
  assert_eq(
    resolver.resolve_object_reference(child).unwrap().target.path,
    Some("/group/child"),
  )
}

///|
test "writer validates external raw-data slots" {
  let mismatch = try {
    Hdf5Writer::new().add_external_dataset(
      "/external",
      [2UL],
      Int32Values([1, 2]),
      [{ file_name: "data.bin", file_offset: 0UL, data_size: 4UL, }],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    mismatch,
    Some(InvalidArgument("external data slots do not match the dataset size")),
  )

  let empty = try {
    Hdf5Writer::new().add_external_dataset(
      "/external",
      [2UL],
      Int32Values([1, 2]),
      [{ file_name: "data.bin", file_offset: 0UL, data_size: 0UL, }],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(empty, Some(InvalidArgument("external data slot is empty")))

  let nul_name = try {
    Hdf5Writer::new().add_external_dataset(
      "/external",
      [2UL],
      Int32Values([1, 2]),
      [{ file_name: "bad\u{0}.bin", file_offset: 0UL, data_size: 8UL, }],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    nul_name,
    Some(InvalidArgument("external data file name cannot contain NUL")),
  )

  let overflowing_offset = try {
    Hdf5Writer::new().add_external_dataset(
      "/external",
      [2UL],
      Int32Values([1, 2]),
      [
        {
          file_name: "data.bin",
          file_offset: 0xFFFFFFFFFFFFFFFFUL,
          data_size: 8UL,
        },
      ],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    overflowing_offset,
    Some(InvalidArgument("external data file offset is too large")),
  )
}

///|
test "writer rejects invalid and conflicting external links" {
  let writer = Hdf5Writer::new()
  let empty_name = try {
    writer.add_external_link("/", "", "target.h5", "/target")
    None
  } catch {
    error => Some(error)
  }
  let slash_name = try {
    writer.add_external_link("/", "bad/name", "target.h5", "/target")
    None
  } catch {
    error => Some(error)
  }
  let empty_file = try {
    writer.add_external_link("/", "link", "", "/target")
    None
  } catch {
    error => Some(error)
  }
  let nul_file = try {
    writer.add_external_link("/", "link", "bad\u{0}file", "/target")
    None
  } catch {
    error => Some(error)
  }
  let empty_path = try {
    writer.add_external_link("/", "link", "target.h5", "")
    None
  } catch {
    error => Some(error)
  }
  let nul_path = try {
    writer.add_external_link("/", "link", "target.h5", "/bad\u{0}path")
    None
  } catch {
    error => Some(error)
  }
  let too_long = try {
    writer.add_external_link("/", "link", "target.h5", "p".repeat(65521))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(empty_name, Some(InvalidArgument("external link name is empty")))
  assert_eq(
    slash_name,
    Some(InvalidArgument("external link names cannot contain '/'")),
  )
  assert_eq(
    empty_file,
    Some(InvalidArgument("external link target file is empty")),
  )
  assert_eq(
    nul_file,
    Some(InvalidArgument("external link target file cannot contain NUL")),
  )
  assert_eq(
    empty_path,
    Some(InvalidArgument("external link target path is empty")),
  )
  assert_eq(
    nul_path,
    Some(InvalidArgument("external link target path cannot contain NUL")),
  )
  assert_eq(
    too_long,
    Some(InvalidArgument("external link message is too long")),
  )

  writer.add_dataset("/real", [], Int64Values([1L]))
  let occupied = try {
    writer.add_external_link("/", "real", "target.h5", "/target")
    None
  } catch {
    error => Some(error)
  }
  writer.add_external_link("/", "link", "target.h5", "/target")
  let duplicate = try {
    writer.add_external_link("/", "link", "other.h5", "/other")
    None
  } catch {
    error => Some(error)
  }
  let group_conflict = try {
    writer.add_group("/link/child")
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    occupied,
    Some(InvalidArgument("writer object path already exists")),
  )
  assert_eq(
    duplicate,
    Some(InvalidArgument("writer object path already exists")),
  )
  assert_eq(
    group_conflict,
    Some(InvalidArgument("writer path conflicts with an external link")),
  )
}

///|
test "writer rejects invalid and conflicting soft links" {
  let writer = Hdf5Writer::new()
  let empty_name = try {
    writer.add_soft_link("/", "", "/target")
    None
  } catch {
    error => Some(error)
  }
  let slash_name = try {
    writer.add_soft_link("/", "bad/name", "/target")
    None
  } catch {
    error => Some(error)
  }
  let dot_name = try {
    writer.add_soft_link("/", ".", "/target")
    None
  } catch {
    error => Some(error)
  }
  let nul_name = try {
    writer.add_soft_link("/", "bad\u{0}name", "/target")
    None
  } catch {
    error => Some(error)
  }
  let empty_target = try {
    writer.add_soft_link("/", "link", "")
    None
  } catch {
    error => Some(error)
  }
  let nul_target = try {
    writer.add_soft_link("/", "link", "/bad\u{0}target")
    None
  } catch {
    error => Some(error)
  }
  let too_long_target = try {
    writer.add_soft_link("/", "link", "t".repeat(65524))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(empty_name, Some(InvalidArgument("soft link name is empty")))
  assert_eq(
    slash_name,
    Some(InvalidArgument("soft link names cannot contain '/'")),
  )
  assert_eq(
    dot_name,
    Some(InvalidArgument("soft link names cannot be dot segments")),
  )
  assert_eq(
    nul_name,
    Some(InvalidArgument("soft link names cannot contain NUL")),
  )
  assert_eq(empty_target, Some(InvalidArgument("soft link target is empty")))
  assert_eq(
    nul_target,
    Some(InvalidArgument("soft link targets cannot contain NUL")),
  )
  assert_eq(
    too_long_target,
    Some(InvalidArgument("soft link message is too long")),
  )

  writer.add_dataset("/real", [], Int64Values([1L]))
  let occupied = try {
    writer.add_soft_link("/", "real", "/other")
    None
  } catch {
    error => Some(error)
  }
  writer.add_soft_link("/", "link", "/real")
  let duplicate = try {
    writer.add_soft_link("/", "link", "/real")
    None
  } catch {
    error => Some(error)
  }
  let dataset_conflict = try {
    writer.add_dataset("/link", [], Int64Values([2L]))
    None
  } catch {
    error => Some(error)
  }
  let group_conflict = try {
    writer.add_group("/link/child")
    None
  } catch {
    error => Some(error)
  }
  let parent_conflict = try {
    writer.add_soft_link("/link", "child", "/real")
    None
  } catch {
    error => Some(error)
  }
  let dataset_parent = try {
    writer.add_soft_link("/real", "child", "/real")
    None
  } catch {
    error => Some(error)
  }
  let attribute_target = try {
    writer.add_attribute("/link", "unit", [], UInt64Values([1UL]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    occupied,
    Some(InvalidArgument("writer object path already exists")),
  )
  assert_eq(
    duplicate,
    Some(InvalidArgument("writer object path already exists")),
  )
  assert_eq(
    dataset_conflict,
    Some(InvalidArgument("writer object path already exists")),
  )
  assert_eq(
    group_conflict,
    Some(InvalidArgument("writer path conflicts with a soft link")),
  )
  assert_eq(
    parent_conflict,
    Some(InvalidArgument("writer path conflicts with a soft link")),
  )
  assert_eq(
    dataset_parent,
    Some(InvalidArgument("writer path conflicts with a dataset")),
  )
  assert_eq(
    attribute_target,
    Some(InvalidArgument("attribute target does not exist")),
  )
}

///|
test "writer stores large metadata in dense storage" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/many_attributes", [], UInt64Values([0UL]))
  for index in 0..<2500 {
    writer.add_attribute(
      "/many_attributes",
      "attr_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  writer.add_group("/many_links")
  for index in 0..<2500 {
    writer.add_soft_link(
      "/many_links",
      "link_" + index.to_string(),
      "/many_attributes",
    )
  }
  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let attributes = file.attributes("/many_attributes")
  assert_eq(attributes.length(), 2500)
  match attributes[0].values {
    Some(UnsignedIntegers(values)) => assert_eq(values, [0UL])
    _ => abort("expected first dense attribute")
  }
  match attributes[2499].values {
    Some(UnsignedIntegers(values)) => assert_eq(values, [2499UL])
    _ => abort("expected last dense attribute")
  }
  let header = parse_object_header(
    bytes,
    file.resolve("/many_attributes").address,
    8,
    8,
    0UL,
  )
  let attribute_info = header.find(msg_attribute_info)[0]
  let attribute_reader = Reader::new(attribute_info.data)
  assert_eq(attribute_reader.read_u8(), b'\x00')
  assert_eq(attribute_reader.read_u8(), b'\x03')
  attribute_reader.skip(2)
  for _ in 0..<3 {
    assert_true(attribute_reader.read_uint_le(8) != 0xFFFFFFFFFFFFFFFFUL)
  }
  assert_true(
    !header.messages.any(message => message.msg_type == msg_attribute),
  )
  assert_eq(file.resolve("/many_links/link_2499").path, "/many_attributes")
  let links_header = parse_object_header(
    bytes,
    file.resolve("/many_links").address,
    8,
    8,
    0UL,
  )
  let link_info = links_header.find(msg_link_info)[0]
  let link_reader = Reader::new(link_info.data)
  assert_eq(link_reader.read_u8(), b'\x00')
  assert_eq(link_reader.read_u8(), b'\x03')
  link_reader.skip(8)
  for _ in 0..<3 {
    assert_true(link_reader.read_uint_le(8) != 0xFFFFFFFFFFFFFFFFUL)
  }
  assert_true(
    !links_header.messages.any(message => message.msg_type == msg_link),
  )
}

///|
test "writer dense attributes span multiple fractal heap direct blocks" {
  let writer = Hdf5Writer::new()
  let value = "m".repeat(60000)
  writer.add_dataset("/multi_block", [], UInt64Values([1UL]))
  for index in 0..<10 {
    writer.add_attribute(
      "/multi_block",
      "multi_" + index.to_string(),
      [],
      FixedStringValues([value], 60000),
    )
  }

  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let attributes = file.attributes("/multi_block")
  assert_eq(attributes.length(), 10)
  for attribute in attributes {
    match attribute.values {
      Some(Strings(values)) => assert_eq(values, [value])
      _ => abort("expected a multi-block dense string attribute")
    }
  }

  let header = parse_object_header(
    bytes,
    file.resolve("/multi_block").address,
    8,
    8,
    0UL,
  )
  let info = Reader::new(header.find(msg_attribute_info)[0].data)
  ignore(info.read_u8())
  if (info.read_u8().to_int() & 0x01) != 0 {
    info.skip(2)
  }
  let heap = parse_fractal_heap(bytes, info.read_uint_le(8), 8, 8, 0UL)
  assert_true(heap.blocks.length() > 1)
  let mut managed_size = 0UL
  for block in heap.blocks {
    managed_size = managed_size + block.size.to_uint64()
  }
  assert_eq(managed_size, heap.managed_space_size)
}

///|
test "writer encodes filtered dense heap blocks and huge objects" {
  let entries : Array[WritableDenseHeapEntry] = []
  for index in 0..<12 {
    entries.push({
      name: "filtered_" + index.to_string(),
      hash: writer_name_hash("filtered_" + index.to_string()),
      data: @utf8.encode(
        "metadata-" + index.to_string() + "-" + "x".repeat(100),
      ),
      creation_order: index.to_uint64(),
      flags: b'\x00',
      shared_id: None,
    })
  }
  let huge_value = @utf8.encode("h".repeat(70000))
  entries.push({
    name: "filtered_huge",
    hash: writer_name_hash("filtered_huge"),
    data: huge_value,
    creation_order: 12UL,
    flags: b'\x00',
    shared_id: None,
  })
  let pipeline = b"\x02\x01\x01\x00\x00\x00\x01\x00\x06\x00\x00\x00"
  let filters : Array[Filter] = [{ id: 1, parameters: [6U], decoder: None, }]
  let (heap_bytes, ids) = encode_writer_dense_heap_storage(
    entries,
    0UL,
    8,
    1024,
    40,
    metadata_filters=filters,
    encoded_filters=pipeline,
  ) catch {
    error => fail("encode filtered heap: " + error.message())
  }
  let heap = parse_fractal_heap(heap_bytes, 0UL, 8, 8, 0UL) catch {
    error => fail("parse filtered heap: " + error.message())
  }
  assert_eq(heap.filter_len, pipeline.length())
  assert_eq(heap.encoded_filters, pipeline)
  assert_true(heap.blocks.length() > 0)
  assert_true(heap.blocks[0].data.length() > heap_bytes.length())
  for index in 0..<entries.length() {
    let decoded = heap.get_data(ids[index]) catch {
      error =>
        fail(
          "read filtered object " + index.to_string() + ": " + error.message(),
        )
    }
    assert_eq(decoded, entries[index].data)
  }
  let huge = read_v2_btree_records(
    heap_bytes,
    heap.huge_btree_address,
    8,
    8,
    0UL,
    [2],
    "filtered huge object v2 B-tree",
  ) catch {
    error => fail("read filtered huge B-tree: " + error.message())
  }
  assert_eq(huge.node_type, 2)
  assert_eq(huge.records.length(), 1)
}

///|
test "writer dense attributes store huge objects through a v2 B-tree" {
  let writer = Hdf5Writer::new()
  let value = "h".repeat(60000)
  writer.add_dataset("/huge_object", [], UInt64Values([1UL]))
  for index in 0..<8 {
    writer.add_attribute(
      "/huge_object",
      "small_" + index.to_string(),
      [],
      UInt64Values([index.to_uint64()]),
    )
  }
  writer.add_attribute(
    "/huge_object",
    "huge",
    [2UL],
    FixedStringValues([value, value], 60000),
  )

  let bytes = writer.encode()
  let file = Hdf5File::parse(bytes)
  let attributes = file.attributes("/huge_object")
  assert_eq(attributes.length(), 9)
  match attributes.search_by(attribute => attribute.name == "huge") {
    Some(index) =>
      match attributes[index].values {
        Some(Strings(values)) => assert_eq(values, [value, value])
        _ => abort("expected the huge dense string attribute")
      }
    None => abort("expected the huge dense attribute")
  }

  let header = parse_object_header(
    bytes,
    file.resolve("/huge_object").address,
    8,
    8,
    0UL,
  )
  let info = Reader::new(header.find(msg_attribute_info)[0].data)
  ignore(info.read_u8())
  if (info.read_u8().to_int() & 0x01) != 0 {
    info.skip(2)
  }
  let heap = parse_fractal_heap(bytes, info.read_uint_le(8), 8, 8, 0UL)
  assert_true(heap.huge_btree_address != heap_undefined_address(8))
  let huge = read_v2_btree_records(
    bytes,
    heap.huge_btree_address,
    8,
    8,
    0UL,
    [1],
    "huge object v2 B-tree",
  )
  assert_eq(huge.node_type, 1)
  assert_eq(huge.records.length(), 1)
  let record = Reader::new(huge.records[0])
  let address = record.read_uint_le(8)
  let stored_size = record.read_uint_le(8)
  let object_id = record.read_uint_le(8)
  assert_true(stored_size > 65535UL)
  assert_eq(object_id, 1UL)
  let huge_message = Reader::at(bytes, address.to_int())
  assert_eq(huge_message.read_u8(), b'\x03')
}

///|
test "writer rejects invalid paths shapes strings and duplicates" {
  let writer = Hdf5Writer::new()
  let relative = try {
    writer.add_group("relative")
    None
  } catch {
    error => Some(error)
  }
  assert_eq(relative, Some(InvalidArgument("writer paths must be absolute")))

  let shape = try {
    writer.add_dataset("/bad", [2UL], Int64Values([1L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    shape,
    Some(InvalidArgument("writer value count does not match dataspace")),
  )

  let text = try {
    writer.add_dataset("/bad", [1UL], FixedStringValues(["long"], 3))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(text, Some(InvalidArgument("fixed string value exceeds its width")))

  let dimension = try {
    writer.add_dataset("/bad", [0UL, 0x80000000UL], UInt64Values([]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(dimension, Some(InvalidArgument("writer dimension is too large")))

  writer.add_dataset("/ok", [], Int64Values([1L]))
  let duplicate = try {
    writer.add_dataset("/ok", [], Int64Values([2L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    duplicate,
    Some(InvalidArgument("writer object path already exists")),
  )
}

///|
test "writer snapshots caller-owned value and dimension arrays" {
  let writer = Hdf5Writer::new()
  let dimensions = [2UL]
  let values = [10L, 20L]
  writer.add_dataset("/values", dimensions, Int64Values(values))
  dimensions[0] = 1UL
  values[0] = 99L
  let file = Hdf5File::parse(writer.encode())
  let dataset = file.read_dataset("/values")
  assert_eq(dataset.dataspace.dimensions, [2UL])
  assert_eq(integer_values(dataset), [10L, 20L])
}

///|
test "writer emits multi-chunk fills and filter pipelines" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/raw",
    [3UL, 5UL],
    [2U, 3U],
    UInt64Values([
      0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 6UL, 7UL, 8UL, 9UL, 10UL, 11UL, 12UL, 13UL, 14UL,
    ]),
  )
  let sparse = Array::make(35, -7L)
  sparse[0] = 42L
  sparse[17] = 99L
  sparse[34] = -2L
  writer.add_chunked_dataset(
    "/filtered",
    [5UL, 7UL],
    [2U, 3U],
    Int64Values(sparse),
    fill_value=Int64Values([-7L]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  let file = Hdf5File::parse(writer.encode())
  let raw = file.read_dataset("/raw")
  assert_true(raw.layout.chunk_index is FixedArray(_))
  assert_eq(unsigned_values(raw), [
    0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 6UL, 7UL, 8UL, 9UL, 10UL, 11UL, 12UL, 13UL, 14UL,
  ])
  let filtered = file.read_dataset("/filtered")
  assert_true(filtered.layout.chunk_index is FixedArray(_))
  assert_eq(integer_values(filtered), sparse)
  let selected = file.read_dataset_selection(
    "/filtered",
    Points([[4UL, 6UL], [0UL, 0UL], [2UL, 3UL], [1UL, 1UL]]),
  )
  match selected.values {
    Integers(values) => assert_eq(values, [-2L, 42L, 99L, -7L])
    _ => abort("expected filtered integer selection")
  }
}

///|
test "writer writes per-chunk filter masks" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/finite",
    [8UL],
    [2U],
    Int64Values([11L, 12L, 21L, 22L, 31L, 32L, 41L, 42L]),
    filters=[Shuffle, Deflate(6)],
  )
  let masks : Array[UInt32] = [0U, 1U, 2U, 3U]
  for index in 0..<4 {
    writer.set_chunk_filter_mask("/finite", index, masks[index])
  }
  writer.add_extensible_dataset(
    "/extensible",
    [4UL, 2UL],
    [None, Some(2UL)],
    [1U, 2U],
    Int64Values([1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L]),
    filters=[Shuffle, Deflate(6)],
  )
  for index in 0..<4 {
    writer.set_chunk_filter_mask("/extensible", index, masks[index])
  }
  let file = Hdf5File::parse(writer.encode())
  assert_eq(integer_values(file.read_dataset("/finite")), [
    11L, 12L, 21L, 22L, 31L, 32L, 41L, 42L,
  ])
  assert_eq(integer_values(file.read_dataset("/extensible")), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L,
  ])

  let excessive = try {
    writer.set_chunk_filter_mask("/finite", 0, 4U)
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    excessive,
    Some(InvalidArgument("chunk filter mask exceeds the filter pipeline")),
  )

  let outside = try {
    writer.set_chunk_filter_mask("/finite", 4, 0U)
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    outside,
    Some(InvalidArgument("chunk index is outside the dataset grid")),
  )

  let unfiltered = try {
    writer.add_chunked_dataset(
      "/unfiltered",
      [2UL],
      [1U],
      Int64Values([1L, 2L]),
    )
    writer.set_chunk_filter_mask("/unfiltered", 0, 0U)
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    unfiltered,
    Some(InvalidArgument("dataset has no filters for a chunk mask")),
  )
}

///|
test "writer preserves chunk filter masks across multi-axis growth" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/masked_multi",
    [2UL, 2UL],
    [None, None],
    [1U, 1U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
    filters=[Shuffle, Deflate(5)],
  )
  writer.set_chunk_filter_mask("/masked_multi", 3, 1U)
  let index = writer.writer_dataset_index("/masked_multi")
  let initial = encode_dataset_chunks(
    writer.datasets[index],
    empty_writable_heap(),
    [],
    writer.custom_filters,
  )
  assert_eq(initial[3].filter_mask, 1U)

  writer.resize_dataset("/masked_multi", [2UL, 3UL])
  let resized = encode_dataset_chunks(
    writer.datasets[index],
    empty_writable_heap(),
    [],
    writer.custom_filters,
  )
  assert_eq(resized[3].filter_mask, 0U)
  assert_eq(resized[4].filter_mask, 1U)

  writer.append_dataset("/masked_multi", [1UL, 1UL], Int64Values([5L]))
  let appended = encode_dataset_chunks(
    writer.datasets[index],
    empty_writable_heap(),
    [],
    writer.custom_filters,
  )
  assert_eq(appended[5].filter_mask, 1U)
  assert_eq(
    integer_values(
      Hdf5File::parse(writer.encode()).read_dataset("/masked_multi"),
    ),
    [1L, 2L, -1L, -1L, 3L, 4L, -1L, -1L, -1L, -1L, -1L, 5L],
  )
}

///|
test "writer emits integer scale-offset chunks" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/auto",
    [8UL],
    [4U],
    Int32Values([10, -7, 12, 13, 100, -7, 101, 102]),
    fill_value=Int32Values([-7]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/fixed",
    [6UL],
    [3U],
    Int16Values([100, 101, 102, 200, 201, 202]),
    fill_value=Int16Values([-1]),
    filters=[ScaleOffset(4)],
  )
  writer.add_chunked_dataset(
    "/pipeline",
    [6UL],
    [3U],
    Int32Values([1000, 1001, 1002, 2000, 2001, 2002]),
    fill_value=Int32Values([-1]),
    filters=[ScaleOffset(0), Deflate(6), Fletcher32],
  )
  writer.add_chunked_dataset(
    "/full",
    [4UL],
    [2U],
    Int32Values([-5, -4, -3, -2]),
    fill_value=Int32Values([0]),
    filters=[ScaleOffset(32)],
  )
  writer.add_chunked_dataset(
    "/i8",
    [4UL],
    [4U],
    Int8Values([-5, -1, 7, 9]),
    fill_value=Int8Values([-1]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/u16",
    [3UL],
    [3U],
    UInt16Values([10000, 10001, 10002]),
    fill_value=UInt16Values([42]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/i64",
    [3UL],
    [3U],
    Int64Values([-(1L << 40), 0L, 1L << 40]),
    fill_value=Int64Values([-1L]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/u64",
    [3UL],
    [3U],
    UInt64Values([1UL << 40, (1UL << 40) + 1UL, (1UL << 40) + 2UL]),
    fill_value=UInt64Values([7UL]),
    filters=[ScaleOffset(0)],
  )
  let file = Hdf5File::parse(writer.encode())
  assert_eq(integer_values(file.read_dataset("/auto")), [
    10L, -7L, 12L, 13L, 100L, -7L, 101L, 102L,
  ])
  assert_eq(integer_values(file.read_dataset("/fixed")), [
    100L, 101L, 102L, 200L, 201L, 202L,
  ])
  assert_eq(integer_values(file.read_dataset("/pipeline")), [
    1000L, 1001L, 1002L, 2000L, 2001L, 2002L,
  ])
  assert_eq(integer_values(file.read_dataset("/full")), [-5L, -4L, -3L, -2L])
  assert_eq(integer_values(file.read_dataset("/i8")), [-5L, -1L, 7L, 9L])
  assert_eq(unsigned_values(file.read_dataset("/u16")), [
    10000UL, 10001UL, 10002UL,
  ])
  assert_eq(integer_values(file.read_dataset("/i64")), [
    -(1L << 40),
    0L,
    1L << 40,
  ])
  assert_eq(unsigned_values(file.read_dataset("/u64")), [
    1UL << 40,
    (1UL << 40) + 1UL,
    (1UL << 40) + 2UL,
  ])
}

///|
test "writer emits floating-point scale-offset chunks" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/f32",
    [6UL],
    [3U],
    Float32Values([
      Float(1.25),
      Float(2.5),
      Float(-1.75),
      Float(9.5),
      Float(-9.5),
      Float(0.0),
    ]),
    fill_value=Float32Values([Float(-9.5)]),
    filters=[ScaleOffset(2)],
  )
  writer.add_chunked_dataset(
    "/f64",
    [5UL],
    [5U],
    Float64Values([1.5, -2.5, 3.5, -9.5, 0.0]),
    fill_value=Float64Values([-9.5]),
    filters=[ScaleOffset(1)],
  )
  writer.add_chunked_dataset(
    "/pipeline",
    [6UL],
    [3U],
    Float32Values([
      Float(1.25),
      Float(2.5),
      Float(-1.75),
      Float(9.5),
      Float(-9.5),
      Float(0.0),
    ]),
    fill_value=Float32Values([Float(-9.5)]),
    filters=[ScaleOffset(2), Deflate(6)],
  )
  let file = Hdf5File::parse(writer.encode())
  assert_eq(float_values(file.read_dataset("/f32")), [
    1.25, 2.5, -1.75, 9.5, -9.5, 0.0,
  ])
  assert_eq(float_values(file.read_dataset("/f64")), [1.5, -2.5, 3.5, -9.5, 0.0])
  assert_eq(float_values(file.read_dataset("/pipeline")), [
    1.25, 2.5, -1.75, 9.5, -9.5, 0.0,
  ])
  let selected = file.read_dataset_selection(
    "/f32",
    Points([[0UL], [2UL], [4UL]]),
  )
  match selected.values {
    Floats(values) => assert_eq(values, [1.25, -1.75, -9.5])
    _ => abort("expected filtered floating-point selection")
  }
}

///|
test "writer emits N-bit chunks for padded arrays compounds and no-op types" {
  let writer = Hdf5Writer::new()
  let padded = Datatype::write_integer(true, 4, precision=12, offset=4)
  let padded_be = Datatype::write_integer_with_order(
    true,
    2,
    false,
    precision=9,
    offset=3,
  )
  let unsigned = Datatype::write_integer(false, 1, precision=4, offset=2)
  writer.add_chunked_dataset(
    "/padded",
    [7UL],
    [3U],
    StructuredValues(padded, [
      SignedInteger(-2048L),
      SignedInteger(-7L),
      SignedInteger(0L),
      SignedInteger(7L),
      SignedInteger(2047L),
      SignedInteger(300L),
      SignedInteger(-300L),
    ]),
    fill_value=StructuredValues(padded, [SignedInteger(-7L)]),
    filters=[Nbit],
  )
  writer.add_chunked_dataset(
    "/padded_be",
    [5UL],
    [4U],
    StructuredValues(padded_be, [
      SignedInteger(-256L),
      SignedInteger(-1L),
      SignedInteger(0L),
      SignedInteger(1L),
      SignedInteger(255L),
    ]),
    filters=[Nbit, Deflate(6)],
  )
  writer.add_chunked_dataset(
    "/unsigned",
    [3UL],
    [3U],
    StructuredValues(unsigned, [
      UnsignedInteger(0UL),
      UnsignedInteger(1UL),
      UnsignedInteger(15UL),
    ]),
    filters=[Nbit],
  )
  let compound = Datatype::write_compound([
    ("left", padded),
    ("right", padded_be),
  ])
  writer.add_chunked_dataset(
    "/compound",
    [2UL],
    [2U],
    StructuredValues(compound, [
      Compound([
        { name: "left", value: SignedInteger(-8L), },
        { name: "right", value: SignedInteger(-256L), },
      ]),
      Compound([
        { name: "left", value: SignedInteger(2047L), },
        { name: "right", value: SignedInteger(255L), },
      ]),
    ]),
    filters=[Nbit],
  )
  let array = Datatype::write_array(padded, [2UL])
  writer.add_chunked_dataset(
    "/array",
    [2UL],
    [2U],
    StructuredValues(array, [
      Elements([SignedInteger(-2048L), SignedInteger(7L)]),
      Elements([SignedInteger(300L), SignedInteger(-300L)]),
    ]),
    filters=[Nbit],
  )
  writer.add_chunked_dataset(
    "/noop",
    [3UL],
    [2U],
    FixedStringValues(["alpha", "beta", "gamma"], 8),
    filters=[Nbit, Deflate(6)],
  )
  writer.add_dataset("/target", [1UL], Int64Values([9L]))
  writer.add_chunked_dataset(
    "/reference",
    [2UL],
    [2U],
    ObjectReferenceValues([Some("/target"), None]),
    filters=[Nbit],
  )

  let file = Hdf5File::parse(writer.encode())
  let chunked_header = file.object_header_at(file.resolve("/compound").address)
  let chunked_filters = parse_filters(
    chunked_header.first(msg_filter_pipeline).unwrap(),
  )
  assert_eq(chunked_filters[0].parameters, [
    18U, 0U, 2U, 3U, 6U, 2U, 0U, 1U, 4U, 0U, 12U, 4U, 4U, 1U, 2U, 1U, 9U, 3U,
  ])
  assert_eq(integer_values(file.read_dataset("/padded")), [
    -2048L, -7L, 0L, 7L, 2047L, 300L, -300L,
  ])
  assert_eq(integer_values(file.read_dataset("/padded_be")), [
    -256L, -1L, 0L, 1L, 255L,
  ])
  assert_eq(unsigned_values(file.read_dataset("/unsigned")), [0UL, 1UL, 15UL])
  match file.read_dataset("/compound").values {
    Structured(values) =>
      assert_eq(values, [
        Compound([
          { name: "left", value: SignedInteger(-8L), },
          { name: "right", value: SignedInteger(-256L), },
        ]),
        Compound([
          { name: "left", value: SignedInteger(2047L), },
          { name: "right", value: SignedInteger(255L), },
        ]),
      ])
    _ => abort("expected N-bit compound")
  }
  match file.read_dataset("/array").values {
    Structured(values) =>
      assert_eq(values, [
        Elements([SignedInteger(-2048L), SignedInteger(7L)]),
        Elements([SignedInteger(300L), SignedInteger(-300L)]),
      ])
    _ => abort("expected N-bit array")
  }
  assert_eq(string_values(file.read_dataset("/noop")), [
    "alpha", "beta", "gamma",
  ])
  match file.read_dataset("/reference").values {
    Structured(values) => {
      assert_eq(values.length(), 2)
      assert_true(values[0] is Reference(_))
      assert_true(values[1] is Reference(_))
    }
    _ => abort("expected N-bit references")
  }
}

///|
test "writer validates N-bit filter ordering and layout" {
  let writer = Hdf5Writer::new()
  let padded = Datatype::write_integer(true, 4, precision=12, offset=4)
  let cases : Array[Hdf5Error?] = [
    try {
      writer.add_chunked_dataset(
        "/after_deflate",
        [1UL],
        [1U],
        Int32Values([1]),
        filters=[Deflate(6), Nbit],
      )
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/duplicate", [1UL], [1U], Int32Values([1]), filters=[
        Nbit,
        Nbit,
      ])
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset(
        "/shuffle_padded",
        [1UL],
        [1U],
        StructuredValues(padded, [SignedInteger(1L)]),
        filters=[Shuffle, Nbit],
      )
      None
    } catch {
      error => Some(error)
    },
    try {
      Datatype::write_integer(true, 4, precision=12, offset=25) |> ignore
      None
    } catch {
      error => Some(error)
    },
  ]
  assert_eq(cases, [
    Some(
      InvalidArgument(
        "N-bit must precede lossless filters and follow only shuffle",
      ),
    ),
    Some(
      InvalidArgument(
        "N-bit must precede lossless filters and follow only shuffle",
      ),
    ),
    Some(InvalidArgument("shuffle with N-bit requires full-precision fields")),
    Some(InvalidArgument("writer integer datatype layout is invalid")),
  ])
}

///|
test "writer validates scale-offset filters" {
  let writer = Hdf5Writer::new()
  let cases : Array[Hdf5Error?] = [
    try {
      writer.add_chunked_dataset(
        "/float",
        [1UL],
        [1U],
        Float32Values([Float(1.5)]),
        filters=[ScaleOffset(39)],
      )
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/bits", [1UL], [1U], Int32Values([1]), filters=[
        ScaleOffset(33),
      ])
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/duplicate", [1UL], [1U], Int32Values([1]), filters=[
        ScaleOffset(0),
        ScaleOffset(0),
      ])
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/order", [1UL], [1U], Int32Values([1]), filters=[
        Deflate(6),
        ScaleOffset(0),
      ])
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset(
        "/lossy_checksum",
        [1UL],
        [1U],
        Float32Values([Float(1.5)]),
        filters=[ScaleOffset(2), Fletcher32],
      )
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/full_range", [1UL], [1U], Int32Values([0]), filters=[
        ScaleOffset(0),
      ])
      writer.add_chunked_dataset("/wide", [1UL], [1U], UInt32Values([0U]), filters=[
        ScaleOffset(0),
      ])
      None
    } catch {
      error => Some(error)
    },
  ]
  assert_eq(cases, [
    Some(
      InvalidArgument(
        "scale-offset decimal digits exceed the datatype precision",
      ),
    ),
    Some(InvalidArgument("scale-offset minimum bits exceed the datatype width")),
    Some(InvalidArgument("scale-offset must be the first writer filter")),
    Some(InvalidArgument("scale-offset must be the first writer filter")),
    Some(
      InvalidArgument(
        "Fletcher32 cannot be combined with floating-point scale-offset",
      ),
    ),
    None,
  ])
}

///|
test "writer skips filters for automatic full-range scale-offset chunks" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/i8",
    [4UL],
    [2U],
    Int8Values([-128, 127, -128, 127]),
    fill_value=Int8Values([0]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/i64",
    [4UL],
    [2U],
    Int64Values([-(1L << 63), (1L << 63) - 1L, -(1L << 63), (1L << 63) - 1L]),
    fill_value=Int64Values([0L]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/f32",
    [4UL],
    [2U],
    Float32Values([Float(-1.0e10), Float(1.0e10), Float(-1.0e10), Float(1.0e10)]),
    fill_value=Float32Values([Float(-9.5)]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/f64",
    [4UL],
    [2U],
    Float64Values([-1.0e20, 1.0e20, -1.0e20, 1.0e20]),
    fill_value=Float64Values([-9.5]),
    filters=[ScaleOffset(0)],
  )
  writer.add_chunked_dataset(
    "/pipeline",
    [4UL],
    [2U],
    Float32Values([Float(-1.0e10), Float(1.0e10), Float(-1.0e10), Float(1.0e10)]),
    fill_value=Float32Values([Float(-9.5)]),
    filters=[ScaleOffset(0), Deflate(6)],
  )
  let file = Hdf5File::parse(writer.encode())
  assert_eq(integer_values(file.read_dataset("/i8")), [-128L, 127L, -128L, 127L])
  assert_eq(integer_values(file.read_dataset("/i64")), [
    -(1L << 63),
    (1L << 63) - 1L,
    -(1L << 63),
    (1L << 63) - 1L,
  ])
  let f32_expected = [-1.0e10, 1.0e10, -1.0e10, 1.0e10]
  assert_eq(float_values(file.read_dataset("/f32")), f32_expected)
  assert_eq(float_values(file.read_dataset("/f64")), [
    -1.0e20, 1.0e20, -1.0e20, 1.0e20,
  ])
  assert_eq(float_values(file.read_dataset("/pipeline")), f32_expected)
  for path in ["/i8", "/i64", "/f32", "/f64", "/pipeline"] {
    let records = relocation_chunk_records(file, path)
    assert_eq(records.length(), 2)
    for record in records {
      assert_eq(record.mask, 1U)
    }
  }
}

///|
test "writer validates chunk metadata filters and fill types" {
  let writer = Hdf5Writer::new()
  let cases : Array[Hdf5Error?] = [
    try {
      writer.add_chunked_dataset(
        "/rank",
        [2UL],
        [1U, 1U],
        Int64Values([1L, 2L]),
      )
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/empty", [0UL], [1U], Int64Values([]))
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset(
        "/fill",
        [1UL],
        [1U],
        Int64Values([1L]),
        fill_value=UInt64Values([0UL]),
      )
      None
    } catch {
      error => Some(error)
    },
    try {
      writer.add_chunked_dataset("/filters", [1UL], [1U], Int64Values([1L]), filters=[
        Deflate(6),
        Shuffle,
      ])
      None
    } catch {
      error => Some(error)
    },
  ]
  assert_eq(cases, [
    Some(InvalidArgument("chunk dimensions must match a simple dataspace")),
    Some(InvalidArgument("chunk dimension is invalid")),
    Some(InvalidArgument("fill value must be one value of the dataset type")),
    Some(InvalidArgument("shuffle must be the first writer filter")),
  ])
}

///|
test "writer fixed arrays handle the page boundary" {
  let writer = Hdf5Writer::new()
  for (path, count) in [("/exact", 1024), ("/many", 1025)] {
    let values = Array::make(count, 0L)
    values[0] = 7L
    values[count - 1] = 9L
    writer.add_chunked_dataset(
      path,
      [count.to_uint64()],
      [1U],
      Int64Values(values),
    )
  }
  let file = Hdf5File::parse(writer.encode())
  for (path, count) in [("/exact", 1024), ("/many", 1025)] {
    let selected = file.read_dataset_selection(
      path,
      Points([[count.to_uint64() - 1UL], [512UL], [0UL]]),
    )
    match selected.values {
      Integers(items) => assert_eq(items, [9L, 0L, 7L])
      _ => fail("expected fixed-array values across the page boundary")
    }
  }
}

///|
test "writer appends resizes and fills extensible datasets" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/series",
    [0UL, 3UL],
    [None, Some(4UL)],
    [2U, 2U],
    Int64Values([]),
    fill_value=Int64Values([-1L]),
  )
  writer.append_dataset(
    "/series",
    [2UL, 3UL],
    Int64Values([1L, 2L, 3L, 4L, 5L, 6L]),
  )
  writer.append_dataset("/series", [1UL, 3UL], Int64Values([7L, 8L, 9L]))
  writer.resize_dataset("/series", [5UL, 3UL])
  let grown_file = Hdf5File::parse(writer.encode())
  let grown = grown_file.read_dataset("/series")
  assert_eq(grown.dataspace.dimensions, [5UL, 3UL])
  assert_eq(grown.dataspace.maximum_dimensions, [0xFFFFFFFFFFFFFFFFUL, 4UL])
  assert_true(grown.layout.chunk_index is ExtensibleArray(_))
  assert_eq(integer_values(grown), [
    1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, -1L, -1L, -1L, -1L, -1L, -1L,
  ])

  writer.resize_dataset("/series", [2UL, 3UL])
  let shrunk = Hdf5File::parse(writer.encode()).read_dataset("/series")
  assert_eq(integer_values(shrunk), [1L, 2L, 3L, 4L, 5L, 6L])
}

///|
test "writer grows multiple unlimited dimensions through a v2 b-tree" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/multi",
    [2UL, 2UL],
    [None, None],
    [1U, 2U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
  )
  writer.resize_dataset("/multi", [3UL, 3UL])
  let encoded = writer.encode()
  let dataset = Hdf5File::parse(encoded).read_dataset("/multi")
  assert_eq(dataset.dataspace.dimensions, [3UL, 3UL])
  assert_eq(dataset.dataspace.maximum_dimensions, [
    0xFFFFFFFFFFFFFFFFUL, 0xFFFFFFFFFFFFFFFFUL,
  ])
  assert_true(dataset.layout.chunk_index is BTreeV2(_))
  assert_eq(integer_values(dataset), [1L, 2L, -1L, 3L, 4L, -1L, -1L, -1L, -1L])
}

///|
test "writer appends multiple unlimited dimensions at the trailing corner" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/multi_append",
    [2UL, 2UL],
    [None, None],
    [1U, 2U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  writer.append_dataset("/multi_append", [1UL, 1UL], Int64Values([5L]))
  writer.append_dataset("/multi_append", [1UL, 2UL], Int64Values([6L, 7L]))
  let dataset = Hdf5File::parse(writer.encode()).read_dataset("/multi_append")
  assert_eq(dataset.dataspace.dimensions, [4UL, 5UL])
  assert_eq(dataset.dataspace.maximum_dimensions, [
    0xFFFFFFFFFFFFFFFFUL, 0xFFFFFFFFFFFFFFFFUL,
  ])
  assert_true(dataset.layout.chunk_index is BTreeV2(_))
  assert_eq(integer_values(dataset), [
    1L, 2L, -1L, -1L, -1L, 3L, 4L, -1L, -1L, -1L, -1L, -1L, 5L, -1L, -1L, -1L, -1L,
    -1L, 6L, 7L,
  ])
}

///|
test "writer writes finite chunked slabs at arbitrary interior coordinates" {
  let writer = Hdf5Writer::new()
  let values : Array[Int64] = []
  for index in 0..<16 {
    values.push(index.to_int64())
  }
  writer.add_chunked_dataset(
    "/grid",
    [4UL, 4UL],
    [2U, 2U],
    Int64Values(values),
    fill_value=Int64Values([-1L]),
    filters=[Shuffle, Deflate(4), Fletcher32],
  )
  writer.write_dataset_slab(
    "/grid",
    [1UL, 1UL],
    [2UL, 3UL],
    Int64Values([100L, 101L, 102L, 103L, 104L, 105L]),
  )
  let file = Hdf5File::parse(writer.encode())
  assert_eq(integer_values(file.read_dataset("/grid")), [
    0L, 1L, 2L, 3L, 4L, 100L, 101L, 102L, 8L, 103L, 104L, 105L, 12L, 13L, 14L, 15L,
  ])
}

///|
test "writer slabs grow unlimited axes beyond the trailing corner" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/series",
    [1UL],
    [None],
    [2U],
    Int64Values([5L]),
    fill_value=Int64Values([-1L]),
  )
  writer.write_dataset_slab("/series", [3UL], [2UL], Int64Values([7L, 8L]))
  let file = Hdf5File::parse(writer.encode())
  let series = file.read_dataset("/series")
  assert_eq(series.dataspace.dimensions, [5UL])
  assert_eq(integer_values(series), [5L, -1L, -1L, 7L, 8L])

  writer.add_extensible_dataset(
    "/matrix",
    [2UL, 2UL],
    [None, None],
    [1U, 2U],
    Int64Values([1L, 2L, 3L, 4L]),
    fill_value=Int64Values([-1L]),
  )
  writer.write_dataset_slab(
    "/matrix",
    [2UL, 3UL],
    [2UL, 2UL],
    Int64Values([10L, 11L, 20L, 21L]),
  )
  let matrix = Hdf5File::parse(writer.encode()).read_dataset("/matrix")
  assert_eq(matrix.dataspace.dimensions, [4UL, 5UL])
  assert_true(matrix.layout.chunk_index is BTreeV2(_))
  assert_eq(integer_values(matrix), [
    1L, 2L, -1L, -1L, -1L, 3L, 4L, -1L, -1L, -1L, -1L, -1L, -1L, 10L, 11L, -1L, -1L,
    -1L, 20L, 21L,
  ])
}

///|
test "writer slabs reject fixed expansion external storage and type changes" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/fixed", [2UL], Int64Values([1L, 2L]))
  let fixed_growth = try {
    writer.write_dataset_slab("/fixed", [1UL], [2UL], Int64Values([3L, 4L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    fixed_growth,
    Some(InvalidArgument("dataset slab extends beyond a fixed dimension")),
  )
  let wrong_type = try {
    writer.write_dataset_slab("/fixed", [0UL], [1UL], UInt64Values([1UL]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_type,
    Some(InvalidArgument("slab values must match the dataset type")),
  )
  let wrong_rank = try {
    writer.write_dataset_slab("/fixed", [], [1UL], Int64Values([1L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_rank,
    Some(InvalidArgument("dataset slab rank does not match the dataset")),
  )
  writer.add_external_dataset("/external", [2UL], Int64Values([1L, 2L]), [
    { file_name: "slab-external.bin", file_offset: 0UL, data_size: 16UL, },
  ])
  let external = try {
    writer.write_dataset_slab("/external", [0UL], [1UL], Int64Values([9L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    external,
    Some(InvalidArgument("external datasets cannot be patched in a builder")),
  )
}

///|
test "writer filters multiple unlimited dimensions through a v2 b-tree" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/filtered_multi",
    [2UL, 2UL],
    [None, None],
    [1U, 2U],
    UInt64Values([1UL, 2UL, 3UL, 4UL]),
    fill_value=UInt64Values([0UL]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  writer.resize_dataset("/filtered_multi", [4UL, 3UL])
  let dataset = Hdf5File::parse(writer.encode()).read_dataset("/filtered_multi")
  assert_true(dataset.layout.chunk_index is BTreeV2(_))
  assert_eq(unsigned_values(dataset), [
    1UL, 2UL, 0UL, 3UL, 4UL, 0UL, 0UL, 0UL, 0UL, 0UL, 0UL, 0UL,
  ])
}

///|
test "writer v2 b-tree chunk storage handles internal nodes" {
  let values : Array[Int64] = []
  for index in 0..<256 {
    values.push((index + 1).to_int64())
  }
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/deep_multi",
    [16UL, 16UL],
    [None, None],
    [1U, 1U],
    Int64Values(values),
    fill_value=Int64Values([-1L]),
  )
  let encoded = writer.encode()
  let dataset = Hdf5File::parse(encoded).read_dataset("/deep_multi")
  assert_true(dataset.layout.chunk_index is BTreeV2(_))
  let selected = Hdf5File::parse(encoded).read_dataset_selection(
    "/deep_multi",
    Points([[15UL, 15UL], [8UL, 8UL], [1UL, 0UL], [0UL, 1UL]]),
  )
  match selected.values {
    Integers(items) => assert_eq(items, [256L, 137L, 17L, 2L])
    _ => fail("expected internal v2 B-tree node values")
  }
}

///|
test "writer extensible arrays use direct data blocks" {
  let values = Array::make(300, 0L)
  values[0] = 1L
  values[127] = 2L
  values[128] = 3L
  values[299] = 4L
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/many",
    [300UL],
    [None],
    [1U],
    Int64Values(values),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  let file = Hdf5File::parse(writer.encode())
  let selected = file.read_dataset_selection(
    "/many",
    Points([[299UL], [128UL], [127UL], [1UL], [0UL]]),
  )
  match selected.values {
    Integers(items) => assert_eq(items, [4L, 3L, 2L, 0L, 1L])
    _ => fail("expected extensible-array direct block values")
  }
}

///|
test "writer extensible arrays use super blocks and paged data blocks" {
  let values = Array::make(134200, 0U)
  values[0] = 1U
  values[243] = 2U
  values[244] = 3U
  values[65523] = 8U
  values[65524] = 9U
  values[131059] = 4U
  values[131060] = 5U
  values[132100] = 6U
  values[134199] = 7U
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/paged",
    [134200UL],
    [None],
    [1U],
    UInt8Values(values),
    filters=[Deflate(6), Fletcher32],
  )
  let file = Hdf5File::parse(writer.encode())
  let selected = file.read_dataset_selection(
    "/paged",
    Points([
      [134199UL],
      [132100UL],
      [131061UL],
      [131060UL],
      [131059UL],
      [65524UL],
      [65523UL],
      [244UL],
      [243UL],
      [0UL],
    ]),
  )
  match selected.values {
    UnsignedIntegers(items) =>
      assert_eq(items, [7UL, 6UL, 0UL, 5UL, 4UL, 9UL, 8UL, 3UL, 2UL, 1UL])
    _ => fail("expected extensible-array super-block values")
  }
}

///|
test "writer rejects chunk grids beyond supported capacity" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/large",
    [0UL, 50000UL],
    [None, Some(50000UL)],
    [1U, 1U],
    Int64Values([]),
  )
  let error = try {
    writer.resize_dataset("/large", [50000UL, 50000UL])
    None
  } catch {
    error => Some(error)
  }
  assert_eq(error, Some(InvalidArgument("writer chunk grid is too large")))
}

///|
test "writer extensible indexes swizzle a nonleading unlimited dimension" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/filtered",
    [2UL, 0UL],
    [Some(2UL), None],
    [1U, 2U],
    UInt64Values([]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  writer.append_dataset(
    "/filtered",
    [2UL, 3UL],
    UInt64Values([1UL, 2UL, 3UL, 4UL, 5UL, 6UL]),
  )
  writer.append_dataset("/filtered", [2UL, 1UL], UInt64Values([7UL, 8UL]))
  let dataset = Hdf5File::parse(writer.encode()).read_dataset("/filtered")
  assert_eq(dataset.dataspace.dimensions, [2UL, 4UL])
  assert_eq(unsigned_values(dataset), [1UL, 2UL, 3UL, 7UL, 4UL, 5UL, 6UL, 8UL])
}

///|
test "writer validates extensible shapes and mutations" {
  let writer = Hdf5Writer::new()
  let missing_unlimited = try {
    writer.add_extensible_dataset(
      "/fixed",
      [2UL],
      [Some(4UL)],
      [2U],
      Int64Values([1L, 2L]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    missing_unlimited,
    Some(
      InvalidArgument(
        "extensible dataset requires at least one unlimited dimension",
      ),
    ),
  )
  let oversized_chunk = try {
    writer.add_extensible_dataset(
      "/oversized_chunk",
      [0UL, 1UL],
      [None, Some(1UL)],
      [0x7FFFFFFFU, 2U],
      Int64Values([]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(oversized_chunk, Some(InvalidArgument("writer chunk is too large")))
  writer.add_extensible_dataset(
    "/values",
    [1UL, 2UL],
    [None, Some(2UL)],
    [1U, 2U],
    Int64Values([1L, 2L]),
  )
  let maximum = try {
    writer.resize_dataset("/values", [2UL, 3UL])
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    maximum,
    Some(InvalidArgument("resized dataset exceeds its maximum dimensions")),
  )
  let append_shape = try {
    writer.append_dataset("/values", [1UL, 1UL], Int64Values([3L]))
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    append_shape,
    Some(InvalidArgument("appended block must match fixed dataset dimensions")),
  )
}

///|
test "writer round-trips narrow integers and float32 across layouts" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/i8", [3UL], Int8Values([-128, 0, 127]))
  writer.add_dataset("/i16", [3UL], Int16Values([-32768, 0, 32767]))
  writer.add_dataset("/i32", [3UL], Int32Values([-2147483647, 0, 2147483647]))
  writer.add_dataset("/u8", [3UL], UInt8Values([0U, 1U, 255U]))
  writer.add_dataset("/u16", [3UL], UInt16Values([0U, 1U, 65535U]))
  writer.add_dataset("/u32", [3UL], UInt32Values([0U, 1U, 0xFFFFFFFFU]))
  writer.add_dataset(
    "/f32",
    [3UL],
    Float32Values([Float(-1.5), Float(0.0), Float(2.25)]),
  )
  writer.add_chunked_dataset(
    "/chunked_i16",
    [5UL],
    [2U],
    Int16Values([-7, 2, -7, 4, -7]),
    fill_value=Int16Values([-7]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  writer.add_extensible_dataset(
    "/growing_f32",
    [0UL],
    [None],
    [2U],
    Float32Values([]),
    fill_value=Float32Values([Float(-1.0)]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  writer.append_dataset(
    "/growing_f32",
    [3UL],
    Float32Values([Float(1.25), Float(2.5), Float(3.75)]),
  )
  writer.resize_dataset("/growing_f32", [4UL])

  let file = Hdf5File::parse(writer.encode())
  assert_eq(integer_values(file.read_dataset("/i8")), [-128L, 0L, 127L])
  assert_eq(integer_values(file.read_dataset("/i16")), [-32768L, 0L, 32767L])
  assert_eq(integer_values(file.read_dataset("/i32")), [
    -2147483647L, 0L, 2147483647L,
  ])
  assert_eq(unsigned_values(file.read_dataset("/u8")), [0UL, 1UL, 255UL])
  assert_eq(unsigned_values(file.read_dataset("/u16")), [0UL, 1UL, 65535UL])
  assert_eq(unsigned_values(file.read_dataset("/u32")), [0UL, 1UL, 0xFFFFFFFFUL])
  assert_eq(float_values(file.read_dataset("/f32")), [-1.5, 0.0, 2.25])
  assert_eq(integer_values(file.read_dataset("/chunked_i16")), [
    -7L, 2L, -7L, 4L, -7L,
  ])
  assert_eq(float_values(file.read_dataset("/growing_f32")), [
    1.25, 2.5, 3.75, -1.0,
  ])
}

///|
test "writer round-trips half-precision floats across layouts" {
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/f16",
    [7UL],
    Float16Values([
      Float(0.0),
      Float(-0.0),
      Float(1.5),
      Float(-2.25),
      Float(0.00006103515625),
      Float(65504.0),
      Float(-65504.0),
    ]),
  )
  writer.add_chunked_dataset(
    "/chunked_f16",
    [5UL],
    [2U],
    Float16Values([Float(1.0), Float(2.0), Float(3.0), Float(4.0), Float(5.0)]),
    fill_value=Float16Values([Float(-1.5)]),
  )
  writer.add_extensible_dataset(
    "/growing_f16",
    [0UL],
    [None],
    [2U],
    Float16Values([]),
    fill_value=Float16Values([Float(-0.5)]),
  )
  writer.append_dataset(
    "/growing_f16",
    [3UL],
    Float16Values([Float(0.25), Float(0.5), Float(0.75)]),
  )
  writer.resize_dataset("/growing_f16", [4UL])
  let structured_type = Datatype::write_float(2)
  writer.add_dataset(
    "/structured_f16",
    [3UL],
    StructuredValues(structured_type, [
      FloatingPoint(0.125),
      FloatingPoint(-3.5),
      FloatingPoint(1024.0),
    ]),
  )

  let file = Hdf5File::parse(writer.encode())
  let metadata = file.read_dataset_metadata("/f16")
  assert_eq(metadata.datatype.class, 1)
  assert_eq(metadata.datatype.size, 2)
  assert_eq(metadata.datatype.bit_precision, 16)
  assert_eq(float_values(file.read_dataset("/f16")), [
    0.0, -0.0, 1.5, -2.25, 0.00006103515625, 65504.0, -65504.0,
  ])
  assert_eq(float_values(file.read_dataset("/chunked_f16")), [
    1.0, 2.0, 3.0, 4.0, 5.0,
  ])
  assert_eq(float_values(file.read_dataset("/growing_f16")), [
    0.25, 0.5, 0.75, -0.5,
  ])
  assert_eq(float_values(file.read_dataset("/structured_f16")), [
    0.125, -3.5, 1024.0,
  ])
}

///|
test "writer rejects narrow integer values outside their datatype" {
  let writer = Hdf5Writer::new()
  let signed = try {
    writer.add_dataset("/signed", [1UL], Int8Values([128]))
    None
  } catch {
    error => Some(error)
  }
  let unsigned = try {
    writer.add_dataset("/unsigned", [1UL], UInt16Values([65536U]))
    None
  } catch {
    error => Some(error)
  }
  let fill = try {
    writer.add_chunked_dataset(
      "/fill",
      [1UL],
      [1U],
      Int8Values([1]),
      fill_value=Int8Values([-129]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(signed, Some(InvalidArgument("Int8 writer value is out of range")))
  assert_eq(
    unsigned,
    Some(InvalidArgument("UInt16 writer value is out of range")),
  )
  assert_eq(fill, Some(InvalidArgument("Int8 writer value is out of range")))
}

///|
fn writer_record_type() -> Datatype raise Hdf5Error {
  let status = Datatype::write_enum(Datatype::write_integer(false, 1), [
    { name: "MISSING", value: EnumValue::Unsigned(0UL), },
    { name: "READY", value: EnumValue::Unsigned(1UL), },
    { name: "DONE", value: EnumValue::Unsigned(2UL), },
  ])
  let samples = Datatype::write_array(Datatype::write_integer(true, 2), [
    2UL, 2UL,
  ])
  Datatype::write_compound([
    ("id", Datatype::write_integer(true, 4)),
    ("status", status),
    ("samples", samples),
    ("label", Datatype::write_fixed_string(6)),
  ])
}

///|
fn writer_record(
  id : Int64,
  status : String,
  samples : Array[Int64],
  label : String,
) -> DatasetValue {
  Compound([
    { name: "id", value: SignedInteger(id), },
    { name: "status", value: Enumeration(status), },
    {
      name: "samples",
      value: Elements(samples.map(value => SignedInteger(value))),
    },
    { name: "label", value: Text(label), },
  ])
}

///|
test "writer encodes compound enum and array values recursively" {
  let writer = Hdf5Writer::new()
  let record_type = writer_record_type()
  let missing = writer_record(0L, "MISSING", [0L, 0L, 0L, 0L], "")
  let first = writer_record(7L, "READY", [1L, 2L, 3L, 4L], "alpha")
  let second = writer_record(-2L, "DONE", [-1L, -2L, -3L, -4L], "beta")
  writer.add_chunked_dataset(
    "/records",
    [3UL],
    [2U],
    StructuredValues(record_type, [first, missing, second]),
    fill_value=StructuredValues(record_type, [missing]),
    filters=[Shuffle, Deflate(6), Fletcher32],
  )
  let array_type = Datatype::write_array(Datatype::write_float(4), [2UL])
  writer.add_dataset(
    "/vectors",
    [2UL],
    StructuredValues(array_type, [
      Elements([FloatingPoint(1.5), FloatingPoint(-2.0)]),
      Elements([FloatingPoint(3.25), FloatingPoint(4.5)]),
    ]),
  )
  writer.add_attribute(
    "/records",
    "prototype",
    [],
    StructuredValues(record_type, [first]),
  )

  let file = Hdf5File::parse(writer.encode())
  let records = file.read_dataset("/records")
  assert_eq(records.datatype.class, 6)
  assert_eq(records.datatype.compound_members.length(), 4)
  assert_eq(structured_values(records), [first, missing, second])
  assert_eq(structured_values(file.read_dataset("/vectors")), [
    Elements([FloatingPoint(1.5), FloatingPoint(-2.0)]),
    Elements([FloatingPoint(3.25), FloatingPoint(4.5)]),
  ])
  match file.attributes("/records")[0].values {
    Some(Structured(values)) => assert_eq(values, [first])
    _ => abort("expected compound attribute")
  }
}

///|
test "writer round-trips nonstandard integer widths" {
  let writer = Hdf5Writer::new()
  let signed_24 = Datatype::write_integer(true, 3)
  let unsigned_40 = Datatype::write_integer(false, 5)
  writer.add_dataset(
    "/signed_24",
    [3UL],
    StructuredValues(signed_24, [
      SignedInteger(42L),
      SignedInteger(-2L),
      SignedInteger(-8388608L),
    ]),
  )
  writer.add_dataset(
    "/unsigned_40",
    [3UL],
    StructuredValues(unsigned_40, [
      UnsignedInteger(0UL),
      UnsignedInteger(1UL),
      UnsignedInteger(0xFFFFFFFFFFUL),
    ]),
  )

  let file = Hdf5File::parse(writer.encode())
  let signed = file.read_dataset("/signed_24")
  assert_eq(signed.datatype.size, 3)
  assert_eq(signed.datatype.bit_precision, 24)
  assert_eq(integer_values(signed), [42L, -2L, -8388608L])
  let unsigned = file.read_dataset("/unsigned_40")
  assert_eq(unsigned.datatype.size, 5)
  assert_eq(unsigned.datatype.bit_precision, 40)
  assert_eq(unsigned_values(unsigned), [0UL, 1UL, 0xFFFFFFFFFFUL])
}

///|
test "writer round-trips big-endian numeric enum and mixed compound values" {
  let writer = Hdf5Writer::new()
  let big_i16 = Datatype::write_integer_with_order(true, 2, false)
  let big_u64 = Datatype::write_integer_with_order(false, 8, false)
  let big_f32 = Datatype::write_float_with_order(4, false)
  let big_f64 = Datatype::write_float_with_order(8, false)
  writer.add_dataset(
    "/big_i16",
    [3UL],
    StructuredValues(big_i16, [
      SignedInteger(-32768L),
      SignedInteger(-1L),
      SignedInteger(12345L),
    ]),
  )
  writer.add_dataset(
    "/big_u64",
    [3UL],
    StructuredValues(big_u64, [
      UnsignedInteger(0UL),
      UnsignedInteger(1UL << 40),
      UnsignedInteger(0xFFFFFFFFFFFFFFFFUL),
    ]),
  )
  writer.add_dataset(
    "/big_f32",
    [3UL],
    StructuredValues(big_f32, [
      FloatingPoint(-1.5),
      FloatingPoint(0.0),
      FloatingPoint(2.25),
    ]),
  )
  writer.add_dataset(
    "/big_f64",
    [3UL],
    StructuredValues(big_f64, [
      FloatingPoint(-1.25),
      FloatingPoint(0.0),
      FloatingPoint(3.5),
    ]),
  )

  let state = Datatype::write_enum(
    Datatype::write_integer_with_order(true, 2, false),
    [
      { name: "LOW", value: EnumValue::Signed(-1L), },
      { name: "HIGH", value: EnumValue::Signed(300L), },
    ],
  )
  writer.add_dataset(
    "/big_state",
    [2UL],
    StructuredValues(state, [Enumeration("HIGH"), Enumeration("LOW")]),
  )

  let samples = Datatype::write_array(
    Datatype::write_integer_with_order(false, 4, false),
    [2UL],
  )
  let record_type = Datatype::write_compound([
    ("id", Datatype::write_integer(true, 4)),
    ("weight", big_f64),
    ("count", Datatype::write_integer_with_order(false, 2, false)),
    ("state", state),
    ("samples", samples),
  ])
  let record = Compound([
    { name: "id", value: SignedInteger(7L), },
    { name: "weight", value: FloatingPoint(-2.5), },
    { name: "count", value: UnsignedInteger(513UL), },
    { name: "state", value: Enumeration("HIGH"), },
    {
      name: "samples",
      value: Elements([UnsignedInteger(1UL), UnsignedInteger(0x10203040UL)]),
    },
  ])
  writer.add_dataset(
    "/big_record",
    [1UL],
    StructuredValues(record_type, [record]),
  )
  writer.add_attribute(
    "/big_record",
    "marker",
    [],
    StructuredValues(Datatype::write_integer_with_order(true, 4, false), [
      SignedInteger(-5L),
    ]),
  )
  writer.add_attribute(
    "/big_record",
    "prototype",
    [],
    StructuredValues(record_type, [record]),
  )

  writer.add_extensible_dataset(
    "/big_fill",
    [1UL],
    [None],
    [2U],
    StructuredValues(big_i16, [SignedInteger(7L)]),
    fill_value=StructuredValues(big_i16, [SignedInteger(-999L)]),
  )
  writer.resize_dataset("/big_fill", [4UL])

  let file = Hdf5File::parse(writer.encode())
  let integers = file.read_dataset("/big_i16")
  assert_eq(integers.datatype.little_endian, false)
  assert_eq(integer_values(integers), [-32768L, -1L, 12345L])
  let unsigned = file.read_dataset("/big_u64")
  assert_eq(unsigned.datatype.little_endian, false)
  assert_eq(unsigned_values(unsigned), [0UL, 1UL << 40, 0xFFFFFFFFFFFFFFFFUL])
  let floats32 = file.read_dataset("/big_f32")
  assert_eq(floats32.datatype.little_endian, false)
  assert_eq(float_values(floats32), [-1.5, 0.0, 2.25])
  let floats64 = file.read_dataset("/big_f64")
  assert_eq(floats64.datatype.little_endian, false)
  assert_eq(float_values(floats64), [-1.25, 0.0, 3.5])
  let states = file.read_dataset("/big_state")
  assert_eq(states.datatype.little_endian, false)
  assert_eq(states.datatype.base_types[0].little_endian, false)
  match states.values {
    Enums(values) => assert_eq(values, ["HIGH", "LOW"])
    _ => abort("expected big-endian enum values")
  }
  assert_eq(states.datatype.enum_members[0].value, EnumValue::Signed(-1L))
  assert_eq(states.datatype.enum_members[1].value, EnumValue::Signed(300L))

  let records = file.read_dataset("/big_record")
  let fields = records.datatype.compound_members
  assert_eq(fields[0].datatype.little_endian, true)
  assert_eq(fields[1].datatype.little_endian, false)
  assert_eq(fields[2].datatype.little_endian, false)
  assert_eq(fields[3].datatype.little_endian, false)
  assert_eq(fields[4].datatype.base_types[0].little_endian, false)
  assert_eq(structured_values(records), [record])
  let attributes = file.attributes("/big_record")
  match attributes.search_by(attribute => attribute.name == "marker") {
    Some(index) => {
      assert_eq(attributes[index].datatype.little_endian, false)
      match attributes[index].values {
        Some(Integers(values)) => assert_eq(values, [-5L])
        _ => abort("expected big-endian integer attribute")
      }
    }
    None => abort("expected big-endian integer attribute")
  }
  match attributes.search_by(attribute => attribute.name == "prototype") {
    Some(index) =>
      match attributes[index].values {
        Some(Structured(values)) => assert_eq(values, [record])
        _ => abort("expected big-endian compound attribute")
      }
    None => abort("expected big-endian compound attribute")
  }
  assert_eq(integer_values(file.read_dataset("/big_fill")), [
    7L, -999L, -999L, -999L,
  ])
}

///|
test "writer round-trips time bitfield and opaque values" {
  let writer = Hdf5Writer::new()
  let time = Datatype::write_time(8)
  let big_time = Datatype::write_time(4, little_endian=false)
  let flags = Datatype::write_bitfield(2, 12, offset=4)
  let opaque_type = Datatype::write_opaque(4, "MOON|V4")
  let untagged = Datatype::write_opaque(3, "")
  writer.add_dataset(
    "/time",
    [3UL],
    StructuredValues(time, [Time(0UL), Time(1700000000UL), Time(42UL)]),
  )
  writer.add_dataset(
    "/big_time",
    [2UL],
    StructuredValues(big_time, [Time(0UL), Time(0x01020304UL)]),
  )
  writer.add_dataset(
    "/flags",
    [3UL],
    StructuredValues(flags, [Bitfield(0UL), Bitfield(1UL), Bitfield(0xABCUL)]),
  )
  writer.add_chunked_dataset(
    "/opaque",
    [2UL],
    [1U],
    StructuredValues(opaque_type, [Opaque(b"\x00\x01\xfe\xff"), Opaque(b"MOON")]),
    filters=[Shuffle, Deflate(6)],
  )
  writer.add_dataset(
    "/untagged",
    [1UL],
    StructuredValues(untagged, [Opaque(b"abc")]),
  )

  let record_type = Datatype::write_compound([
    ("when", time),
    ("flags", flags),
    ("blob", opaque_type),
  ])
  let record = Compound([
    { name: "when", value: Time(1700000000UL), },
    { name: "flags", value: Bitfield(0x345UL), },
    { name: "blob", value: Opaque(b"DATA"), },
  ])
  writer.add_dataset("/record", [1UL], StructuredValues(record_type, [record]))
  writer.add_attribute(
    "/record",
    "flag_marker",
    [],
    StructuredValues(flags, [Bitfield(0x7FFUL)]),
  )
  writer.add_extensible_dataset(
    "/time_fill",
    [1UL],
    [None],
    [2U],
    StructuredValues(time, [Time(7UL)]),
    fill_value=StructuredValues(time, [Time(99UL)]),
  )
  writer.resize_dataset("/time_fill", [3UL])

  let file = Hdf5File::parse(writer.encode())
  let time_dataset = file.read_dataset("/time")
  assert_eq(time_dataset.datatype.class, 2)
  assert_eq(time_dataset.datatype.bit_precision, 64)
  assert_eq(structured_values(time_dataset), [
    Time(0UL),
    Time(1700000000UL),
    Time(42UL),
  ])
  let big_time_dataset = file.read_dataset("/big_time")
  assert_eq(big_time_dataset.datatype.little_endian, false)
  assert_eq(structured_values(big_time_dataset), [Time(0UL), Time(0x01020304UL)])
  let flag_dataset = file.read_dataset("/flags")
  assert_eq(flag_dataset.datatype.class, 4)
  assert_eq(flag_dataset.datatype.bit_offset, 4)
  assert_eq(flag_dataset.datatype.bit_precision, 12)
  assert_eq(structured_values(flag_dataset), [
    Bitfield(0UL),
    Bitfield(1UL),
    Bitfield(0xABCUL),
  ])
  let opaque_dataset = file.read_dataset("/opaque")
  assert_eq(opaque_dataset.datatype.class, 5)
  assert_eq(opaque_dataset.datatype.opaque_tag, "MOON|V4")
  assert_eq(structured_values(opaque_dataset), [
    Opaque(b"\x00\x01\xfe\xff"),
    Opaque(b"MOON"),
  ])
  assert_eq(file.read_dataset("/untagged").datatype.opaque_tag, "")
  assert_eq(structured_values(file.read_dataset("/record")), [record])
  let attributes = file.attributes("/record")
  match attributes.search_by(attribute => attribute.name == "flag_marker") {
    Some(index) =>
      match attributes[index].values {
        Some(Structured(values)) => assert_eq(values, [Bitfield(0x7FFUL)])
        _ => abort("expected bitfield attribute")
      }
    None => abort("expected bitfield attribute")
  }
  assert_eq(structured_values(file.read_dataset("/time_fill")), [
    Time(7UL),
    Time(99UL),
    Time(99UL),
  ])
}

///|
test "writer round-trips variable-length sequences" {
  let writer = Hdf5Writer::new()
  let sequence = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  writer.add_dataset(
    "/sequences",
    [4UL],
    StructuredValues(sequence, [
      Sequence([]),
      Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
      Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
      Sequence([SignedInteger(-1L), SignedInteger(0L)]),
    ]),
  )
  writer.add_attribute(
    "/sequences",
    "prototype",
    [],
    StructuredValues(sequence, [
      Sequence([SignedInteger(7L), SignedInteger(8L)]),
    ]),
  )

  let file = Hdf5File::parse(writer.encode())
  let dataset = file.read_dataset("/sequences")
  assert_eq(dataset.datatype.class, 9)
  assert_eq(dataset.datatype.vlen_is_string, false)
  assert_eq(dataset.datatype.base_types[0].size, 4)
  assert_eq(structured_values(dataset), [
    Sequence([]),
    Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
    Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
    Sequence([SignedInteger(-1L), SignedInteger(0L)]),
  ])
  let attributes = file.attributes("/sequences")
  match attributes[0].values {
    Some(Structured(values)) =>
      assert_eq(values, [Sequence([SignedInteger(7L), SignedInteger(8L)])])
    _ => abort("expected variable-length sequence attribute")
  }
}

///|
test "writer rejects invalid time bitfield and opaque types" {
  let invalid_time : Hdf5Error? = try {
    Datatype::write_time(0) |> ignore
    None
  } catch {
    error => Some(error)
  }
  let invalid_bitfield : Hdf5Error? = try {
    Datatype::write_bitfield(2, 14, offset=4) |> ignore
    None
  } catch {
    error => Some(error)
  }
  let invalid_opaque : Hdf5Error? = try {
    Datatype::write_opaque(0, "") |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    invalid_time,
    Some(InvalidArgument("writer time datatype width is invalid")),
  )
  assert_eq(
    invalid_bitfield,
    Some(InvalidArgument("writer bitfield layout is invalid")),
  )
  assert_eq(
    invalid_opaque,
    Some(InvalidArgument("writer opaque datatype width is invalid")),
  )
  let nested_sequence = Datatype::write_vlen_sequence(
    Datatype::write_vlen_sequence(Datatype::write_integer(true, 4)),
  )
  assert_eq(nested_sequence.class, 9)
  assert_eq(nested_sequence.base_types[0].class, 9)

  let writer = Hdf5Writer::new()
  let sequence = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  let filtered = try {
    writer.add_chunked_dataset(
      "/sequences",
      [1UL],
      [1U],
      StructuredValues(sequence, [Sequence([SignedInteger(1L)])]),
      filters=[Fletcher32],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    filtered,
    Some(
      UnsupportedFeature(
        "Fletcher32 is not supported for variable-length datasets",
      ),
    ),
  )
}

///|
test "writer appends and fills extensible enums" {
  let writer = Hdf5Writer::new()
  let state = Datatype::write_enum(Datatype::write_integer(false, 1), [
    { name: "UNKNOWN", value: EnumValue::Unsigned(0UL), },
    { name: "OPEN", value: EnumValue::Unsigned(1UL), },
    { name: "CLOSED", value: EnumValue::Unsigned(2UL), },
  ])
  writer.add_extensible_dataset(
    "/states",
    [0UL],
    [None],
    [2U],
    StructuredValues(state, []),
    fill_value=StructuredValues(state, [Enumeration("UNKNOWN")]),
  )
  writer.append_dataset(
    "/states",
    [2UL],
    StructuredValues(state, [Enumeration("OPEN"), Enumeration("CLOSED")]),
  )
  writer.resize_dataset("/states", [4UL])
  match Hdf5File::parse(writer.encode()).read_dataset("/states").values {
    Enums(values) => assert_eq(values, ["OPEN", "CLOSED", "UNKNOWN", "UNKNOWN"])
    _ => abort("expected enum values")
  }
}

///|
test "writer validates structured values before encoding" {
  let writer = Hdf5Writer::new()
  let record_type = writer_record_type()
  let wrong_fields = try {
    writer.add_dataset(
      "/bad",
      [1UL],
      StructuredValues(record_type, [
        Compound([
          { name: "status", value: Enumeration("READY"), },
          { name: "id", value: SignedInteger(1L), },
          {
            name: "samples",
            value: Elements([
              SignedInteger(1L),
              SignedInteger(2L),
              SignedInteger(3L),
              SignedInteger(4L),
            ]),
          },
          { name: "label", value: Text("bad"), },
        ]),
      ]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    wrong_fields,
    Some(InvalidArgument("compound value fields are out of order")),
  )
  let oversized_enum = try {
    let invalid = Datatype::write_enum(Datatype::write_integer(false, 1), [
      { name: "TOO_LARGE", value: EnumValue::Unsigned(256UL), },
    ])
    writer.add_dataset(
      "/enum",
      [1UL],
      StructuredValues(invalid, [Enumeration("TOO_LARGE")]),
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    oversized_enum,
    Some(InvalidArgument("structured unsigned integer is out of range")),
  )
}

///|
test "writer round-trips variable-length UTF-8 strings" {
  let writer = Hdf5Writer::new()
  writer.add_dataset(
    "/names",
    [4UL],
    VariableStringValues(["月亮", "HDF5", "", "月亮"]),
  )
  writer.add_chunked_dataset(
    "/chunked_names",
    [5UL],
    [2U],
    VariableStringValues(["alpha", "", "数据", "alpha", ""]),
  )
  writer.add_extensible_dataset(
    "/bounded_names",
    [1UL, 2UL],
    [None, Some(4UL)],
    [1U, 2U],
    VariableStringValues(["a", "b"]),
  )
  writer.add_extensible_dataset(
    "/events",
    [0UL],
    [None],
    [2U],
    VariableStringValues([]),
  )
  writer.append_dataset(
    "/events",
    [2UL],
    VariableStringValues(["start", "结束"]),
  )
  writer.resize_dataset("/events", [3UL])
  writer.add_attribute(
    "/names",
    "description",
    [],
    VariableStringValues(["UTF-8 标签"]),
  )

  let file = Hdf5File::parse(writer.encode())
  let names = file.read_dataset("/names")
  assert_eq(names.datatype.class, 9)
  assert_eq(names.datatype.version, 1)
  assert_eq(names.datatype.base_types.length(), 1)
  assert_eq(names.datatype.base_types[0].class, 0)
  assert_eq(names.datatype.base_types[0].size, 1)
  assert_eq(string_values(file.read_dataset("/names")), [
    "月亮", "HDF5", "", "月亮",
  ])
  assert_eq(string_values(file.read_dataset("/chunked_names")), [
    "alpha", "", "数据", "alpha", "",
  ])
  assert_eq(string_values(file.read_dataset("/bounded_names")), ["a", "b"])
  assert_eq(string_values(file.read_dataset("/events")), ["start", "结束", ""])
  match file.attributes("/names")[0].values {
    Some(Strings(values)) => assert_eq(values, ["UTF-8 标签"])
    _ => abort("expected variable-length string attribute")
  }
}

///|
test "writer filters variable-length values with shuffle and deflate" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/strings",
    [5UL],
    [2U],
    VariableStringValues(["alpha", "", "数据", "alpha", ""]),
    filters=[Shuffle, Deflate(6)],
  )
  writer.add_extensible_dataset(
    "/extensible_strings",
    [0UL],
    [None],
    [1U],
    VariableStringValues([]),
    filters=[Shuffle, Deflate(6)],
  )
  writer.append_dataset(
    "/extensible_strings",
    [3UL],
    VariableStringValues(["first", "", "third"]),
  )
  let sequence = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  writer.add_chunked_dataset(
    "/sequences",
    [4UL],
    [2U],
    StructuredValues(sequence, [
      Sequence([]),
      Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
      Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
      Sequence([SignedInteger(-1L), SignedInteger(0L)]),
    ]),
    filters=[Shuffle, Deflate(6)],
  )

  let file = Hdf5File::parse(writer.encode())
  assert_eq(string_values(file.read_dataset("/strings")), [
    "alpha", "", "数据", "alpha", "",
  ])
  assert_eq(string_values(file.read_dataset("/extensible_strings")), [
    "first", "", "third",
  ])
  assert_eq(structured_values(file.read_dataset("/sequences")), [
    Sequence([]),
    Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
    Sequence([SignedInteger(1L), SignedInteger(-2L), SignedInteger(3L)]),
    Sequence([SignedInteger(-1L), SignedInteger(0L)]),
  ])
}

///|
test "writer rejects vlen-incompatible filters" {
  let fletcher32 = try {
    Hdf5Writer::new().add_chunked_dataset(
      "/strings",
      [2UL],
      [1U],
      VariableStringValues(["alpha", ""]),
      filters=[Deflate(6), Fletcher32],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    fletcher32,
    Some(
      UnsupportedFeature(
        "Fletcher32 is not supported for variable-length datasets",
      ),
    ),
  )
  let scaleoffset = try {
    Hdf5Writer::new().add_extensible_dataset(
      "/strings",
      [0UL],
      [None],
      [1U],
      VariableStringValues([]),
      filters=[ScaleOffset(0)],
    )
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    scaleoffset,
    Some(
      UnsupportedFeature(
        "scale-offset writer filter requires fixed-size numeric values",
      ),
    ),
  )
}

///|
test "writer round-trips custom variable-length fills" {
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/strings",
    [3UL],
    [2U],
    VariableStringValues(["value", "", ""]),
    fill_value=VariableStringValues(["missing"]),
  )
  writer.add_extensible_dataset(
    "/extensible_strings",
    [0UL],
    [None],
    [1U],
    VariableStringValues([]),
    fill_value=VariableStringValues(["missing"]),
  )
  writer.resize_dataset("/extensible_strings", [4UL])

  let file = Hdf5File::parse(writer.encode())
  assert_eq(string_values(file.read_dataset("/strings")), ["value", "", ""])
  assert_eq(string_values(file.read_dataset("/extensible_strings")), [
    "missing", "missing", "missing", "missing",
  ])

  let sequence = Datatype::write_vlen_sequence(Datatype::write_integer(true, 4))
  writer.add_extensible_dataset(
    "/sequences",
    [0UL],
    [None],
    [1U],
    StructuredValues(sequence, []),
    fill_value=StructuredValues(sequence, [Sequence([SignedInteger(1L)])]),
  )
  writer.resize_dataset("/sequences", [3UL])
  let file = Hdf5File::parse(writer.encode())
  assert_eq(structured_values(file.read_dataset("/sequences")), [
    Sequence([SignedInteger(1L)]),
    Sequence([SignedInteger(1L)]),
    Sequence([SignedInteger(1L)]),
  ])
}

///|
test "N-bit compound client data preserves padded member layouts" {
  let left = Datatype::write_integer(true, 4, precision=12, offset=4)
  let right = Datatype::write_integer_with_order(
    true,
    2,
    false,
    precision=9,
    offset=3,
  )
  assert_eq(right.bit_precision, 9)
  assert_eq(right.bit_offset, 3)
  let compound = Datatype::write_compound([("left", left), ("right", right)])
  assert_eq(compound.compound_members[1].datatype.bit_precision, 9)
  assert_eq(compound.compound_members[1].datatype.bit_offset, 3)
  assert_eq(nbit_client_data(compound, 2), [
    18U, 0U, 2U, 3U, 6U, 2U, 0U, 1U, 4U, 0U, 12U, 4U, 4U, 1U, 2U, 1U, 9U, 3U,
  ])
}

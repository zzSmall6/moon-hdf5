///|
test "nested variable-length shrinking clones independent heap descriptors" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_vlen_string())
  let value = Sequence([Text("alpha"), Text("")])
  let fill = Sequence([Text("fill"), Text("keep")])
  for filtered in [false, true] {
    let writer = Hdf5Writer::new()
    writer.add_extensible_dataset(
      "/data",
      [4UL],
      [None],
      [2U],
      StructuredValues(datatype, Array::make(4, value)),
      fill_value=StructuredValues(datatype, [fill]),
      filters=if filtered { [Shuffle, Deflate(4)] } else { [] },
    ) catch {
      error => fail("add nested heap dataset: " + error.message())
    }
    let encoded = writer.encode() catch {
      error => fail("encode nested heap dataset: " + error.message())
    }
    let file = Hdf5File::parse(encoded) catch {
      error => fail("parse nested heap dataset: " + error.message())
    }
    let shrunk = file.resize_dataset("/data", [3UL]) catch {
      error => fail("shrink nested heap dataset: " + error.message())
    }
    let small = Hdf5File::parse(shrunk) catch {
      error => fail("parse shrunk nested heap dataset: " + error.message())
    }
    let regrown = small.resize_dataset("/data", [4UL]) catch {
      error => fail("grow nested heap dataset: " + error.message())
    }
    let grown = Hdf5File::parse(regrown) catch {
      error => fail("parse grown nested heap dataset: " + error.message())
    }
    assert_eq(
      structured_values(
        grown.read_dataset("/data") catch {
          error => fail("read nested heap dataset: " + error.message())
        },
      ),
      [value, value, value, fill],
    )
    let records = relocation_chunk_records(grown, "/data") catch {
      error => fail("inspect nested heap chunks: " + error.message())
    }
    assert_true(!records.is_empty())
    let header = grown.object_header_at(grown.resolve("/data").address)
    let metadata = grown.read_dataset_metadata("/data")
    let filters = match header.first(msg_filter_pipeline) {
      Some(message) =>
        parse_filters(message, custom_filters=grown.custom_filters)
      None => []
    }
    let descriptors : Array[(UInt64, UInt64)] = []
    let chunk_size = chunk_byte_size(
      metadata.layout.chunk_dimensions,
      datatype.size,
    )
    for record in records {
      let chunk = read_filtered_chunk(
        grown.bytes,
        record.address,
        grown.superblock.base_address,
        record.size,
        filters,
        record.mask,
        datatype.size,
        chunk_size,
      ).to_fixedarray()
      let decoded = chunk.unsafe_reinterpret_as_bytes()
      for element in 0..<(chunk_size / datatype.size) {
        let descriptor = element * datatype.size
        let address = read_uint_at(
          decoded,
          descriptor + 4,
          grown.superblock.offset_size,
          true,
        ) catch {
          error => fail("read nested heap address: " + error.message())
        }
        let index = read_uint_at(
          decoded,
          descriptor + 4 + grown.superblock.offset_size,
          4,
          true,
        ) catch {
          error => fail("read nested heap descriptor: " + error.message())
        }
        let token = (address, index)
        assert_true(!descriptors.contains(token))
        descriptors.push(token)
      }
    }
  }
}

///|
test "fixed-array nested variable-length shrinking clones boundary heaps" {
  let datatype = Datatype::write_vlen_sequence(Datatype::write_vlen_string())
  let value = Sequence([Text("alpha"), Text("")])
  let fill = Sequence([Text("fill"), Text("keep")])
  let writer = Hdf5Writer::new()
  writer.add_chunked_dataset(
    "/data",
    [4UL, 4UL],
    [2U, 2U],
    StructuredValues(datatype, Array::make(16, value)),
    fill_value=StructuredValues(datatype, [fill]),
    filters=[Shuffle, Deflate(4)],
  ) catch {
    error => fail("add fixed-array nested heap dataset: " + error.message())
  }
  let file = Hdf5File::parse(writer.encode()) catch {
    error => fail("parse fixed-array nested heap dataset: " + error.message())
  }
  assert_true(
    file.read_dataset_metadata("/data").layout.chunk_index is FixedArray(_),
  )
  let small = Hdf5File::parse(
    file.resize_dataset("/data", [3UL, 3UL]) catch {
      error =>
        fail("shrink fixed-array nested heap dataset: " + error.message())
    },
  )
  assert_eq(
    structured_values(small.read_dataset("/data")),
    Array::make(9, value),
  )
  let grown = Hdf5File::parse(
    small.resize_dataset("/data", [4UL, 4UL]) catch {
      error => fail("grow fixed-array nested heap dataset: " + error.message())
    },
  )
  let expected = Array::make(16, fill)
  for row in 0..<3 {
    for column in 0..<3 {
      expected[row * 4 + column] = value
    }
  }
  assert_eq(structured_values(grown.read_dataset("/data")), expected)
}

///|
fn shrink_then_grow_reference_file(
  file : Hdf5File,
  path : String,
) -> Hdf5File raise Hdf5Error {
  let small = Hdf5File::parse(
    file.resize_dataset(path, [3UL]) catch {
      error => raise InvalidField("shrink " + path + ": " + error.message())
    },
  )
  Hdf5File::parse(
    small.resize_dataset(path, [4UL]) catch {
      error => raise InvalidField("grow " + path + ": " + error.message())
    },
  )
}

///|
test "heap-backed reference datasets shrink and keep targets resolvable" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [2UL], Int32Values([1, 2]))
  writer.add_dataset("/matrix", [2UL, 2UL], Int32Values([1, 2, 3, 4]))
  writer.add_group("/group")
  writer.add_attribute("/group", "label", [], FixedStringValues(["group"], 8))
  let object_type = Datatype::write_version4_object_reference()
  let region_type = Datatype::write_version4_region_reference()
  let legacy_region_type = Datatype::write_region_reference()
  let attribute_type = Datatype::write_version4_attribute_reference()
  writer.add_extensible_dataset(
    "/objects",
    [4UL],
    [None],
    [2U],
    StructuredValues(
      object_type,
      Array::make(4, ObjectReference(Some("/target"))),
    ),
  )
  writer.add_extensible_dataset(
    "/regions",
    [4UL],
    [None],
    [2U],
    StructuredValues(
      region_type,
      Array::make(4, RegionReference(Some("/matrix"), RegionAll)),
    ),
  )
  writer.add_extensible_dataset(
    "/legacy_regions",
    [4UL],
    [None],
    [2U],
    StructuredValues(
      legacy_region_type,
      Array::make(4, RegionReference(Some("/matrix"), RegionAll)),
    ),
  )
  writer.add_extensible_dataset(
    "/attributes",
    [4UL],
    [None],
    [2U],
    StructuredValues(
      attribute_type,
      Array::make(4, AttributeReference(Some("/group"), "label")),
    ),
  )
  let file = Hdf5File::parse(writer.encode())
  let objects = shrink_then_grow_reference_file(file, "/objects") catch {
    error => fail("shrink/grow object references: " + error.message())
  }
  let object_references = reference_value_bytes(
    objects.read_dataset("/objects") catch {
      error => fail("read object references: " + error.message())
    },
  )
  for index in 0..<3 {
    match objects.resolve_object_reference(object_references[index]) {
      Some(target) => assert_eq(target.path, Some("/target"))
      None => fail("expected a retained object reference")
    }
  }
  assert_true(objects.resolve_object_reference(object_references[3]) is None)

  for path in ["/regions", "/legacy_regions"] {
    let regions = shrink_then_grow_reference_file(file, path) catch {
      error => fail("shrink/grow " + path + ": " + error.message())
    }
    let references = reference_value_bytes(
      regions.read_dataset(path) catch {
        error => fail("read " + path + ": " + error.message())
      },
    )
    for index in 0..<3 {
      assert_eq(
        patched_region_selection(regions, references[index]),
        (Some("/matrix"), RegionAll),
      )
    }
    assert_true(regions.resolve_region_reference(references[3]) is None)
  }

  let attributes = shrink_then_grow_reference_file(file, "/attributes") catch {
    error => fail("shrink/grow attribute references: " + error.message())
  }
  let attribute_references = reference_value_bytes(
    attributes.read_dataset("/attributes") catch {
      error => fail("read attribute references: " + error.message())
    },
  )
  for index in 0..<3 {
    match attributes.resolve_attribute_reference(attribute_references[index]) {
      Some(target) => {
        assert_eq(target.path, Some("/group"))
        assert_eq(target.attribute_name, "label")
      }
      None => fail("expected a retained attribute reference")
    }
  }
  assert_true(
    attributes.resolve_attribute_reference(attribute_references[3]) is None,
  )
}

///|
test "variable-length reference sequences shrink recursively" {
  let reference_type = Datatype::write_version4_object_reference()
  let datatype = Datatype::write_vlen_sequence(reference_type)
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [1UL], Int32Values([7]))
  writer.add_extensible_dataset(
    "/data",
    [4UL],
    [None],
    [2U],
    StructuredValues(
      datatype,
      Array::make(4, Sequence([ObjectReference(Some("/target"))])),
    ),
    filters=[Shuffle, Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/data", [3UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/data", [4UL]))
  match grown.read_dataset("/data").values {
    Structured(values) => {
      assert_eq(values.length(), 4)
      for index in 0..<3 {
        match values[index] {
          Sequence([Reference(reference)]) =>
            match grown.resolve_object_reference(reference) {
              Some(target) => assert_eq(target.path, Some("/target"))
              None => fail("expected a retained sequence reference")
            }
          _ => fail("expected a sequence containing one reference")
        }
      }
      assert_eq(values[3], Sequence([]))
    }
    _ => fail("expected nested reference sequence values")
  }
}

///|
test "compound values with strings and references shrink recursively" {
  let datatype = Datatype::write_compound([
    ("name", Datatype::write_vlen_string()),
    ("target", Datatype::write_version4_object_reference()),
  ])
  let value = Compound([
    { name: "name", value: Text("alpha"), },
    { name: "target", value: ObjectReference(Some("/target")), },
  ])
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [1UL], Int32Values([9]))
  writer.add_extensible_dataset(
    "/records",
    [4UL],
    [None],
    [2U],
    StructuredValues(datatype, Array::make(4, value)),
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/records", [3UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/records", [4UL]))
  match grown.read_dataset("/records").values {
    Structured(values) => {
      assert_eq(values.length(), 4)
      for index in 0..<3 {
        match values[index] {
          Compound(
            [
              { name: "name", value: Text("alpha"), },
              { name: "target", value: Reference(reference), },
            ]
          ) =>
            match grown.resolve_object_reference(reference) {
              Some(target) => assert_eq(target.path, Some("/target"))
              None => fail("expected a retained compound reference")
            }
          _ => fail("expected a compound value with a string and reference")
        }
      }
    }
    _ => fail("expected compound values")
  }
}

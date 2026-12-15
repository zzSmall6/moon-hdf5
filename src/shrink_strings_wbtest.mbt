///|
test "string shrinking preserves extent intersections and regrowth fills" {
  for reserve in [0, 16384] {
    for array in [false, true] {
      for fill in ["", "缺省"] {
        for filtered in [false, true] {
          let writer = Hdf5Writer::new()
          writer.set_file_space_reserve(reserve)
          let values = Array::makei(16, index => {
            if index % 3 == 0 {
              ""
            } else {
              "值-" + index.to_string()
            }
          })
          writer.add_extensible_dataset(
            "/data",
            [4UL, 4UL],
            if array {
              [None, Some(4UL)]
            } else {
              [None, None]
            },
            [2U, 2U],
            VariableStringValues(values),
            fill_value=VariableStringValues([fill]),
            filters=if filtered { [Shuffle, Deflate(4)] } else { [] },
          )
          let original = Hdf5File::parse(writer.encode())
          for dimensions in [[3UL, 3UL], [2UL, 4UL], [0UL, 4UL]] {
            let small = Hdf5File::parse(
              original.resize_dataset("/data", dimensions),
            )
            let grown = Hdf5File::parse(
              small.resize_dataset("/data", [4UL, 4UL]),
            )
            let expected = Array::makei(16, index => {
              if index / 4 < dimensions[0].to_int() &&
                index % 4 < dimensions[1].to_int() {
                values[index]
              } else {
                fill
              }
            })
            assert_eq(
              resize_test_strings(grown.read_dataset("/data")),
              expected,
            )
          }
          assert_eq(resize_test_strings(original.read_dataset("/data")), values)
        }
      }
    }
  }
}

///|
test "resize releases superseded global heap collections" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(65536)
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    VariableStringValues(
      Array::makei(16, index => "value-" + index.to_string()),
    ),
    fill_value=VariableStringValues([""]),
  )
  let file = Hdf5File::parse(writer.encode())
  let node = file.resolve("/data")
  let refs : Array[UInt64] = []
  file.object_global_heap_refs(file.object_header_at(node.address), refs)
  assert_true(!refs.is_empty())
  let old_sections = refs.map(address => {
    file.global_heap_collection_section(address)
  })
  let shrunk = Hdf5File::parse(file.resize_dataset("/data", [0UL, 4UL]))
  for section in old_sections {
    assert_true(free_sections_contain(shrunk, section.address, section.size))
  }
  assert_eq(resize_test_strings(shrunk.read_dataset("/data")), [])
}

///|
test "vlen string shrink reclaims fully discarded chunks" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(65536)
  let values = Array::makei(16, index => "value-" + index.to_string())
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    VariableStringValues(values),
    fill_value=VariableStringValues([""]),
  )
  let file = Hdf5File::parse(writer.encode())
  let removed = relocation_chunk_records(file, "/data").filter(record => {
    record.offsets[0] >= 2UL
  })
  assert_eq(removed.length(), 2)
  let mut removed_size = 0UL
  for record in removed {
    removed_size = removed_size + record.size
  }
  let free = raw_allocation_free_total(file)
  let shrunk = Hdf5File::parse(file.resize_dataset("/data", [2UL, 4UL]))
  assert_eq(raw_allocation_free_total(shrunk), free + removed_size)
  for record in removed {
    assert_true(free_sections_contain(shrunk, record.address, record.size))
  }
  assert_eq(
    resize_test_strings(shrunk.read_dataset("/data")),
    Array::makei(8, index => "value-" + index.to_string()),
  )
}

///|
test "mixed string resize and repeated partial shrink preserve only retained values" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    VariableStringValues(
      Array::makei(16, index => "value-" + index.to_string()),
    ),
    fill_value=VariableStringValues(["missing"]),
    filters=[Deflate(4)],
  )
  let file = Hdf5File::parse(writer.encode())
  let mixed = Hdf5File::parse(file.resize_dataset("/data", [3UL, 6UL]))
  let small = Hdf5File::parse(mixed.resize_dataset("/data", [1UL, 3UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/data", [4UL, 4UL]))
  assert_eq(
    resize_test_strings(grown.read_dataset("/data")),
    Array::makei(16, index => {
      if index < 3 {
        "value-" + index.to_string()
      } else {
        "missing"
      }
    }),
  )
}

///|
test "sanitized string slots own distinct heap objects including custom fills" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    VariableStringValues(Array::make(16, "same")),
    fill_value=VariableStringValues(["same"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/data", [3UL, 3UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/data", [4UL, 4UL]))
  let metadata = grown.read_dataset_metadata("/data")
  let seen : Array[(UInt64, UInt64)] = []
  for record in relocation_chunk_records(grown, "/data") {
    if record.offsets == [0UL, 0UL] {
      continue
    }
    let payload = read_filtered_chunk(
      grown.bytes,
      record.address,
      0UL,
      record.size,
      [],
      0U,
      16,
      64,
    )
    for element in 0..<4 {
      let start = element * metadata.datatype.size
      let token = (
        read_uint_at(payload, start + 4, 8, true),
        read_uint_at(payload, start + 12, 4, true),
      )
      assert_true(!seen.contains(token))
      seen.push(token)
    }
  }
  assert_eq(seen.length(), 12)
  assert_eq(
    resize_test_strings(grown.read_dataset("/data")),
    Array::make(16, "same"),
  )
}

///|
test "string boundary cloning splits collections at the heap index limit" {
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/data",
    [65536UL],
    [None],
    [65536U],
    VariableStringValues(Array::make(65536, "a")),
    fill_value=VariableStringValues(["b"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let small = Hdf5File::parse(file.resize_dataset("/data", [65535UL]))
  let grown = Hdf5File::parse(small.resize_dataset("/data", [65536UL]))
  match
    grown.read_dataset_selection("/data", Points([[0UL], [65534UL], [65535UL]])).values {
    Strings(values) => assert_eq(values, ["a", "a", "b"])
    _ => fail("expected string values")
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
  assert_eq(
    read_uint_at(
      grown.bytes,
      record.address.to_int() + 65534 * 16 + 12,
      4,
      true,
    ),
    65535UL,
  )
  assert_eq(
    read_uint_at(
      grown.bytes,
      record.address.to_int() + 65535 * 16 + 12,
      4,
      true,
    ),
    1UL,
  )
}

///|
test "nested string arrays and object references shrink successfully" {
  let nested = Datatype::write_array(Datatype::write_vlen_string(), [1UL])
  let writer = Hdf5Writer::new()
  writer.add_extensible_dataset(
    "/nested",
    [4UL],
    [None],
    [2U],
    StructuredValues(nested, Array::make(4, Elements([Text("nested")]))),
  )
  writer.add_extensible_dataset(
    "/refs",
    [4UL],
    [None],
    [2U],
    ObjectReferenceValues([None, None, None, None]),
  )
  let original = writer.encode()
  let file = Hdf5File::parse(original)
  let shrunk = Hdf5File::parse(file.resize_dataset("/nested", [3UL]))
  assert_eq(shrunk.read_dataset_metadata("/nested").dataspace.dimensions, [3UL])
  match shrunk.read_dataset("/nested").values {
    Structured(values) => {
      assert_eq(values.length(), 3)
      for value in values {
        assert_true(value is Elements([Text("nested")]))
      }
    }
    _ => fail("expected nested string values")
  }
  let grown = Hdf5File::parse(shrunk.resize_dataset("/nested", [4UL]))
  assert_eq(grown.read_dataset_metadata("/nested").dataspace.dimensions, [4UL])
  let references = Hdf5File::parse(file.resize_dataset("/refs", [3UL]))
  match references.read_dataset("/refs").values {
    Structured(values) => {
      assert_eq(values.length(), 3)
      for value in values {
        match value {
          Reference(reference) =>
            assert_true(references.resolve_object_reference(reference) is None)
          _ => fail("expected object reference values")
        }
      }
    }
    _ => fail("expected object reference values")
  }
  assert_eq(file.bytes, original)
}

///|
test "invalid retained string descriptors abort shrinking without committing space changes" {
  let writer = Hdf5Writer::new()
  writer.set_file_space_reserve(16384)
  writer.add_extensible_dataset(
    "/data",
    [4UL, 4UL],
    [None, None],
    [2U, 2U],
    VariableStringValues(Array::makei(16, index => "text-" + index.to_string())),
    fill_value=VariableStringValues(["missing"]),
  )
  let file = Hdf5File::parse(writer.encode())
  let output = file.bytes.to_fixedarray()
  for record in relocation_chunk_records(file, "/data") {
    if record.offsets == [2UL, 0UL] {
      patch_little_endian_uint(
        output,
        record.address.to_int() + 12,
        4,
        0UL,
        "test invalid heap index",
      )
    }
  }
  let bytes = output.unsafe_reinterpret_as_bytes()
  let malformed = Hdf5File::parse(bytes)
  let error = try {
    malformed.resize_dataset("/data", [3UL, 3UL]) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    error,
    Some(InvalidField("variable-length string heap index is invalid")),
  )
  assert_eq(malformed.bytes, bytes)
  assert_eq(allocation_free_total(malformed), 16384UL)
  assert_eq(malformed.read_dataset_metadata("/data").dataspace.dimensions, [
    4UL, 4UL,
  ])
}

///|
test "string heaps reject collection length truncation before encoding" {
  let valid = encode_patch_heap([b"value"], 2)
  assert_eq(valid.data.length(), 4096)
  let error = try {
    encode_patch_heap(Array::make(4096, b"value"), 2) |> ignore
    None
  } catch {
    error => Some(error)
  }
  assert_eq(
    error,
    Some(
      UnsupportedFeature("variable-length heap exceeds the file length width"),
    ),
  )
}

///|
test "writer creates null datasets with primitive structured and vlen types" {
  let integer = Datatype::write_integer(true, 4)
  let compound = Datatype::write_compound([
    ("id", integer),
    ("label", Datatype::write_fixed_string(8)),
  ])
  let writer = Hdf5Writer::new()
  writer.add_null_dataset("/empty_i32", integer)
  writer.add_null_dataset("/empty_vlen", Datatype::write_vlen_string())
  writer.add_null_dataset("/empty_compound", compound)
  writer.add_attribute(
    "/empty_i32",
    "unit",
    [],
    FixedStringValues(["items"], 8),
  )
  let file = Hdf5File::parse(writer.encode())
  for
    (path, datatype_class, datatype_size) in [
      ("/empty_i32", 0, 4),
      ("/empty_vlen", 9, 16),
      ("/empty_compound", 6, 12),
    ] {
    let dataset = file.read_dataset(path)
    assert_true(dataset.dataspace.kind == Null)
    assert_eq(dataset.dataspace.dimensions, [])
    let metadata = file.read_dataset_metadata(path)
    assert_eq(metadata.datatype.class, datatype_class)
    assert_eq(metadata.datatype.size, datatype_size)
    assert_eq(metadata.layout.layout_class, 1)
  }
  let attribute = file.attributes("/empty_i32")[0]
  assert_eq(attribute.name, "unit")
  match attribute.values.unwrap() {
    Strings(values) => assert_eq(values, ["items"])
    _ => abort("expected null-dataset attribute string")
  }
  assert_true(
    try {
      file.patch_dataset_values("/empty_i32", Int32Values([])) |> ignore
      false
    } catch {
      UnsupportedFeature(_) => true
      _ => false
    },
  )
}

///|
test "null datasets reject root duplicate and invalid datatypes" {
  let writer = Hdf5Writer::new()
  writer.add_null_dataset("/empty", Datatype::write_float(8))
  assert_true(
    try {
      writer.add_null_dataset("/", Datatype::write_integer(true, 4))
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
  assert_true(
    try {
      writer.add_null_dataset("/empty", Datatype::write_integer(true, 4))
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
  let invalid = Datatype::write_version4_object_reference_with_address_size(4)
  assert_true(
    try {
      writer.add_null_dataset("/invalid", invalid)
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
}

///|
test "writer creates null attributes distinct from scalar and empty simple" {
  let integer = Datatype::write_integer(true, 4)
  let compound = Datatype::write_compound([
    ("id", integer),
    ("label", Datatype::write_fixed_string(8)),
  ])
  let writer = Hdf5Writer::new()
  writer.add_group("/meta")
  writer.add_dataset("/values", [1UL], Int32Values([5]))
  writer.add_null_attribute("/meta", "null_group", integer)
  writer.add_null_attribute("/values", "null_i32", integer)
  writer.add_null_attribute(
    "/values",
    "null_vlen",
    Datatype::write_vlen_string(),
  )
  writer.add_null_attribute("/values", "null_compound", compound)
  writer.add_attribute("/values", "scalar_note", [], Int32Values([7]))
  writer.add_attribute(
    "/values",
    "empty_simple_note",
    [0UL, 3UL],
    Int32Values([]),
  )
  let file = Hdf5File::parse(writer.encode())
  let attributes = file.attributes("/values")
  for
    (name, datatype_class, datatype_size) in [
      ("null_i32", 0, 4),
      ("null_vlen", 9, 16),
      ("null_compound", 6, 12),
    ] {
    let attribute = find_attribute(attributes, name)
    assert_true(attribute.dataspace.kind == Null)
    assert_eq(attribute.dataspace.dimensions, [])
    assert_eq(attribute.datatype.class, datatype_class)
    assert_eq(attribute.datatype.size, datatype_size)
  }
  let group_attribute = find_attribute(file.attributes("/meta"), "null_group")
  assert_true(group_attribute.dataspace.kind == Null)
  let scalar = find_attribute(attributes, "scalar_note")
  assert_true(scalar.dataspace.kind == Scalar)
  assert_eq(scalar.dataspace.dimensions, [])
  match scalar.values.unwrap() {
    Integers(values) => assert_eq(values, [7L])
    _ => abort("expected scalar attribute values")
  }
  let empty_simple = find_attribute(attributes, "empty_simple_note")
  assert_true(empty_simple.dataspace.kind == Simple)
  assert_eq(empty_simple.dataspace.dimensions, [0UL, 3UL])
  assert_true(
    try {
      file.patch_attribute_values(
        "/values",
        "null_i32",
        StructuredValues(integer, []),
      )
      |> ignore
      false
    } catch {
      UnsupportedFeature(_) => true
      _ => false
    },
  )
}

///|
test "null attributes support file editing and reject invalid updates" {
  let integer = Datatype::write_integer(true, 4)
  let compound = Datatype::write_compound([
    ("id", integer),
    ("label", Datatype::write_fixed_string(8)),
  ])
  let writer = Hdf5Writer::new()
  writer.add_dataset("/values", [1UL], Int32Values([5]))
  let file = Hdf5File::parse(writer.encode())
  let edited = Hdf5File::parse(
    file.add_null_attribute("/values", "edited_meta", compound),
  )
  let attribute = find_attribute(edited.attributes("/values"), "edited_meta")
  assert_true(attribute.dataspace.kind == Null)
  assert_eq(attribute.datatype.class, 6)
  assert_eq(attribute.datatype.size, 12)
  assert_true(
    try {
      edited.patch_attribute_values(
        "/values",
        "edited_meta",
        StructuredValues(compound, []),
      )
      |> ignore
      false
    } catch {
      UnsupportedFeature(_) => true
      _ => false
    },
  )
  assert_true(
    try {
      edited.add_null_attribute("/values", "edited_meta", integer) |> ignore
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
  assert_true(
    try {
      file.add_null_attribute("/missing", "meta", integer) |> ignore
      false
    } catch {
      InvalidField(_) => true
      _ => false
    },
  )
  let invalid = Datatype::write_version4_object_reference_with_address_size(4)
  assert_true(
    try {
      file.add_null_attribute("/values", "invalid", invalid) |> ignore
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
  let renamed = Hdf5File::parse(
    edited.rename_attribute("/values", "edited_meta", "renamed_meta"),
  )
  let renamed_attribute = find_attribute(
    renamed.attributes("/values"),
    "renamed_meta",
  )
  assert_true(renamed_attribute.dataspace.kind == Null)
  let deleted = Hdf5File::parse(
    renamed.delete_attribute("/values", "renamed_meta"),
  )
  assert_eq(deleted.attributes("/values").length(), 0)
  assert_eq(integer_values(deleted.read_dataset("/values")), [5L])
}

///|
test "file editor creates null datasets with preserved datatypes" {
  let integer = Datatype::write_integer(true, 4)
  let compound = Datatype::write_compound([
    ("id", integer),
    ("label", Datatype::write_fixed_string(8)),
  ])
  let writer = Hdf5Writer::new()
  writer.add_group("/target")
  let base = Hdf5File::parse(writer.encode())
  let with_i32 = Hdf5File::parse(
    base.add_null_dataset("/target", "empty_i32", integer),
  )
  let with_vlen = Hdf5File::parse(
    with_i32.add_null_dataset(
      "/target",
      "empty_vlen",
      Datatype::write_vlen_string(),
    ),
  )
  let file = Hdf5File::parse(
    with_vlen.add_null_dataset("/target", "empty_compound", compound),
  )
  for
    (name, datatype_class, datatype_size) in [
      ("empty_i32", 0, 4),
      ("empty_vlen", 9, 16),
      ("empty_compound", 6, 12),
    ] {
    let path = "/target/" + name
    let dataset = file.read_dataset(path)
    assert_true(dataset.dataspace.kind == Null)
    assert_eq(dataset.dataspace.dimensions, [])
    let metadata = file.read_dataset_metadata(path)
    assert_eq(metadata.datatype.class, datatype_class)
    assert_eq(metadata.datatype.size, datatype_size)
    assert_eq(metadata.layout.layout_class, 1)
  }
  assert_true(
    try {
      file.patch_dataset_values("/target/empty_i32", Int32Values([])) |> ignore
      false
    } catch {
      UnsupportedFeature(_) => true
      _ => false
    },
  )
  assert_true(
    try {
      file.add_null_dataset("/target", "empty_i32", integer) |> ignore
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
}

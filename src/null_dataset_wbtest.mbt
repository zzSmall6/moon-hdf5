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

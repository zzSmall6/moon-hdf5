///|
fn assert_resolved_object_references(
  file : Hdf5File,
  values : Array[DatasetValue],
  address : UInt64,
) -> Unit raise Hdf5Error {
  for value in values {
    let reference = match value {
      Reference(bytes) => bytes
      _ => raise InvalidField("expected an object reference")
    }
    let resolved = match file.resolve_object_reference(reference) {
      Some(resolved) => resolved
      None => raise InvalidField("expected a non-null object reference")
    }
    guard resolved.address == address &&
      resolved.kind == Dataset &&
      resolved.path == Some("/real/target") else {
      raise InvalidField("nested reference did not resolve the alias")
    }
  }
}

///|
test "writer reference values resolve hard-link aliases" {
  let writer = Hdf5Writer::new()
  writer.add_group("/real")
  writer.add_dataset("/real/target", [3UL], Int64Values([10L, 20L, 30L]))
  writer.add_attribute("/real/target", "unit", [], Int64Values([7L]))
  writer.add_hard_link("/", "real_alias", "/real")
  writer.add_hard_link("/real", "target_alias", "/real/target")

  let object_type = Datatype::write_version4_object_reference()
  writer.add_dataset(
    "/objects",
    [3UL],
    StructuredValues(object_type, [
      ObjectReference(Some("/real_alias/target")),
      ObjectReference(Some("/real/target_alias")),
      ObjectReference(Some("/real_alias/target_alias")),
    ]),
  )
  writer.add_attribute(
    "/real",
    "target_reference",
    [1UL],
    StructuredValues(object_type, [ObjectReference(Some("/real_alias/target"))]),
  )

  let region_type = Datatype::write_version4_region_reference()
  writer.add_dataset(
    "/regions",
    [1UL],
    StructuredValues(region_type, [
      RegionReference(
        Some("/real_alias/target"),
        RegionHyperslab([0UL], [1UL], [2UL], [1UL]),
      ),
    ]),
  )

  let attribute_type = Datatype::write_version4_attribute_reference()
  writer.add_dataset(
    "/attributes",
    [2UL],
    StructuredValues(attribute_type, [
      AttributeReference(Some("/real/target_alias"), "unit"),
      AttributeReference(Some("/real_alias/target"), "unit"),
    ]),
  )

  let compound_type = Datatype::write_compound([
    ("reference", object_type),
    ("label", Datatype::write_fixed_string(4)),
  ])
  writer.add_dataset(
    "/nested",
    [1UL],
    StructuredValues(compound_type, [
      Compound([
        {
          name: "reference",
          value: ObjectReference(Some("/real_alias/target_alias")),
        },
        { name: "label", value: Text("ok"), },
      ]),
    ]),
  )

  let array_type = Datatype::write_array(object_type, [2UL])
  writer.add_dataset(
    "/nested_array",
    [1UL],
    StructuredValues(array_type, [
      Elements([
        ObjectReference(Some("/real_alias/target")),
        ObjectReference(Some("/real/target_alias")),
      ]),
    ]),
  )

  let sequence_type = Datatype::write_vlen_sequence(object_type)
  writer.add_dataset(
    "/nested_sequence",
    [1UL],
    StructuredValues(sequence_type, [
      Sequence([
        ObjectReference(Some("/real_alias/target_alias")),
        ObjectReference(Some("/real_alias/target")),
      ]),
    ]),
  )

  let file = Hdf5File::parse(writer.encode())
  let target = file.resolve("/real/target")
  let objects = reference_value_bytes(file.read_dataset("/objects"))
  for reference in objects {
    assert_eq(
      file.resolve_object_reference(reference),
      Some({
        address: target.address,
        kind: Dataset,
        path: Some("/real/target"),
      }),
    )
  }
  match find_attribute(file.attributes("/real"), "target_reference").values {
    Some(Structured([Reference(reference)])) =>
      assert_eq(
        file.resolve_object_reference(reference),
        Some({
          address: target.address,
          kind: Dataset,
          path: Some("/real/target"),
        }),
      )
    _ => fail("expected an aliased object-reference attribute")
  }

  let regions = reference_value_bytes(file.read_dataset("/regions"))
  let region = match file.resolve_region_reference(regions[0]) {
    Some(region) => region
    None => fail("expected an aliased region reference")
  }
  assert_eq(region.path, Some("/real/target"))
  assert_eq(region.selection, RegionHyperslab([0UL], [1UL], [2UL], [1UL]))
  assert_eq(writer_region_integer_values(file, regions[0]), [10L, 20L])

  let attributes = reference_value_bytes(file.read_dataset("/attributes"))
  for reference in attributes {
    assert_eq(
      file.resolve_attribute_reference(reference),
      Some({
        address: target.address,
        kind: Dataset,
        path: Some("/real/target"),
        attribute_name: "unit",
      }),
    )
    let attribute = match file.read_attribute_reference(reference) {
      Some(attribute) => attribute
      None => fail("expected an aliased attribute reference")
    }
    match attribute.values {
      Some(Integers(values)) => assert_eq(values, [7L])
      _ => fail("expected the referenced attribute value")
    }
  }

  match file.read_dataset("/nested").values {
    Structured([Compound(fields)]) => {
      let index = fields.search_by(field => field.name == "reference").unwrap()
      let reference = match fields[index].value {
        Reference(bytes) => bytes
        _ => fail("expected a nested object reference")
      }
      assert_eq(
        file.resolve_object_reference(reference),
        Some({
          address: target.address,
          kind: Dataset,
          path: Some("/real/target"),
        }),
      )
    }
    _ => fail("expected a compound with a nested reference")
  }

  match file.read_dataset("/nested_array").values {
    Structured([Elements(references)]) =>
      assert_resolved_object_references(file, references, target.address)
    _ => fail("expected an array of nested references")
  }
  match file.read_dataset("/nested_sequence").values {
    Structured([Sequence(references)]) =>
      assert_resolved_object_references(file, references, target.address)
    _ => fail("expected a sequence of nested references")
  }
}

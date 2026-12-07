///|
test "writer hard links resolve groups datasets and committed datatypes" {
  let writer = Hdf5Writer::new()
  writer.add_group("/source")
  writer.add_dataset("/source/data", [3UL], Int32Values([4, 5, 6]))
  writer.add_committed_datatype("/types/i32", Datatype::write_integer(true, 4))
  writer.add_hard_link("/", "source_alias", "/source")
  writer.add_hard_link("/source", "data_alias", "/source/data")
  writer.add_hard_link("/", "type_alias", "/types/i32")
  writer.add_attribute(
    "/source_alias",
    "unit",
    [],
    FixedStringValues(["count"], 8),
  )
  let file = Hdf5File::parse(writer.encode())
  let source = file.resolve("/source")
  let alias_node = file.resolve("/source_alias")
  assert_eq(alias_node.address, source.address)
  assert_true(alias_node.kind == Group)
  assert_eq(
    file.resolve("/source_alias/data").address,
    file.resolve("/source/data").address,
  )
  assert_eq(
    file.resolve("/source/data_alias").address,
    file.resolve("/source/data").address,
  )
  assert_eq(
    file.resolve("/type_alias").address,
    file.resolve("/types/i32").address,
  )
  assert_eq(integer_values(file.read_dataset("/source_alias/data")), [
    4L, 5L, 6L,
  ])
  assert_eq(integer_values(file.read_dataset("/source/data_alias")), [
    4L, 5L, 6L,
  ])
  assert_eq(file.attributes("/source")[0].name, "unit")
  assert_eq(file.attributes("/source_alias")[0].name, "unit")
}

///|
test "writer hard links use dense groups and resolve alias prefixes" {
  let writer = Hdf5Writer::new()
  writer.add_group("/links")
  writer.add_group("/tree")
  writer.add_dataset("/target", [1UL], Int32Values([9]))
  for index in 0..<10 {
    writer.add_hard_link("/links", "alias_" + index.to_string(), "/target")
  }
  writer.add_hard_link("/", "alias_of_alias", "/links/alias_0")
  writer.add_hard_link("/", "tree_alias", "/tree")
  writer.add_group("/tree_alias/nested")
  writer.add_dataset("/tree_alias/new", [2UL], Int32Values([11, 12]))
  writer.add_group("/tree/inner")
  writer.add_hard_link("/tree", "inner_alias", "/tree/inner")
  writer.add_dataset("/tree/inner_alias/deep", [1UL], Int32Values([13]))
  writer.add_committed_datatype(
    "/tree_alias/integer",
    Datatype::write_integer(true, 4),
  )
  writer.add_attribute(
    "/tree_alias/new",
    "unit",
    [],
    FixedStringValues(["count"], 8),
  )
  writer.add_soft_link("/tree_alias", "latest", "new")
  writer.add_external_link("/tree_alias", "external", "target.h5", "/remote")
  writer.add_hard_link("/", "new_alias", "/tree_alias/new")
  let file = Hdf5File::parse(writer.encode())
  let header = file.object_header_at(file.resolve("/links").address)
  assert_eq(header.find(msg_link).length(), 0)
  assert_eq(file.links(header).length(), 10)
  for index in 0..<10 {
    assert_eq(
      file.resolve("/links/alias_" + index.to_string()).address,
      file.resolve("/target").address,
    )
  }
  assert_eq(
    file.resolve("/alias_of_alias").address,
    file.resolve("/target").address,
  )
  assert_eq(file.resolve("/tree_alias/nested").kind, Group)
  assert_eq(
    file.resolve("/tree_alias/new").address,
    file.resolve("/tree/new").address,
  )
  assert_eq(
    file.resolve("/new_alias").address,
    file.resolve("/tree/new").address,
  )
  assert_eq(
    file.resolve("/tree/inner_alias/deep").address,
    file.resolve("/tree/inner/deep").address,
  )
  assert_eq(
    file.resolve("/tree_alias/integer").address,
    file.resolve("/tree/integer").address,
  )
  assert_eq(file.read_dataset("/tree_alias/new").datatype.class, 0)
  assert_eq(file.attributes("/tree/new")[0].name, "unit")
  assert_eq(file.resolve("/tree/latest").path, "/tree/new")
  assert_eq(
    file.resolve("/tree_alias/latest").address,
    file.resolve("/tree/new").address,
  )
  assert_true(
    file
    .walk()
    .any(node => node.path == "/tree/external" && node.kind == Unknown),
  )
  assert_true(
    try {
      writer.add_hard_link("/links", "alias_0", "/target")
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
  assert_true(
    try {
      writer.add_hard_link("/links", "missing_target", "/missing")
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
  assert_true(
    try {
      writer.add_dataset("/links/alias_0/child", [1UL], Int32Values([1]))
      false
    } catch {
      InvalidArgument(_) => true
      _ => false
    },
  )
}

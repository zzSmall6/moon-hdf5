///|
fn main {
  let args = @env.args()
  if args.length() != 2 {
    eprintln("usage: moon run src/cmd/hard_link_demo -- <output.h5>")
    return
  }
  let status = try {
    let writer = @lib.Hdf5Writer::new()
    writer.add_group("/source")
    writer.add_dataset("/source/data", [3UL], @lib.Int32Values([4, 5, 6]))
    writer.add_committed_datatype(
      "/types/i32",
      @lib.Datatype::write_integer(true, 4),
    )
    writer.add_hard_link("/", "source_alias", "/source")
    writer.add_hard_link("/source", "data_alias", "/source/data")
    writer.add_hard_link("/", "type_alias", "/types/i32")
    writer.add_group("/source_alias/nested")
    writer.add_dataset("/source_alias/created", [2UL], @lib.Int32Values([7, 8]))
    writer.add_attribute(
      "/source_alias/created",
      "unit",
      [],
      @lib.FixedStringValues(["count"], 8),
    )
    writer.add_soft_link("/source_alias", "latest", "created")
    writer.add_hard_link("/", "created_alias", "/source_alias/created")
    let reference_type = @lib.Datatype::write_object_reference()
    writer.add_dataset(
      "/aliased_references",
      [3UL],
      @lib.StructuredValues(reference_type, [
        @lib.ObjectReference(Some("/source_alias/data")),
        @lib.ObjectReference(Some("/source/data_alias")),
        @lib.ObjectReference(Some("/created_alias")),
      ]),
    )
    writer.add_group("/links")
    for index in 0..<10 {
      writer.add_hard_link(
        "/links",
        "alias_" + index.to_string(),
        "/source/data",
      )
    }
    writer.add_hard_link("/", "alias_of_alias", "/links/alias_0")
    @fs.write_bytes_to_file(args[1], writer.encode())
    0
  } catch {
    error => {
      eprintln("hard link demo failed: " + error.to_string())
      1
    }
  }
  @sys.exit(status)
}

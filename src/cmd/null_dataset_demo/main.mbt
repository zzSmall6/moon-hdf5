///|
fn main {
  let args = @env.args()
  if args.length() != 2 {
    eprintln("usage: moon run src/cmd/null_dataset_demo -- <output.h5>")
    return
  }
  let status = try {
    let writer = @lib.Hdf5Writer::new()
    let compound = @lib.Datatype::write_compound([
      ("id", @lib.Datatype::write_integer(true, 4)),
      ("label", @lib.Datatype::write_fixed_string(8)),
    ])
    writer.add_null_dataset("/empty_i32", @lib.Datatype::write_integer(true, 4))
    writer.add_null_dataset("/empty_vlen", @lib.Datatype::write_vlen_string())
    writer.add_null_dataset("/empty_compound", compound)
    writer.add_attribute(
      "/empty_i32",
      "unit",
      [],
      @lib.FixedStringValues(["items"], 8),
    )
    writer.add_dataset("/empty_simple", [0UL, 3UL], @lib.Int32Values([]))
    writer.add_dataset("/scalar", [], @lib.Int32Values([42]))
    @fs.write_bytes_to_file(args[1], writer.encode())
    0
  } catch {
    error => {
      eprintln("null dataset demo failed: " + error.to_string())
      1
    }
  }
  @sys.exit(status)
}

///|
fn run(args : Array[String]) -> Int32 {
  if args.length() != 4 {
    eprintln(
      "usage: moon run src/cmd/compaction_demo -- <fragmented.h5> <compacted.h5> <streamed.h5>",
    )
    return 2
  }
  try {
    let writer = @lib.Hdf5Writer::new()
    writer.set_user_block_content(b"moon-hdf5 compaction demo")
    writer.add_group("/keep")
    writer.add_dataset(
      "/keep/values",
      [8UL],
      @lib.Int64Values([1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L]),
    )
    writer.add_attribute(
      "/keep/values",
      "unit",
      [],
      @lib.FixedStringValues(["count"], 8),
    )
    writer.add_compact_dataset(
      "/keep/compact",
      [3UL],
      @lib.Int32Values([11, 12, 13]),
    )
    writer.add_dataset(
      "/keep/names",
      [3UL],
      @lib.VariableStringValues(["alpha", "beta", "gamma"]),
    )
    writer.add_dataset(
      "/keep/refs",
      [3UL],
      @lib.ObjectReferenceValues([
        Some("/keep/values"),
        Some("/keep/names"),
        None,
      ]),
    )
    writer.add_chunked_dataset(
      "/keep/compressed",
      [12UL, 12UL],
      [4U, 12U],
      @lib.Int32Values(Array::makei(144, index => index * 3 - 20)),
      filters=[@lib.Szip(@lib.NearestNeighbor, 8)],
    )
    writer.add_dataset(
      "/discard",
      [262144UL],
      @lib.Int32Values(Array::makei(262144, index => index)),
    )
    writer.add_hard_link("/", "values_alias", "/keep/values")
    writer.add_soft_link("/", "soft_names", "/keep/names")

    let fragmented = writer.encode()
    let edited = @lib.Hdf5File::parse(fragmented).delete_object("/discard")
    @fs.write_bytes_to_file(args[1], edited)
    let options : @lib.Hdf5CompactionOptions = {
      page_size: 4096,
      reserve_bytes: 8192,
      keep_user_block: true,
    }
    let compacted = @lib.Hdf5File::parse(edited).compact(options~)
    @fs.write_bytes_to_file(args[2], compacted)
    let streamed_sink = @lib.Hdf5MemorySink::new()
    @lib.Hdf5File::parse_source(edited).compact_to(streamed_sink, options~)
    let streamed = streamed_sink.to_bytes()
    @fs.write_bytes_to_file(args[3], streamed)
    println(
      "wrote " +
      args[1] +
      " (" +
      edited.length().to_string() +
      " bytes) and " +
      args[2] +
      " (" +
      compacted.length().to_string() +
      " bytes) and " +
      args[3] +
      " (" +
      streamed.length().to_string() +
      " bytes)",
    )
    0
  } catch {
    error => {
      eprintln("compaction demo error: " + error.to_string())
      1
    }
  }
}

///|
fn main {
  @sys.exit(run(@env.args()))
}
